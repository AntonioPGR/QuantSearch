#include "a2c_agent.hpp"

#include <torch/torch.h>

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <vector>

#include "../config.hpp"
#include "agent_utils.hpp"

namespace quantsearch {

namespace {

struct A2CNetImpl : torch::nn::Module {
	A2CNetImpl(int64_t in_dim, int64_t act_dim) {
		fc1 = register_module("fc1", torch::nn::Linear(in_dim, 128));
		fc2 = register_module("fc2", torch::nn::Linear(128, 64));
		actor_mean = register_module("actor_mean", torch::nn::Linear(64, act_dim));
		critic = register_module("critic", torch::nn::Linear(64, 1));
		log_std = register_parameter("log_std", torch::full({act_dim}, -0.5));
		torch::NoGradGuard guard;
		actor_mean->weight.mul_(0.05);
		actor_mean->bias.zero_();
	}

	std::pair<torch::Tensor, torch::Tensor> forward(const torch::Tensor& x) {
		auto h = torch::relu(fc1->forward(x));
		h = torch::relu(fc2->forward(h));
		return {actor_mean->forward(h), critic->forward(h).squeeze(-1)};
	}

	torch::nn::Linear fc1{nullptr}, fc2{nullptr}, actor_mean{nullptr}, critic{nullptr};
	torch::Tensor log_std;
};
TORCH_MODULE(A2CNet);

} // namespace

struct A2CMatrixAgent::Implementation {
	std::string name = "a2c_matrix";
	std::size_t stock_count;
	bool training = true;
	torch::Device device{torch::cuda::is_available() ? torch::kCUDA : torch::kCPU};
	A2CNet net{nullptr};
	std::unique_ptr<torch::optim::Adam> optimizer;

	std::vector<torch::Tensor> states;
	std::vector<torch::Tensor> actions;
	std::vector<torch::Tensor> values;
	std::vector<double> rewards;
	std::vector<bool> terminals;

	explicit Implementation(std::size_t stocks) : stock_count(stocks) {
		if (stock_count == 0) throw std::invalid_argument("A2CMatrixAgent needs at least one stock");
	}

	void ensureInitialized(int64_t in_dim) {
		if (net) return;
		net = A2CNet(in_dim, static_cast<int64_t>(stock_count));
		net->to(device);
		optimizer = std::make_unique<torch::optim::Adam>(
		    net->parameters(), torch::optim::AdamOptions(Config::LEARNING_RATE).weight_decay(Config::WEIGHT_DECAY));
	}
};

A2CMatrixAgent::A2CMatrixAgent(std::size_t stock_count)
    : implementation_(std::make_unique<Implementation>(stock_count)) {}

A2CMatrixAgent::~A2CMatrixAgent() = default;

const std::string& A2CMatrixAgent::name() const { return implementation_->name; }

void A2CMatrixAgent::setTraining(bool training) { implementation_->training = training; }

void A2CMatrixAgent::beginEpisode() {
	implementation_->states.clear();
	implementation_->actions.clear();
	implementation_->values.clear();
	implementation_->rewards.clear();
	implementation_->terminals.clear();
}

Vector A2CMatrixAgent::act(const AgentInput& input) {
	torch::NoGradGuard no_grad;
	auto state =
	    agent_utils::extractStockReturnMatrix(input, implementation_->stock_count).flatten().to(implementation_->device);
	implementation_->ensureInitialized(state.numel());
	auto [mean, value] = implementation_->net->forward(state.unsqueeze(0));
	mean = mean.squeeze(0);

	torch::Tensor raw_action = mean;
	if (implementation_->training) {
		auto std = torch::exp(implementation_->net->log_std.clamp(-5.0, 1.0));
		raw_action = mean + std * torch::randn_like(mean);
		implementation_->states.push_back(state);
		implementation_->actions.push_back(raw_action);
		implementation_->values.push_back(value.squeeze(0));
	}

	auto probs = torch::softmax(raw_action, 0).to(torch::kCPU, torch::kFloat32).contiguous();
	const float* ptr = probs.data_ptr<float>();
	return Vector(ptr, ptr + implementation_->stock_count);
}

void A2CMatrixAgent::recordReward(double reward, bool terminal) {
	if (!implementation_->training) return;
	implementation_->rewards.push_back(reward);
	implementation_->terminals.push_back(terminal);
}

TrainingStats A2CMatrixAgent::updatePolicy() {
	TrainingStats stats;
	const std::size_t n = implementation_->rewards.size();
	if (!implementation_->training || n == 0 || implementation_->states.size() < n) return stats;

	auto [adv, ret] = agent_utils::computeGae(implementation_->rewards, implementation_->values,
	                                          implementation_->terminals, Config::PPO_GAMMA, Config::PPO_LAMBDA);

	auto state_batch =
	    torch::stack(std::vector<torch::Tensor>(implementation_->states.begin(), implementation_->states.begin() + n));
	auto action_batch =
	    torch::stack(std::vector<torch::Tensor>(implementation_->actions.begin(), implementation_->actions.begin() + n));
	auto adv_tensor =
	    torch::from_blob(adv.data(), {static_cast<int64_t>(n)}, torch::kFloat32).clone().to(implementation_->device);
	auto ret_tensor =
	    torch::from_blob(ret.data(), {static_cast<int64_t>(n)}, torch::kFloat32).clone().to(implementation_->device);
	if (n > 1) adv_tensor = (adv_tensor - adv_tensor.mean()) / (adv_tensor.std() + 1e-8);

	constexpr int A2C_EPOCHS = 3;
	const int64_t count = static_cast<int64_t>(n);
	double total_p = 0.0, total_v = 0.0;
	int updates = 0;

	for (int epoch = 0; epoch < A2C_EPOCHS; ++epoch) {
		auto perm = torch::randperm(count, torch::TensorOptions().dtype(torch::kInt64).device(implementation_->device));
		for (int64_t start = 0; start < count; start += Config::PPO_MINIBATCH_SIZE) {
			const int64_t end = std::min(start + static_cast<int64_t>(Config::PPO_MINIBATCH_SIZE), count);
			auto idx = perm.slice(0, start, end);
			auto ms = state_batch.index_select(0, idx);
			auto ma = action_batch.index_select(0, idx);
			auto madv = adv_tensor.index_select(0, idx);
			auto mret = ret_tensor.index_select(0, idx);

			auto [mean, values] = implementation_->net->forward(ms);
			auto bounded_log_std = implementation_->net->log_std.clamp(-5.0, 1.0);
			auto std = torch::exp(bounded_log_std);
			auto var = std * std;
			auto log_probs = -0.5 * (((ma - mean).pow(2) / var) + 2.0 * bounded_log_std + std::log(2.0 * M_PI));
			log_probs = log_probs.sum(-1);

			auto entropy = (0.5 + 0.5 * std::log(2.0 * M_PI) + bounded_log_std).sum();
			auto policy_loss = -(log_probs * madv).mean() - Config::PPO_ENTROPY_COEF * entropy;
			auto value_loss = torch::mse_loss(values, mret);
			auto total_loss = policy_loss + Config::PPO_VALUE_COEF * value_loss;

			implementation_->optimizer->zero_grad();
			total_loss.backward();
			torch::nn::utils::clip_grad_norm_(implementation_->net->parameters(), Config::PPO_MAX_GRAD_NORM);
			implementation_->optimizer->step();

			total_p += policy_loss.item<double>();
			total_v += value_loss.item<double>();
			++updates;
		}
	}

	if (updates > 0) {
		stats.policy_loss = total_p / updates;
		stats.value_loss = total_v / updates;
	}
	beginEpisode();
	return stats;
}

} // namespace quantsearch

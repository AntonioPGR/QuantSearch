#include "ppo_dirichlet_agent.hpp"

#include <torch/torch.h>

#include <algorithm>
#include <stdexcept>
#include <vector>

#include "../config.hpp"
#include "agent_utils.hpp"

namespace quantsearch {

namespace {

struct DirichletActorCriticImpl : torch::nn::Module {
	DirichletActorCriticImpl(int64_t in_dim, int64_t stock_count) {
		shared = register_module("shared", torch::nn::Sequential(torch::nn::Linear(in_dim, 128), torch::nn::ReLU(),
		                                                         torch::nn::Linear(128, 64), torch::nn::ReLU()));
		alpha_head = register_module("alpha_head", torch::nn::Linear(64, stock_count));
		critic_head = register_module("critic_head", torch::nn::Linear(64, 1));
		torch::NoGradGuard guard;
		alpha_head->weight.mul_(0.05);
		alpha_head->bias.zero_();
	}

	std::pair<torch::Tensor, torch::Tensor> forward(const torch::Tensor& x) {
		auto h = shared->forward(x);
		// Concentration >= 1.0 ensures unimodal Dirichlet exploration on the simplex
		auto alpha = torch::softplus(alpha_head->forward(h)) + 1.0;
		return {alpha.clamp(1.0, 200.0), critic_head->forward(h).squeeze(-1)};
	}

	torch::nn::Sequential shared{nullptr};
	torch::nn::Linear alpha_head{nullptr}, critic_head{nullptr};
};
TORCH_MODULE(DirichletActorCritic);

torch::Tensor dirichletLogProb(const torch::Tensor& weights, const torch::Tensor& alpha) {
	auto safe_w = weights.clamp(1e-6, 1.0);
	safe_w = safe_w / safe_w.sum(-1, true);
	auto alpha_sum = alpha.sum(-1);
	auto log_b = torch::lgamma(alpha).sum(-1) - torch::lgamma(alpha_sum);
	return ((alpha - 1.0) * torch::log(safe_w)).sum(-1) - log_b;
}

torch::Tensor dirichletEntropy(const torch::Tensor& alpha) {
	auto k = static_cast<double>(alpha.size(-1));
	auto alpha_sum = alpha.sum(-1);
	auto log_b = torch::lgamma(alpha).sum(-1) - torch::lgamma(alpha_sum);
	return log_b + (alpha_sum - k) * torch::digamma(alpha_sum) - ((alpha - 1.0) * torch::digamma(alpha)).sum(-1);
}

} // namespace

struct PPODirichletAgent::Implementation {
	std::string name = "ppo_dirichlet";
	std::size_t stock_count;
	bool training = true;
	torch::Device device{torch::cuda::is_available() ? torch::kCUDA : torch::kCPU};
	DirichletActorCritic net{nullptr};
	std::unique_ptr<torch::optim::Adam> optimizer;

	std::vector<torch::Tensor> states, actions, old_log_probs, values;
	std::vector<double> rewards;
	std::vector<bool> terminals;

	explicit Implementation(std::size_t stocks) : stock_count(stocks) {
		if (stock_count == 0) throw std::invalid_argument("PPODirichletAgent needs at least one stock");
	}

	void ensureInitialized(int64_t in_dim) {
		if (net) return;
		net = DirichletActorCritic(in_dim, static_cast<int64_t>(stock_count));
		net->to(device);
		optimizer = std::make_unique<torch::optim::Adam>(
		    net->parameters(), torch::optim::AdamOptions(Config::LEARNING_RATE).weight_decay(Config::WEIGHT_DECAY));
	}
};

PPODirichletAgent::PPODirichletAgent(std::size_t stock_count)
    : implementation_(std::make_unique<Implementation>(stock_count)) {}

PPODirichletAgent::~PPODirichletAgent() = default;

const std::string& PPODirichletAgent::name() const { return implementation_->name; }

void PPODirichletAgent::setTraining(bool training) { implementation_->training = training; }

void PPODirichletAgent::beginEpisode() {
	implementation_->states.clear();
	implementation_->actions.clear();
	implementation_->old_log_probs.clear();
	implementation_->values.clear();
	implementation_->rewards.clear();
	implementation_->terminals.clear();
}

Vector PPODirichletAgent::act(const AgentInput& input) {
	torch::NoGradGuard no_grad;
	auto state =
	    agent_utils::extractStockReturnMatrix(input, implementation_->stock_count).flatten().to(implementation_->device);
	implementation_->ensureInitialized(state.numel());
	auto [alpha, value] = implementation_->net->forward(state.unsqueeze(0));
	alpha = alpha.squeeze(0);

	torch::Tensor weights;
	if (implementation_->training) {
		// Sample Dirichlet on CPU (guaranteed portable across LibTorch builds) then move to device
		weights = torch::_sample_dirichlet(alpha.to(torch::kCPU)).to(implementation_->device);
		weights = weights.clamp(1e-6, 1.0);
		weights = weights / weights.sum();
		auto lp = dirichletLogProb(weights.unsqueeze(0), alpha.unsqueeze(0)).squeeze(0);
		implementation_->states.push_back(state);
		implementation_->actions.push_back(weights);
		implementation_->old_log_probs.push_back(lp);
		implementation_->values.push_back(value.squeeze(0));
	} else {
		weights = alpha / alpha.sum();
	}

	auto cpu_w = weights.to(torch::kCPU, torch::kFloat32).contiguous();
	const float* ptr = cpu_w.data_ptr<float>();
	return Vector(ptr, ptr + implementation_->stock_count);
}

void PPODirichletAgent::recordReward(double reward, bool terminal) {
	if (!implementation_->training) return;
	implementation_->rewards.push_back(reward);
	implementation_->terminals.push_back(terminal);
}

TrainingStats PPODirichletAgent::updatePolicy() {
	TrainingStats stats;
	const std::size_t n = implementation_->rewards.size();
	if (!implementation_->training || n == 0 || implementation_->states.size() < n) return stats;

	auto [adv, ret] = agent_utils::computeGae(implementation_->rewards, implementation_->values,
	                                          implementation_->terminals, Config::PPO_GAMMA, Config::PPO_LAMBDA);

	auto sb =
	    torch::stack(std::vector<torch::Tensor>(implementation_->states.begin(), implementation_->states.begin() + n));
	auto ab =
	    torch::stack(std::vector<torch::Tensor>(implementation_->actions.begin(), implementation_->actions.begin() + n));
	auto olpb = torch::stack(
	    std::vector<torch::Tensor>(implementation_->old_log_probs.begin(), implementation_->old_log_probs.begin() + n));
	auto adv_t =
	    torch::from_blob(adv.data(), {static_cast<int64_t>(n)}, torch::kFloat32).clone().to(implementation_->device);
	auto ret_t =
	    torch::from_blob(ret.data(), {static_cast<int64_t>(n)}, torch::kFloat32).clone().to(implementation_->device);
	if (n > 1) adv_t = (adv_t - adv_t.mean()) / (adv_t.std() + 1e-8);

	double total_p = 0.0, total_v = 0.0;
	int updates = 0;
	const int64_t count = static_cast<int64_t>(n);

	for (int epoch = 0; epoch < Config::PPO_EPOCHS; ++epoch) {
		auto perm = torch::randperm(count, torch::TensorOptions().dtype(torch::kInt64).device(implementation_->device));
		for (int64_t start = 0; start < count; start += Config::PPO_MINIBATCH_SIZE) {
			const int64_t end = std::min(start + static_cast<int64_t>(Config::PPO_MINIBATCH_SIZE), count);
			auto idx = perm.slice(0, start, end);
			auto ms = sb.index_select(0, idx);
			auto ma = ab.index_select(0, idx);
			auto molp = olpb.index_select(0, idx);
			auto madv = adv_t.index_select(0, idx);
			auto mret = ret_t.index_select(0, idx);

			auto [alpha, val] = implementation_->net->forward(ms);
			auto lp = dirichletLogProb(ma, alpha);
			auto ratio = torch::exp((lp - molp).clamp(-10.0, 10.0));
			auto surr1 = ratio * madv;
			auto surr2 = ratio.clamp(1.0 - Config::PPO_CLIP_RANGE, 1.0 + Config::PPO_CLIP_RANGE) * madv;
			auto p_loss = -torch::min(surr1, surr2).mean();
			auto v_loss = torch::mse_loss(val, mret);
			auto entropy = dirichletEntropy(alpha).mean();
			auto loss = p_loss + Config::PPO_VALUE_COEF * v_loss - Config::PPO_ENTROPY_COEF * entropy;

			implementation_->optimizer->zero_grad();
			loss.backward();
			torch::nn::utils::clip_grad_norm_(implementation_->net->parameters(), Config::PPO_MAX_GRAD_NORM);
			implementation_->optimizer->step();

			total_p += p_loss.item<double>();
			total_v += v_loss.item<double>();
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

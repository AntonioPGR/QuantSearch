#include "ppo_attention_agent.hpp"

#include <torch/torch.h>

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <vector>

#include "../config.hpp"
#include "agent_utils.hpp"

namespace quantsearch {

namespace {

struct AttentionActorCriticImpl : torch::nn::Module {
	explicit AttentionActorCriticImpl(int64_t obs_len, int64_t d_model = 32) {
		embed = register_module("embed", torch::nn::Linear(obs_len, d_model));
		q_proj = register_module("q_proj", torch::nn::Linear(d_model, d_model));
		k_proj = register_module("k_proj", torch::nn::Linear(d_model, d_model));
		v_proj = register_module("v_proj", torch::nn::Linear(d_model, d_model));
		actor_head = register_module("actor_head", torch::nn::Linear(d_model, 1));
		critic_head = register_module("critic_head", torch::nn::Linear(d_model, 1));
		log_std = register_parameter("log_std", torch::full({1}, -0.5));
		scale = 1.0 / std::sqrt(static_cast<double>(d_model));
	}

	// x: [B, N, obs_len] where N = stock_count and obs_len = time steps
	std::pair<torch::Tensor, torch::Tensor> forward(const torch::Tensor& x) {
		auto h = torch::relu(embed->forward(x)); // [B, N, D]
		auto q = q_proj->forward(h);
		auto k = k_proj->forward(h);
		auto v = v_proj->forward(h);
		auto attn = torch::softmax(torch::bmm(q, k.transpose(1, 2)) * scale, -1);
		auto ctx = h + torch::bmm(attn, v);                         // residual cross-stock attention
		auto logits = actor_head->forward(ctx).squeeze(-1);         // [B, N]
		auto value = critic_head->forward(ctx.mean(1)).squeeze(-1); // [B]
		return {logits, value};
	}

	torch::nn::Linear embed{nullptr}, q_proj{nullptr}, k_proj{nullptr}, v_proj{nullptr}, actor_head{nullptr},
	    critic_head{nullptr};
	torch::Tensor log_std;
	double scale;
};
TORCH_MODULE(AttentionActorCritic);

} // namespace

struct PPOAttentionAgent::Implementation {
	std::string name = "ppo_attention";
	std::size_t stock_count;
	bool training = true;
	torch::Device device{torch::cuda::is_available() ? torch::kCUDA : torch::kCPU};
	AttentionActorCritic net{nullptr};
	std::unique_ptr<torch::optim::Adam> optimizer;

	std::vector<torch::Tensor> states, actions, old_log_probs, values;
	std::vector<double> rewards;
	std::vector<bool> terminals;

	explicit Implementation(std::size_t stocks) : stock_count(stocks) {
		if (stock_count == 0) throw std::invalid_argument("PPOAttentionAgent needs at least one stock");
	}

	void ensureInitialized(int64_t obs_len) {
		if (net) return;
		net = AttentionActorCritic(obs_len, 32);
		net->to(device);
		optimizer = std::make_unique<torch::optim::Adam>(
		    net->parameters(), torch::optim::AdamOptions(Config::LEARNING_RATE).weight_decay(Config::WEIGHT_DECAY));
	}
};

PPOAttentionAgent::PPOAttentionAgent(std::size_t stock_count)
    : implementation_(std::make_unique<Implementation>(stock_count)) {}

PPOAttentionAgent::~PPOAttentionAgent() = default;

const std::string& PPOAttentionAgent::name() const { return implementation_->name; }

void PPOAttentionAgent::setTraining(bool training) { implementation_->training = training; }

void PPOAttentionAgent::beginEpisode() {
	implementation_->states.clear();
	implementation_->actions.clear();
	implementation_->old_log_probs.clear();
	implementation_->values.clear();
	implementation_->rewards.clear();
	implementation_->terminals.clear();
}

Vector PPOAttentionAgent::act(const AgentInput& input) {
	torch::NoGradGuard no_grad;
	auto state = agent_utils::extractStockReturnMatrix(input, implementation_->stock_count).to(implementation_->device);
	implementation_->ensureInitialized(state.size(1));
	auto [mean, value] = implementation_->net->forward(state.unsqueeze(0));
	mean = mean.squeeze(0);

	torch::Tensor raw_action = mean;
	if (implementation_->training) {
		auto log_std = implementation_->net->log_std.clamp(-5.0, 1.0);
		auto std = torch::exp(log_std);
		raw_action = mean + std * torch::randn_like(mean);
		auto var = std * std;
		auto lp = -0.5 * (((raw_action - mean).pow(2) / var) + 2.0 * log_std + std::log(2.0 * M_PI));
		implementation_->states.push_back(state);
		implementation_->actions.push_back(raw_action);
		implementation_->old_log_probs.push_back(lp.sum());
		implementation_->values.push_back(value.squeeze(0));
	}

	auto probs = torch::softmax(raw_action, 0).to(torch::kCPU, torch::kFloat32).contiguous();
	const float* ptr = probs.data_ptr<float>();
	return Vector(ptr, ptr + implementation_->stock_count);
}

void PPOAttentionAgent::recordReward(double reward, bool terminal) {
	if (!implementation_->training) return;
	implementation_->rewards.push_back(reward);
	implementation_->terminals.push_back(terminal);
}

TrainingStats PPOAttentionAgent::updatePolicy() {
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

			auto [mean, val] = implementation_->net->forward(ms);
			auto log_std = implementation_->net->log_std.clamp(-5.0, 1.0);
			auto std = torch::exp(log_std);
			auto var = std * std;
			auto lp = (-0.5 * (((ma - mean).pow(2) / var) + 2.0 * log_std + std::log(2.0 * M_PI))).sum(-1);
			auto ratio = torch::exp(lp - molp);
			auto surr1 = ratio * madv;
			auto surr2 = ratio.clamp(1.0 - Config::PPO_CLIP_RANGE, 1.0 + Config::PPO_CLIP_RANGE) * madv;
			auto p_loss = -torch::min(surr1, surr2).mean();
			auto v_loss = torch::mse_loss(val, mret);
			auto entropy =
			    static_cast<double>(implementation_->stock_count) * (0.5 + 0.5 * std::log(2.0 * M_PI) + log_std.squeeze(0));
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

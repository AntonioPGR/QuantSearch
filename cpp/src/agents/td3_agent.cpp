#include "td3_agent.hpp"

#include <torch/torch.h>

#include <algorithm>
#include <deque>
#include <random>
#include <stdexcept>
#include <vector>

#include "../config.hpp"
#include "agent_utils.hpp"

namespace quantsearch {

namespace {

struct ActorImpl : torch::nn::Module {
	ActorImpl(int64_t in_dim, int64_t act_dim) {
		fc1 = register_module("fc1", torch::nn::Linear(in_dim, 128));
		fc2 = register_module("fc2", torch::nn::Linear(128, 64));
		out = register_module("out", torch::nn::Linear(64, act_dim));
	}
	torch::Tensor forward(const torch::Tensor& s) {
		auto h = torch::relu(fc1->forward(s));
		h = torch::relu(fc2->forward(h));
		return torch::tanh(out->forward(h)) * 2.5;
	}
	torch::nn::Linear fc1{nullptr}, fc2{nullptr}, out{nullptr};
};
TORCH_MODULE(Actor);

struct CriticImpl : torch::nn::Module {
	CriticImpl(int64_t in_dim, int64_t act_dim) {
		fc1 = register_module("fc1", torch::nn::Linear(in_dim + act_dim, 128));
		fc2 = register_module("fc2", torch::nn::Linear(128, 64));
		out = register_module("out", torch::nn::Linear(64, 1));
	}
	torch::Tensor forward(const torch::Tensor& s, const torch::Tensor& a) {
		auto h = torch::relu(fc1->forward(torch::cat({s, a}, -1)));
		h = torch::relu(fc2->forward(h));
		return out->forward(h).squeeze(-1);
	}
	torch::nn::Linear fc1{nullptr}, fc2{nullptr}, out{nullptr};
};
TORCH_MODULE(Critic);

struct Transition {
	torch::Tensor state;
	torch::Tensor action;
	float reward;
	torch::Tensor next_state;
	bool done;
};

void softUpdate(torch::nn::Module& target, const torch::nn::Module& source, double tau) {
	torch::NoGradGuard no_grad;
	auto t_params = target.parameters();
	auto s_params = source.parameters();
	for (std::size_t i = 0; i < t_params.size(); ++i) {
		t_params[i].mul_(1.0 - tau).add_(s_params[i], tau);
	}
}

} // namespace

struct TD3MatrixAgent::Implementation {
	std::string name = "td3_matrix";
	std::size_t stock_count;
	bool training = true;
	torch::Device device{torch::cuda::is_available() ? torch::kCUDA : torch::kCPU};

	Actor actor{nullptr}, actor_target{nullptr};
	Critic critic1{nullptr}, critic2{nullptr}, critic1_target{nullptr}, critic2_target{nullptr};
	std::unique_ptr<torch::optim::Adam> actor_opt, critic_opt;

	std::deque<Transition> replay;
	static constexpr std::size_t MAX_REPLAY = 8192;
	torch::Tensor last_state, last_action;
	bool has_last = false;
	std::mt19937 rng{42};
	int update_step = 0;

	explicit Implementation(std::size_t stocks) : stock_count(stocks) {
		if (stock_count == 0) throw std::invalid_argument("TD3MatrixAgent needs at least one stock");
	}

	void ensureInitialized(int64_t in_dim) {
		if (actor) return;
		const int64_t act_dim = static_cast<int64_t>(stock_count);

		actor = Actor(in_dim, act_dim);
		actor_target = Actor(in_dim, act_dim);
		critic1 = Critic(in_dim, act_dim);
		critic2 = Critic(in_dim, act_dim);
		critic1_target = Critic(in_dim, act_dim);
		critic2_target = Critic(in_dim, act_dim);

		softUpdate(*actor_target, *actor, 1.0);
		softUpdate(*critic1_target, *critic1, 1.0);
		softUpdate(*critic2_target, *critic2, 1.0);

		actor->to(device);
		actor_target->to(device);
		critic1->to(device);
		critic2->to(device);
		critic1_target->to(device);
		critic2_target->to(device);

		actor_opt = std::make_unique<torch::optim::Adam>(
		    actor->parameters(), torch::optim::AdamOptions(Config::LEARNING_RATE).weight_decay(Config::WEIGHT_DECAY));
		std::vector<torch::Tensor> critic_params;
		for (auto& p : critic1->parameters())
			critic_params.push_back(p);
		for (auto& p : critic2->parameters())
			critic_params.push_back(p);
		critic_opt = std::make_unique<torch::optim::Adam>(
		    critic_params, torch::optim::AdamOptions(Config::LEARNING_RATE).weight_decay(Config::WEIGHT_DECAY));
	}
};

TD3MatrixAgent::TD3MatrixAgent(std::size_t stock_count)
    : implementation_(std::make_unique<Implementation>(stock_count)) {}

TD3MatrixAgent::~TD3MatrixAgent() = default;

const std::string& TD3MatrixAgent::name() const { return implementation_->name; }

void TD3MatrixAgent::setTraining(bool training) { implementation_->training = training; }

void TD3MatrixAgent::beginEpisode() { implementation_->has_last = false; }

Vector TD3MatrixAgent::act(const AgentInput& input) {
	torch::NoGradGuard no_grad;
	auto state =
	    agent_utils::extractStockReturnMatrix(input, implementation_->stock_count).flatten().to(implementation_->device);
	implementation_->ensureInitialized(state.numel());
	auto action = implementation_->actor->forward(state.unsqueeze(0)).squeeze(0);
	if (implementation_->training) {
		action = (action + 0.1 * torch::randn_like(action)).clamp(-2.5, 2.5);
		if (implementation_->has_last && !implementation_->replay.empty()) {
			implementation_->replay.back().next_state = state;
		}
		implementation_->last_state = state;
		implementation_->last_action = action;
		implementation_->has_last = true;
	}
	auto probs = torch::softmax(action, 0).to(torch::kCPU, torch::kFloat32).contiguous();
	const float* ptr = probs.data_ptr<float>();
	return Vector(ptr, ptr + implementation_->stock_count);
}

void TD3MatrixAgent::recordReward(double reward, bool terminal) {
	if (!implementation_->training || !implementation_->has_last) return;
	if (implementation_->replay.size() >= Implementation::MAX_REPLAY) {
		implementation_->replay.pop_front();
	}
	implementation_->replay.push_back({implementation_->last_state, implementation_->last_action,
	                                   static_cast<float>(reward), implementation_->last_state, terminal});
}

TrainingStats TD3MatrixAgent::updatePolicy() {
	TrainingStats stats;
	const std::size_t batch_size = 64;
	if (!implementation_->training || implementation_->replay.size() < batch_size) return stats;

	constexpr int GRADIENT_UPDATES_PER_EPISODE = 32;
	double critic_sum = 0.0;
	double actor_sum = 0.0;
	int actor_updates = 0;

	std::uniform_int_distribution<std::size_t> dist(0, implementation_->replay.size() - 1);
	for (int step = 0; step < GRADIENT_UPDATES_PER_EPISODE; ++step) {
		std::vector<torch::Tensor> s, a, ns;
		std::vector<float> r, d;
		s.reserve(batch_size);
		a.reserve(batch_size);
		ns.reserve(batch_size);
		r.reserve(batch_size);
		d.reserve(batch_size);
		for (std::size_t i = 0; i < batch_size; ++i) {
			const auto& tr = implementation_->replay[dist(implementation_->rng)];
			s.push_back(tr.state);
			a.push_back(tr.action);
			ns.push_back(tr.next_state);
			r.push_back(tr.reward);
			d.push_back(tr.done ? 1.0f : 0.0f);
		}

		auto sb = torch::stack(s);
		auto ab = torch::stack(a);
		auto nsb = torch::stack(ns);
		auto rb = torch::from_blob(r.data(), {static_cast<int64_t>(batch_size)}, torch::kFloat32)
		              .clone()
		              .to(implementation_->device);
		auto db = torch::from_blob(d.data(), {static_cast<int64_t>(batch_size)}, torch::kFloat32)
		              .clone()
		              .to(implementation_->device);

		torch::Tensor target_q;
		{
			torch::NoGradGuard no_grad;
			auto noise = (0.2 * torch::randn_like(ab)).clamp(-0.5, 0.5);
			auto next_a = (implementation_->actor_target->forward(nsb) + noise).clamp(-2.5, 2.5);
			auto q1_t = implementation_->critic1_target->forward(nsb, next_a);
			auto q2_t = implementation_->critic2_target->forward(nsb, next_a);
			target_q = rb + Config::PPO_GAMMA * (1.0f - db) * torch::min(q1_t, q2_t);
		}

		auto q1 = implementation_->critic1->forward(sb, ab);
		auto q2 = implementation_->critic2->forward(sb, ab);
		auto critic_loss = torch::mse_loss(q1, target_q) + torch::mse_loss(q2, target_q);

		implementation_->critic_opt->zero_grad();
		critic_loss.backward();
		torch::nn::utils::clip_grad_norm_(implementation_->critic1->parameters(), 1.0);
		torch::nn::utils::clip_grad_norm_(implementation_->critic2->parameters(), 1.0);
		implementation_->critic_opt->step();
		critic_sum += critic_loss.item<double>();

		++implementation_->update_step;
		if (implementation_->update_step % 2 == 0) {
			auto actor_loss = -implementation_->critic1->forward(sb, implementation_->actor->forward(sb)).mean();
			implementation_->actor_opt->zero_grad();
			actor_loss.backward();
			torch::nn::utils::clip_grad_norm_(implementation_->actor->parameters(), 1.0);
			implementation_->actor_opt->step();
			actor_sum += actor_loss.item<double>();
			++actor_updates;

			softUpdate(*implementation_->actor_target, *implementation_->actor, 0.005);
			softUpdate(*implementation_->critic1_target, *implementation_->critic1, 0.005);
			softUpdate(*implementation_->critic2_target, *implementation_->critic2, 0.005);
		}
	}

	stats.value_loss = critic_sum / GRADIENT_UPDATES_PER_EPISODE;
	stats.policy_loss = actor_updates > 0 ? actor_sum / actor_updates : 0.0;
	return stats;
}

} // namespace quantsearch

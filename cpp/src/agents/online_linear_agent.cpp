#include "online_linear_agent.hpp"

#include <torch/torch.h>

#include <algorithm>
#include <stdexcept>
#include <vector>

#include "../config.hpp"
#include "agent_utils.hpp"

namespace quantsearch {

struct OnlineLinearAgent::Implementation {
	std::string name = "online_linear";
	std::size_t stock_count;
	bool training = true;
	torch::Device device{torch::cuda::is_available() ? torch::kCUDA : torch::kCPU};
	torch::nn::Linear linear{nullptr};
	std::unique_ptr<torch::optim::Adam> optimizer;

	std::vector<torch::Tensor> states;
	std::vector<torch::Tensor> realized_asset_returns;
	Vector prev_prices;

	explicit Implementation(std::size_t stocks) : stock_count(stocks) {
		if (stock_count == 0) throw std::invalid_argument("OnlineLinearAgent needs at least one stock");
	}

	void ensureInitialized(int64_t in_dim) {
		if (linear) return;
		linear = torch::nn::Linear(in_dim, static_cast<int64_t>(stock_count));
		linear->to(device);
		optimizer = std::make_unique<torch::optim::Adam>(
		    linear->parameters(), torch::optim::AdamOptions(Config::LEARNING_RATE).weight_decay(1e-3));
	}
};

OnlineLinearAgent::OnlineLinearAgent(std::size_t stock_count)
    : implementation_(std::make_unique<Implementation>(stock_count)) {}

OnlineLinearAgent::~OnlineLinearAgent() = default;

const std::string& OnlineLinearAgent::name() const { return implementation_->name; }

void OnlineLinearAgent::setTraining(bool training) { implementation_->training = training; }

void OnlineLinearAgent::beginEpisode() {
	implementation_->states.clear();
	implementation_->realized_asset_returns.clear();
	implementation_->prev_prices.clear();
}

Vector OnlineLinearAgent::act(const AgentInput& input) {
	torch::NoGradGuard no_grad;
	auto state =
	    agent_utils::extractStockReturnMatrix(input, implementation_->stock_count).flatten().to(implementation_->device);
	implementation_->ensureInitialized(state.numel());
	if (implementation_->training) {
		const Vector curr_prices = agent_utils::extractLastPrices(input, implementation_->stock_count);
		if (!implementation_->prev_prices.empty()) {
			auto r = torch::zeros({static_cast<int64_t>(implementation_->stock_count)}, torch::kFloat32);
			for (std::size_t s = 0; s < implementation_->stock_count; ++s) {
				r[static_cast<int64_t>(s)] = static_cast<float>((curr_prices[s] / implementation_->prev_prices[s]) - 1.0);
			}
			implementation_->realized_asset_returns.push_back(r.to(implementation_->device));
		}
		implementation_->prev_prices = curr_prices;
		implementation_->states.push_back(state);
	}
	auto logits = implementation_->linear->forward(state.unsqueeze(0)).squeeze(0);
	auto probs = torch::softmax(logits, 0).to(torch::kCPU, torch::kFloat32).contiguous();
	const float* ptr = probs.data_ptr<float>();
	return Vector(ptr, ptr + implementation_->stock_count);
}

void OnlineLinearAgent::recordReward(double, bool) {}

TrainingStats OnlineLinearAgent::updatePolicy() {
	TrainingStats stats;
	// realized_asset_returns[t] corresponds to transition from states[t] -> states[t+1]
	const std::size_t n = implementation_->realized_asset_returns.size();
	if (!implementation_->training || n == 0 || implementation_->states.size() < n + 1) {
		beginEpisode();
		return stats;
	}

	auto sb =
	    torch::stack(std::vector<torch::Tensor>(implementation_->states.begin(), implementation_->states.begin() + n));
	auto rb = torch::stack(implementation_->realized_asset_returns);

	constexpr int EPOCHS = 8;
	double loss_sum = 0.0;
	for (int epoch = 0; epoch < EPOCHS; ++epoch) {
		auto logits = implementation_->linear->forward(sb);
		auto weights = torch::softmax(logits, -1);
		auto gross_ret = (weights * rb).sum(-1);
		auto [port_ret, _w_diff] = agent_utils::applyDifferentiableTradingTaxes(weights, rb, gross_ret);
		auto log_wealth = torch::log((1.0 + port_ret).clamp_min(1e-4)).mean();
		auto entropy = -(weights * torch::log(weights + 1e-8)).sum(-1).mean();
		// Direct differentiable log-wealth maximization with gentle entropy regularization
		auto loss = -log_wealth * 100.0 - 0.01 * entropy;

		implementation_->optimizer->zero_grad();
		loss.backward();
		torch::nn::utils::clip_grad_norm_(implementation_->linear->parameters(), Config::PPO_MAX_GRAD_NORM);
		implementation_->optimizer->step();
		loss_sum += loss.item<double>();
	}

	stats.policy_loss = loss_sum / EPOCHS;
	beginEpisode();
	return stats;
}

} // namespace quantsearch

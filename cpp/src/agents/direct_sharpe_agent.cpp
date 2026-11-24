#include "direct_sharpe_agent.hpp"

#include <torch/torch.h>

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <vector>

#include "../config.hpp"
#include "agent_utils.hpp"

namespace quantsearch {

namespace {

struct CrossStockPolicyImpl : torch::nn::Module {
	explicit CrossStockPolicyImpl(int64_t node_feat_dim, int64_t hidden = 32) {
		fc1 = register_module("fc1", torch::nn::Linear(node_feat_dim, hidden));
		fc2 = register_module("fc2", torch::nn::Linear(hidden * 2, hidden));
		out = register_module("out", torch::nn::Linear(hidden, 1));
	}

	// x: [B, N, F]
	torch::Tensor forward(const torch::Tensor& x) {
		auto h = torch::relu(fc1->forward(x));   // [B, N, H]
		auto ctx = h.mean(1, true).expand_as(h); // [B, N, H] global market context
		auto combined = torch::relu(fc2->forward(torch::cat({h, ctx}, -1)));
		return torch::softmax(out->forward(combined).squeeze(-1), -1); // [B, N]
	}

	torch::nn::Linear fc1{nullptr}, fc2{nullptr}, out{nullptr};
};
TORCH_MODULE(CrossStockPolicy);

} // namespace

struct DirectSharpeAgent::Implementation {
	std::string name = "direct_sharpe";
	std::size_t stock_count;
	bool training = true;
	torch::Device device{torch::cuda::is_available() ? torch::kCUDA : torch::kCPU};
	CrossStockPolicy net{nullptr};
	std::unique_ptr<torch::optim::Adam> optimizer;

	std::vector<torch::Tensor> states;
	std::vector<torch::Tensor> realized_asset_returns;
	Vector prev_prices;

	explicit Implementation(std::size_t stocks) : stock_count(stocks) {
		if (stock_count == 0) throw std::invalid_argument("DirectSharpeAgent needs at least one stock");
	}

	void ensureInitialized(int64_t feat_dim) {
		if (net) return;
		net = CrossStockPolicy(feat_dim, 32);
		net->to(device);
		optimizer = std::make_unique<torch::optim::Adam>(
		    net->parameters(), torch::optim::AdamOptions(Config::LEARNING_RATE).weight_decay(1e-3));
	}
};

DirectSharpeAgent::DirectSharpeAgent(std::size_t stock_count)
    : implementation_(std::make_unique<Implementation>(stock_count)) {}

DirectSharpeAgent::~DirectSharpeAgent() = default;

const std::string& DirectSharpeAgent::name() const { return implementation_->name; }

void DirectSharpeAgent::setTraining(bool training) { implementation_->training = training; }

void DirectSharpeAgent::beginEpisode() {
	implementation_->states.clear();
	implementation_->realized_asset_returns.clear();
	implementation_->prev_prices.clear();
}

Vector DirectSharpeAgent::act(const AgentInput& input) {
	torch::NoGradGuard no_grad;
	auto ret_mat = agent_utils::extractStockReturnMatrix(input, implementation_->stock_count);
	auto p_nodes =
	    agent_utils::extractStandardizedNodeFeatures(input, "price_node_features", implementation_->stock_count);
	auto state = torch::cat({ret_mat, p_nodes}, 1).to(implementation_->device);
	implementation_->ensureInitialized(state.size(1));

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

	auto weights =
	    implementation_->net->forward(state.unsqueeze(0)).squeeze(0).to(torch::kCPU, torch::kFloat32).contiguous();
	const float* ptr = weights.data_ptr<float>();
	return Vector(ptr, ptr + implementation_->stock_count);
}

void DirectSharpeAgent::recordReward(double, bool) {}

TrainingStats DirectSharpeAgent::updatePolicy() {
	TrainingStats stats;
	const std::size_t n = implementation_->realized_asset_returns.size();
	if (!implementation_->training || n < 5 || implementation_->states.size() < n + 1) {
		beginEpisode();
		return stats;
	}

	auto sb =
	    torch::stack(std::vector<torch::Tensor>(implementation_->states.begin(), implementation_->states.begin() + n));
	auto rb = torch::stack(implementation_->realized_asset_returns);

	constexpr int EPOCHS = 8;
	double loss_sum = 0.0;
	for (int epoch = 0; epoch < EPOCHS; ++epoch) {
		auto weights = implementation_->net->forward(sb); // [T, N]
		auto gross_ret = (weights * rb).sum(-1);          // [T]
		auto [port_ret, w_diff] = agent_utils::applyDifferentiableTradingTaxes(weights, rb, gross_ret);
		auto mean_r = port_ret.mean();
		auto std_r = torch::sqrt(port_ret.var(false) + 1e-6);
		auto ann_sharpe = (mean_r / std_r) * std::sqrt(252.0);
		auto hhi = (weights * weights).sum(-1).mean();
		auto turnover = w_diff.numel() > 0 ? w_diff.mean() : torch::zeros({}, weights.options());
		// Maximize annualized differentiable Sharpe with mild turnover and concentration penalties
		auto loss = -ann_sharpe + 0.5 * hhi + 0.05 * turnover;

		implementation_->optimizer->zero_grad();
		loss.backward();
		torch::nn::utils::clip_grad_norm_(implementation_->net->parameters(), Config::PPO_MAX_GRAD_NORM);
		implementation_->optimizer->step();
		loss_sum += loss.item<double>();
	}

	stats.policy_loss = loss_sum / EPOCHS;
	beginEpisode();
	return stats;
}

} // namespace quantsearch

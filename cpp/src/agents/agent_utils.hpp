#pragma once

#include <torch/torch.h>

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "../config.hpp"
#include "agent.hpp"

namespace quantsearch::agent_utils {

inline const Matrix& requireMatrix(const AgentInput& input, const std::string& feature_name) {
	const auto it = input.find(feature_name);
	if (it == input.end() || !std::holds_alternative<Matrix>(it->second)) {
		throw std::invalid_argument("Agent requires matrix feature '" + feature_name + "'");
	}
	return std::get<Matrix>(it->second);
}

// Extracts [stock_count, obs_len - 1] daily log-returns (scaled by 100.0 for neural stability).
// Correctly reads closes[day][stock] across the full time axis instead of transposing stocks/days.
inline torch::Tensor extractStockReturnMatrix(const AgentInput& input, std::size_t stock_count,
                                              const std::string& feature_name = "close_prices") {
	const Matrix& m = requireMatrix(input, feature_name);
	if (m.size() < 2 || m.front().size() != stock_count) {
		throw std::invalid_argument("Matrix feature '" + feature_name + "' has invalid shape");
	}
	const std::size_t days = m.size();
	const int64_t cols = static_cast<int64_t>(days - 1);
	auto t = torch::zeros({static_cast<int64_t>(stock_count), cols}, torch::kFloat32);
	auto acc = t.accessor<float, 2>();
	for (std::size_t day = 1; day < days; ++day) {
		if (m[day].size() != stock_count) {
			throw std::invalid_argument("Matrix feature '" + feature_name + "' has inconsistent row width");
		}
		for (std::size_t s = 0; s < stock_count; ++s) {
			const double prev = m[day - 1][s];
			const double curr = m[day][s];
			double lr = 0.0;
			if (prev > 0.0 && curr > 0.0) {
				lr = std::clamp(std::log(curr / prev) * 10.0, -5.0, 5.0);
			}
			acc[static_cast<int64_t>(s)][static_cast<int64_t>(day - 1)] = static_cast<float>(lr);
		}
	}
	return t;
}

// Extracts [stock_count, feat_dim] standardized node features from a square/node feature matrix.
inline torch::Tensor extractStandardizedNodeFeatures(const AgentInput& input, const std::string& feature_name,
                                                     std::size_t stock_count) {
	const Matrix& m = requireMatrix(input, feature_name);
	if (m.size() != stock_count || m.empty() || m.front().empty()) {
		throw std::invalid_argument("Node feature matrix '" + feature_name + "' has invalid shape");
	}
	const std::size_t dims = m.front().size();
	auto t = torch::zeros({static_cast<int64_t>(stock_count), static_cast<int64_t>(dims)}, torch::kFloat32);
	auto acc = t.accessor<float, 2>();
	for (std::size_t d = 0; d < dims; ++d) {
		double mean = 0.0;
		for (std::size_t s = 0; s < stock_count; ++s)
			mean += m[s][d];
		mean /= static_cast<double>(stock_count);
		double var = 0.0;
		for (std::size_t s = 0; s < stock_count; ++s) {
			const double diff = m[s][d] - mean;
			var += diff * diff;
		}
		const double sd = std::sqrt(var / static_cast<double>(stock_count));
		for (std::size_t s = 0; s < stock_count; ++s) {
			acc[static_cast<int64_t>(s)][static_cast<int64_t>(d)] =
			    sd > 1e-8 ? static_cast<float>((m[s][d] - mean) / sd) : 0.0f;
		}
	}
	return t;
}

inline torch::Tensor extractSquareMatrix(const AgentInput& input, const std::string& feature_name,
                                         std::size_t stock_count) {
	const Matrix& m = requireMatrix(input, feature_name);
	if (m.size() != stock_count) {
		throw std::invalid_argument("Square matrix '" + feature_name + "' has invalid row count");
	}
	auto t = torch::zeros({static_cast<int64_t>(stock_count), static_cast<int64_t>(stock_count)}, torch::kFloat32);
	auto acc = t.accessor<float, 2>();
	for (std::size_t i = 0; i < stock_count; ++i) {
		if (m[i].size() != stock_count) {
			throw std::invalid_argument("Square matrix '" + feature_name + "' has invalid column count");
		}
		for (std::size_t j = 0; j < stock_count; ++j)
			acc[static_cast<int64_t>(i)][static_cast<int64_t>(j)] = static_cast<float>(m[i][j]);
	}
	return t;
}

inline Vector extractLastPrices(const AgentInput& input, std::size_t stock_count) {
	const Matrix& m = requireMatrix(input, "close_prices");
	if (m.empty() || m.back().size() != stock_count) {
		throw std::invalid_argument("close_prices matrix has invalid shape");
	}
	return m.back();
}

inline std::pair<std::vector<float>, std::vector<float>> computeGae(const std::vector<double>& rewards,
                                                                    const std::vector<torch::Tensor>& values,
                                                                    const std::vector<bool>& terminals, double gamma,
                                                                    double lambda) {
	const std::size_t n = rewards.size();
	std::vector<float> adv(n, 0.0f);
	std::vector<float> ret(n, 0.0f);
	double gae = 0.0;
	for (std::size_t i = n; i-- > 0;) {
		const double v = values[i].item<double>();
		const double non_term = terminals[i] ? 0.0 : 1.0;
		const double next_v = (i + 1 < n) ? values[i + 1].item<double>() * non_term : 0.0;
		const double delta = rewards[i] + gamma * next_v - v;
		gae = delta + gamma * lambda * non_term * gae;
		adv[i] = static_cast<float>(gae);
		ret[i] = static_cast<float>(gae + v);
	}
	return {std::move(adv), std::move(ret)};
}

// Applies fixed trading tax (using drifted weights) and profit tax in a differentiable tensor graph.
inline std::pair<torch::Tensor, torch::Tensor>
applyDifferentiableTradingTaxes(const torch::Tensor& weights, const torch::Tensor& asset_returns,
                                const torch::Tensor& port_ret, const TradingTaxConfig& tax_cfg = tradingTaxConfig()) {
	const int64_t n = weights.size(0);
	torch::Tensor w_diff = torch::zeros({0}, weights.options());
	if (n > 1) {
		auto prev_gross = weights.slice(0, 0, n - 1) * (1.0 + asset_returns.slice(0, 0, n - 1)).clamp_min(1e-6);
		auto drifted = prev_gross / prev_gross.sum(-1, true).clamp_min(1e-8);
		w_diff = (weights.slice(0, 1) - drifted).abs().sum(-1);
	}
	torch::Tensor net_ret = port_ret;
	if (tax_cfg.fixed_trading_tax_rate > 0.0 && n > 1) {
		auto traded_frac = tax_cfg.two_sided_trading_tax ? w_diff : 0.5 * w_diff;
		auto fee_mult = (1.0 - tax_cfg.fixed_trading_tax_rate * traded_frac).clamp_min(0.0);
		auto taxed_tail = fee_mult * (1.0 + net_ret.slice(0, 1)) - 1.0;
		net_ret = torch::cat({net_ret.slice(0, 0, 1), taxed_tail}, 0);
	}
	if (tax_cfg.profit_tax_rate > 0.0) {
		const double keep_ratio = 1.0 - std::clamp(tax_cfg.profit_tax_rate, 0.0, 1.0);
		net_ret = torch::where(net_ret > 0.0, net_ret * keep_ratio, net_ret);
	}
	return {net_ret, w_diff};
}

} // namespace quantsearch::agent_utils

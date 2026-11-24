#include "baseline_agents.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <utility>

#include "agent_utils.hpp"

namespace quantsearch {

namespace {

using agent_utils::requireMatrix;

void validateCloseMatrix(const Matrix& closes, std::size_t stock_count) {
	if (closes.empty() || closes.front().size() != stock_count) {
		throw std::invalid_argument("Baseline agent received close_prices matrix with an invalid shape");
	}
	for (const auto& row : closes) {
		if (row.size() != stock_count) {
			throw std::invalid_argument("Baseline agent received close_prices with inconsistent column count");
		}
	}
}

Vector normalizePositiveWeights(Vector weights) {
	double sum = 0.0;
	for (double w : weights)
		sum += std::max(0.0, w);
	if (!std::isfinite(sum) || sum <= 0.0) {
		return Vector(weights.size(), 1.0 / static_cast<double>(weights.size()));
	}
	for (double& w : weights)
		w = std::max(0.0, w) / sum;
	return weights;
}

Matrix computeAnnualizedCovariance(const Matrix& closes, std::size_t stock_count) {
	const std::size_t T = closes.size() - 1;
	Matrix returns(stock_count, Vector(T, 0.0));
	Vector means(stock_count, 0.0);
	for (std::size_t t = 0; t < T; ++t) {
		for (std::size_t s = 0; s < stock_count; ++s) {
			const double prev = closes[t][s];
			const double curr = closes[t + 1][s];
			const double r = (prev > 0.0 && curr > 0.0) ? (curr - prev) / prev : 0.0;
			returns[s][t] = r;
			means[s] += r;
		}
	}
	for (std::size_t s = 0; s < stock_count; ++s)
		means[s] /= static_cast<double>(T);

	Matrix cov(stock_count, Vector(stock_count, 0.0));
	const double denom = static_cast<double>(T > 1 ? T - 1 : 1);
	for (std::size_t i = 0; i < stock_count; ++i) {
		for (std::size_t j = i; j < stock_count; ++j) {
			double sum = 0.0;
			for (std::size_t t = 0; t < T; ++t) {
				sum += (returns[i][t] - means[i]) * (returns[j][t] - means[j]);
			}
			double c = (sum / denom) * 252.0;
			if (i == j) c += 1e-4;
			cov[i][j] = c;
			cov[j][i] = c;
		}
	}
	return cov;
}

} // namespace

SamePercentAgent::SamePercentAgent(std::size_t stock_count) : stock_count_(stock_count) {
	if (stock_count_ == 0) throw std::invalid_argument("SamePercentAgent needs at least one stock");
}

const std::string& SamePercentAgent::name() const { return name_; }

Vector SamePercentAgent::act(const AgentInput&) {
	return Vector(stock_count_, 1.0 / static_cast<double>(stock_count_));
}

BuyAndHoldAgent::BuyAndHoldAgent(std::size_t stock_count) : stock_count_(stock_count) {
	if (stock_count_ == 0) throw std::invalid_argument("BuyAndHoldAgent needs at least one stock");
}

const std::string& BuyAndHoldAgent::name() const { return name_; }

Vector BuyAndHoldAgent::act(const AgentInput& input) {
	const Matrix& closes = requireMatrix(input, "close_prices");
	validateCloseMatrix(closes, stock_count_);
	const std::size_t rows = closes.size();
	bool contiguous = !weights_.empty() && rows >= 2 && last_prices_.size() == stock_count_;
	if (contiguous) {
		for (std::size_t s = 0; s < stock_count_; ++s) {
			if (std::abs(closes[rows - 2][s] - last_prices_[s]) > 1e-9) {
				contiguous = false;
				break;
			}
		}
	}
	if (!contiguous) {
		weights_.assign(stock_count_, 1.0 / static_cast<double>(stock_count_));
	} else {
		for (std::size_t s = 0; s < stock_count_; ++s) {
			if (last_prices_[s] > 0.0) weights_[s] *= closes.back()[s] / last_prices_[s];
		}
		weights_ = normalizePositiveWeights(std::move(weights_));
	}
	last_prices_ = closes.back();
	return weights_;
}

BestPerformingAgent::BestPerformingAgent(std::size_t stock_count) : stock_count_(stock_count) {
	if (stock_count_ == 0) throw std::invalid_argument("BestPerformingAgent needs at least one stock");
}

const std::string& BestPerformingAgent::name() const { return name_; }

Vector BestPerformingAgent::act(const AgentInput& input) {
	const Matrix& prices = requireMatrix(input, "close_prices");
	validateCloseMatrix(prices, stock_count_);

	std::size_t best_stock = 0;
	double best_return = -INFINITY;
	for (std::size_t stock = 0; stock < stock_count_; ++stock) {
		double cumulative_log_return = 0.0;
		for (std::size_t day = 1; day < prices.size(); ++day) {
			if (!std::isfinite(prices[day][stock]) || !std::isfinite(prices[day - 1][stock]) || prices[day][stock] <= 0.0 ||
			    prices[day - 1][stock] <= 0.0) {
				throw std::invalid_argument("BestPerformingAgent received invalid close prices");
			}
			cumulative_log_return += std::log(prices[day][stock] / prices[day - 1][stock]);
		}
		if (cumulative_log_return > best_return) {
			best_return = cumulative_log_return;
			best_stock = stock;
		}
	}

	Vector weights(stock_count_, 0.0);
	weights[best_stock] = 1.0;
	return weights;
}

InverseVolatilityAgent::InverseVolatilityAgent(std::size_t stock_count) : stock_count_(stock_count) {
	if (stock_count_ == 0) throw std::invalid_argument("InverseVolatilityAgent requires at least one stock");
}

const std::string& InverseVolatilityAgent::name() const { return name_; }

Vector InverseVolatilityAgent::act(const AgentInput& input) {
	const auto& prices = requireMatrix(input, "close_prices");
	validateCloseMatrix(prices, stock_count_);
	const std::size_t rows = prices.size();
	Vector inv_vol(stock_count_, 0.0);
	for (std::size_t s = 0; s < stock_count_; ++s) {
		if (rows < 2) {
			inv_vol[s] = 1.0;
			continue;
		}
		double mean = 0.0;
		std::size_t count = 0;
		for (std::size_t t = 1; t < rows; ++t) {
			if (prices[t - 1][s] > 0.0 && prices[t][s] > 0.0) {
				mean += (prices[t][s] / prices[t - 1][s]) - 1.0;
				++count;
			}
		}
		mean = count > 0 ? mean / static_cast<double>(count) : 0.0;
		double var = 0.0;
		for (std::size_t t = 1; t < rows; ++t) {
			if (prices[t - 1][s] > 0.0 && prices[t][s] > 0.0) {
				const double diff = ((prices[t][s] / prices[t - 1][s]) - 1.0) - mean;
				var += diff * diff;
			}
		}
		const double vol = count > 1 ? std::sqrt(var / static_cast<double>(count - 1)) : 0.0;
		inv_vol[s] = (std::isfinite(vol) && vol > 1e-8) ? (1.0 / vol) : 1.0;
	}
	return normalizePositiveWeights(std::move(inv_vol));
}

MomentumTopKAgent::MomentumTopKAgent(std::size_t stock_count, std::size_t top_k)
    : stock_count_(stock_count), top_k_(std::min(stock_count, std::max<std::size_t>(1, top_k))) {
	if (stock_count_ == 0) throw std::invalid_argument("MomentumTopKAgent requires at least one stock");
}

const std::string& MomentumTopKAgent::name() const { return name_; }

Vector MomentumTopKAgent::act(const AgentInput& input) {
	const auto& prices = requireMatrix(input, "close_prices");
	validateCloseMatrix(prices, stock_count_);
	if (prices.size() < 2) return Vector(stock_count_, 1.0 / static_cast<double>(stock_count_));
	std::vector<std::pair<double, std::size_t>> rets;
	rets.reserve(stock_count_);
	for (std::size_t s = 0; s < stock_count_; ++s) {
		const double start_p = prices.front()[s];
		const double end_p = prices.back()[s];
		const double r = (start_p > 0.0 && std::isfinite(end_p)) ? (end_p / start_p - 1.0) : -1e9;
		rets.emplace_back(r, s);
	}
	std::partial_sort(rets.begin(), rets.begin() + static_cast<std::ptrdiff_t>(top_k_), rets.end(),
	                  [](const auto& a, const auto& b) { return a.first > b.first; });
	Vector weights(stock_count_, 0.0);
	const double w = 1.0 / static_cast<double>(top_k_);
	for (std::size_t i = 0; i < top_k_; ++i)
		weights[rets[i].second] = w;
	return weights;
}

SharpeMomentumAgent::SharpeMomentumAgent(std::size_t stock_count, std::size_t top_k)
    : stock_count_(stock_count), top_k_(std::min(stock_count, std::max<std::size_t>(1, top_k))) {
	if (stock_count_ == 0) throw std::invalid_argument("SharpeMomentumAgent requires at least one stock");
}

const std::string& SharpeMomentumAgent::name() const { return name_; }

Vector SharpeMomentumAgent::act(const AgentInput& input) {
	const auto& prices = requireMatrix(input, "close_prices");
	validateCloseMatrix(prices, stock_count_);
	const std::size_t rows = prices.size();
	if (rows < 3) return Vector(stock_count_, 1.0 / static_cast<double>(stock_count_));

	std::vector<std::pair<double, std::pair<std::size_t, double>>> scored;
	scored.reserve(stock_count_);
	for (std::size_t s = 0; s < stock_count_; ++s) {
		double mean = 0.0;
		for (std::size_t t = 1; t < rows; ++t) {
			mean += (prices[t][s] / prices[t - 1][s]) - 1.0;
		}
		mean /= static_cast<double>(rows - 1);
		double var = 0.0;
		for (std::size_t t = 1; t < rows; ++t) {
			const double diff = ((prices[t][s] / prices[t - 1][s]) - 1.0) - mean;
			var += diff * diff;
		}
		const double sd = std::sqrt(var / static_cast<double>(rows - 2));
		const double sr = sd > 1e-8 ? mean / sd : 0.0;
		const double inv_vol = sd > 1e-8 ? 1.0 / sd : 1.0;
		scored.push_back({sr, {s, inv_vol}});
	}
	std::partial_sort(scored.begin(), scored.begin() + static_cast<std::ptrdiff_t>(top_k_), scored.end(),
	                  [](const auto& a, const auto& b) { return a.first > b.first; });
	Vector weights(stock_count_, 0.0);
	for (std::size_t i = 0; i < top_k_; ++i) {
		if (scored[i].first > 0.0) {
			weights[scored[i].second.first] = scored[i].first * scored[i].second.second;
		}
	}
	return normalizePositiveWeights(std::move(weights));
}

MeanReversionAgent::MeanReversionAgent(std::size_t stock_count) : stock_count_(stock_count) {
	if (stock_count_ == 0) throw std::invalid_argument("MeanReversionAgent needs at least one stock");
}

const std::string& MeanReversionAgent::name() const { return name_; }

Vector MeanReversionAgent::act(const AgentInput& input) {
	const Matrix& closes = requireMatrix(input, "close_prices");
	validateCloseMatrix(closes, stock_count_);
	if (closes.size() < 2) {
		return Vector(stock_count_, 1.0 / static_cast<double>(stock_count_));
	}

	Vector weights(stock_count_, 0.0);
	for (std::size_t s = 0; s < stock_count_; ++s) {
		const double first = closes.front()[s];
		const double last = closes.back()[s];
		if (first > 0.0 && last > 0.0) {
			const double ret = (last - first) / first;
			if (ret < 0.0) weights[s] = -ret;
		}
	}
	return normalizePositiveWeights(std::move(weights));
}

MinVarianceAgent::MinVarianceAgent(std::size_t stock_count) : stock_count_(stock_count) {
	if (stock_count_ == 0) throw std::invalid_argument("MinVarianceAgent needs at least one stock");
}

const std::string& MinVarianceAgent::name() const { return name_; }

Vector MinVarianceAgent::act(const AgentInput& input) {
	const Matrix& closes = requireMatrix(input, "close_prices");
	validateCloseMatrix(closes, stock_count_);
	if (closes.size() < 3) {
		return Vector(stock_count_, 1.0 / static_cast<double>(stock_count_));
	}

	const Matrix cov = computeAnnualizedCovariance(closes, stock_count_);
	double trace = 0.0;
	for (std::size_t i = 0; i < stock_count_; ++i)
		trace += cov[i][i];
	const double lr = 1.0 / std::max(trace, 1e-3);

	Vector w(stock_count_, 1.0 / static_cast<double>(stock_count_));
	for (int iter = 0; iter < 200; ++iter) {
		Vector grad(stock_count_, 0.0);
		for (std::size_t i = 0; i < stock_count_; ++i) {
			double g = 0.0;
			for (std::size_t j = 0; j < stock_count_; ++j)
				g += cov[i][j] * w[j];
			grad[i] = 2.0 * g;
		}
		for (std::size_t i = 0; i < stock_count_; ++i)
			w[i] = std::max(0.0, w[i] - lr * grad[i]);
		w = normalizePositiveWeights(std::move(w));
	}
	return w;
}

RiskParityAgent::RiskParityAgent(std::size_t stock_count) : stock_count_(stock_count) {
	if (stock_count_ == 0) throw std::invalid_argument("RiskParityAgent needs at least one stock");
}

const std::string& RiskParityAgent::name() const { return name_; }

Vector RiskParityAgent::act(const AgentInput& input) {
	const Matrix& closes = requireMatrix(input, "close_prices");
	validateCloseMatrix(closes, stock_count_);
	if (closes.size() < 3) {
		return Vector(stock_count_, 1.0 / static_cast<double>(stock_count_));
	}

	const Matrix cov = computeAnnualizedCovariance(closes, stock_count_);
	Vector w(stock_count_, 1.0 / static_cast<double>(stock_count_));
	// Multiplicative Equal Risk Contribution fixed-point iteration
	for (int iter = 0; iter < 60; ++iter) {
		Vector marginal(stock_count_, 0.0);
		double port_var = 0.0;
		for (std::size_t i = 0; i < stock_count_; ++i) {
			double m = 0.0;
			for (std::size_t j = 0; j < stock_count_; ++j)
				m += cov[i][j] * w[j];
			marginal[i] = std::max(m, 1e-12);
			port_var += w[i] * marginal[i];
		}
		const double target_rc = port_var / static_cast<double>(stock_count_);
		for (std::size_t i = 0; i < stock_count_; ++i) {
			const double rc = std::max(w[i] * marginal[i], 1e-12);
			w[i] *= std::sqrt(target_rc / rc);
		}
		w = normalizePositiveWeights(std::move(w));
	}
	return w;
}

NetworkPeripheralAgent::NetworkPeripheralAgent(std::size_t stock_count) : stock_count_(stock_count) {
	if (stock_count_ == 0) throw std::invalid_argument("NetworkPeripheralAgent needs at least one stock");
}

const std::string& NetworkPeripheralAgent::name() const { return name_; }

Vector NetworkPeripheralAgent::act(const AgentInput& input) {
	const Matrix& node_features = requireMatrix(input, "price_node_features");
	if (node_features.size() != stock_count_) {
		throw std::invalid_argument("NetworkPeripheralAgent received node features with invalid stock count");
	}
	Vector weights(stock_count_, 0.0);
	for (std::size_t s = 0; s < stock_count_; ++s) {
		if (node_features[s].size() < 7) {
			throw std::invalid_argument("NetworkPeripheralAgent requires >= 7 node features");
		}
		// Feature 1: weighted correlation strength; Feature 6: eigenvector centrality
		const double centrality_score = std::abs(node_features[s][1]) + 5.0 * std::abs(node_features[s][6]);
		weights[s] = 1.0 / (1.0 + centrality_score);
	}
	return normalizePositiveWeights(std::move(weights));
}

} // namespace quantsearch

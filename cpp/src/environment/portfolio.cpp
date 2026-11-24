#include "portfolio.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

#include "../config.hpp"

namespace quantsearch {

namespace {

void validateInputs(const Vector& weights, const Vector& current_prices, const Vector& next_prices) {
	if (weights.empty() || weights.size() != current_prices.size() || weights.size() != next_prices.size()) {
		throw std::invalid_argument("Portfolio weights and market prices must have the same nonzero size");
	}
	for (std::size_t stock = 0; stock < weights.size(); ++stock) {
		if (!std::isfinite(weights[stock]) || weights[stock] < 0.0 || !std::isfinite(current_prices[stock]) ||
		    current_prices[stock] <= 0.0 || !std::isfinite(next_prices[stock]) || next_prices[stock] <= 0.0) {
			throw std::invalid_argument("Portfolio action or market prices contain invalid values");
		}
	}
}

double computeWeightSum(const Vector& weights) {
	double weight_sum = 0.0;
	for (double w : weights)
		weight_sum += w;
	if (!std::isfinite(weight_sum) || weight_sum <= 0.0) {
		throw std::invalid_argument("Portfolio weights must sum to a positive value");
	}
	return weight_sum;
}

} // namespace

double applyPortfolioAction(double money, const Vector& weights, const Vector& current_prices,
                            const Vector& next_prices, const Vector* previous_weights, double* tax_basis,
                            const TradingTaxConfig& tax_config) {
	validateInputs(weights, current_prices, next_prices);
	if (!std::isfinite(money) || money < 0.0) {
		throw std::invalid_argument("Portfolio money must be finite and nonnegative");
	}
	const double weight_sum = computeWeightSum(weights);
	const double fixed_tax_rate = std::clamp(tax_config.fixed_trading_tax_rate, 0.0, 1.0);

	double traded_fraction = 0.0;
	if (previous_weights != nullptr && previous_weights->size() == weights.size() && fixed_tax_rate > 0.0) {
		const double prev_sum = computeWeightSum(*previous_weights);
		double l1_diff = 0.0;
		for (std::size_t stock = 0; stock < weights.size(); ++stock) {
			l1_diff += std::abs((weights[stock] / weight_sum) - ((*previous_weights)[stock] / prev_sum));
		}
		traded_fraction = tax_config.two_sided_trading_tax ? l1_diff : 0.5 * l1_diff;
	}

	double gross_return = 0.0;
	for (std::size_t stock = 0; stock < weights.size(); ++stock) {
		gross_return += (weights[stock] / weight_sum) * next_prices[stock] / current_prices[stock];
	}

	const double after_fixed_tax_capital = money * std::max(0.0, 1.0 - fixed_tax_rate * traded_fraction);
	const double pre_profit_tax_money = after_fixed_tax_capital * gross_return;

	double next_money = pre_profit_tax_money;
	if (tax_config.profit_tax_rate > 0.0 && std::isfinite(pre_profit_tax_money)) {
		const double profit_rate = std::clamp(tax_config.profit_tax_rate, 0.0, 1.0);
		if (tax_config.profit_tax_use_loss_carryforward && tax_basis != nullptr) {
			if (pre_profit_tax_money > *tax_basis) {
				const double taxable_gain = pre_profit_tax_money - *tax_basis;
				next_money = pre_profit_tax_money - profit_rate * taxable_gain;
				*tax_basis = next_money;
			}
		} else if (pre_profit_tax_money > money) {
			const double taxable_gain = pre_profit_tax_money - money;
			next_money = pre_profit_tax_money - profit_rate * taxable_gain;
		}
	}

	if (!std::isfinite(next_money) || next_money <= Config::BANKRUPTCY_THRESHOLD) return 0.0;
	return next_money;
}

Vector evolvePortfolioWeights(const Vector& weights, const Vector& current_prices, const Vector& next_prices) {
	validateInputs(weights, current_prices, next_prices);
	const double weight_sum = computeWeightSum(weights);
	Vector drifted(weights.size(), 0.0);
	double total = 0.0;
	for (std::size_t stock = 0; stock < weights.size(); ++stock) {
		drifted[stock] = (weights[stock] / weight_sum) * (next_prices[stock] / current_prices[stock]);
		total += drifted[stock];
	}
	if (!std::isfinite(total) || total <= 0.0) {
		return Vector(weights.size(), 1.0 / static_cast<double>(weights.size()));
	}
	for (double& w : drifted)
		w /= total;
	return drifted;
}

} // namespace quantsearch

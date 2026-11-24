#pragma once

#include "../config.hpp"
#include "../types.hpp"

namespace quantsearch {

double applyPortfolioAction(double money, const Vector& weights, const Vector& current_prices,
                            const Vector& next_prices, const Vector* previous_weights = nullptr,
                            double* tax_basis = nullptr, const TradingTaxConfig& tax_config = tradingTaxConfig());

Vector evolvePortfolioWeights(const Vector& weights, const Vector& current_prices, const Vector& next_prices);

} // namespace quantsearch

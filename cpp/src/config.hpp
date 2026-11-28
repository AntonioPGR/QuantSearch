#pragma once

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>

struct Config {
	static constexpr int TRAIN_DAYS = 3 * 252;
	static constexpr int TEST_DAYS = 252;
	static constexpr int OBS_LEN = 50;
	static constexpr int EPISODES_PER_WINDOW = 16;

	static constexpr double STARTING_CASH = 10000.0;
	static constexpr double BANKRUPTCY_THRESHOLD = 0.0;
	static constexpr double RESET_CASH_THRESHOLD = 100000000.0;
	// Default trading taxes / fees (overridable at runtime via CLI flags or env vars; set to 0.0 to disable):
	// 1) Fixed percentage fee/tax applied to traded portfolio fraction on each rebalance
	//    (e.g. 0.0005 = 0.05% = 5 bps). If TWO_SIDED_TRADING_TAX is false, applied to unilateral
	//    turnover 0.5 * sum(|w_target - w_drifted|); if true, applied to buy+sell notional sum(|w_target - w_drifted|).
	static constexpr double FIXED_TRADING_TAX_RATE = 0.01;
	static constexpr bool TWO_SIDED_TRADING_TAX = true;
	// 2) Profit / capital-gains tax rate applied to positive net earnings (amount earned), e.g. 0.15 = 15%.
	//    When PROFIT_TAX_USE_LOSS_CARRYFORWARD is true, losses offset future gains above the high-water mark.
	static constexpr double PROFIT_TAX_RATE = 0.01;
	static constexpr bool PROFIT_TAX_USE_LOSS_CARRYFORWARD = true;

	static constexpr int CLOSE_COLUMN = 1;
	static constexpr int VOLUME_COLUMN = 5;
	static constexpr double NETWORK_THRESHOLD = 0.5;
	static constexpr bool WINNER_TAKES_ALL = false;

	static constexpr double LEARNING_RATE = 3e-4;
	static constexpr double WEIGHT_DECAY = 1e-4;
	static constexpr int PPO_EPOCHS = 5;
	static constexpr int PPO_MINIBATCH_SIZE = 64;
	static constexpr double PPO_GAMMA = 0.99;
	static constexpr double PPO_LAMBDA = 0.95;
	static constexpr double PPO_CLIP_RANGE = 0.2;
	static constexpr double PPO_VALUE_COEF = 0.5;
	static constexpr double PPO_ENTROPY_COEF = 0.01;
	static constexpr double PPO_MAX_GRAD_NORM = 0.5;

	static constexpr const char* DATA_DIR = "_data";
	static constexpr const char* LOGS_DIR = "_logs";
	static constexpr const char* RESULTS_DIR = "_results";

	// Choose any subset of:
	// Baselines: same_percent, buy_and_hold, best_performing, inverse_volatility,
	//            momentum_top_k, sharpe_momentum, mean_reversion, min_variance,
	//            risk_parity, network_peripheral
	// Trainable: price_matrix, volume_matrix, dual_matrix, convolutional,
	//            convolutional_price, convolutional_volume, a2c_matrix, td3_matrix,
	//            ppo_attention, ppo_graph_attention, ppo_dirichlet, online_linear,
	//            direct_sharpe
	static constexpr std::string_view ENABLED_AGENTS[] = {
	    "same_percent",    "buy_and_hold",        "best_performing",      "inverse_volatility", "momentum_top_k",
	    "sharpe_momentum", "mean_reversion",      "min_variance",         "risk_parity",        "network_peripheral",
	    "convolutional",   "convolutional_price", "convolutional_volume", "price_matrix",       "volume_matrix",
	    "dual_matrix",     "a2c_matrix",          "td3_matrix",           "ppo_attention",      "ppo_graph_attention",
	    "ppo_dirichlet",   "online_linear",       "direct_sharpe"};
};

namespace quantsearch {

struct TradingTaxConfig {
	double fixed_trading_tax_rate = Config::FIXED_TRADING_TAX_RATE;
	bool two_sided_trading_tax = Config::TWO_SIDED_TRADING_TAX;
	double profit_tax_rate = Config::PROFIT_TAX_RATE;
	bool profit_tax_use_loss_carryforward = Config::PROFIT_TAX_USE_LOSS_CARRYFORWARD;
};

inline void validateTradingTaxConfig(const TradingTaxConfig& cfg) {
	if (!std::isfinite(cfg.fixed_trading_tax_rate) || cfg.fixed_trading_tax_rate < 0.0 ||
	    cfg.fixed_trading_tax_rate >= 1.0) {
		throw std::invalid_argument("FIXED_TRADING_TAX_RATE must be finite and in [0.0, 1.0)");
	}
	if (!std::isfinite(cfg.profit_tax_rate) || cfg.profit_tax_rate < 0.0 || cfg.profit_tax_rate > 1.0) {
		throw std::invalid_argument("PROFIT_TAX_RATE must be finite and in [0.0, 1.0]");
	}
}

inline TradingTaxConfig& mutableTradingTaxConfig() {
	static TradingTaxConfig instance;
	return instance;
}

inline const TradingTaxConfig& tradingTaxConfig() { return mutableTradingTaxConfig(); }

inline void setTradingTaxConfig(const TradingTaxConfig& cfg) {
	validateTradingTaxConfig(cfg);
	mutableTradingTaxConfig() = cfg;
}

namespace detail {

inline double parseDoubleFlag(const std::string& raw, const std::string& name) {
	std::size_t idx = 0;
	const double val = std::stod(raw, &idx);
	if (idx != raw.size() || !std::isfinite(val)) {
		throw std::invalid_argument("Invalid numeric value for " + name + ": " + raw);
	}
	return val;
}

inline bool parseBoolFlag(const std::string& raw, const std::string& name) {
	if (raw == "1" || raw == "true" || raw == "TRUE" || raw == "yes" || raw == "on") return true;
	if (raw == "0" || raw == "false" || raw == "FALSE" || raw == "no" || raw == "off") return false;
	throw std::invalid_argument("Invalid boolean value for " + name + ": " + raw);
}

inline void printTaxUsage(const char* prog) {
	std::cout << "Usage: " << (prog ? prog : "QuantSearch") << " [options]\n"
	          << "Options:\n"
	          << "  --fixed-tax <rate>         Fixed trading tax/fee fraction per rebalance (e.g. 0.0005 = 0.05%)\n"
	          << "  --fixed-tax-bps <bps>      Fixed trading tax/fee in basis points (e.g. 5 = 0.0005)\n"
	          << "  --profit-tax <rate>        Tax fraction on positive net earnings (e.g. 0.15 = 15%)\n"
	          << "  --two-sided-tax            Apply fixed tax to sum(|w - w_drifted|) (buy+sell)\n"
	          << "  --one-sided-tax            Apply fixed tax to 0.5 * sum(|w - w_drifted|) (default)\n"
	          << "  --loss-carryforward        Offset losses against future profit taxes via high-water mark (default)\n"
	          << "  --no-loss-carryforward     Tax every positive daily gain independently\n"
	          << "  -h, --help                 Show this help message and exit\n"
	          << "Environment overrides: QUANTSEARCH_FIXED_TAX_RATE, QUANTSEARCH_PROFIT_TAX_RATE,\n"
	          << "  QUANTSEARCH_TWO_SIDED_TAX, QUANTSEARCH_PROFIT_TAX_LOSS_CARRYFORWARD\n";
}

} // namespace detail

// Parses optional env vars and CLI flags for trading taxes; returns false if --help was requested.
inline bool configureTaxesFromArgs(int argc, char** argv) {
	TradingTaxConfig cfg;
	if (const char* env_fixed = std::getenv("QUANTSEARCH_FIXED_TAX_RATE")) {
		if (*env_fixed != '\0')
			cfg.fixed_trading_tax_rate = detail::parseDoubleFlag(env_fixed, "QUANTSEARCH_FIXED_TAX_RATE");
	}
	if (const char* env_profit = std::getenv("QUANTSEARCH_PROFIT_TAX_RATE")) {
		if (*env_profit != '\0') cfg.profit_tax_rate = detail::parseDoubleFlag(env_profit, "QUANTSEARCH_PROFIT_TAX_RATE");
	}
	if (const char* env_two_sided = std::getenv("QUANTSEARCH_TWO_SIDED_TAX")) {
		if (*env_two_sided != '\0')
			cfg.two_sided_trading_tax = detail::parseBoolFlag(env_two_sided, "QUANTSEARCH_TWO_SIDED_TAX");
	}
	if (const char* env_carry = std::getenv("QUANTSEARCH_PROFIT_TAX_LOSS_CARRYFORWARD")) {
		if (*env_carry != '\0') {
			cfg.profit_tax_use_loss_carryforward =
			    detail::parseBoolFlag(env_carry, "QUANTSEARCH_PROFIT_TAX_LOSS_CARRYFORWARD");
		}
	}

	for (int i = 1; i < argc; ++i) {
		const std::string arg = argv[i];
		auto nextValue = [&](const std::string& flag) -> std::string {
			const auto eq = arg.find('=');
			if (eq != std::string::npos) return arg.substr(eq + 1);
			if (i + 1 >= argc) throw std::invalid_argument("Missing value for argument " + flag);
			return argv[++i];
		};

		if (arg == "-h" || arg == "--help") {
			detail::printTaxUsage(argc > 0 ? argv[0] : "QuantSearch");
			return false;
		}
		if (arg == "--fixed-tax" || arg.rfind("--fixed-tax=", 0) == 0) {
			cfg.fixed_trading_tax_rate = detail::parseDoubleFlag(nextValue("--fixed-tax"), "--fixed-tax");
		} else if (arg == "--fixed-tax-bps" || arg.rfind("--fixed-tax-bps=", 0) == 0) {
			cfg.fixed_trading_tax_rate = detail::parseDoubleFlag(nextValue("--fixed-tax-bps"), "--fixed-tax-bps") * 1e-4;
		} else if (arg == "--profit-tax" || arg.rfind("--profit-tax=", 0) == 0) {
			cfg.profit_tax_rate = detail::parseDoubleFlag(nextValue("--profit-tax"), "--profit-tax");
		} else if (arg == "--two-sided-tax") {
			cfg.two_sided_trading_tax = true;
		} else if (arg == "--one-sided-tax") {
			cfg.two_sided_trading_tax = false;
		} else if (arg == "--loss-carryforward") {
			cfg.profit_tax_use_loss_carryforward = true;
		} else if (arg == "--no-loss-carryforward") {
			cfg.profit_tax_use_loss_carryforward = false;
		} else {
			throw std::invalid_argument("Unknown command-line argument: " + arg);
		}
	}

	setTradingTaxConfig(cfg);
	return true;
}

} // namespace quantsearch

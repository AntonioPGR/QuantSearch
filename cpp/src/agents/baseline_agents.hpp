#pragma once

#include "agent.hpp"

namespace quantsearch {

class SamePercentAgent final : public Agent {
public:
	explicit SamePercentAgent(std::size_t stock_count);
	const std::string& name() const override;
	Vector act(const AgentInput& input) override;

private:
	std::string name_ = "same_percent";
	std::size_t stock_count_;
};

class BuyAndHoldAgent final : public Agent {
public:
	explicit BuyAndHoldAgent(std::size_t stock_count);
	const std::string& name() const override;
	Vector act(const AgentInput& input) override;

private:
	std::string name_ = "buy_and_hold";
	std::size_t stock_count_;
	Vector weights_;
	Vector last_prices_;
};

class BestPerformingAgent final : public Agent {
public:
	explicit BestPerformingAgent(std::size_t stock_count);
	const std::string& name() const override;
	Vector act(const AgentInput& input) override;

private:
	std::string name_ = "best_performing";
	std::size_t stock_count_;
};

class InverseVolatilityAgent final : public Agent {
public:
	explicit InverseVolatilityAgent(std::size_t stock_count);
	const std::string& name() const override;
	Vector act(const AgentInput& input) override;

private:
	std::string name_ = "inverse_volatility";
	std::size_t stock_count_;
};

class MomentumTopKAgent final : public Agent {
public:
	explicit MomentumTopKAgent(std::size_t stock_count, std::size_t top_k = 3);
	const std::string& name() const override;
	Vector act(const AgentInput& input) override;

private:
	std::string name_ = "momentum_top_k";
	std::size_t stock_count_;
	std::size_t top_k_;
};

class SharpeMomentumAgent final : public Agent {
public:
	explicit SharpeMomentumAgent(std::size_t stock_count, std::size_t top_k = 5);
	const std::string& name() const override;
	Vector act(const AgentInput& input) override;

private:
	std::string name_ = "sharpe_momentum";
	std::size_t stock_count_;
	std::size_t top_k_;
};

class MeanReversionAgent final : public Agent {
public:
	explicit MeanReversionAgent(std::size_t stock_count);
	const std::string& name() const override;
	Vector act(const AgentInput& input) override;

private:
	std::string name_ = "mean_reversion";
	std::size_t stock_count_;
};

class MinVarianceAgent final : public Agent {
public:
	explicit MinVarianceAgent(std::size_t stock_count);
	const std::string& name() const override;
	Vector act(const AgentInput& input) override;

private:
	std::string name_ = "min_variance";
	std::size_t stock_count_;
};

class RiskParityAgent final : public Agent {
public:
	explicit RiskParityAgent(std::size_t stock_count);
	const std::string& name() const override;
	Vector act(const AgentInput& input) override;

private:
	std::string name_ = "risk_parity";
	std::size_t stock_count_;
};

class NetworkPeripheralAgent final : public Agent {
public:
	explicit NetworkPeripheralAgent(std::size_t stock_count);
	const std::string& name() const override;
	Vector act(const AgentInput& input) override;

private:
	std::string name_ = "network_peripheral";
	std::size_t stock_count_;
};

} // namespace quantsearch

#include "agent.hpp"

#include <stdexcept>

#include "a2c_agent.hpp"
#include "baseline_agents.hpp"
#include "direct_sharpe_agent.hpp"
#include "online_linear_agent.hpp"
#include "ppo_attention_agent.hpp"
#include "ppo_dirichlet_agent.hpp"
#include "ppo_graph_attention_agent.hpp"
#include "ppo_matrix_agent.hpp"
#include "td3_agent.hpp"

namespace quantsearch {

std::unique_ptr<Agent> createAgent(const std::string& name, std::size_t stock_count) {
	if (name == "same_percent") return std::make_unique<SamePercentAgent>(stock_count);
	if (name == "buy_and_hold") return std::make_unique<BuyAndHoldAgent>(stock_count);
	if (name == "best_performing") return std::make_unique<BestPerformingAgent>(stock_count);
	if (name == "inverse_volatility") return std::make_unique<InverseVolatilityAgent>(stock_count);
	if (name == "momentum_top_k") return std::make_unique<MomentumTopKAgent>(stock_count);
	if (name == "sharpe_momentum") return std::make_unique<SharpeMomentumAgent>(stock_count);
	if (name == "mean_reversion") return std::make_unique<MeanReversionAgent>(stock_count);
	if (name == "min_variance") return std::make_unique<MinVarianceAgent>(stock_count);
	if (name == "risk_parity") return std::make_unique<RiskParityAgent>(stock_count);
	if (name == "network_peripheral") return std::make_unique<NetworkPeripheralAgent>(stock_count);
	if (name == "a2c_matrix") return std::make_unique<A2CMatrixAgent>(stock_count);
	if (name == "td3_matrix") return std::make_unique<TD3MatrixAgent>(stock_count);
	if (name == "ppo_attention") return std::make_unique<PPOAttentionAgent>(stock_count);
	if (name == "ppo_graph_attention") return std::make_unique<PPOGraphAttentionAgent>(stock_count);
	if (name == "ppo_dirichlet") return std::make_unique<PPODirichletAgent>(stock_count);
	if (name == "online_linear") return std::make_unique<OnlineLinearAgent>(stock_count);
	if (name == "direct_sharpe") return std::make_unique<DirectSharpeAgent>(stock_count);
	if (name == "price_matrix") return std::make_unique<PriceMatrixAgent>(stock_count);
	if (name == "volume_matrix") return std::make_unique<VolumeMatrixAgent>(stock_count);
	if (name == "dual_matrix") return std::make_unique<DualMatrixAgent>(stock_count);
	if (name == "convolutional" || name == "convolutional_both" || name == "convolutional_dual")
		return std::make_unique<ConvolutionalAgent>(stock_count);
	if (name == "convolutional_price" || name == "convolutional_close" || name == "convolutional_closes")
		return std::make_unique<ConvolutionalPriceAgent>(stock_count);
	if (name == "convolutional_volume" || name == "convolutional_volumes")
		return std::make_unique<ConvolutionalVolumeAgent>(stock_count);
	throw std::invalid_argument("Unknown configured agent: " + name);
}

} // namespace quantsearch

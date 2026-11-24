#pragma once

#include <memory>

#include "agent.hpp"

namespace quantsearch {

class PPOGraphAttentionAgent final : public TrainableAgent {
public:
	explicit PPOGraphAttentionAgent(std::size_t stock_count);
	~PPOGraphAttentionAgent() override;

	const std::string& name() const override;
	Vector act(const AgentInput& input) override;
	void setTraining(bool training) override;
	void beginEpisode() override;
	void recordReward(double reward, bool terminal) override;
	TrainingStats updatePolicy() override;

private:
	struct Implementation;
	std::unique_ptr<Implementation> implementation_;
};

} // namespace quantsearch

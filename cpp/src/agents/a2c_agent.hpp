#pragma once

#include <memory>

#include "agent.hpp"

namespace quantsearch {

class A2CMatrixAgent final : public TrainableAgent {
public:
	explicit A2CMatrixAgent(std::size_t stock_count);
	~A2CMatrixAgent() override;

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

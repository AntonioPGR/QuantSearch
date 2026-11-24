#include <exception>
#include <iostream>

#include "agents/experiment_runner.hpp"
#include "config.hpp"

int main(int argc, char** argv) {
	try {
		if (!quantsearch::configureTaxesFromArgs(argc, argv)) {
			return 0;
		}
		quantsearch::runExperiments();
	} catch (const std::exception& error) {
		std::cerr << "QuantSearch failed: " << error.what() << '\n';
		return 1;
	}
	return 0;
}

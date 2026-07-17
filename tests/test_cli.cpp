#include "dense_random/cli.hpp"

#include <cstdint>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

using dense_random::Initializer;
using dense_random::Parameters;
using dense_random::ParsedRunArguments;
using dense_random::parse_run_arguments;
using dense_random::print_usage;

void require(bool condition, const std::string& message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

ParsedRunArguments parse(std::vector<std::string> arguments) {
    std::vector<char*> argv;
    argv.reserve(arguments.size());
    for (std::string& argument : arguments) {
        argv.push_back(argument.data());
    }
    return parse_run_arguments(
        static_cast<int>(argv.size()), argv.data(), 1);
}

template <typename Exception, typename Operation>
void require_throws_exact(Operation&& operation,
                          const std::string& expected,
                          const std::string& message) {
    try {
        std::forward<Operation>(operation)();
    } catch (const Exception& error) {
        require(error.what() == expected, message + ": " + error.what());
        return;
    }
    throw std::runtime_error(message);
}

void test_defaults_and_all_options() {
    const ParsedRunArguments defaults_parsed = parse({"dense_random"});
    const Parameters& defaults = defaults_parsed.parameters;
    require(defaults.particle_count == 4096 && defaults.seed == 42 &&
                defaults.engine == "event" &&
                defaults.initializer == Initializer::lattice_mc &&
                defaults.threads == 0 && defaults.oracle_threads == 0 &&
                defaults.output_path.empty() &&
                defaults_parsed.manifest_path.empty() && !defaults.json &&
                !defaults.skip_oracle,
            "CLI default parameter contract differs");

    const ParsedRunArguments configured_parsed = parse(
        {"dense_random",
         "--engine",
         "all",
         "--seed",
         "18446744073709551615",
         "--particles",
         "17",
         "--init",
         "rsa",
         "--pf-in",
         "0.1",
         "--pf-end",
         "0.2",
         "--radius-end",
         "0.75",
         "--mc-sweeps",
         "3",
         "--mc-step-scale",
         "0.25",
         "--rsa-attempts",
         "4",
         "--compression-a",
         "5",
         "--epsilon-floor",
         "0.0006",
         "--max-trials",
         "7",
         "--max-steps",
         "8",
         "--threads",
         "2",
         "--oracle-threads",
         "3",
         "--output",
         "configuration.txt",
         "--no-output",
         "--manifest",
         "discarded.json",
         "--no-manifest",
         "--manifest",
         "manifest.json",
         "--skip-oracle",
         "--json"});
    const Parameters& configured = configured_parsed.parameters;
    require(configured.engine == "all" &&
                configured.seed == std::numeric_limits<std::uint64_t>::max() &&
                configured.particle_count == 17 &&
                configured.initializer == Initializer::rsa &&
                configured.initial_packing_fraction == 0.1 &&
                configured.final_packing_fraction == 0.2 &&
                configured.final_radius == 0.75 &&
                configured.mc_sweeps == 3 &&
                configured.mc_step_scale == 0.25 &&
                configured.rsa_attempts_per_particle == 4 &&
                configured.compression_a == 5.0 &&
                configured.epsilon_floor == 0.0006 &&
                configured.max_trials_per_move == 7 &&
                configured.max_compression_steps == 8 &&
                configured.threads == 2 &&
                configured.oracle_threads == 3 &&
                configured.output_path.empty() &&
                configured_parsed.manifest_path == "manifest.json" &&
                configured.skip_oracle &&
                configured.json,
            "CLI option mapping differs");

    const Parameters aliases =
        parse({"dense_random", "--engine", "event-fast", "--n", "9",
               "--output", "state.txt"}).parameters;
    require(aliases.engine == "event-fast" && aliases.particle_count == 9 &&
                aliases.output_path == "state.txt",
            "CLI compatibility aliases differ");
}

void test_exact_failures() {
    require_throws_exact<std::invalid_argument>(
        [] { (void)parse({"dense_random", "--seed"}); },
        "missing value for --seed", "missing option value error differs");
    require_throws_exact<std::invalid_argument>(
        [] { (void)parse({"dense_random", "--seed", "1x"}); },
        "invalid integer for --seed: 1x", "malformed integer error differs");
    require_throws_exact<std::invalid_argument>(
        [] { (void)parse({"dense_random", "--pf-in", "nan"}); },
        "invalid number for --pf-in: nan",
        "non-finite number error differs");
    require_throws_exact<std::invalid_argument>(
        [] { (void)parse({"dense_random", "--unknown"}); },
        "unknown option: --unknown", "unknown option error differs");
    require_throws_exact<std::invalid_argument>(
        [] { (void)parse({"dense_random", "--engine", "unknown"}); },
        "unknown engine: unknown", "unknown engine error differs");
    require_throws_exact<std::invalid_argument>(
        [] { (void)parse({"dense_random", "--n", "0"}); },
        "particle count must be in [1, INT_MAX]",
        "semantic validation error differs");
    require_throws_exact<std::invalid_argument>(
        [] { (void)parse({"dense_random", "--oracle-threads", "-1"}); },
        "oracle threads must be nonnegative (zero means runtime default)",
        "negative oracle thread error differs");
}

void test_usage_contract() {
    std::ostringstream output;
    print_usage(output);
    const std::string expected =
        "Usage:\n"
        "  dense_random run [options]\n"
        "  dense_random self-test\n\n"
        "Core options:\n"
        "  --engine scan-legacy|scan-fast|scan-omp|event|all  (default event)\n"
        "  --seed UINT64                              (default 42)\n"
        "  --particles N, --n N                       (default 4096)\n"
        "  --init lattice-mc|rsa                      preparation protocol; no equilibrium claim\n"
        "  --pf-in X --pf-end X --radius-end X\n"
        "  --mc-sweeps N --mc-step-scale X            preparation work; not physical time\n"
        "  --rsa-attempts N                           hard per-particle attempt cap\n"
        "  --compression-a X --epsilon-floor X\n"
        "  --max-trials N --max-steps N               hard caps; exhaustion is censored failure\n"
        "  --threads N                                scan-omp; 0 uses runtime default\n"
        "  --oracle-threads N                         O(N^2) oracle; 0 runtime, 1 serial\n"
        "  --output PATH                              write final coordinates\n"
        "  --no-output                                clear a preceding output path\n"
        "  --manifest PATH                            write reproducibility sidecar\n"
        "  --no-manifest                              clear a preceding manifest path\n"
        "  --skip-oracle                              omit O(N^2) validation for timing\n"
        "  --json                                     one JSON line per engine\n";
    require(output.str() == expected, "usage text contract differs");
}

}  // namespace

int main() {
    try {
        test_defaults_and_all_options();
        test_exact_failures();
        test_usage_contract();
        std::cout << "CLI_TEST PASS\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "CLI_TEST FAIL: " << error.what() << '\n';
        return 1;
    }
}

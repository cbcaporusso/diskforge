#include "dense_random/cli.hpp"

#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>

namespace dense_random {
namespace {

template <typename Integer>
Integer parse_integer(std::string_view text, std::string_view option) {
    Integer value{};
    const char* begin = text.data();
    const char* end = begin + text.size();
    const auto parsed = std::from_chars(begin, end, value);
    if (parsed.ec != std::errc{} || parsed.ptr != end) {
        throw std::invalid_argument(
            "invalid integer for " + std::string(option) + ": " +
            std::string(text));
    }
    return value;
}

double parse_double(std::string_view text, std::string_view option) {
    std::size_t consumed = 0;
    const std::string owned(text);
    const double value = std::stod(owned, &consumed);
    if (consumed != owned.size() || !std::isfinite(value)) {
        throw std::invalid_argument(
            "invalid number for " + std::string(option) + ": " + owned);
    }
    return value;
}

}  // namespace

void print_usage(std::ostream& output) {
    output
        << "Usage:\n"
        << "  dense_random run [options]\n"
        << "  dense_random self-test\n\n"
        << "Core options:\n"
        << "  --engine scan-legacy|scan-fast|scan-omp|event|all  (default event)\n"
        << "  --seed UINT64                              (default 42)\n"
        << "  --particles N, --n N                       (default 4096)\n"
        << "  --init lattice-mc|rsa                      preparation protocol; no equilibrium claim\n"
        << "  --pf-in X --pf-end X --radius-end X\n"
        << "  --mc-sweeps N --mc-step-scale X            preparation work; not physical time\n"
        << "  --rsa-attempts N                           hard per-particle attempt cap\n"
        << "  --compression-a X --epsilon-floor X\n"
        << "  --max-trials N --max-steps N               hard caps; exhaustion is censored failure\n"
        << "  --threads N                                scan-omp; 0 uses runtime default\n"
        << "  --oracle-threads N                         O(N^2) oracle; 0 runtime, 1 serial\n"
        << "  --output PATH                              write final coordinates\n"
        << "  --no-output                                clear a preceding output path\n"
        << "  --manifest PATH                            write reproducibility sidecar\n"
        << "  --no-manifest                              clear a preceding manifest path\n"
        << "  --skip-oracle                              omit O(N^2) validation for timing\n"
        << "  --json                                     one JSON line per engine\n";
}

ParsedRunArguments parse_run_arguments(int argc,
                                       char** argv,
                                       int first_option) {
    ParsedRunArguments parsed;
    Parameters& parameters = parsed.parameters;
    for (int index = first_option; index < argc; ++index) {
        const std::string_view option(argv[index]);
        const auto take_value = [&]() -> std::string_view {
            if (++index >= argc) {
                throw std::invalid_argument(
                    "missing value for " + std::string(option));
            }
            return argv[index];
        };

        if (option == "--engine") {
            parameters.engine = std::string(take_value());
            if (parameters.engine != "all") {
                (void)parse_engine(parameters.engine);
            }
        } else if (option == "--seed") {
            parameters.seed =
                parse_integer<std::uint64_t>(take_value(), option);
        } else if (option == "--particles" || option == "--n") {
            parameters.particle_count =
                parse_integer<std::size_t>(take_value(), option);
        } else if (option == "--init") {
            parameters.initializer = parse_initializer(take_value());
        } else if (option == "--pf-in") {
            parameters.initial_packing_fraction =
                parse_double(take_value(), option);
        } else if (option == "--pf-end") {
            parameters.final_packing_fraction =
                parse_double(take_value(), option);
        } else if (option == "--radius-end") {
            parameters.final_radius = parse_double(take_value(), option);
        } else if (option == "--mc-sweeps") {
            parameters.mc_sweeps =
                parse_integer<std::size_t>(take_value(), option);
        } else if (option == "--mc-step-scale") {
            parameters.mc_step_scale = parse_double(take_value(), option);
        } else if (option == "--rsa-attempts") {
            parameters.rsa_attempts_per_particle =
                parse_integer<std::size_t>(take_value(), option);
        } else if (option == "--compression-a") {
            parameters.compression_a = parse_double(take_value(), option);
        } else if (option == "--epsilon-floor") {
            parameters.epsilon_floor = parse_double(take_value(), option);
        } else if (option == "--max-trials") {
            parameters.max_trials_per_move =
                parse_integer<std::size_t>(take_value(), option);
        } else if (option == "--max-steps") {
            parameters.max_compression_steps =
                parse_integer<std::size_t>(take_value(), option);
        } else if (option == "--threads") {
            parameters.threads = parse_integer<int>(take_value(), option);
        } else if (option == "--oracle-threads") {
            parameters.oracle_threads =
                parse_integer<int>(take_value(), option);
        } else if (option == "--output") {
            parameters.output_path = std::string(take_value());
        } else if (option == "--no-output") {
            parameters.output_path.clear();
        } else if (option == "--manifest") {
            parsed.manifest_path = std::string(take_value());
        } else if (option == "--no-manifest") {
            parsed.manifest_path.clear();
        } else if (option == "--skip-oracle") {
            parameters.skip_oracle = true;
        } else if (option == "--json") {
            parameters.json = true;
        } else if (option == "--help" || option == "-h") {
            print_usage(std::cout);
            std::exit(0);
        } else {
            throw std::invalid_argument(
                "unknown option: " + std::string(option));
        }
    }
    validate_parameters(parameters);
    return parsed;
}

}  // namespace dense_random

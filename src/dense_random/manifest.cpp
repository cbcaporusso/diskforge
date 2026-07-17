#include "dense_random/manifest.hpp"

#include <cmath>
#include <iomanip>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string_view>

namespace dense_random {
namespace {

#ifndef DENSE_RANDOM_BUILD_PROFILE
#define DENSE_RANDOM_BUILD_PROFILE 0
#endif

std::string json_escape(std::string_view value) {
    std::ostringstream output;
    output << '"';
    for (const unsigned char byte : value) {
        switch (byte) {
            case '"':
                output << "\\\"";
                break;
            case '\\':
                output << "\\\\";
                break;
            case '\b':
                output << "\\b";
                break;
            case '\f':
                output << "\\f";
                break;
            case '\n':
                output << "\\n";
                break;
            case '\r':
                output << "\\r";
                break;
            case '\t':
                output << "\\t";
                break;
            default:
                if (byte < 0x20U) {
                    output << "\\u00" << std::hex << std::setw(2)
                           << std::setfill('0')
                           << static_cast<unsigned>(byte) << std::dec
                           << std::setfill(' ');
                } else {
                    output << static_cast<char>(byte);
                }
        }
    }
    output << '"';
    return output.str();
}

std::string build_profile() {
    switch (DENSE_RANDOM_BUILD_PROFILE) {
        case 1:
            return "release";
        case 2:
            return "debug";
        case 3:
            return "asan-ubsan";
        default:
            return "custom";
    }
}

void write_nominal_profile_flags(std::ostream& output) {
    output << "[\"-std=c++20\",\"-fopenmp\",\"-ffp-contract=off\"";
    switch (DENSE_RANDOM_BUILD_PROFILE) {
        case 1:
            output << ",\"-O3\",\"-DNDEBUG\",\"-march=native\",\"-flto\","
                      "\"-flto-partition=one\"";
            break;
        case 2:
            output << ",\"-O0\",\"-g3\",\"-D_GLIBCXX_ASSERTIONS\"";
            break;
        case 3:
            output << ",\"-O1\",\"-g3\",\"-fsanitize=address,undefined\","
                      "\"-fno-omit-frame-pointer\","
                      "\"-fno-sanitize-recover=all\"";
            break;
        default:
            break;
    }
    output << ']';
}

void write_oracle(std::ostream& output,
                  const OracleResult& oracle) {
    if (!oracle.performed) {
        output << "null";
        return;
    }
    output << "{\"pairs\":" << oracle.pairs_checked
           << ",\"overlaps\":" << oracle.overlapping_pairs
           << ",\"threads_used\":" << oracle.threads_used
           << ",\"minimum_distance\":";
    if (std::isfinite(oracle.minimum_distance)) {
        output << oracle.minimum_distance;
    } else {
        output << "null";
    }
    output << ",\"seconds\":" << oracle.seconds << '}';
}

}  // namespace

std::string render_run_manifest(const RunManifestData& data) {
    const double actual_initial_packing_fraction =
        static_cast<double>(data.initial_particle_count) * kPi *
        data.initial_radius * data.initial_radius /
        (data.initial_box * data.initial_box);

    std::ostringstream output;
    output << std::setprecision(17)
           << "{\n"
           << "  \"schema\":\"dense_random.run-manifest\",\n"
           << "  \"schema_version\":2,\n"
           << "  \"status\":\"complete\",\n"
           << "  \"invocation\":{\"argv\":[";
    for (std::size_t index = 0; index < data.argv.size(); ++index) {
        if (index != 0) {
            output << ',';
        }
        output << json_escape(data.argv[index]);
    }
    output << "],\"working_directory\":"
           << json_escape(data.working_directory)
           << ",\"executable\":" << json_escape(data.executable)
           << ",\"selected_environment\":{";
    for (std::size_t index = 0;
         index < data.environment.size(); ++index) {
        if (index != 0) {
            output << ',';
        }
        output << json_escape(data.environment[index].first)
               << ':'
               << json_escape(data.environment[index].second);
    }
    output << "}},\n"
           << "  \"build\":{\"compiler\":" << json_escape(__VERSION__)
           << ",\"cplusplus\":" << __cplusplus
           << ",\"openmp\":";
#ifdef _OPENMP
    output << _OPENMP;
#else
    output << "null";
#endif
    output << ",\"profile\":" << json_escape(build_profile())
           << ",\"assertions_enabled\":";
#ifdef NDEBUG
    output << "false";
#else
    output << "true";
#endif
    output << ",\"nominal_profile_flags\":";
    write_nominal_profile_flags(output);
    output << ",\"custom_build_overrides_recorded\":false";
    output << "},\n"
           << "  \"runtime\":{\"floating_point\":{"
           << "\"rounding_mode\":"
           << json_escape(data.floating_point_rounding_mode)
           << ",\"double_is_iec559\":"
           << (std::numeric_limits<double>::is_iec559
                   ? "true" : "false")
           << ",\"double_digits\":"
           << std::numeric_limits<double>::digits
           << ",\"long_double_digits\":"
           << std::numeric_limits<long double>::digits
           << "}},\n"
           << "  \"parameters\":{"
           << "\"engine_request\":" << json_escape(data.parameters.engine)
           << ",\"initializer\":"
           << json_escape(initializer_name(data.parameters.initializer))
           << ",\"particle_count\":" << data.parameters.particle_count
           << ",\"seed\":" << json_escape(std::to_string(data.parameters.seed))
           << ",\"initial_packing_fraction\":"
           << data.parameters.initial_packing_fraction
           << ",\"final_packing_fraction\":"
           << data.parameters.final_packing_fraction
           << ",\"final_radius\":" << data.parameters.final_radius
           << ",\"compression_a\":" << data.parameters.compression_a
           << ",\"epsilon_floor\":" << data.parameters.epsilon_floor
           << ",\"mc_sweeps\":" << data.parameters.mc_sweeps
           << ",\"mc_step_scale\":" << data.parameters.mc_step_scale
           << ",\"rsa_attempts_per_particle\":"
           << data.parameters.rsa_attempts_per_particle
           << ",\"max_trials_per_move\":"
           << data.parameters.max_trials_per_move
           << ",\"max_compression_steps\":"
           << data.parameters.max_compression_steps
           << ",\"threads_requested\":" << data.parameters.threads
           << ",\"oracle_threads_requested\":"
           << data.parameters.oracle_threads
           << ",\"oracle_enabled\":"
           << (data.parameters.skip_oracle ? "false" : "true")
           << "},\n"
           << "  \"initialization\":{\"state\":{"
           << "\"n\":" << data.initial_particle_count
           << ",\"box\":" << data.initial_box
           << ",\"radius\":" << data.initial_radius
           << ",\"requested_packing_fraction\":"
           << data.parameters.initial_packing_fraction
           << ",\"actual_packing_fraction\":"
           << actual_initial_packing_fraction
           << ",\"checksum\":\"0x" << std::hex
           << data.initial_checksum << std::dec << "\"},"
           << "\"statistics\":{"
           << "\"trials\":" << data.initialization.trials
           << ",\"accepted\":" << data.initialization.accepted
           << ",\"acceptance_fraction\":";
    if (data.initialization.trials == 0) {
        output << "null";
    } else {
        output << static_cast<double>(data.initialization.accepted) /
                      static_cast<double>(data.initialization.trials);
    }
    output
           << ",\"distance_checks\":"
           << data.initialization.distance_checks
           << ",\"rng_draws\":" << data.initialization.rng_draws
           << ",\"seconds\":" << data.initialization.seconds << "},"
           << "\"rng\":{\"algorithm\":\"std::mt19937_64\","
           << "\"seed\":" << json_escape(std::to_string(data.parameters.seed))
           << ",\"draws_consumed\":" << data.initialization.rng_draws
           << ",\"continuation_probe_next_raw\":\"0x" << std::hex
           << data.next_rng_raw << std::dec << "\","
           << "\"serialized_state_included\":false},"
           << "\"oracle\":";
    write_oracle(output, data.initial_oracle);
    output << "},\n"
           << "  \"results\":[";
    for (std::size_t index = 0;
         index < data.result_json_objects.size(); ++index) {
        if (index != 0) {
            output << ',';
        }
        output << data.result_json_objects[index];
    }
    output << "],\n"
           << "  \"artifacts\":{\"manifest\":"
           << json_escape(data.manifest_path)
           << ",\"coordinates\":[";
    for (std::size_t index = 0;
         index < data.coordinate_paths.size(); ++index) {
        if (index != 0) {
            output << ',';
        }
        output << json_escape(data.coordinate_paths[index]);
    }
    output << "]}\n"
           << "}\n";
    if (!output) {
        throw std::runtime_error("failed to render run manifest");
    }
    return output.str();
}

}  // namespace dense_random

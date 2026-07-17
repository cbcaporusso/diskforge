#pragma once

#include "dense_random/foundation.hpp"
#include "dense_random/initialization.hpp"
#include "dense_random/validation.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace dense_random {

struct RunManifestData {
    std::vector<std::string> argv;
    std::string working_directory;
    std::string executable;
    std::string manifest_path;
    std::string floating_point_rounding_mode;
    std::vector<std::pair<std::string, std::string>> environment;
    Parameters parameters;

    std::size_t initial_particle_count = 0;
    double initial_box = 0.0;
    double initial_radius = 0.0;
    std::uint64_t initial_checksum = 0;
    std::uint64_t next_rng_raw = 0;
    InitStats initialization;
    OracleResult initial_oracle;

    std::vector<std::string> result_json_objects;
    std::vector<std::string> coordinate_paths;
};

std::string render_run_manifest(const RunManifestData& data);

}  // namespace dense_random

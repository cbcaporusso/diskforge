#pragma once

#include "dense_random/foundation.hpp"

#include <cstdint>
#include <limits>
#include <span>

namespace dense_random {

struct OracleResult {
    bool performed = false;
    int threads_used = 1;
    std::uint64_t pairs_checked = 0;
    std::uint64_t overlapping_pairs = 0;
    double minimum_distance = std::numeric_limits<double>::infinity();
    double seconds = 0.0;
};

OracleResult final_oracle(std::span<const Point> points,
                          double radius,
                          double box,
                          int requested_threads = 1);
std::uint64_t checksum(std::span<const Point> points, double radius, double box);

}  // namespace dense_random

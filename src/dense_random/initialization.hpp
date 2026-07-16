#pragma once

#include "dense_random/foundation.hpp"

#include <cstdint>
#include <utility>
#include <vector>

namespace dense_random {

struct InitStats {
    std::uint64_t trials = 0;
    std::uint64_t accepted = 0;
    std::uint64_t distance_checks = 0;
    std::uint64_t rng_draws = 0;
    double seconds = 0.0;
};

struct InitialConfiguration {
    std::vector<Point> points;
    ReproducibleRng rng_after_initialization;
    double box = 0.0;
    double radius = 0.0;
    InitStats stats;

    InitialConfiguration(std::vector<Point> input_points,
                         const ReproducibleRng& rng,
                         double input_box,
                         double input_radius,
                         InitStats input_stats)
        : points(std::move(input_points)),
          rng_after_initialization(rng),
          box(input_box),
          radius(input_radius),
          stats(input_stats) {}
};

InitialConfiguration initialize(const Parameters& parameters);

}  // namespace dense_random

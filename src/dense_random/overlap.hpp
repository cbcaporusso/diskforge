#pragma once

#include "dense_random/cell_list.hpp"
#include "dense_random/foundation.hpp"

#include <cstdint>
#include <vector>

namespace dense_random {

inline bool has_strict_overlap(const std::vector<Point>& points,
                               const PeriodicCellList& cells,
                               int particle,
                               StrictOverlapCutoff cutoff,
                               double box,
                               std::uint64_t& distance_checks) {
    bool overlap = false;
    cells.for_each_neighbor_until(particle, [&](int neighbor) {
        if (neighbor == particle) {
            return true;
        }
        ++distance_checks;
        if (strict_overlap_from_squared(
                squared_distance(points[static_cast<std::size_t>(particle)],
                                 points[static_cast<std::size_t>(neighbor)], box),
                cutoff)) {
            overlap = true;
            return false;
        }
        return true;
    });
    return overlap;
}

inline bool has_strict_overlap(const std::vector<Point>& points,
                               const PeriodicCellList& cells,
                               int particle,
                               double radius,
                               double box,
                               std::uint64_t& distance_checks,
                               std::uint64_t* sqrt_calls = nullptr) {
    const double diameter = radius + radius;
    bool overlap = false;
    cells.for_each_neighbor_until(particle, [&](int neighbor) {
        if (neighbor == particle) {
            return true;
        }
        ++distance_checks;
        if (strict_overlap_from_squared(
                squared_distance(points[static_cast<std::size_t>(particle)],
                                 points[static_cast<std::size_t>(neighbor)], box),
                diameter, sqrt_calls)) {
            overlap = true;
            return false;
        }
        return true;
    });
    return overlap;
}

}  // namespace dense_random

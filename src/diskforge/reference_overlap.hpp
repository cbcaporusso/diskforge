#pragma once

#include "diskforge/foundation.hpp"

#include <cstdint>
#include <span>
#include <vector>

namespace diskforge {

struct ReferenceOverlapScan {
    std::vector<int> representatives;
    std::uint64_t pairs_checked = 0;
    std::uint64_t overlapping_pairs = 0;
};

ReferenceOverlapScan scan_overlaps_reference(std::span<const Point> points,
                                             double radius,
                                             double box);

}  // namespace diskforge

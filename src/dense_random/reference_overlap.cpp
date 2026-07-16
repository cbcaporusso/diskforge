#include "dense_random/reference_overlap.hpp"

#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <vector>

namespace dense_random {

ReferenceOverlapScan scan_overlaps_reference(std::span<const Point> points,
                                             double radius,
                                             double box) {
    if (!(radius > 0.0) || !std::isfinite(radius) || !(box > 0.0) ||
        !std::isfinite(box)) {
        throw std::invalid_argument(
            "reference overlap scan requires a finite positive radius and box");
    }
    if (radius + radius > box) {
        throw std::invalid_argument(
            "reference overlap scan requires disk diameter no larger than the periodic box");
    }
    if (points.size() > static_cast<std::size_t>(std::numeric_limits<int>::max())) {
        throw std::invalid_argument(
            "reference overlap scan exceeds the supported particle index range");
    }
    for (const Point& point : points) {
        if (!std::isfinite(point.x) || !std::isfinite(point.y) || point.x < 0.0 ||
            point.x >= box || point.y < 0.0 || point.y >= box) {
            throw std::invalid_argument(
                "reference overlap scan received a non-finite or out-of-box coordinate");
        }
    }

    ReferenceOverlapScan result;
    std::vector<unsigned char> overlapping(points.size(), 0);
    const double half_box = 0.5 * box;
    const double diameter = radius + radius;
    for (std::size_t lhs = 0; lhs < points.size(); ++lhs) {
        for (std::size_t rhs = lhs + 1U; rhs < points.size(); ++rhs) {
            double dx = std::fabs(points[lhs].x - points[rhs].x);
            double dy = std::fabs(points[lhs].y - points[rhs].y);
            if (dx > half_box) {
                dx = box - dx;
            }
            if (dy > half_box) {
                dy = box - dy;
            }
            ++result.pairs_checked;
            if (std::sqrt(dx * dx + dy * dy) < diameter) {
                ++result.overlapping_pairs;
                overlapping[lhs] = 1;
                overlapping[rhs] = 1;
            }
        }
    }

    result.representatives.reserve(points.size());
    for (std::size_t particle = 0; particle < overlapping.size(); ++particle) {
        if (overlapping[particle] != 0) {
            result.representatives.push_back(static_cast<int>(particle));
        }
    }
    return result;
}

}  // namespace dense_random

#include "dense_random/validation.hpp"

#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>

namespace dense_random {

namespace {

using Clock = std::chrono::steady_clock;

}  // namespace

OracleResult final_oracle(std::span<const Point> points, double radius, double box) {
    const auto start = Clock::now();
    if (!(radius > 0.0) || !std::isfinite(radius) || !(box > 0.0) ||
        !std::isfinite(box)) {
        throw std::invalid_argument("oracle requires a finite positive radius and box");
    }
    if (radius + radius > box) {
        throw std::invalid_argument(
            "oracle requires disk diameter no larger than the periodic box");
    }
    for (const Point& point : points) {
        if (!std::isfinite(point.x) || !std::isfinite(point.y) || point.x < 0.0 ||
            point.x >= box || point.y < 0.0 || point.y >= box) {
            throw std::invalid_argument(
                "oracle received a non-finite or out-of-box coordinate");
        }
    }
    OracleResult result;
    result.performed = true;
    const long double long_box = static_cast<long double>(box);
    const long double half_box = 0.5L * long_box;
    const long double diameter = 2.0L * static_cast<long double>(radius);
    long double minimum = std::numeric_limits<long double>::infinity();

    for (std::size_t lhs = 0; lhs < points.size(); ++lhs) {
        for (std::size_t rhs = lhs + 1; rhs < points.size(); ++rhs) {
            long double dx = std::fabs(static_cast<long double>(points[lhs].x) -
                                       static_cast<long double>(points[rhs].x));
            long double dy = std::fabs(static_cast<long double>(points[lhs].y) -
                                       static_cast<long double>(points[rhs].y));
            if (dx > half_box) {
                dx = long_box - dx;
            }
            if (dy > half_box) {
                dy = long_box - dy;
            }
            const long double distance = std::hypotl(dx, dy);
            minimum = std::min(minimum, distance);
            ++result.pairs_checked;
            if (distance < diameter) {
                ++result.overlapping_pairs;
            }
        }
    }
    result.minimum_distance = static_cast<double>(minimum);
    result.seconds = std::chrono::duration<double>(Clock::now() - start).count();
    return result;
}

std::uint64_t checksum(std::span<const Point> points, double radius, double box) {
    constexpr std::uint64_t offset_basis = 1469598103934665603ULL;
    constexpr std::uint64_t prime = 1099511628211ULL;
    std::uint64_t hash = offset_basis;
    const auto mix = [&hash](std::uint64_t value) {
        hash ^= value;
        hash *= prime;
    };
    mix(static_cast<std::uint64_t>(points.size()));
    mix(std::bit_cast<std::uint64_t>(radius));
    mix(std::bit_cast<std::uint64_t>(box));
    for (const Point& point : points) {
        mix(std::bit_cast<std::uint64_t>(point.x));
        mix(std::bit_cast<std::uint64_t>(point.y));
    }
    return hash;
}

}  // namespace dense_random

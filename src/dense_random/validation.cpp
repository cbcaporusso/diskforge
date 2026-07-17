#include "dense_random/validation.hpp"

#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace dense_random {

namespace {

using Clock = std::chrono::steady_clock;

struct alignas(64) OraclePartial {
    std::uint64_t pairs_checked = 0;
    std::uint64_t overlapping_pairs = 0;
    long double minimum_distance =
        std::numeric_limits<long double>::infinity();
};

void scan_oracle_partition(std::span<const Point> points,
                           long double long_box,
                           long double half_box,
                           long double diameter,
                           std::size_t first_lhs,
                           std::size_t lhs_stride,
                           OraclePartial& partial) {
    for (std::size_t lhs = first_lhs;
         lhs < points.size(); lhs += lhs_stride) {
        for (std::size_t rhs = lhs + 1; rhs < points.size(); ++rhs) {
            long double dx =
                std::fabs(static_cast<long double>(points[lhs].x) -
                          static_cast<long double>(points[rhs].x));
            long double dy =
                std::fabs(static_cast<long double>(points[lhs].y) -
                          static_cast<long double>(points[rhs].y));
            if (dx > half_box) {
                dx = long_box - dx;
            }
            if (dy > half_box) {
                dy = long_box - dy;
            }
            const long double distance = std::hypotl(dx, dy);
            partial.minimum_distance =
                std::min(partial.minimum_distance, distance);
            ++partial.pairs_checked;
            if (distance < diameter) {
                ++partial.overlapping_pairs;
            }
        }
    }
}

#ifdef _OPENMP
class OmpDynamicScope {
  public:
    OmpDynamicScope() : previous_(omp_get_dynamic()) {
        omp_set_dynamic(0);
    }

    ~OmpDynamicScope() {
        omp_set_dynamic(previous_);
    }

    OmpDynamicScope(const OmpDynamicScope&) = delete;
    OmpDynamicScope& operator=(const OmpDynamicScope&) = delete;

  private:
    int previous_;
};
#endif

}  // namespace

OracleResult final_oracle(std::span<const Point> points,
                          double radius,
                          double box,
                          int requested_threads) {
    const auto start = Clock::now();
    if (requested_threads < 0) {
        throw std::invalid_argument(
            "oracle thread count must be nonnegative");
    }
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

    int team_size = 1;
#ifdef _OPENMP
    team_size =
        requested_threads > 0 ? requested_threads : omp_get_max_threads();
    const std::size_t useful_threads =
        std::max<std::size_t>(1U, points.size());
    team_size = std::min(
        team_size,
        static_cast<int>(std::min<std::size_t>(
            useful_threads,
            static_cast<std::size_t>(omp_get_thread_limit()))));
#else
    (void)requested_threads;
#endif
    std::vector<OraclePartial> partials(
        static_cast<std::size_t>(team_size));
    int actual_team_size = 1;

#ifdef _OPENMP
    if (team_size > 1) {
        const OmpDynamicScope dynamic_scope;
#pragma omp parallel num_threads(team_size) shared(actual_team_size)
        {
            const int thread = omp_get_thread_num();
#pragma omp single
            { actual_team_size = omp_get_num_threads(); }
            scan_oracle_partition(
                points, long_box, half_box, diameter,
                static_cast<std::size_t>(thread),
                static_cast<std::size_t>(actual_team_size),
                partials[static_cast<std::size_t>(thread)]);
        }
    } else
#endif
    {
        scan_oracle_partition(
            points, long_box, half_box, diameter, 0, 1, partials[0]);
    }
    result.threads_used = actual_team_size;

    long double minimum =
        std::numeric_limits<long double>::infinity();
    for (const OraclePartial& partial : partials) {
        result.pairs_checked += partial.pairs_checked;
        result.overlapping_pairs += partial.overlapping_pairs;
        minimum = std::min(minimum, partial.minimum_distance);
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

#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <numbers>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>

namespace dense_random {

inline constexpr double kPi = std::numbers::pi_v<double>;

struct Point {
    double x = 0.0;
    double y = 0.0;
};

inline double wrap_coordinate(double value, double box) {
    // Relocation displacements are normally smaller than one box, so resolve
    // that overwhelmingly common case without a division and floor. Retain
    // the exact source-shaped formula for wider diagnostic/custom moves.
    if (value == 0.0) {
        return 0.0;  // Preserve the legacy normalization of negative zero.
    }
    const double original = value;
    if (value < 0.0) {
        value += box;
        if (value >= 0.0 && value < box) {
            return value;
        }
    } else if (value >= box) {
        value -= box;
        if (value >= 0.0 && value < box) {
            return value;
        }
    } else {
        return value;
    }

    value = original - box * std::floor(original / box);
    if (value >= box) {
        value = 0.0;
    }
    return value;
}

inline Point wrap_point(Point point, double box) {
    point.x = wrap_coordinate(point.x, box);
    point.y = wrap_coordinate(point.y, box);
    return point;
}

inline double minimum_image(double delta, double box) {
    const double half_box = 0.5 * box;
    if (delta > half_box) {
        delta -= box;
    } else if (delta < -half_box) {
        delta += box;
    }
    return delta;
}

inline double squared_distance(const Point& lhs, const Point& rhs, double box) {
    const double dx = minimum_image(lhs.x - rhs.x, box);
    const double dy = minimum_image(lhs.y - rhs.y, box);
    return dx * dx + dy * dy;
}

class ReproducibleRng {
  public:
    explicit ReproducibleRng(std::uint64_t seed) : engine_(seed) {}

    std::uint64_t raw() {
        ++draw_count_;
        return engine_();
    }

    double unit() {
        // The conversion is explicit so results do not depend on a standard-library
        // uniform_real_distribution implementation.
        return static_cast<double>(raw() >> 11U) * 0x1.0p-53;
    }

    double symmetric(double extent) {
        return (2.0 * unit() - 1.0) * extent;
    }

    std::size_t index(std::size_t bound) {
        if (bound == 0) {
            throw std::invalid_argument("random index bound must be positive");
        }
        const std::uint64_t range = static_cast<std::uint64_t>(bound);
        const std::uint64_t threshold = (0ULL - range) % range;
        std::uint64_t value = 0;
        do {
            value = raw();
        } while (value < threshold);
        return static_cast<std::size_t>(value % range);
    }

    std::uint64_t draw_count() const {
        return draw_count_;
    }

  private:
    std::mt19937_64 engine_;
    std::uint64_t draw_count_ = 0;
};

enum class Engine {
    scan_legacy,
    scan_fast,
    scan_omp,
    event,
};

enum class Initializer {
    lattice_mc,
    rsa,
};

std::string_view engine_name(Engine engine);
std::string_view initializer_name(Initializer initializer);
Engine parse_engine(std::string_view value);
Initializer parse_initializer(std::string_view value);

struct Parameters {
    std::size_t particle_count = 64U * 64U;
    std::uint64_t seed = 42ULL;
    double initial_packing_fraction = 0.500;
    double final_packing_fraction = 0.600;
    double final_radius = 0.5;
    double compression_a = 5000.0;
    double epsilon_floor = 0.000005;
    std::size_t mc_sweeps = 8;
    double mc_step_scale = 1.0;
    std::size_t rsa_attempts_per_particle = 100000;
    std::size_t max_trials_per_move = 1000000;
    std::size_t max_compression_steps = 1000000;
    int threads = 0;
    std::string engine = "event";
    Initializer initializer = Initializer::lattice_mc;
    std::string output_path;
    bool json = false;
    bool skip_oracle = false;
};

void validate_parameters(const Parameters& parameters);
double box_length(const Parameters& parameters);
double initial_radius(const Parameters& parameters, double box);

inline double compression_increment(double radius,
                                    const Parameters& parameters) {
    return 1.0 / (parameters.compression_a * radius) -
           1.0 / (parameters.compression_a * parameters.final_radius) +
           parameters.epsilon_floor;
}

inline double next_compression_radius(double radius,
                                      const Parameters& parameters) {
    const double increment = compression_increment(radius, parameters);
    if (!(increment > 0.0) || !std::isfinite(increment)) [[unlikely]] {
        throw std::runtime_error(
            "non-positive or non-finite compression increment");
    }
    const double next_radius =
        std::min(parameters.final_radius, radius + increment);
    if (!(next_radius > radius)) [[unlikely]] {
        throw std::runtime_error(
            "compression increment does not advance the floating-point radius");
    }
    return next_radius;
}

inline bool strict_overlap_from_squared(double distance_squared,
                                        double diameter,
                                        std::uint64_t* sqrt_calls = nullptr) {
    // The squared comparison is only a rejection guard. Near contact, rounding
    // makes d2 < diameter*diameter differ from sqrt(d2) < diameter, including
    // at apparently exact tangency. Fall back for equality as well: subnormal
    // products can round down such that sqrt(d2) is still strictly smaller.
    const double diameter_squared = diameter * diameter;
    if (distance_squared > diameter_squared) {
        return false;
    }
    if (sqrt_calls != nullptr) {
        ++*sqrt_calls;
    }
    return std::sqrt(distance_squared) < diameter;
}

}  // namespace dense_random

#include "dense_random/foundation.hpp"

#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {

using dense_random::Engine;
using dense_random::Initializer;
using dense_random::Parameters;
using dense_random::Point;
using dense_random::ReproducibleRng;

void require(bool condition, const std::string& message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

template <typename Exception, typename Operation>
void require_throws(Operation&& operation, const std::string& message) {
    try {
        std::forward<Operation>(operation)();
    } catch (const Exception&) {
        return;
    }
    throw std::runtime_error(message);
}

void test_rng_known_answers() {
    constexpr std::array<std::uint64_t, 6> expected_raw{
        0xc151df7d6ee5e2d6ULL,
        0xa3978fb9b92502a8ULL,
        0xc08c967f0e5e7b0aULL,
        0x22e2c43f8a1ad34eULL,
        0xe73ca28e4d361955ULL,
        0x1814dc629c7f4f7cULL,
    };
    ReproducibleRng raw_rng(42);
    for (const std::uint64_t expected : expected_raw) {
        require(raw_rng.raw() == expected, "mt19937_64 known-answer stream differs");
    }
    require(raw_rng.draw_count() == expected_raw.size(),
            "raw RNG draw count differs");

    constexpr std::array<std::uint64_t, 4> expected_unit_bits{
        0x3fe82a3befaddcbcULL,
        0x3fe472f1f73724a0ULL,
        0x3fe81192cfe1cbcfULL,
        0x3fc171621fc50d68ULL,
    };
    ReproducibleRng unit_rng(42);
    for (const std::uint64_t expected : expected_unit_bits) {
        require(std::bit_cast<std::uint64_t>(unit_rng.unit()) == expected,
                "unit-interval RNG conversion differs");
    }

    constexpr std::array<std::size_t, 6> expected_indices{6, 3, 5, 4, 6, 6};
    ReproducibleRng index_rng(42);
    for (const std::size_t expected : expected_indices) {
        require(index_rng.index(7) == expected, "bounded RNG known answer differs");
    }
    require(index_rng.draw_count() == expected_indices.size(),
            "bounded RNG draw count differs");
    require_throws<std::invalid_argument>(
        [&] { (void)index_rng.index(0); }, "zero RNG index bound was accepted");

    for (const std::uint64_t seed :
         std::array<std::uint64_t, 3>{
             0, 42, std::numeric_limits<std::uint64_t>::max()}) {
        for (const double extent :
             std::array<double, 5>{
                 0.0,
                 std::numeric_limits<double>::denorm_min(),
                 0.5,
                 -0.25,
                 1.0e100}) {
            ReproducibleRng scalar(seed);
            ReproducibleRng paired(seed);
            const double x = scalar.symmetric(extent);
            const double y = scalar.symmetric(extent);
            const Point pair = paired.symmetric_pair(extent);
            require(
                std::bit_cast<std::uint64_t>(pair.x) ==
                        std::bit_cast<std::uint64_t>(x) &&
                    std::bit_cast<std::uint64_t>(pair.y) ==
                        std::bit_cast<std::uint64_t>(y) &&
                    scalar.draw_count() == 2 &&
                    paired.draw_count() == 2 &&
                    scalar.raw() == paired.raw() &&
                    scalar.draw_count() == paired.draw_count(),
                "paired symmetric RNG draw changed values or continuation");
        }
    }

    ReproducibleRng original(123);
    (void)original.raw();
    ReproducibleRng copy = original;
    require(original.raw() == copy.raw() &&
                original.draw_count() == copy.draw_count(),
            "copied RNG did not preserve engine and draw-count state");
}

void test_periodic_geometry() {
    const auto reference_wrap = [](double value, double box) {
        value -= box * std::floor(value / box);
        if (value >= box) {
            value = 0.0;
        }
        return value;
    };
    constexpr double box = 7.25;
    std::vector<double> values{
        0.0,
        -0.0,
        std::nextafter(0.0, -std::numeric_limits<double>::infinity()),
        std::nextafter(0.0, std::numeric_limits<double>::infinity()),
        box,
        -box,
        std::nextafter(box, 0.0),
        std::nextafter(box, std::numeric_limits<double>::infinity()),
        std::nextafter(-box, -std::numeric_limits<double>::infinity()),
        std::nextafter(-box, 0.0),
        1234.56789,
        -1234.56789,
    };
    for (int multiple = -12; multiple <= 12; ++multiple) {
        values.push_back(static_cast<double>(multiple) * box);
    }
    for (const double value : values) {
        require(std::bit_cast<std::uint64_t>(
                    dense_random::wrap_coordinate(value, box)) ==
                    std::bit_cast<std::uint64_t>(reference_wrap(value, box)),
                "periodic wrap differs from the floor reference");
    }

    require(dense_random::minimum_image(5.0, 10.0) == 5.0 &&
                dense_random::minimum_image(-5.0, 10.0) == -5.0,
            "minimum-image half-box tie changed");
    require(dense_random::minimum_image(
                std::nextafter(5.0, std::numeric_limits<double>::infinity()),
                10.0) < 0.0 &&
                dense_random::minimum_image(
                    std::nextafter(-5.0,
                                   -std::numeric_limits<double>::infinity()),
                    10.0) > 0.0,
            "minimum-image adjacent half-box branch changed");

    const Point lhs{0.1, 0.1};
    const Point rhs{9.9, 9.9};
    const double expected_component = 0.1 - 9.9 + 10.0;
    require(dense_random::squared_distance(lhs, rhs, 10.0) ==
                2.0 * expected_component * expected_component,
            "periodic squared distance differs");
}

void test_contact_guard() {
    const double radius = 0x1.d391075c3a5f8p-2;
    const double dx = 0x1.d37ac47146d6cp-1;
    const double dy = 0x1.208d140f826dap-6;
    const double distance_squared = dx * dx + dy * dy;
    const double diameter = radius + radius;
    require(distance_squared < diameter * diameter &&
                std::sqrt(distance_squared) == diameter,
            "contact regression no longer exercises guard fallback");
    std::uint64_t sqrt_calls = 0;
    require(!dense_random::strict_overlap_from_squared(
                distance_squared, diameter, &sqrt_calls) &&
                sqrt_calls == 1,
            "guarded contact predicate differs from strict source predicate");
    require(!dense_random::strict_overlap_from_squared(
                std::nextafter(diameter * diameter,
                               std::numeric_limits<double>::infinity()),
                diameter),
            "squared rejection guard accepted a separated pair");

    std::uint64_t cutoff_sqrt_calls = 0;
    const dense_random::StrictOverlapCutoff cutoff =
        dense_random::make_strict_overlap_cutoff(
            diameter, &cutoff_sqrt_calls);
    require(cutoff_sqrt_calls == 1 &&
                cutoff.first_nonoverlap_squared == distance_squared,
            "known contact transition produced the wrong cached cutoff");
    require(!dense_random::strict_overlap_from_squared(
                distance_squared, cutoff) &&
                dense_random::strict_overlap_from_squared(
                    std::nextafter(distance_squared, 0.0), cutoff) &&
                cutoff_sqrt_calls == 1,
            "cached cutoff changed the strict contact boundary");

    const double tiny_diameter = 0x1.8p-538;
    const double unsafe_squared =
        std::nextafter(tiny_diameter, 0.0) *
        std::nextafter(tiny_diameter, 0.0);
    const auto tiny_cutoff =
        dense_random::make_strict_overlap_cutoff(tiny_diameter);
    require(!dense_random::strict_overlap_from_squared(
                unsafe_squared, tiny_cutoff) &&
                !(std::sqrt(unsafe_squared) < tiny_diameter),
            "cached cutoff mishandled a subnormal square");

    const double overflow_diameter = 0x1p+512;
    const auto overflow_cutoff =
        dense_random::make_strict_overlap_cutoff(overflow_diameter);
    require(dense_random::strict_overlap_from_squared(
                std::numeric_limits<double>::max(), overflow_cutoff) &&
                !dense_random::strict_overlap_from_squared(
                    std::numeric_limits<double>::infinity(),
                    overflow_cutoff),
            "cached cutoff mishandled squared overflow");

    const auto zero_cutoff =
        dense_random::make_strict_overlap_cutoff(0.0);
    const auto negative_cutoff =
        dense_random::make_strict_overlap_cutoff(-1.0);
    const auto nan_cutoff = dense_random::make_strict_overlap_cutoff(
        std::numeric_limits<double>::quiet_NaN());
    require(!dense_random::strict_overlap_from_squared(0.0, zero_cutoff) &&
                !dense_random::strict_overlap_from_squared(
                    0.0, negative_cutoff) &&
                !dense_random::strict_overlap_from_squared(0.0, nan_cutoff) &&
                !dense_random::strict_overlap_from_squared(-1.0, cutoff) &&
                !dense_random::strict_overlap_from_squared(
                    std::numeric_limits<double>::quiet_NaN(), cutoff),
            "cached cutoff changed defensive nonphysical-input semantics");
}

void test_cached_contact_cutoff_fuzz() {
    std::uint64_t state = 0x9e3779b97f4a7c15ULL;
    const auto next_bits = [&state]() {
        state ^= state >> 12U;
        state ^= state << 25U;
        state ^= state >> 27U;
        return state * 0x2545f4914f6cdd1dULL;
    };

    for (std::size_t sample = 0; sample < 100000; ++sample) {
        const double diameter = std::bit_cast<double>(
            next_bits() & 0x7fffffffffffffffULL);
        const auto cutoff =
            dense_random::make_strict_overlap_cutoff(diameter);
        const double rounded_square = diameter * diameter;
        const double previous_square =
            std::nextafter(rounded_square, 0.0);
        const std::array<double, 8> distances{
            0.0,
            std::numeric_limits<double>::denorm_min(),
            std::nextafter(previous_square, 0.0),
            previous_square,
            rounded_square,
            std::nextafter(
                rounded_square,
                std::numeric_limits<double>::infinity()),
            std::numeric_limits<double>::max(),
            std::bit_cast<double>(
                next_bits() & 0x7fffffffffffffffULL),
        };
        for (const double distance_squared : distances) {
            const bool source =
                std::sqrt(distance_squared) < diameter;
            const bool cached =
                dense_random::strict_overlap_from_squared(
                    distance_squared, cutoff);
            require(source == cached,
                    "cached cutoff differs from sqrt source predicate");
        }
    }
}

void test_parameter_contract() {
    Parameters parameters;
    require(parameters.particle_count == 4096 && parameters.seed == 42 &&
                parameters.engine == "event" &&
                parameters.threads == 0 && parameters.oracle_threads == 0 &&
                parameters.initializer == Initializer::lattice_mc,
            "default parameter contract differs");
    dense_random::validate_parameters(parameters);
    const double box = dense_random::box_length(parameters);
    const double radius = dense_random::initial_radius(parameters, box);
    require(std::bit_cast<std::uint64_t>(box) == 0x40524e4a86554ee4ULL &&
                std::bit_cast<std::uint64_t>(radius) ==
                    0x3fdd363d1848dcbfULL,
            "default derived geometry known answer differs");

    Parameters equal_fraction;
    equal_fraction.particle_count = 1;
    equal_fraction.initial_packing_fraction = 0.01;
    equal_fraction.final_packing_fraction = 0.01;
    equal_fraction.final_radius = 3.7;
    const double equal_box = dense_random::box_length(equal_fraction);
    require(std::bit_cast<std::uint64_t>(
                dense_random::initial_radius(equal_fraction, equal_box)) ==
                std::bit_cast<std::uint64_t>(equal_fraction.final_radius),
            "equal packing fractions did not preserve the exact target radius");

    require(dense_random::parse_engine("scan-legacy") == Engine::scan_legacy &&
                dense_random::parse_engine("scan-fast") == Engine::scan_fast &&
                dense_random::parse_engine("scan-omp") == Engine::scan_omp &&
                dense_random::parse_engine("event-fast") == Engine::event,
            "engine parser or compatibility alias differs");
    require(dense_random::engine_name(Engine::event) == "event" &&
                dense_random::parse_initializer("rsa") == Initializer::rsa &&
                dense_random::initializer_name(Initializer::lattice_mc) ==
                    "lattice-mc",
            "engine/initializer naming differs");
    require_throws<std::invalid_argument>(
        [] { (void)dense_random::parse_engine("invalid"); },
        "unknown engine was accepted");

    parameters.particle_count = 0;
    require_throws<std::invalid_argument>(
        [&] { dense_random::validate_parameters(parameters); },
        "zero particle count was accepted");
    parameters = Parameters{};
    parameters.initial_packing_fraction = 0.7;
    parameters.final_packing_fraction = 0.6;
    require_throws<std::invalid_argument>(
        [&] { dense_random::validate_parameters(parameters); },
        "decreasing packing-fraction range was accepted");
    parameters = Parameters{};
    parameters.final_radius = std::numeric_limits<double>::infinity();
    require_throws<std::invalid_argument>(
        [&] { (void)dense_random::box_length(parameters); },
        "non-finite derived box was accepted");
    parameters = Parameters{};
    parameters.oracle_threads = -1;
    require_throws<std::invalid_argument>(
        [&] { dense_random::validate_parameters(parameters); },
        "negative oracle thread count was accepted");
}

void test_compression_schedule_progress() {
    Parameters parameters;
    parameters.final_radius = 0.5;
    parameters.compression_a = 250.0;
    parameters.epsilon_floor = 0.001;

    const double radius = 0.44095855184409843;
    const double increment =
        dense_random::compression_increment(radius, parameters);
    const double next =
        dense_random::next_compression_radius(radius, parameters);
    require(std::bit_cast<std::uint64_t>(increment) ==
                0x3f60f782c4935bdaULL &&
                std::bit_cast<std::uint64_t>(next) ==
                    0x3fdc5a993d4d1d45ULL,
            "compression schedule known answer differs");

    require(dense_random::next_compression_radius(
                std::nextafter(parameters.final_radius, 0.0), parameters) ==
                parameters.final_radius,
            "compression schedule did not clamp to the exact target radius");

    parameters.final_radius = 1.0e150;
    parameters.compression_a = 5000.0;
    parameters.epsilon_floor = 1.0e-300;
    require_throws<std::runtime_error>(
        [&] {
            (void)dense_random::next_compression_radius(
                9.0e149, parameters);
        },
        "non-advancing floating-point radius was accepted");

    parameters.final_radius = 1.0;
    parameters.compression_a = std::numeric_limits<double>::infinity();
    parameters.epsilon_floor = std::numeric_limits<double>::infinity();
    require_throws<std::runtime_error>(
        [&] { (void)dense_random::next_compression_radius(0.5, parameters); },
        "non-finite compression increment was accepted");
}

}  // namespace

int main() {
    try {
        test_rng_known_answers();
        test_periodic_geometry();
        test_contact_guard();
        test_cached_contact_cutoff_fuzz();
        test_parameter_contract();
        test_compression_schedule_progress();
        std::cout << "FOUNDATION_TEST PASS\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "FOUNDATION_TEST FAIL: " << error.what() << '\n';
        return 1;
    }
}

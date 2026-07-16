#include "dense_random/initialization.hpp"
#include "dense_random/validation.hpp"

#include <bit>
#include <cstdint>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>

namespace {

using dense_random::InitialConfiguration;
using dense_random::Initializer;
using dense_random::Parameters;
using dense_random::checksum;
using dense_random::final_oracle;
using dense_random::initialize;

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

Parameters micro_parameters() {
    Parameters parameters;
    parameters.particle_count = 16;
    parameters.seed = 42;
    parameters.initial_packing_fraction = 0.35;
    parameters.final_packing_fraction = 0.45;
    parameters.compression_a = 250.0;
    parameters.epsilon_floor = 0.001;
    parameters.mc_sweeps = 2;
    parameters.threads = 2;
    return parameters;
}

bool points_bitwise_equal(const InitialConfiguration& lhs,
                          const InitialConfiguration& rhs) {
    if (lhs.points.size() != rhs.points.size() ||
        std::bit_cast<std::uint64_t>(lhs.box) !=
            std::bit_cast<std::uint64_t>(rhs.box) ||
        std::bit_cast<std::uint64_t>(lhs.radius) !=
            std::bit_cast<std::uint64_t>(rhs.radius)) {
        return false;
    }
    for (std::size_t particle = 0; particle < lhs.points.size(); ++particle) {
        if (std::bit_cast<std::uint64_t>(lhs.points[particle].x) !=
                std::bit_cast<std::uint64_t>(rhs.points[particle].x) ||
            std::bit_cast<std::uint64_t>(lhs.points[particle].y) !=
                std::bit_cast<std::uint64_t>(rhs.points[particle].y)) {
            return false;
        }
    }
    return true;
}

void test_lattice_mc_known_answer() {
    const Parameters parameters = micro_parameters();
    InitialConfiguration initial = initialize(parameters);
    require(checksum(initial.points, initial.radius, initial.box) ==
                0x6c8346edeecc3983ULL,
            "lattice-MC initial checksum differs");
    require(initial.stats.trials == 32 && initial.stats.accepted == 29 &&
                initial.stats.distance_checks == 156 &&
                initial.stats.rng_draws == 94 && initial.stats.seconds >= 0.0,
            "lattice-MC initialization statistics differ");
    require(initial.rng_after_initialization.raw() == 0x654028ee86f47566ULL,
            "lattice-MC RNG continuation differs");
    require(final_oracle(initial.points, initial.radius, initial.box)
                    .overlapping_pairs == 0,
            "lattice-MC initializer produced an overlap");

    const InitialConfiguration repeated = initialize(parameters);
    require(points_bitwise_equal(initial, repeated),
            "repeated lattice-MC coordinates differ");
    require(repeated.stats.trials == 32 && repeated.stats.accepted == 29 &&
                repeated.stats.distance_checks == 156 &&
                repeated.stats.rng_draws == 94,
            "repeated lattice-MC statistics differ");
}

void test_zero_sweep_lattice_is_seed_independent() {
    Parameters first_parameters = micro_parameters();
    first_parameters.mc_sweeps = 0;
    first_parameters.seed = 1;
    Parameters second_parameters = first_parameters;
    second_parameters.seed = 999;
    const InitialConfiguration first = initialize(first_parameters);
    const InitialConfiguration second = initialize(second_parameters);
    require(points_bitwise_equal(first, second),
            "zero-sweep lattice unexpectedly depends on the seed");
    require(first.stats.trials == 0 && first.stats.accepted == 0 &&
                first.stats.distance_checks == 0 && first.stats.rng_draws == 0,
            "zero-sweep lattice consumed work or random numbers");
    require(final_oracle(first.points, first.radius, first.box).overlapping_pairs == 0,
            "zero-sweep lattice contains an overlap");
}

void test_rsa_known_answer() {
    Parameters parameters = micro_parameters();
    parameters.seed = 17;
    parameters.initial_packing_fraction = 0.10;
    parameters.final_packing_fraction = 0.10;
    parameters.initializer = Initializer::rsa;
    parameters.rsa_attempts_per_particle = 10000;
    parameters.mc_sweeps = 0;
    InitialConfiguration initial = initialize(parameters);
    require(checksum(initial.points, initial.radius, initial.box) ==
                0xa45ab89b3c0c0b98ULL,
            "RSA initial checksum differs");
    require(initial.stats.trials == 26 && initial.stats.accepted == 16 &&
                initial.stats.distance_checks == 16 &&
                initial.stats.rng_draws == 52,
            "RSA initialization statistics differ");
    require(initial.rng_after_initialization.raw() == 0x913e51bf0056660aULL,
            "RSA RNG continuation differs");
    require(final_oracle(initial.points, initial.radius, initial.box)
                    .overlapping_pairs == 0,
            "RSA initializer produced an overlap");
}

void test_failure_paths() {
    Parameters rsa = micro_parameters();
    rsa.initializer = Initializer::rsa;
    rsa.initial_packing_fraction = 0.50;
    rsa.final_packing_fraction = 0.50;
    rsa.rsa_attempts_per_particle = 1;
    require_throws<std::runtime_error>(
        [&] { (void)initialize(rsa); },
        "single-attempt dense RSA unexpectedly completed");

    Parameters non_finite_move = micro_parameters();
    non_finite_move.mc_step_scale = std::numeric_limits<double>::infinity();
    require_throws<std::invalid_argument>(
        [&] { (void)initialize(non_finite_move); },
        "non-finite Monte Carlo move extent was accepted");

    Parameters self_image;
    self_image.particle_count = 1;
    self_image.initial_packing_fraction = 1.0;
    self_image.final_packing_fraction = 1.0;
    self_image.initializer = Initializer::rsa;
    self_image.mc_sweeps = 0;
    require_throws<std::invalid_argument>(
        [&] { (void)initialize(self_image); },
        "disk overlapping its own periodic image was accepted");
}

}  // namespace

int main() {
    try {
        test_lattice_mc_known_answer();
        test_zero_sweep_lattice_is_seed_independent();
        test_rsa_known_answer();
        test_failure_paths();
        std::cout << "INITIALIZATION_TEST PASS\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "INITIALIZATION_TEST FAIL: " << error.what() << '\n';
        return 1;
    }
}

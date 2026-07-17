#include "dense_random/validation.hpp"

#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace {

using dense_random::OracleResult;
using dense_random::Point;
using dense_random::checksum;
using dense_random::final_oracle;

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

void test_oracle_geometry() {
    const std::vector<Point> empty;
    const OracleResult empty_result = final_oracle(empty, 0.5, 10.0);
    require(empty_result.performed && empty_result.pairs_checked == 0 &&
                empty_result.overlapping_pairs == 0 &&
                std::isinf(empty_result.minimum_distance) &&
                empty_result.seconds >= 0.0,
            "empty oracle result differs");

    const std::vector<Point> separated{{1.0, 1.0}, {4.0, 5.0}};
    const OracleResult separated_result = final_oracle(separated, 0.5, 10.0);
    require(separated_result.pairs_checked == 1 &&
                separated_result.overlapping_pairs == 0 &&
                separated_result.minimum_distance == 5.0,
            "separated-pair oracle result differs");

    const std::vector<Point> overlap{{1.0, 1.0}, {1.5, 1.0}, {8.0, 8.0}};
    const OracleResult overlap_result = final_oracle(overlap, 0.5, 10.0);
    require(overlap_result.pairs_checked == 3 &&
                overlap_result.overlapping_pairs == 1 &&
                overlap_result.minimum_distance == 0.5,
            "overlapping-pair oracle result differs");

    const std::vector<Point> periodic{{0.1, 5.0}, {9.2, 5.0}};
    const OracleResult periodic_result = final_oracle(periodic, 0.5, 10.0);
    require(periodic_result.overlapping_pairs == 1 &&
                std::fabs(periodic_result.minimum_distance - 0.9) < 1.0e-14,
            "periodic minimum-image oracle result differs");
}

void test_strict_oracle_boundary() {
    constexpr double radius = 0.5;
    const std::vector<Point> tangent{{1.0, 1.0}, {2.0, 1.0}};
    require(final_oracle(tangent, radius, 10.0).overlapping_pairs == 0,
            "oracle classified exact tangency as overlap");

    const std::vector<Point> inside{
        {1.0, 1.0},
        {std::nextafter(2.0, -std::numeric_limits<double>::infinity()), 1.0},
    };
    require(final_oracle(inside, radius, 10.0).overlapping_pairs == 1,
            "oracle missed the inside nextafter");

    const std::vector<Point> outside{
        {1.0, 1.0},
        {std::nextafter(2.0, std::numeric_limits<double>::infinity()), 1.0},
    };
    require(final_oracle(outside, radius, 10.0).overlapping_pairs == 0,
            "oracle accepted the outside nextafter");

    const double contact_radius = 0x1.d391075c3a5f8p-2;
    const double contact_dx = 0x1.d37ac47146d6cp-1;
    const double contact_dy = 0x1.208d140f826dap-6;
    const std::vector<Point> rounded_source_contact{
        {0.0, 0.0}, {contact_dx, contact_dy}};
    require(final_oracle(rounded_source_contact, contact_radius, 10.0)
                .overlapping_pairs == 1,
            "high-precision oracle no longer exposes the rounded source contact");
}

void test_parallel_oracle_equivalence() {
    constexpr double box = 17.0;
    constexpr double radius = 0.2;
    std::uint64_t state = 0x243f6a8885a308d3ULL;
    const auto unit = [&state] {
        state = state * 6364136223846793005ULL + 1442695040888963407ULL;
        return static_cast<double>(state >> 11U) * 0x1.0p-53;
    };
    std::vector<Point> points;
    points.reserve(257);
    for (std::size_t index = 0; index < 257; ++index) {
        points.push_back({unit() * box, unit() * box});
    }

    const OracleResult serial =
        final_oracle(points, radius, box, 1);
    require(serial.threads_used == 1,
            "serial oracle did not report one worker");
    for (const int threads : std::vector<int>{2, 3, 4, 0, 3}) {
        const OracleResult parallel =
            final_oracle(points, radius, box, threads);
        require(parallel.threads_used >= 1 &&
                    (threads == 0 ||
                     parallel.threads_used <= threads) &&
                    parallel.performed == serial.performed &&
                    parallel.pairs_checked == serial.pairs_checked &&
                    parallel.overlapping_pairs ==
                        serial.overlapping_pairs &&
                    parallel.minimum_distance == serial.minimum_distance,
                "parallel oracle differs from serial long-double scan");
    }

#ifdef _OPENMP
    const int dynamic_before = omp_get_dynamic();
    omp_set_dynamic(1);
    (void)final_oracle(points, radius, box, 3);
    require(omp_get_dynamic() == 1,
            "parallel oracle leaked its dynamic-team setting");
    omp_set_dynamic(dynamic_before);
#endif
}

void test_checksum_contract() {
    const std::vector<Point> points{{0.0, 0.0}, {1.0, 2.0}};
    require(checksum(points, 0.5, 10.0) == 0xb29801d96884d15bULL,
            "known-answer state checksum differs");

    const std::vector<Point> reversed{{1.0, 2.0}, {0.0, 0.0}};
    require(checksum(reversed, 0.5, 10.0) != checksum(points, 0.5, 10.0),
            "checksum lost particle ordering");

    const std::vector<Point> negative_zero{{-0.0, 0.0}, {1.0, 2.0}};
    require(checksum(negative_zero, 0.5, 10.0) != checksum(points, 0.5, 10.0),
            "checksum lost floating-point sign bits");
    require(checksum(points, 0.5, 10.0) !=
                checksum(points, std::nextafter(0.5, 1.0), 10.0),
            "checksum lost radius bits");
}

void test_invalid_oracle_inputs() {
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const double infinity = std::numeric_limits<double>::infinity();
    const std::vector<Point> empty;
    require_throws<std::invalid_argument>(
        [&] { (void)final_oracle(empty, 0.0, 10.0); },
        "zero oracle radius was accepted");
    require_throws<std::invalid_argument>(
        [&] { (void)final_oracle(empty, 0.5, 0.0); },
        "zero oracle box was accepted");
    require_throws<std::invalid_argument>(
        [&] { (void)final_oracle(empty, infinity, 10.0); },
        "infinite oracle radius was accepted");
    require_throws<std::invalid_argument>(
        [&] { (void)final_oracle(empty, 5.1, 10.0); },
        "disk wider than the periodic box was accepted");
    require_throws<std::invalid_argument>(
        [nan] {
            const std::vector<Point> points{{nan, 0.0}};
            (void)final_oracle(points, 0.5, 10.0);
        },
        "NaN oracle coordinate was accepted");
    require_throws<std::invalid_argument>(
        [] {
            const std::vector<Point> points{{10.0, 0.0}};
            (void)final_oracle(points, 0.5, 10.0);
        },
        "upper oracle box boundary was accepted");
    require_throws<std::invalid_argument>(
        [&] { (void)final_oracle(empty, 0.5, 10.0, -1); },
        "negative oracle thread count was accepted");
}

}  // namespace

int main() {
    try {
        test_oracle_geometry();
        test_strict_oracle_boundary();
        test_parallel_oracle_equivalence();
        test_checksum_contract();
        test_invalid_oracle_inputs();
        std::cout << "VALIDATION_TEST PASS\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "VALIDATION_TEST FAIL: " << error.what() << '\n';
        return 1;
    }
}

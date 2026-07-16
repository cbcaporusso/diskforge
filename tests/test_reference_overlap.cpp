#include "dense_random/reference_overlap.hpp"

#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

using dense_random::Point;
using dense_random::ReferenceOverlapScan;
using dense_random::scan_overlaps_reference;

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

void require_scan(const ReferenceOverlapScan& scan,
                  std::uint64_t pairs,
                  std::uint64_t overlaps,
                  const std::vector<int>& representatives,
                  const std::string& context) {
    require(scan.pairs_checked == pairs, context + ": pair count differs");
    require(scan.overlapping_pairs == overlaps, context + ": overlap count differs");
    require(scan.representatives == representatives,
            context + ": representative order differs");
}

void test_basic_overlap_graphs() {
    require_scan(scan_overlaps_reference({}, 0.5, 10.0), 0, 0, {},
                 "empty configuration");
    require_scan(scan_overlaps_reference({{{1.0, 1.0}, {4.0, 4.0}}}, 0.5, 10.0),
                 1, 0, {}, "separated pair");
    require_scan(
        scan_overlaps_reference(
            {{{1.0, 1.0}, {1.75, 1.0}, {2.5, 1.0}, {8.0, 8.0}}},
            0.5, 10.0),
        6, 2, {0, 1, 2}, "overlap chain");
    require_scan(scan_overlaps_reference({{{2.0, 2.0}, {2.0, 2.0}}}, 0.5, 10.0),
                 1, 1, {0, 1}, "duplicate points");
}

void test_periodic_edges_and_corners() {
    require_scan(scan_overlaps_reference({{{0.1, 5.0}, {9.2, 5.0}}}, 0.5, 10.0),
                 1, 1, {0, 1}, "periodic edge");
    require_scan(scan_overlaps_reference({{{0.1, 0.1}, {9.5, 9.5}}}, 0.5, 10.0),
                 1, 1, {0, 1}, "periodic corner");
    require_scan(scan_overlaps_reference({{{0.1, 0.1}, {8.9, 8.9}}}, 0.5, 10.0),
                 1, 0, {}, "separated periodic corner");
}

void test_strict_contact_boundaries() {
    constexpr double radius = 0.5;
    require_scan(scan_overlaps_reference({{{1.0, 1.0}, {2.0, 1.0}}}, radius, 10.0),
                 1, 0, {}, "exact tangency");
    require_scan(
        scan_overlaps_reference(
            {{{1.0, 1.0},
              {std::nextafter(2.0, -std::numeric_limits<double>::infinity()), 1.0}}},
            radius, 10.0),
        1, 1, {0, 1}, "inside nextafter");
    require_scan(
        scan_overlaps_reference(
            {{{1.0, 1.0},
              {std::nextafter(2.0, std::numeric_limits<double>::infinity()), 1.0}}},
            radius, 10.0),
        1, 0, {}, "outside nextafter");

    const double contact_radius = 0x1.d391075c3a5f8p-2;
    const double contact_dx = 0x1.d37ac47146d6cp-1;
    const double contact_dy = 0x1.208d140f826dap-6;
    const double contact_d2 = contact_dx * contact_dx + contact_dy * contact_dy;
    const double contact_diameter = contact_radius + contact_radius;
    require(contact_d2 < contact_diameter * contact_diameter &&
                std::sqrt(contact_d2) == contact_diameter,
            "hex regression no longer distinguishes squared and source predicates");
    require_scan(
        scan_overlaps_reference({{{0.0, 0.0}, {contact_dx, contact_dy}}},
                                contact_radius, 10.0),
        1, 0, {}, "hexadecimal contact regression");
}

void test_invalid_inputs() {
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const double infinity = std::numeric_limits<double>::infinity();
    require_throws<std::invalid_argument>(
        [] { (void)scan_overlaps_reference({}, 0.0, 10.0); },
        "zero radius was accepted");
    require_throws<std::invalid_argument>(
        [] { (void)scan_overlaps_reference({}, 0.5, 0.0); },
        "zero box was accepted");
    require_throws<std::invalid_argument>(
        [nan] { (void)scan_overlaps_reference({}, nan, 10.0); },
        "NaN radius was accepted");
    require_throws<std::invalid_argument>(
        [infinity] { (void)scan_overlaps_reference({}, 0.5, infinity); },
        "infinite box was accepted");
    require_throws<std::invalid_argument>(
        [] { (void)scan_overlaps_reference({}, 5.1, 10.0); },
        "disk wider than the periodic box was accepted");
    require_throws<std::invalid_argument>(
        [nan] { (void)scan_overlaps_reference({{{nan, 0.0}}}, 0.5, 10.0); },
        "NaN coordinate was accepted");
    require_throws<std::invalid_argument>(
        [] { (void)scan_overlaps_reference({{{10.0, 0.0}}}, 0.5, 10.0); },
        "upper box boundary was accepted");
}

}  // namespace

int main() {
    try {
        test_basic_overlap_graphs();
        test_periodic_edges_and_corners();
        test_strict_contact_boundaries();
        test_invalid_inputs();
        std::cout << "REFERENCE_OVERLAP_TEST PASS\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "REFERENCE_OVERLAP_TEST FAIL: " << error.what() << '\n';
        return 1;
    }
}

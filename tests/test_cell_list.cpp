#include "dense_random/cell_list.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

using dense_random::PeriodicCellList;
using dense_random::Point;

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

template <typename Exception, typename Operation>
void require_throws_containing(Operation&& operation,
                               const std::string& expected,
                               const std::string& message) {
    try {
        std::forward<Operation>(operation)();
    } catch (const Exception& error) {
        require(std::string(error.what()).find(expected) != std::string::npos, message);
        return;
    }
    throw std::runtime_error(message);
}

std::vector<int> sorted(std::vector<int> values) {
    std::sort(values.begin(), values.end());
    return values;
}

bool includes(const std::vector<int>& values, int value) {
    return std::find(values.begin(), values.end(), value) != values.end();
}

void test_grid_stencils() {
    for (int cells_per_axis = 1; cells_per_axis <= 5; ++cells_per_axis) {
        constexpr double cutoff = 2.0;
        const double box = cutoff * static_cast<double>(cells_per_axis);
        const std::size_t count =
            static_cast<std::size_t>(cells_per_axis * cells_per_axis);
        PeriodicCellList cells(box, cutoff, count);
        require(cells.cells_per_axis() == cells_per_axis,
                "integer-boundary cell count changed");
        require(cells.cell_size() == cutoff, "integer-boundary cell width changed");

        std::vector<Point> points(count);
        for (int y = 0; y < cells_per_axis; ++y) {
            for (int x = 0; x < cells_per_axis; ++x) {
                const int particle = y * cells_per_axis + x;
                points[static_cast<std::size_t>(particle)] = {
                    cutoff * (static_cast<double>(x) + 0.5),
                    cutoff * (static_cast<double>(y) + 0.5),
                };
                cells.add(particle, points[static_cast<std::size_t>(particle)]);
            }
        }
        require(cells.validate(points), "grid cell list failed validation");

        std::vector<std::pair<int, int>> pairs;
        for (std::size_t cell = 0; cell < cells.cell_count(); ++cell) {
            cells.for_each_unordered_neighbor_pair_owned_by_cell(
                static_cast<int>(cell), [&](int first, int second) {
                    pairs.emplace_back(
                        std::min(first, second), std::max(first, second));
                });
        }
        std::sort(pairs.begin(), pairs.end());
        require(std::adjacent_find(pairs.begin(), pairs.end()) == pairs.end(),
                "unordered cell traversal returned a duplicate pair");
        std::vector<std::pair<int, int>> expected_pairs;
        for (int first = 0; first < static_cast<int>(count); ++first) {
            const int first_x = first % cells_per_axis;
            const int first_y = first / cells_per_axis;
            for (int second = first + 1;
                 second < static_cast<int>(count); ++second) {
                const int second_x = second % cells_per_axis;
                const int second_y = second / cells_per_axis;
                const int raw_x = std::abs(second_x - first_x);
                const int raw_y = std::abs(second_y - first_y);
                if (std::min(raw_x, cells_per_axis - raw_x) <= 1 &&
                    std::min(raw_y, cells_per_axis - raw_y) <= 1) {
                    expected_pairs.emplace_back(first, second);
                }
            }
        }
        require(pairs == expected_pairs,
                "unordered cell traversal is incomplete or contains a remote pair");

        for (int y = 0; y < cells_per_axis; ++y) {
            for (int x = 0; x < cells_per_axis; ++x) {
                const int particle = y * cells_per_axis + x;
                std::vector<int> gathered;
                cells.gather_neighbors(particle, gathered);
                require(gathered == cells.neighbors_allocating(particle),
                        "precomputed and dynamic stencil order differ");
                const auto ordered = sorted(gathered);
                require(std::adjacent_find(ordered.begin(), ordered.end()) == ordered.end(),
                        "periodic stencil returned a duplicate particle");

                std::vector<int> expected;
                for (int candidate_y = 0; candidate_y < cells_per_axis; ++candidate_y) {
                    const int raw_y = std::abs(candidate_y - y);
                    const int periodic_y = std::min(raw_y, cells_per_axis - raw_y);
                    for (int candidate_x = 0; candidate_x < cells_per_axis; ++candidate_x) {
                        const int raw_x = std::abs(candidate_x - x);
                        const int periodic_x =
                            std::min(raw_x, cells_per_axis - raw_x);
                        if (periodic_x <= 1 && periodic_y <= 1) {
                            expected.push_back(candidate_y * cells_per_axis + candidate_x);
                        }
                    }
                }
                require(ordered == sorted(expected),
                        "periodic stencil is incomplete or contains a remote cell");
            }
        }
    }
}

void test_rounded_relocation_cell_span() {
    constexpr double box = 1.6;
    constexpr double cutoff = 0.1;
    PeriodicCellList cells(box, cutoff, 0);
    require(cells.cells_per_axis() == 16,
            "rounded-span fixture has the wrong grid");

    const double anchor = std::nextafter(14.0 * cutoff, 0.0);
    const std::array<double, 4> displacements{
        -cutoff,
        0.0,
        0.5 * cutoff,
        (1.0 - 0x1.0p-52) * cutoff,
    };
    std::vector<int> candidate_cells;
    for (const double dx : displacements) {
        for (const double dy : displacements) {
            candidate_cells.push_back(
                cells.cell_for_point({anchor + dx, anchor + dy}));
        }
    }
    std::sort(candidate_cells.begin(), candidate_cells.end());
    candidate_cells.erase(
        std::unique(candidate_cells.begin(), candidate_cells.end()),
        candidate_cells.end());
    require(candidate_cells.size() == 16,
            "fixture no longer exposes the rounded 4x4 candidate-cell span");
}

void test_periodic_edges_and_early_exit() {
    PeriodicCellList cells(8.0, 2.0, 4);
    const std::vector<Point> points{
        {0.1, 0.1},
        {7.9, 0.1},
        {0.1, 7.9},
        {7.9, 7.9},
    };
    for (std::size_t particle = 0; particle < points.size(); ++particle) {
        cells.add(static_cast<int>(particle), points[particle]);
    }
    require(cells.validate(points), "periodic edge/corner list failed validation");

    std::vector<int> neighbors;
    cells.gather_neighbors(0, neighbors);
    for (int particle = 0; particle < 4; ++particle) {
        require(includes(neighbors, particle),
                "periodic edge/corner neighbor was omitted");
    }

    int visits = 0;
    const bool completed = cells.for_each_neighbor_until(0, [&visits](int) {
        ++visits;
        return visits < 2;
    });
    require(!completed && visits == 2, "neighbor early exit was not honored");

    std::vector<int> point_neighbors;
    cells.for_each_point_neighbor_until({7.99, 7.99}, [&](int particle) {
        point_neighbors.push_back(particle);
        return true;
    });
    const int candidate_cell = cells.cell_for_point({7.99, 7.99});
    require(candidate_cell == 15,
            "public point-to-cell classification differs");
    std::vector<int> gathered_point_neighbors;
    cells.gather_cell_neighbors(candidate_cell, gathered_point_neighbors);
    require(gathered_point_neighbors == point_neighbors,
            "cached cell-neighbor order differs from the point query");
    for (int particle = 0; particle < 4; ++particle) {
        require(includes(point_neighbors, particle),
                "candidate-point query omitted a periodic neighbor");
    }
}

void test_swap_delete_order_and_candidate_query() {
    PeriodicCellList cells(4.0, 4.0, 3);
    const std::vector<Point> points{{0.2, 0.2}, {0.3, 0.3}, {0.4, 0.4}};
    for (int particle = 0; particle < 3; ++particle) {
        cells.add(particle, points[static_cast<std::size_t>(particle)]);
    }

    cells.remove(1);
    cells.add(1, points[1]);
    std::vector<int> neighbors;
    cells.gather_neighbors(0, neighbors);
    require(neighbors == std::vector<int>({0, 2, 1}),
            "swap-delete/reinsert neighbor ordering changed");
    require(cells.validate(points), "swap-delete/reinsert broke bookkeeping");

    cells.remove(2);
    std::vector<int> candidate_neighbors;
    cells.for_each_point_neighbor_until(points[2], [&](int particle) {
        candidate_neighbors.push_back(particle);
        return true;
    });
    std::vector<int> cached_candidate_neighbors;
    cells.gather_cell_neighbors(
        cells.cell_for_point(points[2]), cached_candidate_neighbors);
    require(cached_candidate_neighbors == candidate_neighbors,
            "removed-particle cached neighborhood order changed");
    require(!includes(candidate_neighbors, 2) && includes(candidate_neighbors, 0) &&
                includes(candidate_neighbors, 1),
            "removed-particle candidate query returned the wrong occupants");
    cells.add(2, points[2]);
    require(cells.validate(points), "candidate-query recovery broke bookkeeping");
}

void test_move_between_cells_and_high_occupancy() {
    PeriodicCellList cells(8.0, 2.0, 3);
    std::vector<Point> points{{0.2, 0.2}, {0.3, 0.3}, {0.4, 0.4}};
    for (int particle = 0; particle < 3; ++particle) {
        cells.add(particle, points[static_cast<std::size_t>(particle)]);
    }
    cells.remove(1);
    points[1] = {4.2, 4.2};
    cells.add(1, points[1]);
    require(cells.validate(points), "cross-cell move broke bookkeeping");
    std::vector<int> local;
    cells.gather_neighbors(0, local);
    require(!includes(local, 1), "cross-cell move left a stale occupant");

    constexpr int count = 32;
    PeriodicCellList crowded(8.0, 2.0, count);
    std::vector<Point> crowded_points;
    crowded_points.reserve(count);
    for (int particle = 0; particle < count; ++particle) {
        const double offset = 0.001 * static_cast<double>(particle);
        crowded_points.push_back({0.1 + offset, 0.1 + offset});
        crowded.add(particle, crowded_points.back());
    }
    std::vector<int> crowded_neighbors;
    crowded.gather_neighbors(0, crowded_neighbors);
    require(crowded_neighbors.size() == static_cast<std::size_t>(count),
            "high-occupancy cell lost a particle");
    std::size_t crowded_pairs = 0;
    for (std::size_t cell = 0; cell < crowded.cell_count(); ++cell) {
        crowded.for_each_unordered_neighbor_pair_owned_by_cell(
            static_cast<int>(cell), [&](int, int) { ++crowded_pairs; });
    }
    require(crowded_pairs ==
                static_cast<std::size_t>(count * (count - 1) / 2),
            "high-occupancy unordered traversal did not visit each pair once");
    require(crowded.validate(crowded_points),
            "high-occupancy cell failed validation");
}

void test_validation_and_transactional_failures() {
    PeriodicCellList cells(4.0, 1.0, 2);
    const std::vector<Point> points{{0.5, 0.5}, {2.5, 2.5}};
    cells.add(0, points[0]);
    cells.add(1, points[1]);
    require(cells.validate(points), "valid baseline cell list was rejected");

    std::vector<int> invalid_neighbors;
    require_throws<std::out_of_range>(
        [&] { cells.gather_cell_neighbors(-1, invalid_neighbors); },
        "negative cell-neighbor query was accepted");
    require_throws<std::out_of_range>(
        [&] { cells.gather_cell_neighbors(16, invalid_neighbors); },
        "out-of-range cell-neighbor query was accepted");
    require_throws<std::out_of_range>(
        [&] {
            cells.for_each_unordered_neighbor_pair_owned_by_cell(
                -1, [](int, int) {});
        },
        "negative unordered-pair owner cell was accepted");
    require_throws<std::out_of_range>(
        [&] {
            cells.for_each_unordered_neighbor_pair_owned_by_cell(
                static_cast<int>(cells.cell_count()), [](int, int) {});
        },
        "out-of-range unordered-pair owner cell was accepted");

    require_throws<std::logic_error>(
        [&] { cells.add(0, points[0]); }, "duplicate add was accepted");
    require(cells.validate(points), "duplicate add corrupted a valid cell list");
    require_throws<std::out_of_range>(
        [&] { cells.add(2, points[0]); }, "out-of-range add was accepted");
    require_throws<std::out_of_range>(
        [&] { cells.remove(-1); }, "negative remove was accepted");
    require(cells.validate(points), "out-of-range operation corrupted the cell list");

    cells.remove(1);
    require_throws<std::invalid_argument>(
        [&] { cells.add(1, {std::numeric_limits<double>::quiet_NaN(), 2.5}); },
        "non-finite coordinate was accepted");
    require(!cells.contains(1), "failed add partially inserted a particle");
    require_throws<std::invalid_argument>(
        [&] { cells.add(1, {4.0, 2.5}); }, "upper box boundary was accepted");
    require(!cells.contains(1), "out-of-box add partially inserted a particle");
    cells.add(1, points[1]);
    require(cells.validate(points), "valid recovery after failed add was rejected");

    auto wrong_count = points;
    wrong_count.pop_back();
    require(!cells.validate(wrong_count), "wrong point count passed validation");
    auto moved_without_update = points;
    moved_without_update[0] = {3.5, 3.5};
    require(!cells.validate(moved_without_update),
            "external coordinate move passed validation");
    auto non_finite = points;
    non_finite[0].x = std::numeric_limits<double>::infinity();
    require(!cells.validate(non_finite), "non-finite point passed validation");

    cells.remove(0);
    require(!cells.validate(points), "missing particle passed validation");
    require_throws<std::logic_error>(
        [&] { cells.remove(0); }, "second remove of an absent particle was accepted");
    cells.add(0, points[0]);
    require(cells.validate(points), "re-add after absent remove did not recover");
}

void test_constructor_rejections() {
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const double infinity = std::numeric_limits<double>::infinity();
    require_throws<std::invalid_argument>(
        [] { PeriodicCellList cells(0.0, 1.0, 1); },
        "zero box was accepted");
    require_throws<std::invalid_argument>(
        [] { PeriodicCellList cells(4.0, 0.0, 1); },
        "zero cutoff was accepted");
    require_throws<std::invalid_argument>(
        [nan] { PeriodicCellList cells(nan, 1.0, 1); },
        "NaN box was accepted");
    require_throws<std::invalid_argument>(
        [infinity] { PeriodicCellList cells(4.0, infinity, 1); },
        "infinite cutoff was accepted");
    require_throws<std::invalid_argument>(
        [] {
            PeriodicCellList cells(
                2.0 * static_cast<double>(std::numeric_limits<int>::max()), 0.5, 1);
        },
        "overflowing cell count was accepted");

    require_throws<std::logic_error>(
        [] { PeriodicCellList cells(1.0, 2.0, 1); },
        "cell width smaller than the interaction cutoff was accepted");
}

void test_grid_allocation_limits() {
    PeriodicCellList ordinary_noninteger_grid(7.5, 2.0, 0);
    require(ordinary_noninteger_grid.cells_per_axis() == 3,
            "ordinary floor-based cell count changed");
    require(ordinary_noninteger_grid.cell_size() == 2.5,
            "ordinary noninteger-ratio cell width changed");

    constexpr std::size_t metadata_budget_bytes = 128U * 1024U * 1024U;
    constexpr std::size_t metadata_bytes_per_cell =
        sizeof(std::vector<int>) + sizeof(std::array<int, 9>) + sizeof(int);
    constexpr std::size_t maximum_cells =
        metadata_budget_bytes / metadata_bytes_per_cell;

    std::size_t largest_axis_within_budget =
        static_cast<std::size_t>(std::sqrt(static_cast<long double>(maximum_cells)));
    while (largest_axis_within_budget + 1U <=
           maximum_cells / (largest_axis_within_budget + 1U)) {
        ++largest_axis_within_budget;
    }
    while (largest_axis_within_budget >
           maximum_cells / largest_axis_within_budget) {
        --largest_axis_within_budget;
    }
    const std::size_t first_axis_over_budget = largest_axis_within_budget + 1U;

    require(largest_axis_within_budget <=
                maximum_cells / largest_axis_within_budget &&
                first_axis_over_budget > maximum_cells / first_axis_over_budget,
            "test did not identify the fixed-metadata budget boundary");
    require_throws_containing<std::invalid_argument>(
        [first_axis_over_budget] {
            PeriodicCellList cells(static_cast<double>(first_axis_over_budget), 1.0, 0);
        },
        "128 MiB fixed-metadata budget",
        "first grid above the fixed-metadata budget was not rejected clearly");

    require_throws_containing<std::invalid_argument>(
        [] {
            PeriodicCellList cells(
                static_cast<double>(std::numeric_limits<int>::max()), 1.0, 0);
        },
        "signed cell-index range",
        "extreme in-range axis count was not rejected before allocation");
}

}  // namespace

int main() {
    try {
        test_grid_stencils();
        test_rounded_relocation_cell_span();
        test_periodic_edges_and_early_exit();
        test_swap_delete_order_and_candidate_query();
        test_move_between_cells_and_high_occupancy();
        test_validation_and_transactional_failures();
        test_constructor_rejections();
        test_grid_allocation_limits();
        std::cout << "CELL_LIST_TEST PASS\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "CELL_LIST_TEST FAIL: " << error.what() << '\n';
        return 1;
    }
}

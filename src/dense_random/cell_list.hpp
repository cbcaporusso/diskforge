#pragma once

#include "dense_random/foundation.hpp"

#include <array>
#include <cstddef>
#include <stdexcept>
#include <utility>
#include <vector>

namespace dense_random {

class PeriodicCellList {
  public:
    PeriodicCellList(double box, double interaction_cutoff, std::size_t particle_count);

    int cells_per_axis() const;
    std::size_t cell_count() const;
    double cell_size() const;
    bool contains(int particle) const;
    int cell_for_point(const Point& point) const;

    void add(int particle, const Point& point);
    void remove(int particle);
    void gather_neighbors(int particle, std::vector<int>& output) const;
    void gather_cell_neighbors(int cell, std::vector<int>& output) const;
    std::vector<int> neighbors_allocating(int particle) const;

    template <typename Visitor>
    bool for_each_neighbor_until(int particle, Visitor&& visitor) const {
        const std::size_t particle_index = static_cast<std::size_t>(particle);
        if (particle < 0 || particle_index >= particle_cell_.size()) {
            throw std::out_of_range("neighbor query particle index is out of range");
        }
        const int center = particle_cell_[particle_index];
        if (center < 0) {
            throw std::logic_error("neighbor query for particle absent from the cell list");
        }

        return for_each_stencil_neighbor_until(center, std::forward<Visitor>(visitor));
    }

    template <typename Visitor>
    bool for_each_point_neighbor_until(const Point& point, Visitor&& visitor) const {
        return for_each_stencil_neighbor_until(cell_for(point), std::forward<Visitor>(visitor));
    }

    template <typename Visitor>
    bool for_each_neighbor_until_dynamic(int particle, Visitor&& visitor) const {
        const int center = particle_cell_.at(static_cast<std::size_t>(particle));
        if (center < 0) {
            throw std::logic_error("neighbor query for particle absent from the cell list");
        }

        std::array<int, 9> neighbor_cells{};
        const int neighbor_cell_count = fill_unique_neighbor_cells(center, neighbor_cells);
        for (int cell_index = 0; cell_index < neighbor_cell_count; ++cell_index) {
            const auto& occupants =
                members_.at(static_cast<std::size_t>(neighbor_cells[cell_index]));
            for (const int neighbor : occupants) {
                if (!visitor(neighbor)) {
                    return false;
                }
            }
        }
        return true;
    }

    template <typename Visitor>
    void for_each_unordered_neighbor_pair_owned_by_cell(
        int cell, Visitor&& visitor) const {
        if (cell < 0 ||
            static_cast<std::size_t>(cell) >= members_.size()) {
            throw std::out_of_range(
                "unordered-pair owner cell index is out of range");
        }

        const std::size_t cell_index = static_cast<std::size_t>(cell);
        const auto& occupants = members_[cell_index];
        for (std::size_t first = 0; first < occupants.size(); ++first) {
            for (std::size_t second = first + 1;
                 second < occupants.size(); ++second) {
                visitor(occupants[first], occupants[second]);
            }
        }

        const auto& neighbor_cells = neighbor_cells_[cell_index];
        const int neighbor_cell_count = neighbor_cell_counts_[cell_index];
        for (int neighbor_index = 0;
             neighbor_index < neighbor_cell_count; ++neighbor_index) {
            const int neighbor_cell = neighbor_cells[neighbor_index];
            if (neighbor_cell <= cell) {
                continue;
            }
            const auto& neighbors =
                members_[static_cast<std::size_t>(neighbor_cell)];
            for (const int particle : occupants) {
                for (const int neighbor : neighbors) {
                    visitor(particle, neighbor);
                }
            }
        }
    }

    bool validate(const std::vector<Point>& points) const;

  private:
    static int compute_cells_per_axis(double box, double interaction_cutoff);
    static std::size_t compute_cell_count(int cells_per_axis);
    bool point_is_in_box(const Point& point) const;

    template <typename Visitor>
    bool for_each_stencil_neighbor_until(int center, Visitor&& visitor) const {
        const std::size_t center_index = static_cast<std::size_t>(center);
        const auto& neighbor_cells = neighbor_cells_[center_index];
        const int neighbor_cell_count = neighbor_cell_counts_[center_index];
        for (int cell_index = 0; cell_index < neighbor_cell_count; ++cell_index) {
            const auto& occupants =
                members_[static_cast<std::size_t>(neighbor_cells[cell_index])];
            for (const int neighbor : occupants) {
                if (!visitor(neighbor)) {
                    return false;
                }
            }
        }
        return true;
    }

    int cell_for(const Point& point) const;
    int fill_unique_neighbor_cells(int center, std::array<int, 9>& output) const;

    double box_;
    int cells_per_axis_;
    double cell_size_;
    std::vector<std::vector<int>> members_;
    std::vector<std::array<int, 9>> neighbor_cells_;
    std::vector<int> neighbor_cell_counts_;
    std::vector<int> particle_cell_;
    std::vector<std::size_t> particle_slot_;
};

}  // namespace dense_random

#include "dense_random/cell_list.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace dense_random {
namespace {

// The grid owns this fixed metadata even when every cell is empty. Bounding it
// at 128 MiB prevents an accidentally tiny cutoff from turning a dilute system
// into an unbounded allocation, while retaining about two million cells on the
// usual 64-bit libstdc++ ABI.
constexpr std::size_t kFixedCellMetadataBudgetBytes = 128U * 1024U * 1024U;

constexpr std::size_t kFixedMetadataBytesPerCell =
    sizeof(std::vector<int>) + sizeof(std::array<int, 9>) + sizeof(int);

}  // namespace

PeriodicCellList::PeriodicCellList(double box,
                                   double interaction_cutoff,
                                   std::size_t particle_count)
    : box_(box),
      cells_per_axis_(compute_cells_per_axis(box, interaction_cutoff)),
      cell_size_(box / static_cast<double>(cells_per_axis_)),
      members_(compute_cell_count(cells_per_axis_)),
      neighbor_cells_(members_.size()),
      neighbor_cell_counts_(members_.size(), 0),
      particle_cell_(particle_count, -1),
      particle_slot_(particle_count, 0) {
    if (cell_size_ < interaction_cutoff) {
        throw std::logic_error("cell size is smaller than the interaction cutoff");
    }
    for (std::size_t cell = 0; cell < members_.size(); ++cell) {
        neighbor_cell_counts_[cell] =
            fill_unique_neighbor_cells(static_cast<int>(cell), neighbor_cells_[cell]);
    }
}

int PeriodicCellList::cells_per_axis() const {
    return cells_per_axis_;
}

std::size_t PeriodicCellList::cell_count() const {
    return members_.size();
}

double PeriodicCellList::cell_size() const {
    return cell_size_;
}

bool PeriodicCellList::contains(int particle) const {
    return particle_cell_.at(static_cast<std::size_t>(particle)) >= 0;
}

int PeriodicCellList::cell_for_point(const Point& point) const {
    return cell_for(point);
}

void PeriodicCellList::add(int particle, const Point& point) {
    const std::size_t index = static_cast<std::size_t>(particle);
    if (particle_cell_.at(index) >= 0) {
        throw std::logic_error("attempted to add a particle already in the cell list");
    }
    const int cell = cell_for(point);
    auto& occupants = members_.at(static_cast<std::size_t>(cell));
    particle_cell_[index] = cell;
    particle_slot_[index] = occupants.size();
    occupants.push_back(particle);
}

void PeriodicCellList::remove(int particle) {
    const std::size_t index = static_cast<std::size_t>(particle);
    const int cell = particle_cell_.at(index);
    if (cell < 0) {
        throw std::logic_error("attempted to remove a particle absent from the cell list");
    }

    auto& occupants = members_.at(static_cast<std::size_t>(cell));
    const std::size_t slot = particle_slot_.at(index);
    const int last_particle = occupants.back();
    occupants[slot] = last_particle;
    particle_slot_[static_cast<std::size_t>(last_particle)] = slot;
    occupants.pop_back();
    particle_cell_[index] = -1;
}

void PeriodicCellList::gather_neighbors(int particle, std::vector<int>& output) const {
    output.clear();
    for_each_neighbor_until(particle, [&output](int neighbor) {
        output.push_back(neighbor);
        return true;
    });
}

void PeriodicCellList::gather_cell_neighbors(
    int cell, std::vector<int>& output) const {
    if (cell < 0 ||
        static_cast<std::size_t>(cell) >= members_.size()) {
        throw std::out_of_range(
            "cell-neighbor query cell index is out of range");
    }
    output.clear();
    for_each_stencil_neighbor_until(cell, [&output](int neighbor) {
        output.push_back(neighbor);
        return true;
    });
}

std::vector<int> PeriodicCellList::neighbors_allocating(int particle) const {
    std::vector<int> output;
    for_each_neighbor_until_dynamic(particle, [&output](int neighbor) {
        output.push_back(neighbor);
        return true;
    });
    return output;
}

bool PeriodicCellList::validate(const std::vector<Point>& points) const {
    if (points.size() != particle_cell_.size()) {
        return false;
    }
    for (const Point& point : points) {
        if (!point_is_in_box(point)) {
            return false;
        }
    }
    std::vector<unsigned char> seen(points.size(), 0);
    for (std::size_t cell = 0; cell < members_.size(); ++cell) {
        const auto& occupants = members_[cell];
        for (std::size_t slot = 0; slot < occupants.size(); ++slot) {
            const int particle = occupants[slot];
            if (particle < 0 || static_cast<std::size_t>(particle) >= points.size()) {
                return false;
            }
            const std::size_t index = static_cast<std::size_t>(particle);
            if (seen[index] != 0 || particle_cell_[index] != static_cast<int>(cell) ||
                particle_slot_[index] != slot ||
                cell_for(points[index]) != static_cast<int>(cell)) {
                return false;
            }
            seen[index] = 1;
        }
    }
    for (std::size_t index = 0; index < seen.size(); ++index) {
        if (particle_cell_[index] < 0 || seen[index] == 0) {
            return false;
        }
    }
    return true;
}

int PeriodicCellList::compute_cells_per_axis(double box, double interaction_cutoff) {
    if (!(box > 0.0) || !std::isfinite(box) || !(interaction_cutoff > 0.0) ||
        !std::isfinite(interaction_cutoff)) {
        throw std::invalid_argument("box and interaction cutoff must be finite and positive");
    }
    const double cells = std::floor(box / interaction_cutoff);
    if (!std::isfinite(cells) ||
        cells > static_cast<double>(std::numeric_limits<int>::max())) {
        throw std::invalid_argument("cell count exceeds the supported integer range");
    }
    return std::max(1, static_cast<int>(cells));
}

std::size_t PeriodicCellList::compute_cell_count(int cells_per_axis) {
    if (cells_per_axis <= 0) {
        throw std::invalid_argument("cell-grid axis count must be positive");
    }
    const std::size_t axis = static_cast<std::size_t>(cells_per_axis);
    if (axis > std::numeric_limits<std::size_t>::max() / axis) {
        throw std::invalid_argument("cell-grid square overflows the supported size range");
    }

    const std::size_t cell_count = axis * axis;
    if (cell_count > static_cast<std::size_t>(std::numeric_limits<int>::max())) {
        throw std::invalid_argument(
            "cell grid exceeds the supported signed cell-index range");
    }
    if (cell_count > kFixedCellMetadataBudgetBytes / kFixedMetadataBytesPerCell) {
        throw std::invalid_argument(
            "cell grid exceeds the 128 MiB fixed-metadata budget");
    }
    return cell_count;
}

bool PeriodicCellList::point_is_in_box(const Point& point) const {
    return std::isfinite(point.x) && std::isfinite(point.y) && point.x >= 0.0 &&
           point.x < box_ && point.y >= 0.0 && point.y < box_;
}

int PeriodicCellList::cell_for(const Point& point) const {
    if (!point_is_in_box(point)) {
        throw std::invalid_argument(
            "cell-list coordinate must be finite and inside [0, box)");
    }
    int x = static_cast<int>(point.x / cell_size_);
    int y = static_cast<int>(point.y / cell_size_);
    x = std::clamp(x, 0, cells_per_axis_ - 1);
    y = std::clamp(y, 0, cells_per_axis_ - 1);
    return y * cells_per_axis_ + x;
}

int PeriodicCellList::fill_unique_neighbor_cells(int center,
                                                 std::array<int, 9>& output) const {
    const int center_x = center % cells_per_axis_;
    const int center_y = center / cells_per_axis_;
    int count = 0;
    for (int offset_y = -1; offset_y <= 1; ++offset_y) {
        for (int offset_x = -1; offset_x <= 1; ++offset_x) {
            const int x = (center_x + offset_x + cells_per_axis_) % cells_per_axis_;
            const int y = (center_y + offset_y + cells_per_axis_) % cells_per_axis_;
            const int candidate = y * cells_per_axis_ + x;
            bool duplicate = false;
            for (int previous = 0; previous < count; ++previous) {
                if (output[previous] == candidate) {
                    duplicate = true;
                    break;
                }
            }
            if (!duplicate) {
                output[count++] = candidate;
            }
        }
    }
    return count;
}

}  // namespace dense_random

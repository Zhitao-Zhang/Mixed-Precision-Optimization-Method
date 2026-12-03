#pragma once

constexpr int NX = 180, NY = 180, NZ = 300, NP = 30;
constexpr int PX = 3, PY = 3, PZ = 3;

namespace grid {
constexpr int global_x = NX + 2 * NP;
constexpr int global_y = NY + 2 * NP;
constexpr int global_z = NZ + 2 * NP;
static_assert(global_x % PX == 0 && global_y % PY == 0 && global_z % PZ == 0,
              "The Cartesian partition must tile the extended grid exactly.");
constexpr int owned_x = global_x / PX;
constexpr int owned_y = global_y / PY;
constexpr int owned_z = global_z / PZ;
constexpr int slab_count = 3;
static_assert(owned_z % slab_count == 0, "Each rank must have three equal z slabs.");
constexpr int slab_depth = owned_z / slab_count;

// Owned cells are numbered 1..owned; 0 and owned+1 store neighbor data.
constexpr int pitch_x = owned_x + 2;
constexpr int pitch_y = owned_y + 2;
constexpr int padded_z = owned_z + 2;
struct Bounds {
    int x_begin, x_end, y_begin, y_end, z_begin, z_end;
};

inline Bounds update_bounds(const int coord[3]) {
    // Leave the outermost physical plane fixed on each global face.
    return {1 + (coord[0] == 0), owned_x + 1 - (coord[0] == PX - 1),
            1 + (coord[1] == 0), owned_y + 1 - (coord[1] == PY - 1),
            1 + (coord[2] == 0), owned_z + 1 - (coord[2] == PZ - 1)};
}
}

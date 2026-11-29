// The rules of Go as pgx 2.6.0 computes them (pgx/_src/games/go.py), ported operation by operation.
//
// The aim is to return exactly what `jax.vmap(env.step)` returns, leaf for leaf, so nothing here is a
// cleverer algorithm than pgx's: the board holds pgx's chain ids, atari is decided from pgx's
// pseudo-liberty sums, and pgx's quirks are kept as they are:
//   - a chain's id is the smallest cell of the chain plus one, positive for black and negative for
//     white; ids are passed on by capture and merge, never recomputed from connectivity;
//   - the number of captured stones counts a chain once per side on which it touches the played cell;
//   - a ko needs every neighbour on the board to be an opponent stone before the capture;
//   - the position's hash is recorded after a pass too, but a repeated position ends the game only
//     after a move, and then the player who made it loses;
//   - an empty region that touches no stone of the other colour is territory, so one that touches
//     neither colour counts for both.
//
// It is pgx's computation, not pgx's program. The places where the two differ on the way to the same
// result:
//   - where pgx reads through an index of -1 (the neighbour of a border cell, the chain of an empty
//     cell), JAX wraps to the last element and pgx then masks the value out; this code does not read it;
//   - pgx divides by zero for a chain without liberties and then ignores the quotient; this code
//     does not divide;
//   - pgx computes everything and selects (the score of an unfinished game, the legal moves of a
//     finished one, both branches of a move and a pass); this code computes what is selected;
//   - pgx clears the ko cell after building the mask; this code leaves it out while building it;
//   - one warp works on one position: lane l owns the cells l, l + 32 and l + 64, every loop over the
//     cells is shared out that way, and pgx's sums over the board (pseudo-liberties, captured
//     stones, matching hashes, the xor of the hash) are added up across the warp or with atomic adds.
//     They are integer sums and xors, so the order does not matter.
// Whether the result is the same is a comparison with pgx, in tests/test_go_rules.py: every position
// of the boards up to 4x4 for the arithmetic, and play on larger boards (where a lane owns more than
// one cell) for the sharing-out.
//
// The board and the scratch live in shared memory, one slice per warp. Two layers, both without
// kernel or tree state:
//   position: board, colour, action -> board, captures, ko, legal moves, hash, score;
//   history:  the planes of the observation and the repetition test.
// Board sizes 2 to 9.

#pragma once

#include <cuda_runtime.h>

#include <cstdint>

namespace scacchi_go {

constexpr int MAX_SIZE = 9;
constexpr int MAX_CELLS = MAX_SIZE * MAX_SIZE;
constexpr int CELL_SLOTS = 96;           // the cells of a board, rounded up to three per lane
constexpr int HISTORY = 8;               // boards in pgx's board_history
constexpr int PLANES = 2 * HISTORY + 1;  // observation planes
constexpr int ZOBRIST_CELLS = 19 * 19;   // pgx's table is [3][361][2] for every board size
constexpr int NO_KO = -1;
constexpr unsigned WARP = 0xffffffffu;

#define GO_FN __host__ __device__ __forceinline__

GO_FN int magnitude(int v) { return v < 0 ? -v : v; }
GO_FN int sign_of(int colour) { return colour == 0 ? 1 : -1; }           // pgx _signs: black 1, white -1
GO_FN int colour_of(int id) { return id > 0 ? 1 : (id < 0 ? -1 : 0); }   // pgx jnp.clip(board, -1, 1)

// pgx _adj_ixs: the cells above, below, left and right, in that order; -1 off the board.
GO_FN void adjacent(int cell, int size, int adj[4]) {
  const int row = cell / size, col = cell - row * size;
  adj[0] = row > 0 ? cell - size : -1;
  adj[1] = row < size - 1 ? cell + size : -1;
  adj[2] = col > 0 ? cell - 1 : -1;
  adj[3] = col < size - 1 ? cell + 1 : -1;
}

// Pseudo-liberties: for each stone of a chain, each empty neighbour (so a liberty is counted once per
// stone it touches): how many, the sum of (cell + 1), the sum of (cell + 1)^2.
struct Counts {
  int n, s, q;
};

// pgx: (idx_sum ** 2) == idx_squared_sum * num_pseudo, in int32. True when every pseudo-liberty is the
// same cell, and for a chain with none.
GO_FN bool in_atari(const Counts& c) {
  return static_cast<uint32_t>(c.s) * static_cast<uint32_t>(c.s) == static_cast<uint32_t>(c.q) * static_cast<uint32_t>(c.n);
}

// One stone's share of its chain's sums.
GO_FN Counts empty_neighbours(const int* board, int size, int cell) {
  Counts c{0, 0, 0};
  int adj[4];
  adjacent(cell, size, adj);
  for (int k = 0; k < 4; ++k)
    if (adj[k] >= 0 && board[adj[k]] == 0) {
      c.n += 1;
      c.s += adj[k] + 1;
      c.q += (adj[k] + 1) * (adj[k] + 1);
    }
  return c;
}

__device__ __forceinline__ int warp_sum(int v) {
  for (int offset = 16; offset > 0; offset >>= 1) v += __shfl_xor_sync(WARP, v, offset);
  return v;
}

__device__ __forceinline__ uint32_t warp_xor(uint32_t v) {
  for (int offset = 16; offset > 0; offset >>= 1) v ^= __shfl_xor_sync(WARP, v, offset);
  return v;
}

// The position a warp works on. The pointers are that warp's slices of shared memory.
struct Position {
  int* board;      // [CELL_SLOTS] chain ids
  int* table;      // [3 * MAX_CELLS] pgx _count: (n, s, q) of the chain with |id| = x + 1 at 3 * x
  int8_t* fill_a;  // [CELL_SLOTS] scratch of the territory count
  int8_t* fill_b;  // [CELL_SLOTS]
  int cells, size, lane;
};

struct Move {
  int captured;  // as pgx counts it
  int ko;        // the cell the opponent may not retake, or NO_KO
};

// pgx _apply_action on the warp's board: capture, place the stone, merge. `action` is a cell.
__device__ inline Move apply_action(const Position& p, int colour, int action) {
  const int my = sign_of(colour), opp = -my;
  int adj[4], ids[4];
  adjacent(action, p.size, adj);
  bool ko_may_occur = true;
  for (int k = 0; k < 4; ++k) {
    ids[k] = adj[k] >= 0 ? p.board[adj[k]] : 0;
    if (adj[k] >= 0 && ids[k] * opp <= 0) ko_may_occur = false;
  }
  // pgx _count, the entries of the opponent chains next to the played cell: the sums over the stones
  // whose |id| is the chain's.
  Counts sums[4] = {{0, 0, 0}, {0, 0, 0}, {0, 0, 0}, {0, 0, 0}};
  for (int i = p.lane; i < p.cells; i += 32) {
    const int v = magnitude(p.board[i]);
    bool wanted = false;
    for (int k = 0; k < 4; ++k) wanted = wanted || (ids[k] * opp > 0 && v == magnitude(ids[k]));
    if (!wanted) continue;
    const Counts c = empty_neighbours(p.board, p.size, i);
    for (int k = 0; k < 4; ++k)
      if (ids[k] * opp > 0 && v == magnitude(ids[k])) {
        sums[k].n += c.n;
        sums[k].s += c.s;
        sums[k].q += c.q;
      }
  }
  bool killed[4];
  for (int k = 0; k < 4; ++k) {
    const Counts c{warp_sum(sums[k].n), warp_sum(sums[k].s), warp_sum(sums[k].q)};
    // pgx: (idx_squared_sum // idx_sum) - 1. It divides by zero only for a chain with no liberty,
    // and whatever that gives is not the played cell; -2 is not one either.
    const int single_liberty = c.s != 0 ? c.q / c.s - 1 : -2;
    killed[k] = ids[k] * opp > 0 && in_atari(c) && single_liberty == action;
  }
  int ko_ix = 0;  // pgx: jnp.nonzero(is_killed, size=1)[0][0], which is 0 when nothing is killed
  for (int k = 3; k >= 0; --k)
    if (killed[k]) ko_ix = k;
  int captured = 0;  // pgx: count_nonzero of [cells][4] (stone, neighbour) pairs
  for (int i = p.lane; i < p.cells; i += 32) {
    const int v = p.board[i];
    bool removed = false;
    for (int k = 0; k < 4; ++k)
      if (killed[k] && v == ids[k]) {
        captured += 1;
        removed = true;
      }
    if (removed) p.board[i] = 0;
  }
  captured = warp_sum(captured);
  const int ko = ko_may_occur && captured == 1 ? adj[ko_ix] : NO_KO;

  const int new_id = (action + 1) * my;
  if ((action & 31) == p.lane) p.board[action] = new_id;
  __syncwarp();
  int target[4], smallest = 9999;
  bool merge[4];
  for (int k = 0; k < 4; ++k) {
    target[k] = adj[k] >= 0 ? p.board[adj[k]] : 0;
    merge[k] = adj[k] >= 0 && target[k] * my > 0;
    if (merge[k] && magnitude(target[k]) < smallest) smallest = magnitude(target[k]);
  }
  const int smallest_id = (magnitude(new_id) < smallest ? magnitude(new_id) : smallest) * my;
  for (int i = p.lane; i < p.cells; i += 32) {
    const int v = p.board[i];
    bool member = v == new_id;
    for (int k = 0; k < 4; ++k) member = member || (merge[k] && v == target[k]);
    if (member) p.board[i] = smallest_id;
  }
  __syncwarp();
  return Move{captured, ko};
}

// pgx _count for every chain, into the warp's table.
__device__ inline void count_chains(const Position& p) {
  for (int x = p.lane; x < p.cells; x += 32) p.table[3 * x] = p.table[3 * x + 1] = p.table[3 * x + 2] = 0;
  __syncwarp();
  for (int i = p.lane; i < p.cells; i += 32) {
    const int x = magnitude(p.board[i]) - 1;
    if (x < 0 || x >= p.cells) continue;
    const Counts c = empty_neighbours(p.board, p.size, i);
    atomicAdd(p.table + 3 * x, c.n);
    atomicAdd(p.table + 3 * x + 1, c.s);
    atomicAdd(p.table + 3 * x + 2, c.q);
  }
  __syncwarp();
}

// pgx legal_action_mask for the player `colour` to move, after count_chains: an empty cell with a
// neighbour that is empty, an opponent chain in atari, or an own chain not in atari; not the ko cell.
// Writes the lane's cells of `mask`; the pass, mask[cells], is always legal.
__device__ inline void legal_moves(const Position& p, int colour, int ko, uint8_t* mask) {
  const int my = sign_of(colour);
  for (int i = p.lane; i < p.cells; i += 32) {
    bool ok = false;
    if (p.board[i] == 0 && i != ko) {
      int adj[4];
      adjacent(i, p.size, adj);
      for (int k = 0; k < 4; ++k) {
        if (adj[k] < 0) continue;
        const int v = p.board[adj[k]];
        if (v == 0) {
          ok = true;
        } else {
          const int x = magnitude(v) - 1;
          const bool atari = x < p.cells && in_atari(Counts{p.table[3 * x], p.table[3 * x + 1], p.table[3 * x + 2]});
          ok = ok || (v * my > 0 ? !atari : atari);
        }
      }
    }
    mask[i] = ok ? 1 : 0;
  }
  if (p.lane == 0) mask[p.cells] = 1;
}

// pgx _compute_hash: the xor over the cells of the table entry of what is there (0 empty, 1 black,
// 2 white: pgx indexes with -1 for white, which wraps to the last row).
__device__ inline void position_hash(const Position& p, const uint32_t* zobrist, uint32_t hash[2]) {
  uint32_t h0 = 0u, h1 = 0u;
  for (int i = p.lane; i < p.cells; i += 32) {
    const int row = p.board[i] > 0 ? 1 : (p.board[i] < 0 ? 2 : 0);
    const uint32_t* z = zobrist + (static_cast<size_t>(row) * ZOBRIST_CELLS + i) * 2;
    h0 ^= z[0];
    h1 ^= z[1];
  }
  hash[0] = warp_xor(h0);
  hash[1] = warp_xor(h1);
}

// pgx _count_ji for the colour of sign `sign`: mark as the opponent's every empty cell next to an
// opponent cell, all cells at once, until nothing changes; what stays empty is territory.
__device__ inline int territory(const Position& p, int sign) {
  for (int i = p.lane; i < p.cells; i += 32) p.fill_a[i] = static_cast<int8_t>(colour_of(p.board[i] * sign));
  __syncwarp();
  for (;;) {
    bool filled = false;
    for (int i = p.lane; i < p.cells; i += 32) {
      bool fill = false;
      if (p.fill_a[i] == 0) {
        int adj[4];
        adjacent(i, p.size, adj);
        for (int k = 0; k < 4; ++k) fill = fill || (adj[k] >= 0 && p.fill_a[adj[k]] == -1);
      }
      p.fill_b[i] = fill ? static_cast<int8_t>(-1) : p.fill_a[i];
      filled = filled || fill;
    }
    const bool changed = __any_sync(WARP, filled) != 0;
    for (int i = p.lane; i < p.cells; i += 32) p.fill_a[i] = p.fill_b[i];
    __syncwarp();
    if (!changed) break;
  }
  int empty = 0;
  for (int i = p.lane; i < p.cells; i += 32) empty += p.fill_a[i] == 0;
  return warp_sum(empty);
}

// pgx rewards of a finished game, by colour (0 black, 1 white). `to_play` is the colour to move in the
// finished position: after a repetition it is the opponent of the player who repeated, and it wins.
__device__ inline void final_rewards(const Position& p, float komi, bool repetition, int to_play, float by_colour[2]) {
  int score[2];
  for (int c = 0; c < 2; ++c) {
    const int sign = sign_of(c);
    int stones = 0;
    for (int i = p.lane; i < p.cells; i += 32) stones += p.board[i] * sign > 0;
    score[c] = territory(p, sign) + warp_sum(stones);
  }
  const bool black_wins = static_cast<float>(score[0]) - komi > static_cast<float>(score[1]);
  by_colour[0] = black_wins ? 1.0f : -1.0f;
  by_colour[1] = black_wins ? -1.0f : 1.0f;
  if (repetition) {
    by_colour[0] = by_colour[1] = -1.0f;
    by_colour[to_play] = 1.0f;
  }
}

// ---- History layer.

// pgx observe: plane 2r is "the board r moves ago has a stone of the player to move here", plane
// 2r + 1 the same for the opponent, and the last plane is the colour to move. `stone` is an entry of
// board_history: 1 black, -1 white, 0 empty, 2 before the game began.
GO_FN bool observation_plane(int stone, int plane, int colour) {
  if (plane == PLANES - 1) return colour != 0;
  const int my = sign_of(colour);
  return stone == ((plane & 1) == 0 ? my : -my);
}

// pgx hash_history and _is_psk: copies the history with the new hash at row `row` (no row if it is
// outside the history), and tells whether that hash is now there more than once. A repetition only
// counts after a move, which is the caller's to check.
__device__ inline bool record_position(const uint32_t* before, uint32_t* after, int rows, int row, const uint32_t hash[2], int lane) {
  int same = 0;
  for (int r = lane; r < rows; r += 32) {
    const uint32_t h0 = r == row ? hash[0] : before[2 * r], h1 = r == row ? hash[1] : before[2 * r + 1];
    after[2 * r] = h0;
    after[2 * r + 1] = h1;
    same += h0 == hash[0] && h1 == hash[1];
  }
  return warp_sum(same) > 1;
}

}  // namespace scacchi_go

// pgx Go's environment step for a batch of states: one kernel that returns what jax.vmap(env.step)
// returns (pgx/core.py Env.step around pgx/go.py and pgx/_src/games/go.py), leaf for leaf.
// One warp per state, whose 32 threads share every loop over the cells and every copy; the rules are the
// functions of go_rules.cuh.
#include <climits>

#include "go_rules.cuh"
#include "xla/ffi/api/ffi.h"

namespace ffi = xla::ffi;
namespace go = scacchi_go;

namespace {

struct StepIO {
  // The state going in (pgx.go.State and its GameState), one row per state.
  const int32_t* current_player;  // [B]
  const uint8_t* terminated;      // [B]
  const uint8_t* truncated;       // [B]
  const uint8_t* legal;           // [B][cells + 1]
  const int32_t* env_steps;       // [B] State._step_count
  const int32_t* player_order;    // [B][2] colour -> player
  const int32_t* step_count;      // [B] GameState.step_count
  const int32_t* board;           // [B][cells] chain ids
  const int32_t* history;         // [B][8][cells]
  const int32_t* captured;        // [B][2]
  const int32_t* passes;          // [B]
  const int32_t* ko;              // [B]
  const uint8_t* repetition;      // [B] GameState.is_psk
  const uint32_t* hashes;         // [B][max_steps][2]
  const int32_t* action;          // [B]
  const uint32_t* zobrist;        // [3][361][2] pgx's table
  // The state coming out. truncated and player_order do not change and are not written.
  int32_t* o_current_player;
  uint8_t* o_observation;         // [B][cells][17]
  float* o_rewards;               // [B][2] by player
  uint8_t* o_terminated;
  uint8_t* o_legal;
  int32_t* o_env_steps;
  int32_t* o_step_count;
  int32_t* o_board;
  int32_t* o_history;
  int32_t* o_captured;
  int32_t* o_passes;
  int32_t* o_ko;
  uint8_t* o_repetition;
  uint32_t* o_hashes;
  int B, size, cells, max_steps;
  float komi, penalty;
};

constexpr int WARPS = 4;  // positions per block

__global__ void __launch_bounds__(32 * WARPS) go_step_kernel(StepIO p) {
  __shared__ int board_s[WARPS][go::CELL_SLOTS];
  __shared__ int table_s[WARPS][3 * go::MAX_CELLS];
  __shared__ int8_t fill_s[WARPS][2][go::CELL_SLOTS];
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int b = blockIdx.x * WARPS + warp;
  if (b >= p.B) return;
  const int cells = p.cells, rows = p.max_steps;
  const size_t at = static_cast<size_t>(b);
  const go::Position position{board_s[warp], table_s[warp], fill_s[warp][0], fill_s[warp][1], cells, p.size, lane};
  int* board = position.board;
  const int32_t* history_in = p.history + at * go::HISTORY * cells;
  int32_t* history_out = p.o_history + at * go::HISTORY * cells;
  const uint32_t* hashes_in = p.hashes + at * rows * 2;
  uint32_t* hashes_out = p.o_hashes + at * rows * 2;
  const uint8_t* legal_in = p.legal + at * (cells + 1);
  uint8_t* legal_out = p.o_legal + at * (cells + 1);

  for (int i = lane; i < cells; i += 32) board[i] = p.board[at * cells + i];
  __syncwarp();
  const int action = p.action[b];
  const int asked = action < 0 ? 0 : (action > cells ? cells : action);  // keeps the read inside the mask
  const bool illegal = legal_in[asked] == 0;
  const bool over = p.terminated[b] != 0 || p.truncated[b] != 0;
  const int player_in = p.current_player[b];
  const int order[2] = {p.player_order[2 * at], p.player_order[2 * at + 1]};

  int step = p.step_count[b], passes = p.passes[b], ko = p.ko[b], env_steps = p.env_steps[b];
  int captured[2] = {p.captured[2 * at], p.captured[2 * at + 1]};
  bool repetition = p.repetition[b] != 0, terminated = p.terminated[b] != 0;
  int current_player = player_in;
  float rewards[2] = {0.0f, 0.0f};

  if (over) {
    // pgx: a finished game does not move; only its rewards go to zero.
    for (int i = lane; i < 2 * rows; i += 32) hashes_out[i] = hashes_in[i];
  } else {
    env_steps += 1;
    const int colour = step & 1;
    ko = go::NO_KO;
    if (action >= 0 && action < cells) {
      const go::Move move = go::apply_action(position, colour, action);
      passes = 0;
      captured[colour] += move.captured;
      ko = move.ko;
    } else {
      passes += 1;
    }
    // hash_history: the new position at row `step`, then the repetition test on the whole history.
    uint32_t hash[2];
    go::position_hash(position, p.zobrist, hash);
    repetition = go::record_position(hashes_in, hashes_out, rows, step, hash, lane) && passes == 0;
    step += 1;
    current_player = order[step & 1];
    terminated = passes >= 2 || repetition || rows <= step;
    if (terminated) {
      float by_colour[2];
      go::final_rewards(position, p.komi, repetition, step & 1, by_colour);
      rewards[0] = by_colour[order[0] & 1];
      rewards[1] = by_colour[order[1] & 1];
    }
  }
  if (illegal) {
    // pgx _step_with_illegal_action: the player who moved gets the penalty, the other its opposite.
    rewards[0] = rewards[1] = -p.penalty;
    rewards[player_in & 1] = p.penalty;
    terminated = true;
  }
  // legal_action_mask: every action once the game is over, else what the rules allow the player to move.
  if (terminated) {
    for (int i = lane; i <= cells; i += 32) legal_out[i] = 1;
  } else if (over) {
    for (int i = lane; i <= cells; i += 32) legal_out[i] = legal_in[i];
  } else {
    go::count_chains(position);
    go::legal_moves(position, step & 1, ko, legal_out);
  }
  // board_history: one row down with the new board (as colours) on top, unless the game did not move.
  // The observation reads the same rows.
  const int shift = over ? 0 : cells;
  for (int e = lane; e < go::HISTORY * cells; e += 32)
    history_out[e] = e < shift ? go::colour_of(board[e]) : history_in[e - shift];
  const int colour_out = step & 1;
  uint8_t* observation = p.o_observation + at * cells * go::PLANES;
  for (int i = lane; i < cells; i += 32) {
    for (int r = 0; r < go::HISTORY; ++r) {
      const int e = r * cells + i;
      const int stone = e < shift ? go::colour_of(board[e]) : history_in[e - shift];
      observation[i * go::PLANES + 2 * r] = go::observation_plane(stone, 2 * r, colour_out) ? 1 : 0;
      observation[i * go::PLANES + 2 * r + 1] = go::observation_plane(stone, 2 * r + 1, colour_out) ? 1 : 0;
    }
    observation[i * go::PLANES + go::PLANES - 1] = go::observation_plane(0, go::PLANES - 1, colour_out) ? 1 : 0;
    p.o_board[at * cells + i] = board[i];
  }
  if (lane == 0) {
    p.o_current_player[b] = current_player;
    p.o_rewards[2 * at] = rewards[0];
    p.o_rewards[2 * at + 1] = rewards[1];
    p.o_terminated[b] = terminated ? 1 : 0;
    p.o_env_steps[b] = env_steps;
    p.o_step_count[b] = step;
    p.o_captured[2 * at] = captured[0];
    p.o_captured[2 * at + 1] = captured[1];
    p.o_passes[b] = passes;
    p.o_ko[b] = ko;
    p.o_repetition[b] = repetition ? 1 : 0;
  }
}

bool is_shape(const ffi::AnyBuffer::Dimensions& dims, std::initializer_list<int64_t> want) {
  if (dims.size() != want.size()) return false;
  size_t i = 0;
  for (int64_t w : want)
    if (dims[i++] != w) return false;
  return true;
}

ffi::Error go_step(cudaStream_t stream, ffi::Buffer<ffi::S32> current_player, ffi::Buffer<ffi::PRED> terminated,
                   ffi::Buffer<ffi::PRED> truncated, ffi::Buffer<ffi::PRED> legal, ffi::Buffer<ffi::S32> env_steps,
                   ffi::Buffer<ffi::S32> player_order, ffi::Buffer<ffi::S32> step_count, ffi::Buffer<ffi::S32> board,
                   ffi::Buffer<ffi::S32> history, ffi::Buffer<ffi::S32> captured, ffi::Buffer<ffi::S32> passes,
                   ffi::Buffer<ffi::S32> ko, ffi::Buffer<ffi::PRED> repetition, ffi::Buffer<ffi::U32> hashes,
                   ffi::Buffer<ffi::S32> action, ffi::Buffer<ffi::U32> zobrist, int64_t size, float komi, float penalty,
                   ffi::Result<ffi::Buffer<ffi::S32>> o_current_player, ffi::Result<ffi::Buffer<ffi::PRED>> o_observation,
                   ffi::Result<ffi::Buffer<ffi::F32>> o_rewards, ffi::Result<ffi::Buffer<ffi::PRED>> o_terminated,
                   ffi::Result<ffi::Buffer<ffi::PRED>> o_legal, ffi::Result<ffi::Buffer<ffi::S32>> o_env_steps,
                   ffi::Result<ffi::Buffer<ffi::S32>> o_step_count, ffi::Result<ffi::Buffer<ffi::S32>> o_board,
                   ffi::Result<ffi::Buffer<ffi::S32>> o_history, ffi::Result<ffi::Buffer<ffi::S32>> o_captured,
                   ffi::Result<ffi::Buffer<ffi::S32>> o_passes, ffi::Result<ffi::Buffer<ffi::S32>> o_ko,
                   ffi::Result<ffi::Buffer<ffi::PRED>> o_repetition, ffi::Result<ffi::Buffer<ffi::U32>> o_hashes) {
  if (size < 2 || size > go::MAX_SIZE) return ffi::Error::InvalidArgument("go step: board size must be 2 to 9");
  const int64_t cells = size * size;
  const auto action_dims = action.dimensions();
  if (action_dims.size() != 1 || action_dims[0] <= 0 || action_dims[0] > INT_MAX / 64)
    return ffi::Error::InvalidArgument("go step: actions must be a vector of 1 to 33 million entries");
  const int64_t batch = action_dims[0];
  const auto hash_dims = hashes.dimensions();
  if (hash_dims.size() != 3 || hash_dims[0] != batch || hash_dims[1] <= 0 || hash_dims[1] > 4096 || hash_dims[2] != 2)
    return ffi::Error::InvalidArgument("go step: hash_history must be [batch, steps, 2]");
  const int64_t rows = hash_dims[1];
  const bool ok =
      is_shape(current_player.dimensions(), {batch}) && is_shape(terminated.dimensions(), {batch}) &&
      is_shape(truncated.dimensions(), {batch}) && is_shape(legal.dimensions(), {batch, cells + 1}) &&
      is_shape(env_steps.dimensions(), {batch}) && is_shape(player_order.dimensions(), {batch, 2}) &&
      is_shape(step_count.dimensions(), {batch}) && is_shape(board.dimensions(), {batch, cells}) &&
      is_shape(history.dimensions(), {batch, go::HISTORY, cells}) && is_shape(captured.dimensions(), {batch, 2}) &&
      is_shape(passes.dimensions(), {batch}) && is_shape(ko.dimensions(), {batch}) &&
      is_shape(repetition.dimensions(), {batch}) && is_shape(zobrist.dimensions(), {3, go::ZOBRIST_CELLS, 2}) &&
      is_shape(o_current_player->dimensions(), {batch}) &&
      is_shape(o_observation->dimensions(), {batch, size, size, go::PLANES}) &&
      is_shape(o_rewards->dimensions(), {batch, 2}) && is_shape(o_terminated->dimensions(), {batch}) &&
      is_shape(o_legal->dimensions(), {batch, cells + 1}) && is_shape(o_env_steps->dimensions(), {batch}) &&
      is_shape(o_step_count->dimensions(), {batch}) && is_shape(o_board->dimensions(), {batch, cells}) &&
      is_shape(o_history->dimensions(), {batch, go::HISTORY, cells}) && is_shape(o_captured->dimensions(), {batch, 2}) &&
      is_shape(o_passes->dimensions(), {batch}) && is_shape(o_ko->dimensions(), {batch}) &&
      is_shape(o_repetition->dimensions(), {batch}) && is_shape(o_hashes->dimensions(), {batch, rows, 2});
  if (!ok) return ffi::Error::InvalidArgument("go step: a state leaf has an unexpected shape");

  StepIO p{};
  p.current_player = current_player.typed_data();
  p.terminated = reinterpret_cast<const uint8_t*>(terminated.untyped_data());
  p.truncated = reinterpret_cast<const uint8_t*>(truncated.untyped_data());
  p.legal = reinterpret_cast<const uint8_t*>(legal.untyped_data());
  p.env_steps = env_steps.typed_data();
  p.player_order = player_order.typed_data();
  p.step_count = step_count.typed_data();
  p.board = board.typed_data();
  p.history = history.typed_data();
  p.captured = captured.typed_data();
  p.passes = passes.typed_data();
  p.ko = ko.typed_data();
  p.repetition = reinterpret_cast<const uint8_t*>(repetition.untyped_data());
  p.hashes = hashes.typed_data();
  p.action = action.typed_data();
  p.zobrist = zobrist.typed_data();
  p.o_current_player = o_current_player->typed_data();
  p.o_observation = reinterpret_cast<uint8_t*>(o_observation->untyped_data());
  p.o_rewards = o_rewards->typed_data();
  p.o_terminated = reinterpret_cast<uint8_t*>(o_terminated->untyped_data());
  p.o_legal = reinterpret_cast<uint8_t*>(o_legal->untyped_data());
  p.o_env_steps = o_env_steps->typed_data();
  p.o_step_count = o_step_count->typed_data();
  p.o_board = o_board->typed_data();
  p.o_history = o_history->typed_data();
  p.o_captured = o_captured->typed_data();
  p.o_passes = o_passes->typed_data();
  p.o_ko = o_ko->typed_data();
  p.o_repetition = reinterpret_cast<uint8_t*>(o_repetition->untyped_data());
  p.o_hashes = o_hashes->typed_data();
  p.B = static_cast<int>(batch);
  p.size = static_cast<int>(size);
  p.cells = static_cast<int>(cells);
  p.max_steps = static_cast<int>(rows);
  p.komi = komi;
  p.penalty = penalty;
  go_step_kernel<<<(p.B + WARPS - 1) / WARPS, 32 * WARPS, 0, stream>>>(p);
  const cudaError_t error = cudaGetLastError();
  return error == cudaSuccess ? ffi::Error::Success() : ffi::Error::Internal(cudaGetErrorString(error));
}

}  // namespace

XLA_FFI_DEFINE_HANDLER_SYMBOL(ScacchiGoStep, go_step,
                              ffi::Ffi::Bind()
                                  .Ctx<ffi::PlatformStream<cudaStream_t>>()
                                  .Arg<ffi::Buffer<ffi::S32>>()   // current_player
                                  .Arg<ffi::Buffer<ffi::PRED>>()  // terminated
                                  .Arg<ffi::Buffer<ffi::PRED>>()  // truncated
                                  .Arg<ffi::Buffer<ffi::PRED>>()  // legal_action_mask
                                  .Arg<ffi::Buffer<ffi::S32>>()   // _step_count
                                  .Arg<ffi::Buffer<ffi::S32>>()   // _player_order
                                  .Arg<ffi::Buffer<ffi::S32>>()   // step_count
                                  .Arg<ffi::Buffer<ffi::S32>>()   // board
                                  .Arg<ffi::Buffer<ffi::S32>>()   // board_history
                                  .Arg<ffi::Buffer<ffi::S32>>()   // num_captured
                                  .Arg<ffi::Buffer<ffi::S32>>()   // consecutive_pass_count
                                  .Arg<ffi::Buffer<ffi::S32>>()   // ko
                                  .Arg<ffi::Buffer<ffi::PRED>>()  // is_psk
                                  .Arg<ffi::Buffer<ffi::U32>>()   // hash_history
                                  .Arg<ffi::Buffer<ffi::S32>>()   // action
                                  .Arg<ffi::Buffer<ffi::U32>>()   // zobrist table
                                  .Attr<int64_t>("size")
                                  .Attr<float>("komi")
                                  .Attr<float>("penalty")
                                  .Ret<ffi::Buffer<ffi::S32>>()   // current_player
                                  .Ret<ffi::Buffer<ffi::PRED>>()  // observation
                                  .Ret<ffi::Buffer<ffi::F32>>()   // rewards
                                  .Ret<ffi::Buffer<ffi::PRED>>()  // terminated
                                  .Ret<ffi::Buffer<ffi::PRED>>()  // legal_action_mask
                                  .Ret<ffi::Buffer<ffi::S32>>()   // _step_count
                                  .Ret<ffi::Buffer<ffi::S32>>()   // step_count
                                  .Ret<ffi::Buffer<ffi::S32>>()   // board
                                  .Ret<ffi::Buffer<ffi::S32>>()   // board_history
                                  .Ret<ffi::Buffer<ffi::S32>>()   // num_captured
                                  .Ret<ffi::Buffer<ffi::S32>>()   // consecutive_pass_count
                                  .Ret<ffi::Buffer<ffi::S32>>()   // ko
                                  .Ret<ffi::Buffer<ffi::PRED>>()  // is_psk
                                  .Ret<ffi::Buffer<ffi::U32>>(),  // hash_history
                              {ffi::Traits::kCmdBufferCompatible});

"""Time the actual Go9 self-play, D4 minibatches, losses, and Muon updates.

Run from the checkout with PYTHONPATH=. Use --checkpoint to resume in memory.
Two warmups compile initialization and the persistent-environment search.
"""
import argparse
import ctypes
import json
from pathlib import Path
from time import perf_counter

# Set the same CUDA graph flags as the regular training entry point before JAX starts.
from scacchi.train import jax
import numpy as np
import orbax.checkpoint as ocp
from flax import nnx
from hydra import compose, initialize_config_dir

from scacchi.checkpoint import _checkpoint_manager_options
from scacchi.envs import make_env
from scacchi.loss import make_compute_input_for_lossfn
from scacchi.network import build_model
from scacchi.pipeline import _train_minibatches_fast, _with_data_stats, build_optimizer
from scacchi.play import make_selfplay
from scacchi.types import load_config
from scripts.go9_roofline import training_roofline


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training", default="xla")
    parser.add_argument("--inference", default="int8")
    parser.add_argument("--checkpoint", type=Path, help="Specific numbered checkpoint directory")
    parser.add_argument("--iterations", type=int, default=3, help="Timed iterations following two warmups")
    parser.add_argument("--capture-update", action="store_true",
                        help="Bracket the first timed training phase with the CUDA profiler API for Nsight")
    parser.add_argument("--capture-selfplay", action="store_true",
                        help="Bracket the first timed self-play phase with the CUDA profiler API for Nsight")
    parser.add_argument("--updates", type=int, help="Cap optimizer steps per iteration during a smoke test")
    parser.add_argument("--fixed-rollout", action="store_true", help="Reuse the first self-play batch to compare updates")
    parser.add_argument("--edges", choices=["kernel", "heads", "xla"], default="kernel",
                        help="With --inference int8_fused: which of the stem and heads run inside the kernel "
                             "(both, the heads only, or neither)")
    args = parser.parse_args()
    if args.iterations < 1 or (args.updates is not None and args.updates < 1):
        parser.error("iterations and updates must be positive")
    with initialize_config_dir(config_dir=str(Path(__file__).resolve().parents[1] / "scacchi/configs"),
                               version_base=None):
        config = load_config(compose(config_name="go9_katatf"))
    config.model.aznet_kata_transformer.training_kernel = args.training
    config.selfplay.search.binned_thompson.network_kernel = args.inference
    config.training.learning_rate = 5e-5  # rtvl2seo
    config.training.max_updates_per_iter = args.updates
    if args.edges != "kernel":
        from functools import partial

        from scacchi.native_binned import kata_fused
        kata_fused.make_kata_fused_evaluator = partial(kata_fused.make_kata_fused_evaluator, edges=args.edges)
    env = make_env(config.env.id, config.env.board_size)
    model = build_model(config, num_actions=env.num_actions, observation_shape=env.observation_shape,
                        rngs=nnx.Rngs(config.run.seed))
    opt = build_optimizer(model, config)
    if args.checkpoint:
        checkpoint = args.checkpoint.resolve()
        with ocp.CheckpointManager(checkpoint.parent, options=_checkpoint_manager_options(read_only=True)) as manager:
            result = manager.restore(int(checkpoint.name), args=ocp.args.Composite(
                model=ocp.args.StandardRestore(nnx.state(model)),
                optimizer=ocp.args.StandardRestore(nnx.state(opt))))
        nnx.update(model, result["model"])
        nnx.update(opt, result["optimizer"])

    selfplay = make_selfplay(env, config)
    prepare = make_compute_input_for_lossfn(config)

    @nnx.jit
    def update(model, optimizer, trajectory, perm_key):
        metrics = _train_minibatches_fast(model, optimizer, prepare(trajectory), perm_key, config, int(env.num_actions))
        return _with_data_stats(metrics, trajectory, int(env.num_actions))

    key = jax.random.PRNGKey(config.run.seed)
    cudart = ctypes.CDLL("libcudart.so.13") if args.capture_update or args.capture_selfplay else None
    for iteration in range(args.iterations + 2):
        key, play_key, perm_key = jax.random.split(key, 3)
        before = int(opt.step[...])
        start = perf_counter()
        capture_play = cudart is not None and args.capture_selfplay and iteration == 2
        if capture_play and cudart.cudaProfilerStart() != 0:
            raise RuntimeError("cudaProfilerStart failed")
        if iteration == 0 or not args.fixed_rollout:
            trajectory = jax.block_until_ready(selfplay(model, play_key))
        if capture_play and cudart.cudaProfilerStop() != 0:
            raise RuntimeError("cudaProfilerStop failed")
        after_play = perf_counter()
        capture = cudart is not None and args.capture_update and iteration == 2
        if capture and cudart.cudaProfilerStart() != 0:
            raise RuntimeError("cudaProfilerStart failed")
        metrics = jax.block_until_ready(update(model, opt, trajectory, perm_key))
        end = perf_counter()
        if capture and cudart.cudaProfilerStop() != 0:
            raise RuntimeError("cudaProfilerStop failed")
        losses = [float(np.mean(x)) for x in (metrics.policy_loss, metrics.value_binned_loss, metrics.q_binned_loss)]
        if not np.isfinite(losses).all():
            raise FloatingPointError(f"Nonfinite loss at update {before}: {losses}")
        updates = int(opt.step[...]) - before
        boards = updates * config.training.batch_size
        work, ideal_seconds = training_roofline(args.training)
        update_seconds = end - after_play
        on_5090 = "RTX 5090" in jax.devices()[0].device_kind and jax.device_count() == 1
        print(json.dumps(dict(warmup=iteration < 2, training=args.training,
                              inference=args.inference + ("" if args.edges == "kernel" else f":{args.edges}"),
                              steps=updates, selfplay_s=after_play-start, update_s=update_seconds,
                              total_s=end-start, model_tflops_per_s=boards * work / update_seconds / 1e12,
                              training_mfu=boards * ideal_seconds / update_seconds if on_5090 else None,
                              losses=losses)), flush=True)


if __name__ == "__main__":
    main()

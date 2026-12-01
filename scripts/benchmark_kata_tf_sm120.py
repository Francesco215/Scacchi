"""Benchmark rtvl2seo Go 9x9 inference against the checkpoint's BF16 outputs.

Run from the checkout with python -m scripts.benchmark_kata_tf_sm120 CHECKPOINT_DIR.
To capture one warmed mode under Nsight Systems, use --capture MODE together
with nsys profile --trace=cuda --capture-range=cudaProfilerApi.
"""

import argparse
import ctypes
import json
from pathlib import Path
import time

import jax
import jax.numpy as jnp

from scacchi.checkpoint import from_pretrained
from scacchi.envs import make_env
from scacchi.native_binned.kata_tf import SM120_MODES, make_kata_tf_evaluator, supports_kata_tf
from scacchi.play import _init_dephased_env_state
from scripts.go9_roofline import inference_roofline


def fidelity(reference, result, legal, points):
    def policy(logits):
        return jax.nn.softmax(jnp.where(legal, logits, -1e9), axis=-1)

    p, q = policy(reference[0]), policy(result[0])
    kl = jnp.sum(p * (jnp.log(p.clip(1e-8)) - jnp.log(q.clip(1e-8))), axis=-1)
    value_error = jnp.abs((reference[1] - result[1]) @ points)
    q_error = jnp.abs((reference[2] - result[2]) @ points)
    return {
        "finite": all(bool(jnp.all(jnp.isfinite(x))) for x in result),
        "policy_kl": float(kl.mean()),
        "top1_agreement": float((p.argmax(-1) == q.argmax(-1)).mean()),
        "value_mae": float(value_error.mean()),
        "legal_q_mae": float(jnp.where(legal, q_error, 0).sum() / legal.sum()),
    }


def main():
    modes = ("xla", "int8", *SM120_MODES)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--modes", choices=modes, nargs="+", default=modes)
    parser.add_argument("--batch", type=int, default=2048)
    parser.add_argument("--positions", type=int, default=256)
    parser.add_argument("--repetitions", type=int, default=50)
    parser.add_argument("--capture", choices=modes, help="profile the warmed calls for this mode")
    args = parser.parse_args()
    if min(args.batch, args.positions, args.repetitions) < 1:
        parser.error("batch, positions, and repetitions must be positive")
    if args.capture and args.capture not in args.modes:
        parser.error("capture mode must also be in --modes")

    env = make_env("go_9x9")
    model = from_pretrained(str(args.checkpoint), env)
    matches_run = (
        supports_kata_tf(model) and len(model.blocks) == 4 and model.height == 9
        and model.bins.count == 9 and model.conv.kernel[...].shape[2] == 18
        and all(block.ffns[0].w_down.kernel[...].shape[0] == 512 for block in model.blocks)
    )
    on_5090 = "RTX 5090" in jax.devices()[0].device_kind and jax.device_count() == 1
    states = _init_dephased_env_state(env, jax.random.PRNGKey(42), args.positions)
    obs = states.observation
    # Every mode sees exactly the same dephased Go positions.
    timed_obs = obs[jnp.arange(args.batch) % args.positions]

    def bf16(x):
        out = model(x, train=False)
        return out.logits, out.value_probs, out.action_probs

    reference = jax.jit(bf16)(obs)
    points = model(obs[:1], train=False).support
    for mode in args.modes:
        if mode == "xla":
            fn = jax.jit(bf16)
        else:
            evaluate = make_kata_tf_evaluator(model, mode)

            def native(x):
                out = evaluate(x)
                return out.logits, out.alpha_v, out.alpha_q

            fn = jax.jit(native)
        result = fn(obs)
        metrics = fidelity(reference, result, states.legal_action_mask, points)
        jax.block_until_ready(fn(timed_obs))
        start = time.perf_counter()
        for _ in range(args.repetitions):
            out = fn(timed_obs)
        jax.block_until_ready(out)
        seconds = (time.perf_counter() - start) / args.repetitions
        if matches_run:
            work, ideal_seconds = inference_roofline(mode)
            metrics["model_tflops_per_s"] = args.batch * work / seconds / 1e12
            metrics["inference_mfu"] = args.batch * ideal_seconds / seconds if on_5090 else None
        if args.capture == mode:
            profile = ctypes.CDLL("libcudart.so.13")
            if profile.cudaProfilerStart():
                raise RuntimeError("cudaProfilerStart failed")
            try:
                for _ in range(min(args.repetitions, 12)):
                    out = fn(timed_obs)
                jax.block_until_ready(out)
            finally:
                if profile.cudaProfilerStop():
                    raise RuntimeError("cudaProfilerStop failed")
        print(json.dumps(dict(mode=mode, batch=args.batch, ms=seconds * 1000,
                              boards_per_second=args.batch / seconds, **metrics)), flush=True)


if __name__ == "__main__":
    main()

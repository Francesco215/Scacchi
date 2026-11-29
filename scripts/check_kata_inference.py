"""Accuracy and cost of the Go9 KataTransformer evaluators on real positions.

Compares each inference kernel's policy, value and Q beliefs with the BF16 model's on the same
positions, and times whole evaluator calls at the self-play batch size.

    PYTHONPATH=. python scripts/check_kata_inference.py --checkpoint <dir>/1099
"""
import argparse
import sys
import time
from pathlib import Path

from scacchi.train import jax  # sets the XLA flags before JAX starts
import jax.numpy as jnp
import numpy as np
from flax import nnx

sys.path.insert(0, str(Path(__file__).resolve().parent))
import check_kata_fused as ck  # noqa: E402
from scacchi.native_binned import kata_fused as kf  # noqa: E402
from scacchi.native_binned.kata_tf import make_kata_tf_evaluator  # noqa: E402
from scacchi.play_search import make_evaluator  # noqa: E402


def kl(p, q):
    p, q = np.asarray(p, np.float64), np.asarray(q, np.float64)
    return np.sum(p * (np.log(p + 1e-30) - np.log(q + 1e-30)), axis=-1)


def softmax(x):
    x = np.asarray(x, np.float64)
    x = x - x.max(-1, keepdims=True)
    e = np.exp(x)
    return e / e.sum(-1, keepdims=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--boards", type=int, default=2048)
    parser.add_argument("--calls", type=int, default=32)
    parser.add_argument("--kernels", nargs="*", default=["int8", "int8_fused"])
    args = parser.parse_args()
    config, env, model = ck.load_model(args.checkpoint)
    obs = ck.real_observations(config, env, model, 1024)
    obs = jnp.asarray(np.concatenate([obs] * (-(-args.boards // obs.shape[0])))[: args.boards])

    def build(name):
        if name == "bf16":
            return make_evaluator(model)
        if name == "int8_fused":
            return kf.make_kata_fused_evaluator(model)
        if name.startswith("int8_fused:"):   # int8_fused:chain, or which edges run in the kernel: int8_fused:heads, int8_fused:xla
            option = name.split(":", 1)[1]
            return kf.make_kata_fused_evaluator(model, **({"trunk": option} if option == "chain" else {"edges": option}))
        return make_kata_tf_evaluator(model, name)

    def run(name):
        @jax.jit
        def once(o):
            out = build(name)(o)
            return out.logits, out.alpha_v, out.alpha_q

        @jax.jit
        def looped(o):
            evaluator = build(name)
            def body(i, c):
                out = evaluator(jnp.roll(o, i, axis=0))
                return c + jnp.sum(out.alpha_v) * 1e-9 + jnp.sum(out.logits) * 1e-12 + jnp.sum(out.alpha_q) * 1e-12
            return jax.lax.fori_loop(0, args.calls, body, jnp.float32(0))

        out = [np.asarray(v, np.float64) for v in once(obs)]
        jax.block_until_ready(looped(obs))
        ts = []
        for _ in range(3):
            t0 = time.perf_counter(); jax.block_until_ready(looped(obs)); ts.append(time.perf_counter() - t0)
        return out, min(ts) / args.calls

    ref, t_ref = run("bf16")
    support = np.asarray(make_evaluator(model)(obs[:2]).support, np.float64)
    p_ref = softmax(ref[0])
    print(f"{args.boards} boards; BF16 model (XLA): {t_ref * 1e3:.3f} ms per call")
    # "top-1 worth": the BF16 probability of the kernel's first choice over that of BF16's own, so a swap
    # between two moves the model rates equal counts as agreement.
    print(f"{'kernel':24s} {'ms/call':>8s} {'us/board':>9s} | {'policy KL':>10s} {'top-1 same':>10s} {'top-1 worth':>11s} | {'value KL':>9s} {'|d mean|':>9s} | {'Q KL':>8s}")
    for name in args.kernels:
        out, t = run(name)
        pk = kl(p_ref, softmax(out[0]))
        top = np.mean(np.argmax(ref[0], -1) == np.argmax(out[0], -1))
        worth = np.mean(np.take_along_axis(p_ref, np.argmax(out[0], -1)[:, None], -1)[:, 0] / p_ref.max(-1))
        vk = kl(ref[1], out[1])
        dv = np.abs((ref[1] - out[1]) @ support)
        qk = kl(ref[2], out[2])
        print(f"{name:24s} {t * 1e3:8.3f} {t / args.boards * 1e6:9.3f} | {pk.mean():10.5f} {top:10.4f} {worth:11.4f} | {vk.mean():9.5f} {dv.mean():9.5f} | {qk.mean():8.5f}", flush=True)


if __name__ == "__main__":
    main()

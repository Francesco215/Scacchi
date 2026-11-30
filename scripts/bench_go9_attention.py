"""Time full Go9 Q/K normalization, 2D RoPE, attention and their gradients."""

import argparse
import ctypes
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np

from scacchi.native_binned.kata_rotary_attention import rotary_attention


def standard_attention(qkv, affine, freq, backend, padded_length):
    batch, seq, _, _, _ = qkv.shape
    pos = jnp.arange(seq)
    angle = (pos % 9 - 4)[:, None, None] * freq[..., 0] + (pos // 9 - 4)[:, None, None] * freq[..., 1]
    cos, sin = jnp.cos(angle).astype(qkv.dtype), jnp.sin(angle).astype(qkv.dtype)

    def prepare(t, scale, bias):
        fp = t.astype(jnp.float32)
        z = fp * jax.lax.rsqrt(jnp.mean(fp**2, axis=-1, keepdims=True) + 1e-5) * scale + bias
        a, b = jnp.split(z.astype(t.dtype), 2, axis=-1)
        return jnp.concatenate((a * cos - b * sin, a * sin + b * cos), axis=-1)

    q = prepare(qkv[:, :, 0], affine[0], affine[1])
    k = prepare(qkv[:, :, 1], affine[2], affine[3])
    v = qkv[:, :, 2]
    kwargs = {}
    if padded_length > seq:
        widths = ((0, 0), (0, padded_length - seq), (0, 0), (0, 0))
        q, k, v = (jnp.pad(x, widths) for x in (q, k, v))
        lengths = jnp.full((batch,), seq, jnp.int32)
        kwargs = {"query_seq_lengths": lengths, "key_value_seq_lengths": lengths}
    return jax.nn.dot_product_attention(q, k, v, implementation=backend, **kwargs)[:, :seq]


def full_update(fn):
    def run(qkv, affine, freq, upstream):
        output, pullback = jax.vjp(fn, qkv, affine, freq)
        return (output, *pullback(upstream))

    return jax.jit(run)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--rounds", type=int, default=20)
    p.add_argument("--capture", action="store_true", help="Bracket timed samples for Nsight Systems")
    args = p.parse_args()
    if args.rounds < 1:
        p.error("--rounds must be positive")
    batch, seq, heads, dim = 1024, 81, 6, 32
    normal, key = jax.random.normal, jax.random.key
    qkv = normal(key(0), (batch, seq, 3, heads, dim), jnp.bfloat16)
    upstream = normal(key(1), (batch, seq, heads, dim), jnp.bfloat16)
    affine = normal(key(2), (4, dim)) * 0.25 + jnp.asarray([1, 0, 1, 0])[:, None]
    freq = normal(key(3), (heads, dim // 2, 2))
    inputs = (qkv, affine, freq, upstream)
    funcs = {"xla": full_update(lambda x, a, f: standard_attention(x, a, f, "xla", seq))}
    # Dense padding masks and cuDNN's sequence-length interface can dispatch
    # different algorithms. Use explicit lengths to exclude all extra tokens.
    for padded in (81, 82, 96, 128):
        funcs[f"cudnn_{padded}"] = full_update(
            lambda x, a, f, n=padded: standard_attention(x, a, f, "cudnn", n)
        )
    funcs["fused_rotary"] = full_update(lambda x, a, f: rotary_attention(x, a, f, 9, 9))
    results = {}
    timed = {}
    reference = None
    for name, f in funcs.items():
        try:
            output = jax.block_until_ready(f(*inputs))
        except (NotImplementedError, RuntimeError, ValueError) as exc:
            results[name] = {"unsupported": str(exc)[:1024]}
            print(name, type(exc).__name__, str(exc)[:200], flush=True)
            continue
        if reference is None:
            reference = output
        diffs = [
            float(jnp.linalg.norm(o.astype(jnp.float32) - r) / jnp.linalg.norm(r.astype(jnp.float32)))
            for o, r in zip(output, reference, strict=True)
        ]
        if not np.isfinite(diffs).all():
            raise FloatingPointError(name)
        results[name] = {"relative_l2_output_dqkv_daffine_dfreq": diffs}
        timed[name] = f
        print(name, "relative_l2", diffs, flush=True)
    times = {name: [] for name in timed}
    if args.capture:
        cudart = ctypes.CDLL("libcudart.so.13")
        assert cudart.cudaProfilerStart() == 0
    for round_ in range(args.rounds):
        order = list(timed) if round_ % 2 == 0 else list(reversed(timed))
        for name in order:
            start = perf_counter()
            jax.block_until_ready(timed[name](*inputs))
            times[name].append(1000 * (perf_counter() - start))
    if args.capture:
        assert cudart.cudaProfilerStop() == 0
    for name, t in times.items():
        results[name].update(median_ms=median(t), min_ms=min(t), max_ms=max(t))
    report = {
        "device": jax.devices()[0].device_kind,
        "jax": jax.__version__,
        "batch": batch,
        "seq": seq,
        "heads": heads,
        "head_dim": dim,
        "dtype": "bfloat16",
        "rounds": args.rounds,
        "results": results,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print({n: round(median(t), 4) for n, t in times.items()}, flush=True)


if __name__ == "__main__":
    main()

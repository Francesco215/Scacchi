"""In-graph fwd+bwd time of the FFN and attention sublayers of the Go9 KataTransformer at 1,024 boards.

Run from the repo root with PYTHONPATH=. ; --training selects model.aznet_kata_transformer.training_kernel.
"""
import argparse
import time

from scacchi.train import jax  # sets the XLA command-buffer flags before JAX starts
import jax.numpy as jnp
from flax import nnx
from hydra import compose, initialize_config_dir
from pathlib import Path

from scacchi.envs import make_env
from scacchi.network import build_model
from scacchi.types import load_config


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--training", default="xla")
    parser.add_argument("--boards", type=int, default=1024)
    parser.add_argument("--loops", type=int, default=32)
    args = parser.parse_args()
    with initialize_config_dir(config_dir=str(Path(__file__).resolve().parents[1] / "scacchi/configs"), version_base=None):
        config = load_config(compose(config_name="go9_katatf"))
    config.model.aznet_kata_transformer.training_kernel = args.training
    env = make_env(config.env.id, config.env.board_size)
    model = build_model(config, num_actions=env.num_actions, observation_shape=env.observation_shape, rngs=nnx.Rngs(0))
    graphdef, state = nnx.split(model)
    kernel = args.training
    precision = kernel if kernel in {"int8", "int8_switchback", "mxfp8"} else "bf16"
    fused = kernel != "xla"
    idx = jnp.arange(81, dtype=jnp.int32)
    s_y = (idx // 9).astype(jnp.float32) - 4.0
    s_x = (idx % 9).astype(jnp.float32) - 4.0
    x0 = jax.random.normal(jax.random.PRNGKey(3), (args.boards, 81, 192), jnp.bfloat16)
    key0 = jax.random.PRNGKey(7)
    n = args.loops

    def looped(fn):
        @jax.jit
        def run(st, x):
            def body(i, c):
                def f(s, xx):
                    m = nnx.merge(graphdef, s)
                    return jnp.sum(fn(m, xx, jax.random.fold_in(key0, i)).astype(jnp.float32)) * 1e-4
                g_s, g_x = jax.grad(f, argnums=(0, 1))(st, x + (c * 0).astype(x.dtype))
                gn = sum(jnp.sum(v.astype(jnp.float32)) for v in jax.tree.leaves(g_s)) + jnp.sum(g_x.astype(jnp.float32))
                return c + 1e-9 * gn
            return jax.lax.fori_loop(0, n, body, jnp.float32(0))
        return run

    def bench(name, fn):
        run = looped(fn)
        jax.block_until_ready(run(state, x0))
        ts = []
        for _ in range(4):
            t0 = time.perf_counter(); jax.block_until_ready(run(state, x0)); ts.append(time.perf_counter() - t0)
        print(f"{args.training:16s} {name:34s}: {min(ts) / n * 1e3:7.3f} ms", flush=True)

    blk = lambda m: m.blocks[0]
    fused_int8 = kernel in {"int8_fused", "int8_fused_core"}
    core = "int8" if kernel == "int8_fused_core" else "bf16"
    if fused_int8:
        bench("FFN sublayer (1 block) fwd+bwd", lambda m, x, k: blk(m).ffns[0].residual_int8_fused(x, k))
        bench("attention sublayer (1 block)", lambda m, x, k: blk(m).attns[0].residual_int8_fused(x, k, core))
    else:
        bench("FFN sublayer (1 block) fwd+bwd", lambda m, x, k: x + blk(m).ffns[0](x, precision=precision, key=k))
        bench("attention sublayer (1 block)", lambda m, x, k: x + blk(m).attns[0](
            x, s_x, s_y, precision=precision, key=k, fused_attention=fused))
    if fused:
        # The attention core alone: Q/K norm, rotary embedding, scores, softmax, value product.
        from scacchi.native_binned import kata_fused as kf
        from scacchi.native_binned.kata_rotary_attention import rotary_attention
        qkv0 = jax.random.normal(jax.random.PRNGKey(5), (args.boards, 81, 3, 6, 32), jnp.bfloat16)
        def core_fn(m, q, k):
            attn = blk(m).attns[0]
            affine = jnp.stack([attn.q_norm.scale[...], attn.q_norm.bias[...], attn.k_norm.scale[...], attn.k_norm.bias[...]])
            if core == "int8":
                return kf.rotary_attention(q, affine, attn.rope_freqs[...], 9, 9, k, eps=attn.q_norm.eps)
            return rotary_attention(q, affine, attn.rope_freqs[...], 9, 9, attn.q_norm.eps)
        run = looped(core_fn)
        jax.block_until_ready(run(state, qkv0))
        ts = []
        for _ in range(4):
            t0 = time.perf_counter(); jax.block_until_ready(run(state, qkv0)); ts.append(time.perf_counter() - t0)
        print(f"{args.training:16s} {'attention core alone':34s}: {min(ts) / n * 1e3:7.3f} ms", flush=True)
    bench("whole trunk (4 blocks)", lambda m, x, k: m._apply_blocks(x, s_x, s_y, kernel, k))


if __name__ == "__main__":
    main()

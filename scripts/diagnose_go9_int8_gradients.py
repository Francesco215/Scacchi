"""Isolate forward and backward signed quantization error on a fixed Go9 minibatch."""

import argparse
import json
from pathlib import Path
from unittest.mock import patch

import jax.numpy as jnp
import numpy as np
from flax import nnx
from hydra import compose, initialize_config_dir

from scacchi import network
from scacchi.envs import make_env
from scacchi.loss import train_binned_fast
from scacchi.native_binned import kata_tf_train_linear as linear
from scacchi.train import jax
from scacchi.types import load_config
from scripts.check_go9_int8_training import (
    alignment,
    array_dict,
    fixed_batches,
    groups,
    model_and_optimizer,
    restore,
)


def experiment_projection(mode):
    def bf16(x, w):
        return jnp.matmul(x, w.astype(x.dtype), preferred_element_type=x.dtype)

    @jax.custom_vjp
    def control(x, w, seed):
        if mode == "bf16_forward_int8_backward":
            return bf16(x, w)
        return linear._int8_forward(x, w, seed)[0]

    def forward(x, w, seed):
        y, quantized = linear._int8_forward(x, w, seed)
        if mode == "bf16_forward_int8_backward":
            y = bf16(x, w)
        return y, (x, w, quantized)

    def backward(saved, dy):
        x, w, native = saved
        if mode == "bf16_forward_int8_backward":
            return linear._int8_backward(native, dy)
        if mode == "int8_forward_bf16_backward":
            _, pullback = jax.vjp(bf16, x, w)
            dx, dw = pullback(dy)
        else:
            # Isolate the dY/accumulation path: retain exactly the INT8 data
            # and FP32 scales used in forward, then differentiate those operands
            # with unquantized cotangents and FP32 matrix products.
            xq, xs, wq, ws = native[:4]
            xhat = xq.astype(jnp.float32) * xs[:, None]
            w_transposed = wq.astype(jnp.float32) * ws[:, None]
            dx = jnp.matmul(dy.astype(jnp.float32), w_transposed, precision=jax.lax.Precision.HIGHEST)
            dw = jnp.matmul(xhat.T, dy.astype(jnp.float32), precision=jax.lax.Precision.HIGHEST)
        return dx.astype(x.dtype), dw.astype(w.dtype), None

    control.defvjp(forward, backward)

    def project(x, w, precision, key, projection):
        if mode == "bf16":
            return bf16(x, w)
        seed = jax.random.fold_in(key, projection)
        if mode == "int8":
            return linear.training_linear(x, w, seed, "int8")
        if mode == "int8_group64":
            # Each K group fits 64 signed lanes, with its own per-token
            # activation and per-output weight scales. All three products in
            # every group remain signed INT8 tensor-core products.
            chunks = []
            for i in range(0, x.shape[-1], 64):
                chunk = linear.training_linear(
                    x[..., i : i + 64], w[i : i + 64], jax.random.fold_in(seed, i), "int8"
                )
                chunks.append(chunk.astype(jnp.float32))
            return sum(chunks).astype(x.dtype)
        return control(x.reshape(-1, x.shape[-1]), w, seed).reshape(*x.shape[:-1], w.shape[-1])

    return project


def gradients(mode, model, optimizer, batch, config):
    @nnx.jit
    def run(m, o, b):
        class Capture:
            def __init__(self):
                self.step = o.step

            def update(self, _, grad):
                self.grad = grad

        capture = Capture()
        values = train_binned_fast(m, capture, b, config)
        return values, capture.grad

    project = experiment_projection(mode)

    def swiglu(module, x, *, precision="bf16", key=None):
        # The packed signed epilogue also performs down-projection. Split it
        # here so every intervention controls all four projections per block.
        norm = module.norm(x)
        weight = jnp.concatenate((module.w_gate.kernel[...], module.w_up.kernel[...]), axis=-1)
        gate, up = jnp.split(project(norm, weight, precision, key, 2), 2, axis=-1)
        return project(jax.nn.silu(gate) * up, module.w_down.kernel[...], precision, key, 3)

    with patch.object(network, "_kata_projection", project), patch.object(network.KataSwiGLU, "__call__", swiglu):
        values, grad = jax.block_until_ready(run(model, optimizer, batch))
    return list(map(float, values)), array_dict(grad)


def error_shares(ref, candidate):
    total = 0
    error = {}
    for path, value in ref.items():
        diff = np.asarray(value, dtype=np.float64) - candidate[path]
        ss = np.sum(diff * diff)
        total += ss
        for group in groups(path)[1:]:
            error[group] = error.get(group, 0.0) + ss
    return {key: float(v / total) for key, v in error.items()} if total else {}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", required=True, type=Path)
    p.add_argument("--quality-report", required=True, type=Path, help="Prior fixed-data comparison")
    p.add_argument("--output", required=True, type=Path)
    args = p.parse_args()
    previous = json.loads(args.quality_report.read_text())
    with initialize_config_dir(
        config_dir=str(Path(__file__).resolve().parents[1] / "scacchi/configs"), version_base=None
    ):
        config = load_config(compose(config_name="go9_katatf"))
    config.training.learning_rate = 5e-5
    config.model.aznet_kata_transformer.training_kernel = "int8"
    config.selfplay.search.binned_thompson.network_kernel = "int8"
    env = make_env(config.env.id, config.env.board_size)
    model, optimizer = model_and_optimizer(config, env)
    restore(args.checkpoint.resolve(), model, optimizer)
    batches, digest = fixed_batches(model, config, env, len(previous["steps"]))
    if digest != previous["sample_sha256"]:
        raise RuntimeError(f"fixed D4 batch digest differs: {digest}")
    batch = batches[0]
    print(f"First minibatch verified against {digest}.", flush=True)
    del batches
    controls = [
        "bf16",
        "int8",
        "int8_forward_bf16_backward",
        "bf16_forward_int8_backward",
        "int8_forward_exact_dy",
    ]
    result = {"optimizer_step": int(optimizer.step[...]), "sample_sha256": digest, "comparisons": {}}
    values, grads = {}, {}
    for mode in controls:
        losses, gradient = gradients(mode, model, optimizer, batch, config)
        values[mode] = losses
        grads[mode] = gradient
        if mode == "bf16":
            continue
        comparison = alignment(grads["bf16"], gradient)
        result["comparisons"][mode] = {
            "vs_bf16": comparison,
            "share_of_squared_error": error_shares(grads["bf16"], gradient),
        }
        if mode != "int8":
            result["comparisons"][mode]["vs_int8"] = alignment(grads["int8"], gradient)["all"]
        print(mode, comparison["all"], flush=True)
    forward = result["comparisons"]["int8_forward_bf16_backward"]["vs_bf16"]["all"]["relative_rms"]
    backward = result["comparisons"]["bf16_forward_int8_backward"]["vs_bf16"]["all"]["relative_rms"]
    if forward > backward:
        mode = "int8_group64"
        values[mode], gradient = gradients(mode, model, optimizer, batch, config)
        comparison = alignment(grads["bf16"], gradient)
        result["comparisons"][mode] = {
            "vs_bf16": comparison,
            "share_of_squared_error": error_shares(grads["bf16"], gradient),
        }
        print(mode, comparison["all"], flush=True)
    result["losses_policy_value_q"] = values
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()

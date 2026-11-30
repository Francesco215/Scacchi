"""Whole-model gradient of the Go9 KataTransformer under a quantized training kernel, against BF16.

For one real minibatch from self-play it compares, per parameter group, the loss gradient and the
optimizer update (Muon orthogonalizes weight gradients, so the update is what training sees) with the
BF16 kernel's. The yardstick is minibatch noise: the same comparison between two different BF16
minibatches. Quantization noise well below that is small next to what SGD already averages over.

Run from the repo root:  PYTHONPATH=. python scripts/check_kata_model_gradients.py --checkpoint <dir>/1099
"""
import argparse
from pathlib import Path

from scacchi.train import jax  # sets the XLA flags before JAX starts
import jax.numpy as jnp
import numpy as np
import orbax.checkpoint as ocp
from flax import nnx
from hydra import compose, initialize_config_dir

from scacchi.checkpoint import _checkpoint_manager_options
from scacchi.envs import make_env
from scacchi.loss import _compute_dirichlet_losses, _training_output, make_compute_input_for_lossfn
from scacchi.network import build_model
from scacchi.pipeline import build_optimizer
from scacchi.play import make_selfplay
from scacchi.types import load_config

ROOT = Path(__file__).resolve().parents[1]
GROUPS = (("attention q/k/v", ("attns", "q_proj")), ("attention q/k/v", ("attns", "k_proj")),
          ("attention q/k/v", ("attns", "v_proj")), ("attention out", ("attns", "out_proj")),
          ("attention q/k norm", ("attns", "q_norm")), ("attention q/k norm", ("attns", "k_norm")),
          ("rotary frequencies", ("rope_freqs",)), ("attention norm", ("attns", "norm")),
          ("FFN gate/up", ("ffns", "w_gate")), ("FFN gate/up", ("ffns", "w_up")), ("FFN down", ("ffns", "w_down")),
          ("FFN norm", ("ffns", "norm")))


def build(config, env, kernel, checkpoint):
    config.model.transformer_training_kernel = kernel
    model = build_model(config, num_actions=env.num_actions, observation_shape=env.observation_shape,
                        rngs=nnx.Rngs(config.run.seed))
    opt = build_optimizer(model, config)
    with ocp.CheckpointManager(checkpoint.parent, options=_checkpoint_manager_options(read_only=True)) as manager:
        result = manager.restore(int(checkpoint.name), args=ocp.args.Composite(
            model=ocp.args.StandardRestore(nnx.state(model)), optimizer=ocp.args.StandardRestore(nnx.state(opt))))
    nnx.update(model, result["model"])
    nnx.update(opt, result["optimizer"])
    return model, opt


def group_of(path):
    parts = [str(p) for p in path]
    for name, keys in GROUPS:
        if all(any(k == p for p in parts) for k in keys):
            return name
    return "stem and heads"


def flat(tree):
    return {tuple(str(k) for k in path): np.asarray(value, np.float64)
            for path, value in nnx.to_flat_state(tree) if hasattr(value, "shape")} if not isinstance(tree, dict) else tree


def leaves(state):
    out = {}
    for path, value in nnx.to_flat_state(state):
        value = value[...] if hasattr(value, "__getitem__") and not isinstance(value, (np.ndarray, jax.Array)) else value
        out[tuple(str(k) for k in path)] = np.asarray(value, np.float64)
    return out


def compare(a, b):
    """Per group and overall: cosine and norm ratio of a against b."""
    acc = {}
    for path in b:
        g = acc.setdefault(group_of(path), [0.0, 0.0, 0.0])
        g[0] += float(np.sum(a[path] * b[path])); g[1] += float(np.sum(a[path] ** 2)); g[2] += float(np.sum(b[path] ** 2))
    total = [sum(v[i] for v in acc.values()) for i in range(3)]
    acc["everything"] = total
    return {k: (v[0] / (np.sqrt(v[1] * v[2]) + 1e-300), np.sqrt(v[1] / (v[2] + 1e-300))) for k, v in acc.items()}


def layer_cos(a, b):
    return float(np.sum(a * b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-300))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--kernels", nargs="*", default=["int8_fused", "int8_fused_core", "int8"])
    parser.add_argument("--reference", default="fused_bf16")
    parser.add_argument("--per-layer", action="store_true", help="also print the update cosine of every block weight")
    args = parser.parse_args()
    with initialize_config_dir(config_dir=str(ROOT / "scacchi/configs"), version_base=None):
        config = load_config(compose(config_name="go9_katatf"))
    config.training.learning_rate = 5e-5
    env = make_env(config.env.id, config.env.board_size)
    checkpoint = args.checkpoint.resolve()
    ref_model, ref_opt = build(config, env, args.reference, checkpoint)
    trajectory = make_selfplay(env, config)(ref_model, jax.random.PRNGKey(config.run.seed))
    samples = make_compute_input_for_lossfn(config)(trajectory)
    rows = samples.obs.shape[0] * samples.obs.shape[1]
    flat_samples = jax.tree.map(lambda x: x.reshape((rows, *x.shape[2:])) if isinstance(x, jax.Array) else x, samples)
    perm = jax.random.permutation(jax.random.PRNGKey(1), rows)
    size = int(config.training.batch_size)
    batches = [jax.tree.map(lambda x: x[perm[i * size:(i + 1) * size]] if isinstance(x, jax.Array) else x, flat_samples)
               for i in range(2)]

    @nnx.jit
    def step(model, opt, batch):
        """Loss gradient and the parameter update the optimizer makes from it."""
        def loss_fn(m):
            out = _training_output(m, opt, batch.obs, config)
            return _compute_dirichlet_losses(out.logits, out.value_probs, out.action_probs, batch, config,
                                             bin_support=out.support)[0]
        loss, grads = nnx.value_and_grad(loss_fn)(model)
        before = jax.tree.map(lambda v: v, nnx.state(model, nnx.Param))
        opt.update(model, grads)
        update = jax.tree.map(lambda new, old: new.astype(jnp.float32) - old.astype(jnp.float32),
                              nnx.state(model, nnx.Param), before)
        return loss, grads, update

    def run(kernel, batch):
        model, opt = (ref_model, ref_opt) if kernel is None else build(config, env, kernel, checkpoint)
        if kernel is None:
            model, opt = build(config, env, args.reference, checkpoint)
        loss, grads, update = step(model, opt, batch)
        return float(loss), leaves(grads), leaves(update)

    loss_ref, g_ref, u_ref = run(None, batches[0])
    loss_b, g_b, u_b = run(None, batches[1])
    rows_out = [("another BF16 minibatch", loss_b, compare(g_b, g_ref), compare(u_b, u_ref), u_b)]
    for kernel in args.kernels:
        loss, g, u = run(kernel, batches[0])
        rows_out.append((kernel, loss, compare(g, g_ref), compare(u, u_ref), u))
    names = ["everything"] + sorted(k for k in rows_out[0][2] if k != "everything")
    print(f"reference {args.reference}: loss {loss_ref:.5f}, {size} boards; cells are cosine / norm ratio against it")
    for title, index in (("loss gradient", 2), ("optimizer update", 3)):
        print(f"\n{title}")
        print(f"{'':22s}" + "".join(f"{r[0]:>24s}" for r in rows_out))
        for name in names:
            print(f"{name:22s}" + "".join(f"{r[index][name][0]:>16.4f} / {r[index][name][1]:5.3f}" for r in rows_out))
    print("\nloss        " + "".join(f"{r[0]}: {r[1]:.5f}   " for r in rows_out))
    if args.per_layer:
        print("\noptimizer update, cosine per weight matrix")
        print(f"{'':34s}" + "".join(f"{r[0]:>24s}" for r in rows_out))
        for path in sorted(u_ref):
            if u_ref[path].ndim == 2 and "blocks" in path:
                label = "block " + path[path.index("blocks") + 1] + " " + ".".join(p for p in path if p in (
                    "attns", "ffns", "q_proj", "k_proj", "v_proj", "out_proj", "w_gate", "w_up", "w_down"))
                print(f"{label:34s}" + "".join(f"{layer_cos(r[4][path], u_ref[path]):>24.4f}" for r in rows_out))


if __name__ == "__main__":
    main()

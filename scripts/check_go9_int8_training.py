"""Compare signed INT8 and fused BF16 updates on identical Go9 self-play rows.

Run with PYTHONPATH=. and pass a numbered rtvl2seo checkpoint directory.
The numbered output entries show pre-update losses and the gradients and
parameter movements from that update. Only the first update starts from equal
weights. The held-out minibatch is disjoint from every training minibatch.
"""

import argparse
import copy
import hashlib
import json
import tempfile
from collections import defaultdict
from pathlib import Path

import jax.numpy as jnp
import numpy as np
import orbax.checkpoint as ocp
from flax import nnx
from hydra import compose, initialize_config_dir

from scacchi.checkpoint import _checkpoint_manager_options, maybe_save
from scacchi.envs import make_env
from scacchi.loss import (
    _training_output,
    make_compute_input_for_lossfn,
    train_binned_fast,
)
from scacchi.network import build_model
from scacchi.pipeline import _apply_d4_symmetry, build_optimizer
from scacchi.play import make_selfplay
from scacchi.train import jax
from scacchi.types import load_config


def model_and_optimizer(config, env):
    model = build_model(
        config,
        num_actions=env.num_actions,
        observation_shape=env.observation_shape,
        rngs=nnx.Rngs(config.run.seed),
    )
    return model, build_optimizer(model, config)


def restore(path, model, optimizer):
    with ocp.CheckpointManager(path.parent, options=_checkpoint_manager_options(read_only=True)) as manager:
        state = manager.restore(
            int(path.name),
            args=ocp.args.Composite(
                model=ocp.args.StandardRestore(nnx.state(model)),
                optimizer=ocp.args.StandardRestore(nnx.state(optimizer)),
            ),
        )
    nnx.update(model, state["model"])
    nnx.update(optimizer, state["optimizer"])


def array_dict(state):
    paths, _ = jax.tree_util.tree_flatten_with_path(jax.device_get(state))
    result = {}
    for keys, value in paths:
        name = tuple(str(getattr(key, "key", getattr(key, "idx", getattr(key, "name", key)))) for key in keys)
        result[name] = np.asarray(value)
    return result


def groups(path):
    result = ["all"]
    if path[0] == "blocks" and len(path) > 2:
        block = "/".join(path[:2])
        result.append(block)
        projections = {"q_proj", "k_proj", "v_proj", "out_proj", "w_gate", "w_up", "w_down"}
        result += [f"{block}/{p}" for p in path if p in projections]
    else:
        result.append(path[0])
    return result


def alignment(reference, signed, before_reference=None, before_signed=None):
    if reference.keys() != signed.keys():
        raise ValueError("state trees differ by leaf name")
    moments = defaultdict(lambda: np.zeros(3, dtype=np.float64))
    for path, ref_leaf in reference.items():
        r = np.asarray(ref_leaf, dtype=np.float64)
        s = np.asarray(signed[path], dtype=np.float64)
        if r.shape != s.shape or not (np.isfinite(r).all() and np.isfinite(s).all()):
            raise FloatingPointError(f"invalid comparison at {path}")
        if before_reference is not None:
            r = r - before_reference[path]
            s = s - before_signed[path]
        moments_here = np.array([np.sum(r * r), np.sum(s * s), np.sum(r * s)])
        for group in groups(path):
            moments[group] += moments_here
    result = {}
    for group, (rr, ss, rs) in moments.items():
        result[group] = {
            "cosine": float(rs / np.sqrt(rr * ss)) if rr > 0 and ss > 0 else None,
            "relative_rms": float(np.sqrt(max(rr + ss - 2 * rs, 0) / rr)) if rr > 0 else None,
            "candidate_over_reference_norm": float(np.sqrt(ss / rr)) if rr > 0 else None,
        }
    return result


def bitwise_equal(a, b):
    return a.keys() == b.keys() and all(
        arr.shape == b[path].shape and arr.dtype == b[path].dtype and arr.tobytes() == b[path].tobytes()
        for path, arr in a.items()
    )


def comparison_steps(config):
    @nnx.jit
    def step(model, optimizer, batch):
        # Observe the unmodified production gradient at the optimizer boundary.
        class Capture:
            def __init__(self):
                self.step = optimizer.step

            def update(self, model, grad):
                self.grad = grad
                optimizer.update(model, grad)

        capture = Capture()
        losses = train_binned_fast(model, capture, batch, config)
        return losses, capture.grad

    @nnx.jit
    def predictions(model, optimizer, batch):
        output = _training_output(model, optimizer, batch.obs, config)
        policy = jax.nn.softmax(output.logits, where=batch.policy_mask)
        return policy, output.value_probs, output.action_probs

    return step, predictions


def drift(ref, signed, legal):
    (p, v, q), (p1, v1, q1) = ((np.asarray(x, dtype=np.float64) for x in t) for t in (ref, signed))
    if not all(np.isfinite(x).all() for x in (p, v, q, p1, v1, q1)):
        raise FloatingPointError("nonfinite held-out prediction")
    tiny = np.finfo(np.float64).tiny
    kl = np.sum(p * (np.log(np.maximum(p, tiny)) - np.log(np.maximum(p1, tiny))), axis=-1)
    return {
        "policy_kl": float(np.mean(kl)),
        "policy_top1_agreement": float(np.mean(p.argmax(-1) == p1.argmax(-1))),
        "value_probability_mae": float(np.mean(np.abs(v - v1))),
        "legal_q_probability_mae": float(np.mean(np.abs(q[legal] - q1[legal]))),
    }


def fixed_batches(model, config, env, steps):
    _, play_key, sample_key = jax.random.split(jax.random.PRNGKey(config.run.seed), 3)
    rollout = make_selfplay(env, config)(model, play_key)
    sample = make_compute_input_for_lossfn(config)(rollout)
    total = sample.obs.shape[0] * sample.obs.shape[1]
    flat = jax.tree.map(lambda x: x.reshape((total, *x.shape[2:])), sample)
    bs = int(config.training.batch_size)
    if (steps + 1) * bs > total:
        raise ValueError("the requested updates leave no disjoint held-out minibatch")
    # Match the first symmetry epoch produced by _train_minibatches_fast.
    sym_key, _, perm_root = jax.random.split(sample_key, 3)
    sym = jax.random.randint(sym_key, (total,), 0, 8, dtype=jnp.int32)
    epoch_key = jax.random.split(perm_root, int(config.training.symmetry_epochs))[0]
    indices = jax.random.permutation(epoch_key, total)[: (steps + 1) * bs].reshape(steps + 1, bs)

    @jax.jit
    def gather(flat, sym, rows):
        return _apply_d4_symmetry(jax.tree.map(lambda x: x[rows], flat), sym[rows], 9)

    batches = [jax.block_until_ready(gather(flat, sym, rows)) for rows in indices]
    digest = hashlib.sha256()
    for batch in batches:
        for arr in jax.tree.leaves(batch):
            digest.update(np.asarray(arr).tobytes())
    return batches, digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=4)
    parser.add_argument("--candidate", choices=("int8", "int8_switchback"), default="int8")
    args = parser.parse_args()
    if args.steps < 2:
        parser.error("at least two steps are needed for a mid-run restore")
    with initialize_config_dir(
        config_dir=str(Path(__file__).resolve().parents[1] / "scacchi/configs"), version_base=None
    ):
        config = load_config(compose(config_name="go9_katatf"))
    config.training.learning_rate = 5e-5
    config.model.aznet_kata_transformer.training_kernel = "fused_bf16"
    config.selfplay.search.binned_thompson.network_kernel = "int8"
    env = make_env(config.env.id, config.env.board_size)
    ref_model, ref_opt = model_and_optimizer(config, env)
    checkpoint = args.checkpoint.resolve()
    restore(checkpoint, ref_model, ref_opt)
    signed_config = copy.deepcopy(config)
    signed_config.model.aznet_kata_transformer.training_kernel = args.candidate
    candidate, cand_opt = model_and_optimizer(signed_config, env)
    nnx.update(candidate, nnx.state(ref_model))
    nnx.update(cand_opt, nnx.state(ref_opt))
    start_step = int(ref_opt.step[...])
    initial_ref, initial_signed = array_dict(nnx.state(ref_opt)), array_dict(nnx.state(cand_opt))
    assert bitwise_equal(array_dict(nnx.state(ref_model)), array_dict(nnx.state(candidate)))
    assert bitwise_equal(initial_ref, initial_signed)
    batches, digest = fixed_batches(ref_model, config, env, args.steps)
    holdout = batches.pop()
    ref_step, ref_predict = comparison_steps(config)
    cand_step, cand_predict = comparison_steps(signed_config)

    def heldout():
        return drift(
            ref_predict(ref_model, ref_opt, holdout),
            cand_predict(candidate, cand_opt, holdout),
            np.asarray(holdout.policy_mask),
        )

    report = {
        "checkpoint": str(checkpoint),
        "optimizer_step_start": start_step,
        "reference_training": "fused_bf16",
        "candidate_training": args.candidate,
        "data_inference": "int8",
        "loss_order": ["policy", "value_binned", "q_binned"],
        "batch_size": config.training.batch_size,
        "seed": config.run.seed,
        "sample_sha256": digest,
        "steps": [],
        "initial_state_bitwise_equal": True,
        "heldout_before": heldout(),
    }
    print(f"Fixed {len(batches)} training batches and one holdout; optimizer step {start_step}.", flush=True)
    resumed = None
    replay_matches = []
    with tempfile.TemporaryDirectory(prefix="go9-int8-replay-") as directory:
        for i, batch in enumerate(batches, start=1):
            ref_before, cand_before = array_dict(nnx.state(ref_model)), array_dict(nnx.state(candidate))
            ref_losses, ref_grad = jax.block_until_ready(ref_step(ref_model, ref_opt, batch))
            cand_losses, cand_grad = jax.block_until_ready(cand_step(candidate, cand_opt, batch))
            if not np.isfinite(np.asarray([ref_losses, cand_losses])).all():
                raise FloatingPointError("nonfinite production losses")
            cand_state = array_dict(nnx.state(candidate))
            gradients = alignment(array_dict(ref_grad), array_dict(cand_grad))
            updates = alignment(array_dict(nnx.state(ref_model)), cand_state, ref_before, cand_before)
            if not updates["all"]["candidate_over_reference_norm"]:
                raise AssertionError("the signed training step made no parameter update")
            assert int(ref_opt.step[...]) == int(cand_opt.step[...]) == start_step + i
            report["steps"].append(
                {
                    "step": start_step + i,
                    "reference_losses": list(map(float, ref_losses)),
                    "int8_losses": list(map(float, cand_losses)),
                    "gradients": gradients,
                    "updates": updates,
                }
            )
            print(
                f"Step {i}  gradient cosine {gradients['all']['cosine']:.6f},"
                f" update cosine {updates['all']['cosine']:.6f}",
                flush=True,
            )
            if resumed is not None:
                replay_model, replay_opt = resumed
                replay_losses, _ = jax.block_until_ready(cand_step(replay_model, replay_opt, batch))
                replay_matches.append(
                    {
                        "step": start_step + i,
                        "losses": bool(np.array_equal(np.asarray(cand_losses), np.asarray(replay_losses))),
                        "model": bitwise_equal(cand_state, array_dict(nnx.state(replay_model))),
                        "optimizer": bitwise_equal(
                            array_dict(nnx.state(cand_opt)), array_dict(nnx.state(replay_opt))
                        ),
                    }
                )
            elif i == len(batches) // 2:
                with ocp.CheckpointManager(directory, options=_checkpoint_manager_options()) as manager:
                    maybe_save(
                        manager,
                        i,
                        candidate,
                        cand_opt,
                        jax.random.PRNGKey(config.run.seed),
                        signed_config,
                        0,
                        0,
                        force=True,
                    )
                    manager.wait_until_finished()
                resumed = model_and_optimizer(signed_config, env)
                restore(Path(directory) / str(i), *resumed)
                assert bitwise_equal(cand_state, array_dict(nnx.state(resumed[0])))
                assert bitwise_equal(array_dict(nnx.state(cand_opt)), array_dict(nnx.state(resumed[1])))
    report["heldout_after"] = heldout()
    ref_optimizer, signed_optimizer = array_dict(nnx.state(ref_opt)), array_dict(nnx.state(cand_opt))
    moment_keys = {p for p, v in ref_optimizer.items() if jnp.issubdtype(v.dtype, jnp.inexact)}
    report["optimizer_counter_parity"] = all(
        np.array_equal(v, signed_optimizer[p]) for p, v in ref_optimizer.items() if p not in moment_keys
    )
    report["optimizer_moment_change_alignment"] = alignment(
        {p: ref_optimizer[p] for p in moment_keys}, {p: signed_optimizer[p] for p in moment_keys},
        initial_ref, initial_signed,
    )["all"]
    report["checkpoint_replay"] = replay_matches
    report["checkpoint_replay_bitwise_equal"] = all(
        item["losses"] and item["model"] and item["optimizer"] for item in replay_matches
    )
    report["replayed_updates"] = len(batches) - len(batches) // 2
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(f"Wrote {args.output}", flush=True)
    if not report["checkpoint_replay_bitwise_equal"]:
        raise AssertionError("restoring the signed model/optimizer changed a subsequent fixed-data update")


if __name__ == "__main__":
    main()

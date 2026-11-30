"""Time the Go9 inference megakernel on full batches (also the target for Nsight Compute).

    PYTHONPATH=. python scripts/sm120_constraints/megakernel_eval.py --checkpoint <dir>/1099 [--boards 2048]
    python scripts/sm120_constraints/ncu_kernel.py kata_tf_board_int8_kernel_2h 20 -- \\
        python scripts/sm120_constraints/megakernel_eval.py --checkpoint <dir>/1099 --calls 8
"""
import argparse, time
from pathlib import Path
from scacchi.train import jax
import jax.numpy as jnp
import numpy as np
import orbax.checkpoint as ocp
from flax import nnx
from hydra import compose, initialize_config_dir
from scacchi.checkpoint import _checkpoint_manager_options
from scacchi.envs import make_env
from scacchi.network import build_model
from scacchi.types import load_config
from scacchi.native_binned.kata_tf import make_kata_tf_evaluator

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--checkpoint", type=Path, required=True, help="numbered checkpoint directory of a go9_katatf run")
parser.add_argument("--boards", type=int, default=2048)
parser.add_argument("--calls", type=int, default=64)
parser.add_argument("--kernel", default="int8")
args = parser.parse_args()
boards, calls, kernel = args.boards, args.calls, args.kernel
with initialize_config_dir(config_dir=str(Path("scacchi/configs").resolve()), version_base=None):
    config = load_config(compose(config_name="go9_katatf"))
env = make_env(config.env.id, config.env.board_size)
model = build_model(config, num_actions=env.num_actions, observation_shape=env.observation_shape, rngs=nnx.Rngs(config.run.seed))
ck = args.checkpoint.resolve()
with ocp.CheckpointManager(ck.parent, options=_checkpoint_manager_options(read_only=True)) as manager:
    result = manager.restore(int(ck.name), args=ocp.args.Composite(model=ocp.args.StandardRestore(nnx.state(model))))
nnx.update(model, result["model"])
# Random stones: the kernel's cost does not depend on the position.
obs = jnp.asarray(np.random.default_rng(0).random((boards, *env.observation_shape)) < 0.3)
evaluator = make_kata_tf_evaluator(model, kernel)

@jax.jit
def run(o):
    def body(i, c):
        p = evaluator(jnp.roll(o, i, axis=0))
        return c + jnp.sum(p.alpha_v) * 1e-9
    return jax.lax.fori_loop(0, calls, body, jnp.float32(0))

jax.block_until_ready(run(obs))
ts = []
for _ in range(4):
    t0 = time.perf_counter(); jax.block_until_ready(run(obs)); ts.append(time.perf_counter() - t0)
print(f"{kernel} megakernel, {boards} boards: {min(ts) / calls * 1e3:.3f} ms per call, {min(ts) / calls / boards * 1e6:.3f} us per board", flush=True)

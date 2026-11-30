"""Self-play time with the real network kernel and with the network replaced by constants.

The second number is everything self-play does besides evaluating the network: tree selection,
environment steps, backups and bookkeeping (the tree it searches differs, since beliefs are uniform).

    PYTHONPATH=. python scripts/sm120_constraints/selfplay_glue.py real --checkpoint <dir>/1099
    PYTHONPATH=. python scripts/sm120_constraints/selfplay_glue.py stub --checkpoint <dir>/1099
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
from scacchi.play import make_selfplay
from scacchi.types import load_config
from scacchi.native_binned import kata_tf

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("mode", choices=["real", "stub"])
parser.add_argument("--checkpoint", type=Path, required=True, help="numbered checkpoint directory of a go9_katatf run")
args = parser.parse_args()
stub = args.mode == "stub"
with initialize_config_dir(config_dir=str(Path("scacchi/configs").resolve()), version_base=None):
    config = load_config(compose(config_name="go9_katatf"))
config.selfplay.search.binned_thompson.network_kernel = "int8"
env = make_env(config.env.id, config.env.board_size)
model = build_model(config, num_actions=env.num_actions, observation_shape=env.observation_shape, rngs=nnx.Rngs(config.run.seed))
ck = args.checkpoint.resolve()
with ocp.CheckpointManager(ck.parent, options=_checkpoint_manager_options(read_only=True)) as manager:
    result = manager.restore(int(ck.name), args=ocp.args.Composite(model=ocp.args.StandardRestore(nnx.state(model))))
nnx.update(model, result["model"])
if stub:
    def fake(packed, observation, num_actions, atoms):
        b = observation.shape[0]
        # Depend on the observation so nothing is constant-folded away; values are uniform beliefs.
        z = jnp.sum(observation.astype(jnp.float32), axis=(1, 2, 3)) * 0.0
        return (jnp.zeros((b, num_actions), jnp.float32) + z[:, None], jnp.full((b, atoms), 1.0 / atoms, jnp.float32) + z[:, None],
                jnp.full((b, num_actions, atoms), 1.0 / atoms, jnp.float32) + z[:, None, None])
    kata_tf.apply_kata_tf = fake
selfplay = make_selfplay(env, config)
key = jax.random.PRNGKey(config.run.seed)
times = []
for it in range(5):
    key, k = jax.random.split(key)
    t0 = time.perf_counter(); jax.block_until_ready(selfplay(model, k)); times.append(time.perf_counter() - t0)
print(("network stubbed out" if stub else "real network") + f": self-play phases {np.round(times, 3).tolist()} s", flush=True)

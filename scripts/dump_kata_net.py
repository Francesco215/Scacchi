"""Write a packed KataTransformer and a batch of inputs as raw files for scripts/stress_kata_infer.cu.

    PYTHONPATH=. python scripts/dump_kata_net.py hex 5 400 /tmp/net_hex5        # random model, 5x5 Hex
    PYTHONPATH=. python scripts/dump_kata_net.py go_9x9 9 400 /tmp/net_go9

Small boards matter: most warps of the inference kernel have no rows there and run ahead of the busy
ones, which is where a missing barrier shows.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests"))
from scacchi.train import jax  # noqa: F401  (sets the XLA flags before JAX starts)
import numpy as np

import test_kata_fused as t
from scacchi.native_binned import kata_fused as kf

game, side, boards, out = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), Path(sys.argv[4])
out.mkdir(parents=True, exist_ok=True)
env, model = t._hex_model(side, seed=side, canonicalize=False, game=game)
packed = kf.pack_net(model)
if not packed.edges:
    raise SystemExit("this model's stem and heads cannot run inside the kernel")
obs = t._hex_observations(boards, side, seed=1) if game == "hex" else t._random_planes(boards, env.observation_shape, seed=1)
np.asarray(obs).astype(np.uint8).tofile(out / "obs.bin")
np.asarray(t._stem(model, obs)).view(np.uint16).tofile(out / "x.bin")
np.asarray(packed.w).tofile(out / "w.bin")
for name in ("tables", "trig", "aux"):
    np.asarray(getattr(packed, name), np.float32).tofile(out / f"{name}.bin")
(out / "meta.txt").write_text(
    f"{boards} {packed.cells} {packed.width} {packed.layers} {packed.ffn} {packed.obs_channels} {packed.actions} {packed.bins} "
    f"{packed.eps} {packed.qk_eps}\n")
print(f"wrote {out}: {boards} boards of {packed.cells} cells, {packed.actions} actions, {packed.obs_channels} planes")

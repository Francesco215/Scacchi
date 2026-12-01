"""Rewrite the config stored with each checkpoint into the per-network model layout. One-off.

The loader holds no translation code, so a checkpoint saved before `model` was split into one block per network
(`model.num_channels`, `model.transformer_heads`, ...) is rewritten on disk once:

    python scripts/rewrite_checkpoint_configs.py checkpoints --backup checkpoints/metadata_before_rewrite.tar
    python scripts/rewrite_checkpoint_configs.py checkpoints --restore checkpoints/metadata_before_rewrite.tar

What changes in each `<step>/meta/metadata` file:
  - `config.model` becomes `{"network": N, N: {...}}`, with every option of network N written out. An option the
    old config did not store gets the default it had then, so the rewritten file does not depend on today's defaults.
  - A config from before the nested sections (flat keys such as `env_id`) is first put into sections, keeping the
    fields the loader used to read. Its other flat keys were ignored by the loader and are not kept.
Nothing else is touched: settings outside `model` that the current code refuses are still refused.
Every original file goes into the backup tarball, which is verified before the first file is written.
"""
import argparse, hashlib, json, os, tarfile
from pathlib import Path

# The defaults of the flat ModelConfig that these files were saved under.
OLD_DEFAULTS = {
    "num_channels": 128, "num_layers": 6, "compute_dtype": "float32", "resnet_v2": True, "legacy_dirichlet_head_init": False,
    "dirichlet_head_parameterization": "log_concentration", "dirichlet_concentration_floor": None, "dirichlet_initial_concentration": None,
    "rezero_kernel_init": "variance_scaling", "bins": {"count": 9}, "fp8_training": False, "canonicalize_hex_color": True,
    "transformer_mid_channels": None, "transformer_ffn_channels": None, "transformer_heads": 4, "transformer_inner_blocks": 2,
    "transformer_qk_norm": True, "transformer_infer_chunk_size": 512, "transformer_training_kernel": "xla",
    "inkling_kv_heads": 2, "inkling_passes": 1, "inkling_gate_rank": 32, "inkling_layers_per_block": 2,
}
DIRICHLET_HEAD = {"parameterization": "dirichlet_head_parameterization", "concentration_floor": "dirichlet_concentration_floor", "initial_concentration": "dirichlet_initial_concentration"}
RESNET = {"channels": "num_channels", "blocks": "num_layers", "resnet_v2": "resnet_v2", "compute_dtype": "compute_dtype"}
BOARDLAW = {"channels": "num_channels", "blocks": "num_layers", "compute_dtype": "compute_dtype", "rezero_kernel_init": "rezero_kernel_init"}
KATA = {"compute_dtype": "compute_dtype", "fp8_training": "fp8_training", "canonicalize_hex_color": "canonicalize_hex_color", "bins": "bins"}
# For each network, its new option names and the old flat option each one was read from.
BLOCKS = {
    "aznet": RESNET,
    "aznet_dirichlet": {**RESNET, "fp8_training": "fp8_training", "dirichlet_head": DIRICHLET_HEAD},
    "aznet_binned": {**RESNET, "fp8_training": "fp8_training", "bins": "bins"},
    "aznet_kata_conv": {"channels": "num_channels", "blocks": "num_layers", **KATA},
    "aznet_kata_transformer": {
        "channels": "num_channels", "blocks": "num_layers", "mid_channels": "transformer_mid_channels", "ffn_channels": "transformer_ffn_channels",
        "heads": "transformer_heads", "inner_blocks": "transformer_inner_blocks", "qk_norm": "transformer_qk_norm",
        "infer_chunk_size": "transformer_infer_chunk_size", "training_kernel": "transformer_training_kernel", **KATA,
    },
    "aznet_inkling": {
        "channels": "num_channels", "blocks": "num_layers", "layers_per_block": "inkling_layers_per_block", "passes": "inkling_passes",
        "ffn_channels": "transformer_ffn_channels", "heads": "transformer_heads", "kv_heads": "inkling_kv_heads", "gate_rank": "inkling_gate_rank",
        "infer_chunk_size": "transformer_infer_chunk_size", **KATA,
    },
    "boardlaw": BOARDLAW,
    "boardlaw_dirichlet": {**BOARDLAW, "legacy_dirichlet_head_init": "legacy_dirichlet_head_init", "dirichlet_head": DIRICHLET_HEAD},
}


def sections_from_flat(raw: dict) -> dict:
    """The nested config that the loader used to build from a config saved before the sections existed."""
    sections = {
        "run": {"seed": raw.get("seed", 0), "max_num_iters": raw.get("max_num_iters", 400)},
        "env": {"id": raw.get("env_id", "go_9x9"), "board_size": raw.get("board_size")},
        "model": {"network": raw.get("network", "aznet"), "num_channels": raw.get("num_channels", 128), "num_layers": raw.get("num_layers", 6), "resnet_v2": raw.get("resnet_v2", True)},
        "selfplay": {"batch_size": raw.get("selfplay_batch_size", 1024), "max_num_steps": raw.get("max_num_steps", 256), "search": {"kind": "gumbel", "gumbel": {"num_simulations": raw.get("num_simulations", 32)}}},
        "training": {"batch_size": raw.get("training_batch_size", 4096), "learning_rate": raw.get("learning_rate", 0.001)},
        "eval": {"interval": raw.get("eval_interval", 5), "batch_size": raw.get("eval_batch_size", 16)},
        "logging": {"interval": raw.get("log_interval", 1), "wandb": {"enabled": raw.get("wandb_enabled", True), "project": raw.get("wandb_project", "scacchi-az")}},
        "checkpointing": {"max_to_keep": raw.get("ckpt_max_to_keep", 3), "save_interval_steps": raw.get("ckpt_save_interval_steps", 50)},
    }
    q_losses = {name: raw[name] for name in ("q_loss_weight_mode", "q_dir_kl_reduction") if name in raw}
    if q_losses:
        sections["training"]["losses"] = q_losses
    return sections


def known(name: str, value) -> bool:
    """Whether the flat ModelConfig had this option, with no sub-option it lacked."""
    return name in OLD_DEFAULTS and not (isinstance(value, dict) and set(value) - set(OLD_DEFAULTS[name]))


def is_rewritten(config: dict) -> bool:
    model = config.get("model")
    return isinstance(model, dict) and isinstance(model.get(model.get("network")), dict) and not (set(model) & set(OLD_DEFAULTS))


def rewrite(config: dict) -> dict:
    """The stored config with `model` in the per-network layout. The input is not modified."""
    config = json.loads(json.dumps(config))
    if not ("model" in config or "env" in config or "run" in config):
        config = sections_from_flat(config)
    model = dict(config.get("model") or {})
    network = model.pop("network", "aznet")
    old = {**OLD_DEFAULTS, **model}
    # A Dirichlet head saved before its parameterization was recorded is a legacy head; so is one whose config
    # carries a concentration floor or the retired density loss. This is what the loader used to infer.
    if "dirichlet_head_parameterization" not in model:
        retired_loss = "categorical_epsilon" in ((config.get("training") or {}).get("losses") or {})
        if network.endswith("_dirichlet") or retired_loss or model.get("dirichlet_concentration_floor") is not None:
            old["dirichlet_head_parameterization"] = "legacy"
    block = {new: ({inner: old[name] for inner, name in source.items()} if isinstance(source, dict) else old[source]) for new, source in BLOCKS[network].items()}
    # An option (or sub-option) the old config never had cannot be placed. Keep it in the block so the file is refused as before.
    block.update({name: value for name, value in model.items() if name not in block and not known(name, value)})
    config["model"] = {"network": network, network: block}
    return config


def metadata_files(root: Path) -> list[Path]:
    return sorted(Path(directory, "metadata") for directory, _, names in os.walk(root) if "metadata" in names and Path(directory).name == "meta")


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("root", type=Path, help="directory that holds the checkpoints")
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--backup", type=Path, help="tarball to save the original metadata files to before rewriting; must not exist")
    action.add_argument("--restore", type=Path, help="tarball written by --backup; puts the original metadata files back")
    args = parser.parse_args()
    root = args.root.resolve()

    if args.restore is not None:
        with tarfile.open(args.restore) as archive:
            members = archive.getmembers()
            for member in members:
                target = root / member.name
                data = archive.extractfile(member).read()
                mode = target.stat().st_mode & 0o777
                temporary = target.with_name("metadata.restoring")
                temporary.write_bytes(data)
                os.chmod(temporary, mode)
                os.replace(temporary, target)
        print(f"restored {len(members)} metadata files under {root}")
        return

    files = metadata_files(root)
    originals = {path: path.read_bytes() for path in files}
    pending = {}
    for path, data in originals.items():
        meta = json.loads(data)
        if json.dumps(meta).encode() != data:
            raise SystemExit(f"{path} is not in the JSON format this script writes back; nothing was changed")
        if not is_rewritten(meta["config"]):
            pending[path] = json.dumps({**meta, "config": rewrite(meta["config"])}).encode()
    print(f"{len(files)} metadata files under {root}: {len(pending)} to rewrite, {len(files) - len(pending)} already in the new layout")
    if not pending:
        return

    if args.backup.exists():
        raise SystemExit(f"{args.backup} already exists; a second backup would hold rewritten files. Nothing was changed.")
    with tarfile.open(args.backup, "x") as archive:
        for path in files:
            archive.add(path, arcname=str(path.relative_to(root)))
    with tarfile.open(args.backup) as archive:
        saved = {member.name: sha256(archive.extractfile(member).read()) for member in archive.getmembers()}
    if saved != {str(path.relative_to(root)): sha256(data) for path, data in originals.items()}:
        raise SystemExit(f"{args.backup} does not match the files on disk; nothing was changed")
    print(f"backed up {len(saved)} original files to {args.backup}")

    for path, data in pending.items():
        mode = path.stat().st_mode & 0o777
        temporary = path.with_name("metadata.rewriting")
        temporary.write_bytes(data)
        os.chmod(temporary, mode)
        os.replace(temporary, path)
    print(f"rewrote {len(pending)} files")


if __name__ == "__main__":
    main()

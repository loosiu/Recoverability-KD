#!/usr/bin/env python3
"""Resolve portable paths, select one GPU, and run the original training loop."""
import argparse
from contextlib import ExitStack
import json
import os
from pathlib import Path
import subprocess
import sys
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.release_utils import portable_config


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, default=ROOT / "configs/full.yaml")
    p.add_argument("--data-root", type=Path)
    p.add_argument(
        "--pretrained", type=Path, help="ImageNet ResNet-50-vd backbone weights"
    )
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--gpu", type=int, default=0, help="Physical nvidia-smi GPU index")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--resume", type=Path)
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="Resolve paths and validate inputs without allocating CUDA",
    )
    args = p.parse_args()
    cfg = portable_config(args.config, args.data_root, args.seed, args.output)
    if args.pretrained:
        cfg["model"]["pretrained"] = str(args.pretrained.resolve())
    for split in ("train", "val"):
        for key in ("ann_file", "image_root"):
            path = Path(cfg["data"][split][key])
            if not path.exists():
                raise FileNotFoundError(path)
    if not Path(cfg["model"]["pretrained"]).is_file():
        raise FileNotFoundError("Run tools/download_backbone.py or supply --pretrained")
    if args.dry_run:
        print(yaml.safe_dump(cfg, sort_keys=False))
        return
    from tools.gpu_runtime import acquire_locks, idle_uuid, cuda_ordinal

    with ExitStack() as stack:
        acquire_locks(stack, args.gpu)
        uuid = idle_uuid(args.gpu)
        env = dict(
            os.environ,
            CUDA_DEVICE_ORDER="PCI_BUS_ID",
            CUDA_VISIBLE_DEVICES=str(cuda_ordinal(uuid)),
            RECOVERABILITY_GPU_UUID=uuid,
        )
        output = Path(cfg["train"]["output_dir"])
        output.mkdir(parents=True, exist_ok=True)
        effective = output / "config.yaml"
        if effective.exists():
            if yaml.safe_load(effective.read_text()) != cfg:
                raise ValueError(
                    "Existing effective configuration differs; use a new output directory"
                )
        else:
            effective.write_text(yaml.safe_dump(cfg, sort_keys=False))
        command = [
            sys.executable,
            str(ROOT / "tools/train_engine.py"),
            "--config",
            str(effective),
        ]
        if args.resume:
            command += ["--resume", str(args.resume.resolve())]
        print(json.dumps(dict(gpu=args.gpu, uuid=uuid, output=str(output))), flush=True)
        subprocess.run(command, cwd=ROOT, env=env, check=True)


if __name__ == "__main__":
    main()

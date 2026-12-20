"""Portable configuration and Student checkpoint loading; no CUDA initialization."""

from pathlib import Path
import yaml

ROOT = Path(__file__).resolve().parents[1]


def portable_config(config, data_root=None, seed=None, output=None):
    with Path(config).open() as stream:
        cfg = yaml.safe_load(stream)
    if seed is not None:
        cfg["seed"] = int(seed)
    if output is not None:
        cfg["train"]["output_dir"] = str(Path(output).resolve())
    else:
        cfg["train"]["output_dir"] = str((ROOT / cfg["train"]["output_dir"]).resolve())
    for split in ("train", "val"):
        for key in ("ann_file", "image_root"):
            if data_root is None:
                cfg["data"][split][key] = str(
                    (ROOT / cfg["data"][split][key]).resolve()
                )
            else:
                relative = (
                    Path("annotations") / f"{split}.json"
                    if key == "ann_file"
                    else Path(split)
                )
                cfg["data"][split][key] = str(Path(data_root).resolve() / relative)
    pretrained = cfg["model"].get("pretrained")
    if isinstance(pretrained, str):
        cfg["model"]["pretrained"] = str((ROOT / pretrained).resolve())
    return cfg


def select_student_weights(state, weights="auto"):
    if weights not in ("auto", "ema", "model"):
        raise ValueError("weights must be auto, ema, or model")
    if weights == "ema" or (weights == "auto" and state.get("ema") is not None):
        if not state.get("ema") or "module" not in state["ema"]:
            raise ValueError("Requested EMA weights are absent")
        return state["ema"]["module"]
    if "model" not in state:
        raise ValueError("Expected a Student checkpoint with model or ema.module")
    return state["model"]


def load_student(checkpoint, config=None, weights="auto"):
    import copy
    import torch
    from models.detector import build_detector

    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    if config:
        with Path(config).open() as stream:
            cfg = yaml.safe_load(stream)
    else:
        cfg = copy.deepcopy(state["config"])
    options = dict(cfg["model"])
    options["pretrained"] = (
        False  # All detector weights are loaded below, no backbone download.
    )
    model = build_detector(options)
    model.load_state_dict(select_student_weights(state, weights), strict=True)
    model.eval()
    return model, cfg, list(state.get("category_ids", [0, 1, 2]))

#!/usr/bin/env python3
"""Joint temporal-Teacher/Student training; only Student validation/inference."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import random
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import torch
import numpy as np
from torch.utils.data import DataLoader

from detector.runtime import (
    load_config,
    seed_everything,
    seed_worker,
    make_dataset,
    make_loader,
    warmup_factor,
    evaluate,
    save_checkpoint,
)
from detector.training import ModelEMA, set_learning_rate, optimizer_summary
from temporal.data import TemporalDataset, temporal_collate
from temporal.system import TrainingSystem, move_batch


def dataset(config, training):
    if not training:
        return make_dataset(config, "val", False)
    options = dict(config["data"]["train"])
    options.update(image_size=tuple(config["data"]["image_size"]), training=True)
    return TemporalDataset(**options, **config["data"].get("augmentation", {}))


def atomic_torch_save(path, state):
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(state, temporary)
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(ROOT / "configs/full.yaml"))
    parser.add_argument("--resume", type=Path)
    args = parser.parse_args()
    config = load_config(args.config)
    device = torch.device("cuda:0")
    assert torch.cuda.device_count() == 1
    from tools.gpu_runtime import verify_allocated_pid
    import os

    allocation = torch.empty(1, device=device)
    identity = verify_allocated_pid(os.environ["RECOVERABILITY_GPU_UUID"])
    seed_everything(config["seed"])
    assert len(torch.cuda.get_rng_state_all()) == 1
    output = ROOT / config["train"]["output_dir"]
    if (output / "train.jsonl").exists() and not args.resume:
        raise FileExistsError("Existing training log; explicit resume required")
    output.mkdir(parents=True, exist_ok=True)
    system = TrainingSystem(config).to(device)
    optimizer = system.optimizer()
    (output / "cuda_identity.json").write_text(json.dumps(identity, indent=2) + "\n")
    ema = ModelEMA(
        system.student,
        **{k: v for k, v in config["train"]["ema"].items() if k != "enabled"},
    )
    train = dataset(config, True)
    val = dataset(config, False)
    loader = DataLoader(
        train,
        batch_size=config["train"]["batch_size"],
        shuffle=True,
        num_workers=config["train"]["workers"],
        collate_fn=temporal_collate,
        pin_memory=True,
        worker_init_fn=seed_worker,
    )
    val_loader = make_loader(
        val, config["train"]["batch_size"], config["train"]["workers"], False
    )
    settings = config["train"]
    step = 0
    best = -float("inf")
    start_epoch = 0
    if args.resume:
        state = torch.load(args.resume, map_location="cpu", weights_only=False)
        if state["config"] != config:
            raise ValueError("Resume config differs")
        system.student.load_state_dict(state["student"], strict=True)
        system.temporal.load_state_dict(state["temporal"], strict=True)
        system.teacher.load_state_dict(state["teacher"], strict=True)
        optimizer.load_state_dict(state["optimizer"])
        ema.load_state_dict(state["ema"])
        step = state["global_step"]
        best = state["best_AP50"]
        start_epoch = state["epoch"] + 1
        random.setstate(state["rng"]["python"])
        np.random.set_state(state["rng"]["numpy"])
        torch.set_rng_state(state["rng"]["torch"])
        torch.cuda.set_rng_state_all(state["rng"]["cuda"])
    print(
        json.dumps(
            dict(
                status="training",
                student_parameters=sum(p.numel() for p in system.student.parameters()),
                temporal_parameters=sum(
                    p.numel() for p in system.temporal.parameters()
                ),
                teacher_parameters=sum(p.numel() for p in system.teacher.parameters()),
                teacher_trainable_parameters=sum(
                    p.numel() for p in system.teacher.parameters() if p.requires_grad
                ),
                training_mode="joint_teacher_student_from_baseline_original_initialization",
                optimizer=optimizer_summary(optimizer),
                train_frames=len(train),
                val_frames=len(val),
            )
        ),
        flush=True,
    )
    started = time.monotonic()
    with (output / "train.jsonl").open("a", buffering=1) as stream:
        for epoch in range(start_epoch, settings["epochs"]):
            system.train()
            for iteration, batch in enumerate(loader):
                set_learning_rate(
                    optimizer,
                    settings["lr"],
                    warmup_factor(
                        step, settings["warmup_steps"], settings["warmup_factor"]
                    ),
                )
                optimizer.zero_grad(set_to_none=True)
                batch = move_batch(batch, device, settings["resize_sizes"])
                loss, components = system.loss(batch)
                if not bool(torch.isfinite(loss)):
                    raise RuntimeError("Nonfinite training loss")
                loss.backward()
                norm, teacher_norm = system.clip_gradients(settings["clip_grad_norm"])
                optimizer.step()
                ema.update(system.student)
                step += 1
                if step <= 5 or step % 10 == 0:
                    record = dict(
                        event="train",
                        epoch=epoch + 1,
                        iteration=iteration + 1,
                        global_step=step,
                        loss=float(loss.detach()),
                        gradient_norm=float(norm),
                        teacher_gradient_norm=float(teacher_norm),
                        lr=optimizer.param_groups[-1]["lr"],
                        elapsed_seconds=round(time.monotonic() - started, 2),
                        peak_gpu_MiB=round(
                            torch.cuda.max_memory_allocated() / 1024**2, 1
                        ),
                        **components,
                    )
                    line = json.dumps(record)
                    stream.write(line + "\n")
                    print(line, flush=True)
                    (output / "latest_step.json").write_text(line + "\n")
            metrics = evaluate(
                ema.module,
                val_loader,
                device,
                config["data"]["val"]["ann_file"],
                val.category_ids,
                output / "validation/latest",
                protocol=config["evaluation"]["protocol"],
            )
            metric = float(metrics["AP50"])
            improved = metric > best
            best = max(best, metric)
            record = dict(
                event="validation",
                epoch=epoch + 1,
                global_step=step,
                best_AP50=best,
                **metrics,
            )
            stream.write(json.dumps(record) + "\n")
            print(json.dumps(record), flush=True)
            (output / "validation" / f"epoch_{epoch+1:03d}_metrics.json").write_text(
                json.dumps(record, indent=2) + "\n"
            )
            save_checkpoint(
                output / "last.pth",
                system.student,
                None,
                None,
                config,
                epoch,
                step,
                best,
                val.category_ids,
                ema=ema,
            )
            if improved:
                save_checkpoint(
                    output / "best.pth",
                    system.student,
                    None,
                    None,
                    config,
                    epoch,
                    step,
                    best,
                    val.category_ids,
                    ema=ema,
                )
            atomic_torch_save(
                output / "teacher_last.pth",
                dict(
                    teacher=system.teacher.state_dict(),
                    temporal=system.temporal.state_dict(),
                    config=config,
                    epoch=epoch,
                    global_step=step,
                    training_mode="joint",
                ),
            )
            atomic_torch_save(
                output / "training_state.pth",
                dict(
                    student=system.student.state_dict(),
                    teacher=system.teacher.state_dict(),
                    temporal=system.temporal.state_dict(),
                    ema=ema.state_dict(),
                    optimizer=optimizer.state_dict(),
                    config=config,
                    epoch=epoch,
                    global_step=step,
                    best_AP50=best,
                    rng=dict(
                        python=random.getstate(),
                        numpy=np.random.get_state(),
                        torch=torch.get_rng_state(),
                        cuda=torch.cuda.get_rng_state_all(),
                    ),
                ),
            )
    (output / "completed.json").write_text(
        json.dumps(
            dict(
                epochs=settings["epochs"],
                global_step=step,
                best_AP50=best,
                finished_utc=datetime.now(timezone.utc).isoformat(),
            ),
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()

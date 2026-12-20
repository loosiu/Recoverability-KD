# Training and evaluation

## Canonical recipe

| Item | Setting |
|---|---|
| Initialization | ImageNet ResNet-50-vd for both modalities; detector heads initialized from scratch |
| Teacher | Trainable copy of initial Student; STF at P3/P4/P5 |
| Duration | 20 epochs |
| Batch size | 2 |
| Precision | FP32; AMP disabled |
| Optimizer | AdamW, LR 0.00025, weight decay 0.0001 |
| Backbone LR | 0.1× base LR |
| Warmup | 2,000 steps, start factor 0.001 |
| Gradient clipping | 0.1, Student and Teacher/STF groups clipped separately |
| Batch resizing | 448×576, 512×640 or 576×704, sampled on GPU after synchronized augmentation |
| Validation | 512×640, current pair only |
| Checkpoint | Best validation AP50, Student EMA |
| EMA | Decay 0.9999, warmups 2,000 |

TFD weight 1, CQD weight 5, correspondence auxiliary weight 0.1, selector auxiliary weight 0.1. KD terms are multiplied by the batch fraction with accepted references. The native loop is [`tools/train_engine.py`](../tools/train_engine.py); [`tools/train.py`](../tools/train.py) supplies portable paths and single-GPU allocation.

## Run

```bash
python tools/train.py --config configs/full.yaml --seed 0 --gpu 0 --output outputs/full_seed0
python tools/train.py --config configs/no_kd.yaml --seed 0 --gpu 1 --output outputs/no_kd_seed0
```

Repeat with seeds 1–4 using distinct output paths. `configs/tfd_only.yaml` and `configs/cqd_only.yaml` change only the KD weights. No-KD is the matched online pipeline with both KD losses set to zero; its Student receives detection supervision only. Additional Teacher execution, CPU/GPU resize placement and random-number consumption differ from a separately implemented standalone detector training loop, so use the **matched** baseline for component attribution. The two names do not denote different Student inference architectures.

The launcher checks input paths, uses a cooperative GPU lock, and refuses an occupied GPU. `--gpu` is a physical `nvidia-smi` index, not a remapped CUDA index. Each run exposes one CUDA device to the original loop. Distributed/multi-GPU training is not implemented.

```bash
python tools/train.py --config configs/full.yaml --seed 0 --gpu 0 \
  --output outputs/full_seed0 --dry-run
python tools/train.py --config configs/full.yaml --seed 0 --gpu 0 \
  --output outputs/full_seed0 --resume outputs/full_seed0/training_state.pth
```

Resume requires the identical effective configuration. `training_state.pth` includes both networks, optimizer, EMA, RNG and STF. `best.pth`/`last.pth` are Student checkpoints. `teacher_last.pth` contains final raw Teacher/STF weights and is not a validation-best EMA Teacher checkpoint.

For runs started before the code cleanup, use the run's saved configuration when resuming. The current presets omit inactive historical options, and the resume check compares configuration contents strictly:

```bash
python tools/train.py --config outputs/full_seed0/config.yaml --seed 0 --gpu 0 \
  --output outputs/full_seed0 --resume outputs/full_seed0/training_state.pth
```

## Student evaluation

```bash
python tools/evaluate.py --checkpoint outputs/full_seed0/best.pth \
  --data-root data/prepared --weights auto --output outputs/full_seed0/eval
```

`auto` selects Student EMA if present, or the deployment weights of an exported checkpoint. The benchmark reports AP25, AP50 and AP75 at its specified tiny-object scale ranges and maxDets=1000. Those thresholds do not equal COCO AP50–95. Do not relabel one as the other. `--split test` is available only if you separately supply a genuine `annotations/test.json` and `test/{visible,thermal}` tree; the canonical dataset preparation does not invent a test split.

## Single-pair inference

```bash
python tools/infer.py --checkpoint outputs/full_seed0/best.pth \
  --rgb /path/to/current_rgb.jpg --thermal /path/to/current_thermal.jpg \
  --threshold 0.3 --output outputs/demo
```

Predictions are saved as JSON and drawn on the current Thermal image. There is no temporal input at Student inference. CPU inference/evaluation is available with `--device cpu`.

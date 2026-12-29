# Recoverability-KD

**Recoverability-Guided Temporal Fusion for RGB–T Tiny Object Detection**  
SiWoo Kim, SungJu An, Jhonghyun An · Gachon University

[Project Page](https://loosiu.github.io/Recoverability-KD/) · [Pretrained Model](weights/README.md) · [Dataset](https://nnnnerd.github.io/RGBTDronePerson/)

A temporal Teacher transfers reference information to a current-pair Student through Selective Temporal Fusion and feature/query distillation. **Inference uses only the current RGB–Thermal pair.**

![Architecture](docs/assets/figures/architecture.webp)

## Installation

Python 3.9 · PyTorch 1.13.1 · torchvision 0.14.1 · CUDA 11.6

```bash
GIT_LFS_SKIP_SMUDGE=1 git clone https://github.com/loosiu/Recoverability-KD.git
cd Recoverability-KD
python3.9 -m venv .venv
source .venv/bin/activate
pip install torch==1.13.1+cu116 torchvision==0.14.1+cu116 --extra-index-url https://download.pytorch.org/whl/cu116
pip install -r requirements.txt
python tools/download_backbone.py
```

## Data

Download RGBTDronePerson from the [official dataset page](https://nnnnerd.github.io/RGBTDronePerson/) and extract it with the original filenames and annotations. See [data preparation](datasets/README.md) for the expected layout.

```bash
python tools/prepare_data.py --raw-root /path/to/RGBTDronePerson --output data/prepared
```

## Training

```bash
python tools/train.py --config configs/full.yaml --seed 0 --gpu 0 --output outputs/full_seed0
```

The default recipe jointly trains Teacher and Student for 20 epochs from ImageNet backbone initialization. The best Student EMA checkpoint is selected by validation AP50. `--gpu` selects a physical GPU and rejects occupied devices.

| Configuration | TFD | CQD |
|---|:---:|:---:|
| [`full.yaml`](configs/full.yaml) | ✓ | ✓ |
| [`no_kd.yaml`](configs/no_kd.yaml) | — | — |
| [`tfd_only.yaml`](configs/tfd_only.yaml) | ✓ | — |
| [`cqd_only.yaml`](configs/cqd_only.yaml) | — | ✓ |

All configurations use the same joint training pipeline. To resume, use the run's saved configuration:

```bash
python tools/train.py --config outputs/full_seed0/config.yaml --seed 0 --gpu 0 \
  --output outputs/full_seed0 --resume outputs/full_seed0/training_state.pth
```

## Evaluation and inference

The default example uses **Full (15%), seed 0**, with the validation-best Student EMA from epoch 20:

```bash
git lfs pull --include="weights/full/seed0.pth"
python tools/evaluate.py --checkpoint weights/full/seed0.pth --output outputs/full_seed0/eval

python tools/infer.py --checkpoint weights/full/seed0.pth \
  --rgb /path/to/current_rgb.jpg --thermal /path/to/current_thermal.jpg \
  --output outputs/demo
```

Add `--device cpu` for CPU inference or evaluation. **All five seeds of Full and matched No-KD**, with per-seed results and mean ± sample standard deviation, are available in [GitHub Releases](https://github.com/loosiu/Recoverability-KD/releases/tag/original-five-seed-v1). Seed 0 is a fixed usage example, not a substitute for the five-seed results.

## Code structure

```text
models/       Dual-stream RT-DETR, STF and distillation
engine/       Joint training system, optimizer and evaluation
datasets/     RGB–Thermal loaders and reference manifest
configs/      Training and ablation configurations
tools/        Data preparation, training, evaluation and inference
docs/         Project page
tests/        Correctness and checkpoint compatibility checks
```

STF: [`models/temporal/sampling.py`](models/temporal/sampling.py) · Distillation: [`models/temporal/distillation.py`](models/temporal/distillation.py) · Joint training: [`engine/system.py`](engine/system.py)

## Citation

```bibtex
@software{kim2026recoverabilitykd,
  author = {Kim, SiWoo and An, SungJu and An, Jhonghyun},
  title = {Recoverability-KD: Recoverability-Guided Temporal Fusion for RGB--T Tiny Object Detection},
  year = {2026},
  url = {https://github.com/loosiu/Recoverability-KD}
}
```

## Acknowledgments

Built on [RT-DETR](https://github.com/lyuwenyu/RT-DETR), distillation ideas from [V2I-DETR](https://arxiv.org/abs/2408.14051), external [MINIMA](https://github.com/LSXI7/MINIMA)/[RoMa](https://github.com/LSXI7/RoMa_minima), and the [RGBTDronePerson evaluator](https://github.com/NNNNerd/mmdet-rgbtdroneperson). Licensed under [Apache 2.0](LICENSE); upstream notices are in [third_party](third_party/README.md) and [NOTICE](NOTICE).

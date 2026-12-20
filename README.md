# Recoverability-KD

**Recoverability-Guided Temporal Fusion for RGB–T Tiny Object Detection**  
SiWoo Kim, SungJu An, Jhonghyun An · Gachon University

[Project Page](https://loosiu.github.io/Recoverability-KD/) · [Method](documentation/method.md) · [Figures](documentation/figures.md) · [Data](documentation/data.md) · [한국어](README_KO.md)

Recoverability-KD jointly trains a temporal Teacher and a current-pair Student. Selective Temporal Fusion (STF) reads reference features through two correspondence routes and combines them with a spatial selector. Feature and query distillation transfer Teacher representations to the Student. **Inference uses only the current RGB–Thermal pair.**

[![Overall architecture](docs/assets/figures/architecture.webp)](docs/assets/figures/architecture.pdf)

Manuscript under revision. [STF architecture and all manuscript figures](documentation/figures.md).

## Installation

Tested with Python 3.9, PyTorch 1.13.1, torchvision 0.14.1 and CUDA 11.6 on Linux.

```bash
git clone https://github.com/loosiu/Recoverability-KD.git
cd Recoverability-KD
python3.9 -m venv .venv
source .venv/bin/activate
pip install torch==1.13.1+cu116 torchvision==0.14.1+cu116 --extra-index-url https://download.pytorch.org/whl/cu116
pip install -r requirements.txt
python tools/download_backbone.py
```

The backbone download provides ImageNet initialization. Trained detector checkpoints are not yet publicly hosted; see [checkpoint availability and export](documentation/weights.md).

## Dataset

Download **RGBTDronePerson** from the authors' [official page](https://nnnnerd.github.io/RGBTDronePerson/): [Google Drive](https://drive.google.com/drive/folders/1Mi3NXQ-YG1iiIWkPbe3GQoDK68dARMN6?usp=sharing) / [Baidu](https://pan.baidu.com/s/10o8WMPPR7MxhpfgXBMNPQQ?pwd=rr7o) (code: `rr7o`). Keep the original filenames and Thermal-coordinate labels. The [data guide](documentation/data.md) describes the archive layout and reference selection.

```bash
python tools/prepare_data.py --raw-root /path/to/RGBTDronePerson --output data/prepared
```

The supplied manifest retains all 4,900 training pairs: 4,245 have accepted references and 655 use current information only. Dataset files are downloaded separately.

## Training

```bash
python tools/train.py --config configs/full.yaml --seed 0 --gpu 0 --output outputs/full_seed0
```

| Configuration | TFD | CQD |
|---|:---:|:---:|
| [`full.yaml`](configs/full.yaml) | ✓ | ✓ |
| [`no_kd.yaml`](configs/no_kd.yaml) | — | — |
| [`tfd_only.yaml`](configs/tfd_only.yaml) | ✓ | — |
| [`cqd_only.yaml`](configs/cqd_only.yaml) | — | ✓ |

All four configurations use the matched joint Teacher–Student training path. The released recipe trains for 20 epochs from ImageNet backbone initialization and selects Student EMA by validation AP50. `--gpu` selects a physical GPU; occupied devices are rejected. See [training settings and resume](documentation/training.md).

## Evaluation and inference

```bash
python tools/evaluate.py --checkpoint outputs/full_seed0/best.pth --output outputs/full_seed0/eval

python tools/infer.py --checkpoint outputs/full_seed0/best.pth \
  --rgb /path/to/current_rgb.jpg --thermal /path/to/current_thermal.jpg \
  --output outputs/demo
```

Use `--device cpu` for CPU evaluation or inference. Predictions use Student EMA when available. Existing Student checkpoints with disabled legacy model options remain supported.

## Qualitative results

[![Ground Truth, COXNet, Dual-stream RT-DETR and Ours](docs/assets/figures/qualitative-comparison.webp)](docs/assets/figures/qualitative-comparison.pdf)

Green: correct detections; orange: missed detections; red: false detections. [Distillation, reference-threshold and input comparisons](documentation/figures.md) are available with full-resolution images and original PDFs.

## Implementation

```text
detector/             Dual-stream RT-DETR, data loading, losses and evaluation
temporal/             STF, auxiliary supervision and TFD/CQD
reference_selection/  MINIMA matching and geometric reference screening
configs/              Full and distillation ablation configurations
tools/                Data preparation, training, evaluation and inference
tests/                CPU correctness and checkpoint compatibility tests
docs/                 Project page and manuscript figures
```

Start with [`temporal/system.py`](temporal/system.py) for joint training, [`sampling.py`](temporal/sampling.py) for STF, [`auxiliary.py`](temporal/auxiliary.py) for recoverability supervision, and [`distillation.py`](temporal/distillation.py) for TFD/CQD. The current-pair detector is [`detector/model.py`](detector/model.py).

## Tests

```bash
CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 python -m unittest discover -s tests -v
```

The [CPU workflow](.github/workflows/tests.yml) runs the same suite on GitHub. Source attribution and cleanup verification are documented in [provenance](documentation/provenance.md).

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

Built on [RT-DETR](https://github.com/lyuwenyu/RT-DETR), distillation ideas from [V2I-DETR](https://arxiv.org/abs/2408.14051), external [MINIMA](https://github.com/LSXI7/MINIMA)/[RoMa](https://github.com/LSXI7/RoMa_minima), and the [RGBTDronePerson evaluator](https://github.com/NNNNerd/mmdet-rgbtdroneperson). Code: [Apache 2.0](LICENSE). Upstream notices and separate dataset/model terms are retained in [NOTICE](NOTICE) and [third_party](third_party/).

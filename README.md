# Recoverability-KD

**Recoverability-Guided Temporal Fusion for RGB–T Tiny Object Detection**  
SiWoo Kim · SungJu An · Jhonghyun An  
School of Computing, Gachon University

[Project page](https://loosiu.github.io/Recoverability-KD/) · [Paper figures](#paper-figures) · [Method](documentation/method.md) · [Data](documentation/data.md) · [Training & inference](documentation/training.md) · [한국어 안내](README_KO.md)

*Manuscript under revision · Public model implementation and manuscript figures.*

Recoverability-KD trains a temporal Teacher and a current-pair Student together. Selective Temporal Fusion (STF) finds reference features through same-modality and complementary-modality correspondence routes. A spatial selector weights the two reads and a null option. Distillation transfers Teacher information to the Student, which uses **only the current RGB–Thermal pair at inference**.

[![Recoverability-KD overall architecture from the manuscript](docs/assets/figures/architecture.webp)](docs/assets/figures/architecture.pdf)

**Overall architecture.** A temporal Teacher learns from current and reference RGB–Thermal pairs. TFD and CQD transfer its representations to the current-pair Student. [Enlarge](docs/assets/figures/architecture@2x.webp) · [Original PDF](docs/assets/figures/architecture.pdf)

## Paper figures

The following figures are from the manuscript under revision. Original predictions, annotations and column labels are preserved; selected examples do not replace dataset-level evaluation. See the [figure gallery](documentation/figures.md) for all six figures and original PDFs.

### Current and reference pairs

[![Reference and current RGB–Thermal pairs with varying viewpoint and scene content](docs/assets/figures/reference-current.webp)](docs/assets/figures/reference-current@2x.webp)

Reference pairs can retain useful evidence or have substantially different scene content. These are input examples, not alignment results. [Original PDF](docs/assets/figures/reference-current.pdf)

### Selective Temporal Fusion

[![RGB and Thermal-guided correspondence routes with bilinear sampling and a three-way spatial selector](docs/assets/figures/stf.webp)](docs/assets/figures/stf@2x.webp)

Both routes read the same reference RGB feature tensor at different locations. One spatial selector controls the two reads and the null option before residual fusion. The Thermal branch is symmetric. [Original PDF](docs/assets/figures/stf.pdf) · [Implementation](temporal/sampling.py)

### Qualitative detector comparison

[![Ground Truth, COXNet, Dual-stream RT-DETR and Ours detections on RGBTDronePerson](docs/assets/figures/qualitative-comparison.webp)](docs/assets/figures/qualitative-comparison@2x.webp)

**Ground Truth → COXNet → Dual-stream RT-DETR → Ours.** Green: correct detections; orange: missed detections; red: false detections. [Original PDF](docs/assets/figures/qualitative-comparison.pdf)

### Distillation comparison

[![Ground Truth, No distillation, TFD only, CQD only and TFD plus CQD](docs/assets/figures/qualitative-distillation.webp)](docs/assets/figures/qualitative-distillation@2x.webp)

**Ground Truth → No distillation → TFD only → CQD only → TFD+CQD.** Selected scenes illustrate the four training settings. [Original PDF](docs/assets/figures/qualitative-distillation.pdf)

### Reference-screening thresholds

[![Ground Truth, Dual-stream RT-DETR and Ours with 15 percent, 12 percent and 10 percent reference-screening thresholds](docs/assets/figures/qualitative-threshold.webp)](docs/assets/figures/qualitative-threshold@2x.webp)

**Ground Truth → Dual-stream RT-DETR → Ours (15%) → Ours (12%) → Ours (10%).** These percentages refer to reference screening during training, not detection-score thresholds. [Original PDF](docs/assets/figures/qualitative-threshold.pdf)

## Quick start

Tested research runtime: Linux, Python 3.9, PyTorch 1.13.1 + CUDA 11.6, torchvision 0.14.1. The CPU tests do not require a GPU. Install PyTorch for your platform first, then the remaining dependencies:

```bash
git clone https://github.com/loosiu/Recoverability-KD.git
cd Recoverability-KD
python3.9 -m venv .venv
source .venv/bin/activate
pip install torch==1.13.1+cu116 torchvision==0.14.1+cu116 --extra-index-url https://download.pytorch.org/whl/cu116
pip install -r requirements.txt
python tools/download_backbone.py
```

## Dataset

Download **RGBTDronePerson** from the authors' [official page](https://nnnnerd.github.io/RGBTDronePerson/) using [Google Drive](https://drive.google.com/drive/folders/1Mi3NXQ-YG1iiIWkPbe3GQoDK68dARMN6?usp=sharing) or [Baidu Netdisk](https://pan.baidu.com/s/10o8WMPPR7MxhpfgXBMNPQQ?pwd=rr7o) (code: `rr7o`). Full dataset files and GT annotation files stay outside this repository; selected manuscript figures are included above.

Extract the files under one dataset root. The preparation script accepts the original `visible/images` and `infrared/images` layout below, as well as `train/{visible,thermal}` and `val/{visible,thermal}`. Preserve filenames and Thermal-coordinate labels; the reference manifest expects training images `00000.jpg`–`04899.jpg` and validation images `04900.jpg`–`06124.jpg`.

```text
RGBTDronePerson/
├── train_thermal.json
├── val_thermal.json
├── visible/images/
│   ├── train/
│   └── val/
└── infrared/images/
    ├── train/
    └── val/
```

The [data guide](documentation/data.md) documents reference selection and the original split. Prepare local image links and annotations, then train or evaluate:

```bash
python tools/prepare_data.py --raw-root /path/to/RGBTDronePerson --output data/prepared
python tools/train.py --config configs/full.yaml --seed 0 --gpu 0 --output outputs/full_seed0
python tools/evaluate.py --checkpoint outputs/full_seed0/best.pth --output outputs/full_seed0/evaluation
python tools/infer.py --checkpoint outputs/full_seed0/best.pth \
  --rgb /path/to/current_rgb.jpg --thermal /path/to/current_thermal.jpg --output outputs/demo
```

`best.pth` is selected by validation AP50 using Student EMA weights. `--resume outputs/full_seed0/training_state.pth` resumes training with the same configuration; deployment-only exports are not training states. A GPU is checked for existing work before a training run begins.

## What is included

- Faithful STF, known-transform auxiliary supervision, TFD and query-replay CQD implementation in [`temporal/`](temporal/).
- Dual-stream RT-DETR, its adapted upstream components and benchmark evaluation in [`dyfclt/`](dyfclt/). The historical namespace is retained for checkpoint compatibility.
- Full / No-KD / TFD-only / CQD-only [configurations](configs/), a portable single-GPU training launcher, evaluation and inference.
- An exact [4,900-row reference manifest](data/reference_manifest.csv): 4,245 with references, 655 current-only; **all current images remain in training**.
- [Reference selection code](reference_selection/) and the metadata needed to recreate the training input.
- A standalone academic project page in [`docs/`](docs/).

## Code map

| Component | Source |
|---|---|
| Joint Teacher–Student system | [`temporal/system.py`](temporal/system.py) |
| STF correspondence, bilinear reading, three-way selection | [`temporal/sampling.py`](temporal/sampling.py) |
| Known-transform auxiliary supervision | [`temporal/auxiliary.py`](temporal/auxiliary.py) |
| TFD and query-replay CQD | [`temporal/distillation.py`](temporal/distillation.py) |
| Current-pair detector and dual-stream encoder | [`dyfclt/model.py`](dyfclt/model.py), [`dyfclt/dual_encoder.py`](dyfclt/dual_encoder.py) |
| Training / evaluation / prediction | [`tools/`](tools/) |

## Reproduction checks

```bash
CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 python -m unittest discover -s tests -v
```

See [provenance](documentation/provenance.md) for exact source hashes and attribution. The original model and loss code is retained; release wrappers resolve local paths and package data preparation. A full new 20-epoch reproduction through the portable wrapper has not been run as part of packaging.

This is a model-code release. Raw datasets, experiment logs and unpublished manuscript drafts are not included. Trained weights are not committed to Git; see [weights and exports](documentation/weights.md) for the checkpoint format and availability.

## Acknowledgments and license

This implementation builds on [RT-DETR](https://github.com/lyuwenyu/RT-DETR), distillation ideas from [V2I-DETR](https://arxiv.org/abs/2408.14051), external [MINIMA](https://github.com/LSXI7/MINIMA)/[RoMa](https://github.com/LSXI7/RoMa_minima), and the [QFDet/RGBTDronePerson evaluator](https://github.com/NNNNerd/mmdet-rgbtdroneperson). The code is distributed under [Apache 2.0](LICENSE), with upstream notices in [NOTICE](NOTICE) and [third_party/](third_party/). Dataset and external model licenses apply separately.

```bibtex
@software{kim2026recoverabilitykd,
  author = {Kim, SiWoo and An, SungJu and An, Jhonghyun},
  title = {Recoverability-KD: Recoverability-Guided Temporal Fusion for RGB--T Tiny Object Detection},
  year = {2026},
  url = {https://github.com/loosiu/Recoverability-KD}
}
```

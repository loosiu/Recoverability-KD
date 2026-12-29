# Pretrained model

The default example is **Full (15%), seed 0**, using the validation-AP50-selected Student EMA at epoch 20. Inference requires only the current RGB–Thermal pair.

| Model | Seed | Selected epoch | Tiny1 AP50 | All-size AP50 | Download |
|---|---:|---:|---:|---:|---|
| Full: TFD + CQD, 15% | 0 | 20 | 35.38 | 59.33 | [seed0.pth](full/seed0.pth) |

Seed 0 is the first seed and is retained as the default usage example. It does not represent the five-seed mean.

## All seeds and results

**Full and matched No-KD, seeds 0–4 (ten checkpoints)** are available in [GitHub Releases](https://github.com/loosiu/Recoverability-KD/releases/tag/original-five-seed-v1). The release includes every seed's selected epoch and performance, plus the five-seed mean and sample standard deviation.

- [Full-precision per-seed results](https://github.com/loosiu/Recoverability-KD/releases/download/original-five-seed-v1/per_seed_metrics.csv)
- [Five-seed mean and sample standard deviation](https://github.com/loosiu/Recoverability-KD/releases/download/original-five-seed-v1/summary_metrics.csv)

These are the original-supervision checkpoints for the historical 4,900/1,225 train/validation protocol. Validation also informed original checkpoint and threshold selection. Retrospective-holdout models and revised-loss experiments are separate.

## Download and use

The default file uses Git LFS and is about 325 MiB:

```bash
GIT_LFS_SKIP_SMUDGE=1 git clone https://github.com/loosiu/Recoverability-KD.git
cd Recoverability-KD
git lfs pull --include="weights/full/seed0.pth"
python tools/evaluate.py --checkpoint weights/full/seed0.pth --output outputs/full_seed0_eval
```

Other checkpoints can be downloaded directly from the Release assets and passed to the same evaluation command. Files contain the Student deployment weights and portable configuration; Teacher, optimizer and RNG states are excluded.

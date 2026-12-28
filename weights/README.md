# Student checkpoints

Best validation-AP50 Student **EMA** weights for all five seeds of the Full 15% method and its matched no-KD control. Each file preserves the source tensors exactly in FP32 and loads with the public implementation. Teacher, optimizer, RNG and local machine paths are excluded.

These weights correspond to the historical 4,900/1,225 train/validation protocol. They are separate from the retrospective holdout models; validation was also used during historical checkpoint/threshold development. A single seed is not the five-seed mean.

The files use Git LFS. To clone the source without downloading every checkpoint:

```bash
GIT_LFS_SKIP_SMUDGE=1 git clone https://github.com/loosiu/Recoverability-KD.git
cd Recoverability-KD
git lfs pull --include="weights/full/seed0.pth"
python tools/evaluate.py --checkpoint weights/full/seed0.pth --output outputs/full_seed0_eval
```

Use `git lfs pull --include="weights/**/*.pth"` to download all ten files. See [manifest.json](manifest.json) for exact per-seed metrics, selected epochs, source/export SHA256 and protocol; [SHA256SUMS](SHA256SUMS) checks the downloaded files. Approximate file size is 325 MiB each.

## Full: TFD + CQD, 15%

| Seed | Best epoch | AP50 tiny1 | AP50 all | Checkpoint |
|---:|---:|---:|---:|---|
| 0 | 20 | 35.38 | 59.33 | [seed0.pth](full/seed0.pth) |
| 1 | 17 | 34.78 | 59.47 | [seed1.pth](full/seed1.pth) |
| 2 | 18 | 35.34 | 59.54 | [seed2.pth](full/seed2.pth) |
| 3 | 19 | 34.37 | 59.61 | [seed3.pth](full/seed3.pth) |
| 4 | 20 | 29.65 | 59.32 | [seed4.pth](full/seed4.pth) |

## Matched no KD

| Seed | Best epoch | AP50 tiny1 | AP50 all | Checkpoint |
|---:|---:|---:|---:|---|
| 0 | 20 | 31.62 | 59.49 | [seed0.pth](no_kd/seed0.pth) |
| 1 | 20 | 35.14 | 59.70 | [seed1.pth](no_kd/seed1.pth) |
| 2 | 20 | 34.14 | 59.35 | [seed2.pth](no_kd/seed2.pth) |
| 3 | 19 | 34.92 | 59.14 | [seed3.pth](no_kd/seed3.pth) |
| 4 | 19 | 34.43 | 59.11 | [seed4.pth](no_kd/seed4.pth) |

The no-KD files contain the current-pair Student from the matched joint-training control, with both distillation losses disabled; teacher computation remained active in that training pipeline. All released deployment models use only the current RGB–Thermal pair.

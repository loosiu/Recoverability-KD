# Student checkpoints

All five seeds (**0–4**) of **Full (TFD + CQD, 15%)** and the **matched No-KD control** are available below. Each file contains the validation-AP50-selected Student EMA, with its original FP32 tensor values preserved. All models use only the current RGB–Thermal pair at inference.

These ten files reproduce the paper's **original-supervision, historical 4,900/1,225 train/validation results**. They are separate from retrospective-holdout models and the revised-loss experiments started on December 29, 2026. Revised-training checkpoints, if released, will be identified separately. Validation also informed the original checkpoint and threshold selection.

## Download and evaluate

Each checkpoint is about **325 MiB**; all ten total about **3.18 GiB**. Install Git LFS, then clone without downloading every model:

```bash
GIT_LFS_SKIP_SMUDGE=1 git clone https://github.com/loosiu/Recoverability-KD.git
cd Recoverability-KD
git lfs pull --include="weights/full/seed0.pth"
python tools/evaluate.py --checkpoint weights/full/seed0.pth --output outputs/full_seed0_eval
```

To download all ten checkpoints and verify their checksums:

```bash
git lfs pull --include="weights/full/*.pth,weights/no_kd/*.pth"
(cd weights && sha256sum -c SHA256SUMS)
```

## Per-seed results

AP values below are percentages on the historical validation split. Each row is a single run, not the five-seed mean. Selection uses all-size validation AP50; every seed is included.

### Matched No-KD

| Seed | Selected epoch | Tiny1 AP50 | All-size AP50 | Checkpoint |
|---:|---:|---:|---:|---|
| 0 | 20 | 31.62 | 59.49 | [seed0.pth](no_kd/seed0.pth) |
| 1 | 20 | 35.14 | 59.70 | [seed1.pth](no_kd/seed1.pth) |
| 2 | 20 | 34.14 | 59.35 | [seed2.pth](no_kd/seed2.pth) |
| 3 | 19 | 34.92 | 59.14 | [seed3.pth](no_kd/seed3.pth) |
| 4 | 19 | 34.43 | 59.11 | [seed4.pth](no_kd/seed4.pth) |

### Full: TFD + CQD, 15%

| Seed | Selected epoch | Tiny1 AP50 | All-size AP50 | Checkpoint |
|---:|---:|---:|---:|---|
| 0 | 20 | 35.38 | 59.33 | [seed0.pth](full/seed0.pth) |
| 1 | 17 | 34.78 | 59.47 | [seed1.pth](full/seed1.pth) |
| 2 | 18 | 35.34 | 59.54 | [seed2.pth](full/seed2.pth) |
| 3 | 19 | 34.37 | 59.61 | [seed3.pth](full/seed3.pth) |
| 4 | 20 | 29.65 | 59.32 | [seed4.pth](full/seed4.pth) |

No-KD is the Student from the matched joint-training control with TFD and CQD disabled. Teacher computation was retained in that control, but no distillation signal was passed to Student.

Each portable file includes the deployment model, relative-path configuration, category IDs and provenance. It excludes Teacher weights, optimizer state, RNG state and local machine paths. See [manifest.json](manifest.json) for exact per-seed metrics, source/export SHA256 and selection policies; [SHA256SUMS](SHA256SUMS) for checksums; and [verification.json](verification.json) for export/loading verification. No weights were reselected for this release.

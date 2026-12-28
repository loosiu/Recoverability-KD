# Full model

The released model is the **Full 15% method, seed 0**: the best validation-AP50 Student **EMA** checkpoint, selected at **epoch 20**. It preserves the source tensors exactly in FP32 and uses only the current RGB–Thermal pair at inference. Teacher, optimizer, RNG state and local machine paths are excluded.

| Model | Seed | Selected epoch | AP50 tiny1 | AP50 all | Download |
|---|---:|---:|---:|---:|---|
| Full: TFD + CQD, 15% | 0 | 20 | 35.38 | 59.33 | [seed0.pth](full/seed0.pth) |

These are this checkpoint's historical validation results, not the paper's five-seed mean. The model uses the historical 4,900/1,225 train/validation protocol; validation also informed historical checkpoint/threshold development. This is separate from the retrospective holdout models.

## Download and use

The checkpoint uses Git LFS and is about 325 MiB. Install Git LFS, then run:

```bash
GIT_LFS_SKIP_SMUDGE=1 git clone https://github.com/loosiu/Recoverability-KD.git
cd Recoverability-KD
git lfs pull --include="weights/full/seed0.pth"
python tools/evaluate.py --checkpoint weights/full/seed0.pth --output outputs/full_seed0_eval
```

Verify the downloaded file from the `weights` directory:

```bash
cd weights
sha256sum -c SHA256SUMS
```

See [manifest.json](manifest.json) for the exact metrics, selected epoch, source/export SHA256 and protocol, and [verification.json](verification.json) for the tensor, loading and forward-equivalence checks.

# Checkpoints and release assets

ImageNet backbone weights are downloaded by `python tools/download_backbone.py` from the upstream RT-DETR storage release. They are initialization weights, not trained Recoverability-KD detector weights.

Trained detector weights are too large for ordinary Git files and are not embedded in the source repository. **No trained-weight download URL is advertised until a corresponding GitHub Release asset is actually available.**

To produce an EMA-only public Student checkpoint from a completed run:

```bash
python tools/export_student.py --checkpoint outputs/full_seed0/best.pth \
  --output /path/to/release_assets/recoverability_kd_15_seed0_student.pth
```

The export preserves the source configuration (including input resolution and KD recipe), EMA tensors and category IDs, while replacing machine-specific paths and removing optimizer/RNG state. Its JSON sidecar records source/export SHA-256, epoch and seed. The export itself does not establish that its source was a validation-best checkpoint; source selection is labeled unspecified. Use the completed run's validation records to document that claim separately. The exported file can be used directly by `tools/evaluate.py` and `tools/infer.py`. A Student deployment file does not contain the temporal Teacher or support training resume.

To share an actual Teacher diagnostic checkpoint, publish the raw Teacher/STF artifact separately and label its epoch and selection protocol. Do not describe `teacher_last.pth` as a validation-best Student/EMA artifact.

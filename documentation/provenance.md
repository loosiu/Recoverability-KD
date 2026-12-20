# Source provenance

The public release contains the Dual-stream RT-DETR detector (`detector/`), STF and distillation (`temporal/`), reference selection, and reproducible entry points. Current implementation file hashes are recorded in [`source_sha256.json`](source_sha256.json).

## Release cleanup

The [pre-cleanup source snapshot](https://github.com/loosiu/Recoverability-KD/tree/bf46fe0c2a290d2fb14c4e311cb35cc060969f5f) preserves the original experiment implementation and its file hashes. The cleaned release removes inactive DFCA/SSE/FRef branches, spectral-analysis utilities, mask-loss code, unused training helpers and obsolete options. The historical package is renamed to `detector/`, and the training engine is `tools/train_engine.py`. Owned Python code is consistently formatted; upstream vendor source is retained.

Validation compared the original and cleaned detector on CPU with seeds 0, 1 and 2: initialization tensors, state-dict keys, parameter order, RNG state, predicted logits/boxes, detection losses, gradients and optimizer groups matched exactly. The existing trained Student EMA export loaded strictly and produced identical logits/boxes. These are functional cleanup checks, not additional training runs or a claim of new benchmark results. A full 20-epoch rerun of the packaged entry point is not part of release validation.

Old checkpoint dictionaries are accepted when their legacy model modules were disabled. Enabled alternative architectures are rejected rather than silently changed. Detector checkpoint state keys and serialized training-state fields are preserved. KD and auxiliary execution order is retained, including matched No-KD controls.

## Upstream basis

- **RT-DETR:** [lyuwenyu/RT-DETR](https://github.com/lyuwenyu/RT-DETR), revision `29320b6fd828f8e0987a71426cf2d961b09dfed7`. Backbone/encoder/decoder/matching/criterion adaptations retain headers. Changes include explicit construction without registry decorators and local packaging. Apache 2.0.
- **Evaluation:** official [QFDet/RGBTDronePerson](https://github.com/NNNNerd/mmdet-rgbtdroneperson) tiny-object evaluator with the COCO API evaluator ancestry. See [third_party/README.md](../third_party/README.md), Apache 2.0 and COCO Simplified BSD notices.
- **Distillation:** TFD/CQD ideas from [V2I-DETR](https://arxiv.org/abs/2408.14051), with local Student query-replay adaptation. This repository does not claim that the entire distillation framework is newly invented.
- **Reference matching:** external [MINIMA](https://github.com/LSXI7/MINIMA) and [RoMa_minima](https://github.com/LSXI7/RoMa_minima), frozen pretrained matcher; no matcher fine-tuning by Recoverability-KD.

The project website uses original HTML/CSS/SVG assets and the authors' supplied manuscript figures. The figures include selected RGBTDronePerson examples; their original PDFs and lossless web previews are documented in the [figure gallery](figures.md). Full dataset files, GT annotation files, unpublished manuscript drafts, private reviewer correspondence and lab-specific run directories are not part of the public source release.

The publication-page layout follows the visual references [SafeDrive](https://spa-junghokim.github.io/SafeDrive-Page/) and [Nerfies](https://nerfies.github.io/). It uses original page code and the authors' own text/figures; reference-site research content and lab logos are not copied.

# Source provenance

The `dyfclt/` and `temporal/` packages and `tools/train_v2i.py` were copied unchanged from the completed experiment source snapshot. [`source_sha256.json`](source_sha256.json) records the exact copied file hashes. New release-only entry points resolve paths, prepare references and expose evaluation/inference without changing model mathematics. CPU tests cover correspondence composition, shared Value reads, null identity, synthetic supervision, detached KD targets, decoder query identity and initialization/gradient separation.

The retained `dyfclt` name is historical. Released presets use `architecture: dual_rtdetr`, `use_dfca: false`, `use_sse: false`, `use_fref: false`. Legacy modules are retained because model imports and checkpoint compatibility depend on the package layout; they are not contributions of the STF experiments.

## Upstream basis

- **RT-DETR:** [lyuwenyu/RT-DETR](https://github.com/lyuwenyu/RT-DETR), revision `29320b6fd828f8e0987a71426cf2d961b09dfed7`. Backbone/encoder/decoder/matching/criterion adaptations retain headers. Changes include explicit construction without registry decorators and local packaging. Apache 2.0.
- **Evaluation:** official [QFDet/RGBTDronePerson](https://github.com/NNNNerd/mmdet-rgbtdroneperson) tiny-object evaluator with the COCO API evaluator ancestry. See [third_party/README.md](../third_party/README.md), Apache 2.0 and COCO Simplified BSD notices.
- **Distillation:** TFD/CQD ideas from [V2I-DETR](https://arxiv.org/abs/2408.14051), with local Student query-replay adaptation. This repository does not claim that the entire distillation framework is newly invented.
- **Reference matching:** external [MINIMA](https://github.com/LSXI7/MINIMA) and [RoMa_minima](https://github.com/LSXI7/RoMa_minima), frozen pretrained matcher; no matcher fine-tuning by Recoverability-KD.

The project website uses original HTML/CSS/SVG assets and the authors' supplied manuscript figures. The figures include selected RGBTDronePerson examples; their original PDFs and lossless web previews are documented in the [figure gallery](figures.md). Full dataset files, GT annotation files, unpublished manuscript drafts, private reviewer correspondence and lab-specific run directories are not part of the public source release.

The publication-page layout follows the visual references [SafeDrive](https://spa-junghokim.github.io/SafeDrive-Page/) and [Nerfies](https://nerfies.github.io/). It uses original page code and the authors' own text/figures; reference-site research content and lab logos are not copied.

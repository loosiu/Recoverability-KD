# Manuscript figures

Figures supplied by the authors from the manuscript under revision. The project page presents the architecture, method and qualitative comparisons together. Click a preview to enlarge it; the original PDFs are also available below.

The PDFs are copied byte-for-byte. Web previews are lossless WebP exports with exterior white margins trimmed. No predictions, boxes, annotations or column labels are changed. Source filenames, PDF hashes and preview dimensions are recorded in [figures.json](figures.json). These are selected qualitative examples, not a replacement for dataset-level evaluation.

## Overall architecture

[![Overall architecture](../docs/assets/figures/architecture.webp)](../docs/assets/figures/architecture@2x.webp)

The temporal Teacher uses current and reference pairs during joint training. TFD and CQD transfer representations to a Student that uses only the current RGB–Thermal pair at inference.

[Original PDF](../docs/assets/figures/architecture.pdf) · [Method details](method.md)

## Current and reference examples

[![Reference RGB, Current RGB, Reference Thermal and Current Thermal](../docs/assets/figures/reference-current.webp)](../docs/assets/figures/reference-current@2x.webp)

The examples show different levels of overlap and changes in viewpoint or scene content. They illustrate the inputs, not a measured alignment improvement. Filename adjacency does not establish the elapsed time between captures.

[Original PDF](../docs/assets/figures/reference-current.pdf) · [Data and reference selection](data.md)

## Selective Temporal Fusion

[![Selective Temporal Fusion RGB branch](../docs/assets/figures/stf.webp)](../docs/assets/figures/stf@2x.webp)

The RGB route and Thermal-guided route locate reference RGB evidence. Both sample the same reference RGB Value tensor. A spatial selector weights the two reads and a null option; the weighted temporal feature is added residually. RGB and Thermal are processed symmetrically.

[Original PDF](../docs/assets/figures/stf.pdf) · [STF implementation](../temporal/sampling.py)

## Detector comparison

[![Detector comparison on RGBTDronePerson](../docs/assets/figures/qualitative-comparison.webp)](../docs/assets/figures/qualitative-comparison@2x.webp)

Columns, as labeled in the supplied figure: **Ground Truth → COXNet → Dual-stream RT-DETR → Ours**. The original legend identifies correct detections (green), missed detections (orange) and false detections (red).

[Original PDF](../docs/assets/figures/qualitative-comparison.pdf)

## Distillation comparison

[![Distillation comparison on RGBTDronePerson](../docs/assets/figures/qualitative-distillation.webp)](../docs/assets/figures/qualitative-distillation@2x.webp)

Columns: **Ground Truth → No distillation → TFD only → CQD only → TFD+CQD**. These selected examples compare training configurations; they do not establish that both losses outperform either single loss across the evaluation set.

[Original PDF](../docs/assets/figures/qualitative-distillation.pdf) · [Distillation implementation](../temporal/distillation.py)

## Reference-screening threshold comparison

[![Reference-screening threshold comparison on RGBTDronePerson](../docs/assets/figures/qualitative-threshold.webp)](../docs/assets/figures/qualitative-threshold@2x.webp)

Columns: **Ground Truth → Dual-stream RT-DETR → Ours (15%) → Ours (12%) → Ours (10%)**. These thresholds are support-area conditions for accepting training references, not detection-score thresholds. The public Full configuration and reference manifest use the 15% recipe, which also includes the additional geometric acceptance branch documented in the data guide.

[Original PDF](../docs/assets/figures/qualitative-threshold.pdf) · [Reference policy](data.md)

## Data attribution

The qualitative and input-example figures contain imagery from [RGBTDronePerson](https://nnnnerd.github.io/RGBTDronePerson/). Download the full dataset from its authors. The code license does not change the terms of external datasets; see the [data guide](data.md) and [source attribution](provenance.md).

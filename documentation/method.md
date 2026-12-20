# Method and implementation map

## Training and deployment

`temporal/system.py::TrainingSystem` initializes the current-pair Student from ImageNet backbone weights and deep-copies it into a trainable Teacher. Training jointly optimizes both detectors, STF and auxiliary losses. The Teacher is **not a frozen pretrained detector**. Student EMA is used for checkpoint selection and deployment.

The Teacher reads the current RGB–Thermal pair and an accepted reference pair. The Student reads the current pair only. A current-only sample still trains both current detectors; its temporal, KD and synthetic auxiliary terms are zero.

## Selective Temporal Fusion

Implemented in `temporal/sampling.py`, independently at P3, P4 and P5. RGB and Thermal are processed symmetrically with separate projections and selectors.

For the RGB branch:

1. **Same-modality route:** compare projected, normalized current RGB Query tokens with reference RGB Key tokens. Softmax similarities define a correspondence distribution.
2. **Complementary route:** connect current RGB → current Thermal → reference Thermal → reference RGB correspondence probabilities. Their matrix product defines a second distribution over reference RGB locations.
3. **Read features:** convert each distribution to expected coordinates, then bilinearly sample the **same reference RGB Value tensor** at the two coordinate sets. Thermal supplies correspondence evidence for the second route; its features are not substituted for RGB values.
4. **Select and fuse:** concatenate current RGB, the two sampled features and six matching statistics. One spatial selector predicts three softmax weights: same-modality / complementary / null. The first two weight the sampled features; the null weight contributes zero temporal residual. Apply a bias-free 1×1 convolution to the sum and add it to current RGB.

Keys use a grid capped at 16×20, while queries retain each feature level's native spatial resolution. Bilinear feature reads use `grid_sample(..., align_corners=False)` with pixel-center coordinates. STF is feature-space sampling, not a claim of physical RGB–Thermal image registration.

## Auxiliary supervision

`temporal/auxiliary.py` constructs synthetic references using known isotropic scaling and translation. The correspondence target distributes continuous target coordinates over the **four neighboring key-grid cells with bilinear weights**, rather than rounding to one cell. Validity masks exclude unavailable reference areas.

Selector targets use detached, object-scale-normalized actual coordinate errors. The direct route is selected when valid and sufficiently accurate; otherwise the complementary route may be selected; otherwise null. Selector-supervision inputs are detached from the correspondence estimators. Synthetic auxiliary losses train STF without updating detector weights or Teacher batch-normalization buffers.

## Distillation adapted from V2I-DETR

`temporal/distillation.py` contains:

- **TFD:** GT-box Gaussian masks emphasize object regions; normalized-mask L1 matches detached Teacher Thermal P5 features with Student features. Only P5 is used by the released Full recipe.
- **CQD:** select Teacher current/reference queries, keep their corresponding Teacher decoded targets, and run an additional replay pass through the **same Student decoder** with Student current-image encoder memory. Match replayed decoded representations to detached Teacher targets. The ordinary Student inference queries are not replaced by Teacher queries.

These distillation ideas are adapted from [V2I-DETR](https://arxiv.org/abs/2408.14051). The separate query-replay pass is the local implementation and should not be described as an unchanged reproduction of every V2I-DETR operation.

## Objective

Student detection + Teacher detection + history fraction × (TFD + 5 CQD) + 0.1 correspondence auxiliary + 0.1 selector auxiliary.

The history fraction is the fraction of batch samples with accepted references. KD targets are detached; KD does not backpropagate into the Teacher. Teacher detection trains the Teacher and STF. No-KD disables both KD terms while retaining the matched online training execution path.

## Scope of contributions

The recoverability-oriented feature reader, complementary correspondence composition, spatial D/A/null selection and known-transform auxiliary training are implemented in `temporal/`. The RT-DETR backbone, hybrid encoder primitives, decoder, detection matching/losses and benchmark evaluator are adapted dependencies. The retained historical `dyfclt` namespace includes inactive legacy branches; all released presets explicitly disable DFCA/SSE/FRef.

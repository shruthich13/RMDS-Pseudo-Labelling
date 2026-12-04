# Can unlabelled pictures help? Self-training with confident pseudo-labels when only half of the training masks are kept

This repository holds one Colab notebook, `Shruthi-pseudo-labelling.ipynb`, which labels every pixel of a picture as background, person, car, chair or clock. It asks whether training pictures without masks can still help, when a first model labels them and only its confident pixels are kept.

## The question and the three arms

The training split is divided once, by a fixed seeded rule, into a labelled half and an unlabelled half. The masks of the unlabelled half are hidden from training and are used only to measure how good the pseudo-labels are. Validation and test pictures are never pseudo-labelled.

| Arm | Training targets | Seeds |
|---|---|---|
| labelled-only | the labelled half with its true masks; this model is also the teacher for its seed | 4601, 4602, 4603 |
| self-training | the labelled half with true masks plus the unlabelled half with the teacher's pseudo-labels; pixels below softmax confidence 0.9 are ignored (label 255) | 4601, 4602, 4603 |
| full-label reference | the whole training split with true masks (upper bound) | 4601, 4602, 4603 |

All arms use the same network, start weights for a given seed (ImageNet encoder), crop size, augmentation, loss weights, number of updates and selection rule. The self-training student is a fresh network, not the teacher trained further.

The four hypothesis clauses, and the result that would count against each, are listed at the top of the notebook. Stage L prints exactly one decision line for each clause with the same words, and prints INCONCLUSIVE when fewer than two seeds finished.

## Model and training recipe

- Encoder: torchvision MobileNetV2 with ImageNet weights. Its BatchNorm layers are frozen (running statistics and affine weights), and it learns at 0.1 times the head learning rate.
- Head: pyramid pooling over the last encoder map with bins 1, 2, 3 and 6 (adaptive averages computed from integral images), a 3x3 fusion, then one skip from the stride-4 encoder map. Every head block uses GroupNorm and Hardswish. Input side 320.
- Optimiser: RAdam with decoupled weight decay 0.0001 and a one-cycle learning-rate schedule (head peak 0.002, a quarter of the updates spent warming up, cosine decay). No gradient clipping.
- Loss: cross-entropy with class weights from the inverse square root of the labelled-half pixel share, normalised to mean 1 and capped at 4, the same in every arm. Ignored pixels (crowd regions, crop padding and low-confidence pseudo pixels) use label 255.
- Sampling: crops are anchored on a pixel of the rarest class present in the target (80% of crops, with a random offset), scale is drawn from 0.8 to 1.25 of the evaluation scale, and pictures whose target holds clock are drawn twice per pass.
- Precision: on CUDA the forward pass during training uses mixed precision with a gradient scaler (which skips a step whose gradients overflow), but the loss is always computed on float32 logits outside autocast. Validation and test scoring, pseudo-labelling, the reload check, the Gemini pictures and `paint_classes` all run in float32.
- Evaluation keeps the aspect ratio: the shorter side is resized to 320, the picture is padded to a multiple of 32, the padding is cropped from the logits, and the logits are resized back to the original size before scoring. Crowd regions are ignored.
- Selection: within each run I keep the epoch with the best two-epoch mean of validation fg4, counted only from the second half of training. The same rule is used in every arm and only the validation split is used. Each kept checkpoint is scored once on the test split. The deployed model is the completed run with the highest validation fg4.

## Data placement

Put `RMDS_segmentation_dataset_semA_2026.zip` next to the notebook or in `/content`; an extracted folder with `annotations.json` and `images/` also works. Put the ten Gemini pictures in `gemini/` with `gemini/prompts.txt`, or upload `Gemini-images.zip`. On Colab, stage A opens an upload box for anything it cannot find. If the Gemini pictures are still missing, stage O prints a skip message and the run still finishes.

## Running on Colab

1. Open the notebook in Google Colab and choose Runtime, Change runtime type, T4 GPU.
2. Upload the dataset zip and `Gemini-images.zip` to `/content`, or upload them when stage A asks.
3. Leave `"start_clean": true` in `KNOBS_JSON` and choose Runtime, Run all.
4. Read the stage G projection. If it says OVER BUDGET, lower `"epochs"` to the value it prints and Run all again.
5. If the session disconnects, set `"start_clean": false` and Run all again. Finished runs are reused, matched by a hash of the settings, the split manifest, the labelled half, the arm, the seed and (for self-training) the teacher.
6. Stage P downloads `selftrain_evidence.zip`. Also download the executed notebook.

Any setting can be replaced by an environment variable named `PL_` plus the key in capitals, for example `PL_EPOCHS=30` or `PL_WORKERS=0`.

## Run order

| Stage | What it does |
|---|---|
| A fetch | settings, stage board, finds the dataset and the Gemini pictures |
| B survey | decodes polygons and both RLE forms at original size, overlap and crowd rules, checks |
| C partition | near-duplicate screen, 70/15/15 split by duplicate group, labelled and unlabelled halves, manifest and hashes |
| D explore | training-split EDA: class shares and loss weights, object sizes, co-occurrence, picture shapes |
| E metrics | IoU, Dice, precision, recall, fg4 and fg3 from 5x5 counts, checked by hand; the paired bootstrap |
| F assemble | picture caches, network, crop feed |
| G pilot | timing of real calls and the projection against 115 minutes |
| H teachers | labelled-only arm |
| I pseudo | teacher pseudo-labels for the unlabelled half and their quality against the hidden masks |
| J students | self-training arm |
| K fulllabel | full-label reference arm |
| L verdict | arm tables, per-class tables, gap closed, bootstrap, hypothesis decisions |
| M segformer | pretrained SegFormer reference on the same test pictures |
| N reload | reload check and the `paint_classes` helper |
| O gemini | the Gemini pictures |
| P bundle | ledger, timings and the evidence zip |

## Runtime

The notebook was run once with Run all on a Colab Tesla T4 GPU, with the default settings (no PL_ variables). Stage G projected 47.6 minutes against the 115 minute budget. The three training stages took 824.6 s (H teachers), 830.9 s (J students) and 829.2 s (K fulllabel), about 41.4 minutes together for the nine runs (9 finished, 0 aborted), and stage P reported 42.60 minutes in total with a peak RAM of 4.33 GB. `selftrain_evidence.zip` holds 64 files in 21.73 MB, with only the deployed checkpoint `full_4601.pt` inside.

## What the run writes

The folder `selftrain_evidence/` holds:

- `figures/`: every figure, also shown inline
- `tables/`: the split manifest, settings used, pseudo-label quality, arm and per-class tables, bootstrap, decisions, reload check, Gemini pixel tables and run records
- `confusions/`: per-picture 5x5 confusion counts as `.npz` for validation and test, one file per run, plus the SegFormer reference
- `gemini_maps/`: class-id label maps (PNG) of the Gemini pictures
- `checkpoint/`: the deployed float32 checkpoint
- `ledger.txt`: the numbered one-line findings of every stage

`selftrain_evidence.zip` packs all of this. Work files (caches, every checkpoint, reload references) stay in `pl_work/`.

## Segmenting a new picture

After stage N has run, call:

```python
label_map = paint_classes("my_photo.jpg")
```

It returns a uint8 array at the original height and width with 0 background, 1 person, 2 car, 3 chair and 4 clock. It also accepts a PIL picture or an RGB array, and it runs in float32.

## Reproducibility

The settings text, the split seed (4690) and the arm seeds fix the split, the two halves, the crops and the start weights. Stage C prints the split manifest hash and the labelled-half hash. Package versions are in `requirements.txt`. Mixed precision and GPU kernels are not bit-exact from one session to the next, so a rerun can differ slightly; the reload check prints how many pixels differ between each reloaded checkpoint and the model in memory.

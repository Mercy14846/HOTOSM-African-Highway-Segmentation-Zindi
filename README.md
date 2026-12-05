# HOTOSM African Highway Segmentation — Zindi

Road-centreline extraction from 256×256 aerial tiles →
`MULTILINESTRING` in tile pixel coordinates.
Challenge: <https://zindi.world/competitions/hotosm-african-highway-segmentation>
(closes **13 Dec 2026**).

## Compliance (read first)

- **No test labels, ever.** Per Zindi staff (2 Dec 2026): obtaining or reconstructing
  road labels for test imagery from any source (OSM, Overture, Google, etc.) is
  prohibited, for matching *or* training/fine-tuning, even if openly licensed.
  This repo never downloads OSM or any vector data for test areas.
- Training data: competition `Train` only, plus the organiser-listed externals
  **SpaceNet 3 Roads (CC BY-SA 4.0)** and **SROADEX (CC BY 4.0)** if used.
- Pretrained weights: ImageNet weights from `timm` (openly available).
  DINOv3 checkpoints are **not used** until organisers confirm they are allowed.
- Code must be private to the team (no sharing outside the team). Keep this
  GitHub repo **private** until the challenge ends.
- Seeds are fixed (`--seed`) so results reproduce for code review.

## Approach

1. **Segmentation**: U-Net (scSE attention) with a timm encoder, input
   upsampled 256→512 so thin roads span more pixels. Two output channels:
   a road band (~4 m wide) and a thin centreline core (~1.5 m), both set in
   metres via `metres_per_pixel` so all resolutions get comparable labels.
2. **Loss**: BCE + Dice + soft-clDice (rewards connected, topology-correct
   centrelines; helps APLS/TOPO).
3. **Validation**: folds grouped by city when Train.csv has a city/region column,
   matching the unseen-region test set. Heavy colour/blur/JPEG augmentation
   for robustness to new imagery sources.
4. **Vectorising**: threshold → skeletonise → trace a pixel graph → merge
   junction blobs → prune spurs and fragments → bridge gaps → snap to tile edge
   → simplify. All parameters are tuned on out-of-fold predictions (`tune_post.py`)
   against a local copy of the buffered-F1 metric plus an APLS proxy.
5. **Inference**: 8× dihedral TTA, averaged across folds/encoders/seeds.

## Setup

```powershell
py -3 -m venv --system-site-packages .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
```

Download `HOTOSM_Train.zip`, `HOTOSM_Test.zip` and `SampleSubmission.csv` from the
Zindi Data tab and extract them all into `data/` (images may sit in any subfolder).

## Run

```powershell
# quick sanity run (a few minutes)
.\.venv\Scripts\python train.py --limit 600 --epochs 3 --workers 0
# full: one run per fold
.\.venv\Scripts\python train.py --fold 0 --epochs 30
.\.venv\Scripts\python train.py --fold 1 --epochs 30
.\.venv\Scripts\python train.py --fold 2 --epochs 30
# tune post-processing on out-of-fold predictions
.\.venv\Scripts\python tune_post.py
# optional: pretrain on SpaceNet 3 Khartoum roads (CC BY-SA 4.0, organiser-approved)
# download SN3_roads_train_AOI_5_Khartoum.tar.gz from the public spacenet-dataset S3 bucket,
# extract PS-RGB/ and geojson_roads/, then:
.\.venv\Scripts\python scripts\prep_spacenet.py --src <AOI_5_Khartoum> --out <sn3_tiles>
.\.venv\Scripts\python train.py --data <sn3_tiles> --full --epochs 12 --width_m 2.5 --out outputs/sn3pre
.\.venv\Scripts\python train.py --fold 0 --epochs 16 --width_m 2.5 --init outputs/sn3pre/unet_tu-efficientnet_b4_512_full_s42.pth --out outputs/sn3ft
# predict with every checkpoint in outputs/
.\.venv\Scripts\python predict.py --out outputs/submission.csv
```

Other encoders worth adding to the ensemble: `tu-convnext_small`,
`tu-regnety_040`, `tu-efficientnetv2_m`; also `--arch unetpp`.

## Files

| file | role |
| --- | --- |
| `src/data.py` | CSV/WKT parsing, rasterising targets, dataset + augmentations |
| `src/model.py` | model factory, BCE+Dice+clDice loss, TTA |
| `src/graph.py` | probability map → cleaned polylines |
| `src/metric.py` | local buffered-centreline F1, APLS proxy |
| `train.py` / `tune_post.py` / `predict.py` | train a fold / tune post-proc / write submission |
| `scripts/make_synthetic.py` | fake dataset for smoke tests |
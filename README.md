# HOTOSM African Highway Segmentation (Zindi)

Extracts road centrelines from 256×256 aerial tiles and writes them as `MULTILINESTRING`
in tile pixel coordinates.

- Challenge: <https://zindi.world/competitions/hotosm-african-highway-segmentation>
- Author: Mercy14846

## Final submissions

| Selected | File | Public score | Centreline F1 | APLS | TOPO F1 |
| --- | --- | --- | --- | --- | --- |
| 1 (main) | `submission_dino3_blend73_core_t22_sp2_tj12.csv` | **0.563** | 0.5803 | 0.5617 | 0.5217 |
| 2 (backup, no DINOv3) | `submission_sn3all_t3_tj8.csv` | 0.53838 | 0.5592 | 0.5324 | 0.4953 |

- **Main:** 70% DINOv3 (3 folds) + 30% U-Net (3 folds), lines traced from the centreline core map.
- **Backup:** the U-Net alone, in case the DINOv3 License is not accepted.

Both can be rebuilt from the saved weights (section "Reproduce", part A). The SHA-256 of each
file is given there.

## Notebooks (quickest way to review)

| Notebook | What it does |
| --- | --- |
| [`notebooks/2_predict_and_submit.ipynb`](notebooks/2_predict_and_submit.ipynb) | Rebuilds both final submissions from the six saved checkpoints, checks rows, IDs and SHA-256 against the uploaded files, and plots predictions on test tiles |
| [`notebooks/1_train.ipynb`](notebooks/1_train.ipynb) | Trains every model: SpaceNet preparation, U-Net pretraining and fine-tuning, DINOv3 folds, then shows the validation scores |

The notebooks call the same scripts as the commands below, so both routes give identical
results. Each step is skipped when its output already exists, so a notebook can be re-run after an
interruption. They are saved with the outputs of a full run, so the results can be read without
running anything.

**Use the project environment as the notebook kernel.** In VS Code: kernel picker (top right) →
Select Another Kernel → Python Environments → `.venv`. In Jupyter, start it from the environment:
`.\.venv\Scripts\python -m jupyter lab`. If the notebook is opened with another Python 3.11 (for
example Anaconda), the first cell switches to the `.venv` packages by itself.

## Data and pretrained models

| Source | Licence | Used for | In main | In backup |
| --- | --- | --- | --- | --- |
| Challenge `Train` tiles | CC BY-SA 4.0 | Training and validation | Yes | Yes |
| SpaceNet 3 Roads: Las Vegas, Paris, Shanghai, Khartoum | CC BY-SA 4.0 | Pretraining the U-Net only | Yes | Yes |
| timm `efficientnet_b4.ra2_in1k` (ImageNet-1K) | Apache 2.0 | U-Net encoder start | Yes | Yes |
| timm `vit_large_patch16_dinov3.sat493m` (Meta) | DINOv3 License | DINOv3 encoder start | Yes | No |
| timm `samvit_base_patch16.sa1b` (Meta) | Apache 2.0 | Tested only | No | No |
| timm `convnext_tiny.in12k_ft_in1k` | Apache 2.0 | Tested only | No | No |

**No test-area road labels were used.** Nothing here downloads OpenStreetMap, fAIr, Hugging Face
HOTOSM or any other vector data for the test imagery. Test tiles are not matched, stitched or
geolocated, and test images are used only as model input at prediction time. These sources match
the disclosure posted on the challenge forum on 12 December 2026.

## Method

1. **Input.** Tiles are upsampled from 256 to 512 px so thin roads cover more pixels.
2. **Targets.** Each model predicts two maps: a 2.5 m wide road band and a 1.5 m centreline
   core. Widths are set in metres using `metres_per_pixel`.
3. **Models.**
   - **DINOv3:** ViT-L encoder with satellite-pretrained weights. The first 12 of its 24 blocks
     stay frozen. The decoder combines four encoder depths with a full-resolution conv branch.
   - **U-Net:** EfficientNet-B4 encoder with scSE attention, pretrained on 67,703 SpaceNet 3
     tiles, then fine-tuned on the challenge tiles.
4. **Loss.** BCE + Dice + soft-clDice (clDice rewards connected centrelines).
5. **Validation.** 3 folds. Tiles are grouped in blocks of 200 consecutive IDs, so tiles likely
   to be neighbours stay in the same fold.
6. **Prediction.** Each model averages 8 flips and rotations, and each architecture averages its
   3 folds. Main submission: 0.7 × DINOv3 + 0.3 × U-Net.
7. **Lines from predictions** (`src/graph.py`), main submission settings
   (`configs/post_core_t22_sp2_tj12.json`):
   - take the centreline core map, threshold at 0.22, thin to a skeleton and trace it as a graph;
   - remove spurs under 2 m and join gaps up to 15 m;
   - snap loose ends onto the side of another road within 12 m, splitting that road so the
     joint is a graph node;
   - extend loose ends to the tile border within 8 m;
   - simplify with a 0.4 px tolerance.

   The backup uses `configs/post_t3_tj8.json`: 0.6 × band + 0.4 × core, threshold 0.3, 3 m
   spurs, 8 m T-junctions, default simplification.

Low thresholds were chosen from leaderboard feedback: a threshold of 0.4 broke roads apart and
lowered APLS and TOPO. The local APLS estimate (`src/metric.py`) densifies predicted lines every
2 px before matching, and agrees with the leaderboard.

## Results

Public leaderboard:

| Submission | Public score | Centreline F1 | APLS | TOPO F1 |
| --- | --- | --- | --- | --- |
| U-Net, thin 2.5 m targets, no SpaceNet | 0.52310 | 0.5499 | 0.5281 | 0.4486 |
| U-Net, Khartoum pretraining | 0.53129 | 0.5532 | 0.5353 | 0.4705 |
| U-Net, 4-city pretraining, threshold 0.4 | 0.52826 | 0.5595 | 0.5285 | 0.4498 |
| **U-Net, 4-city, threshold 0.3, T-junctions 8 m (backup)** | **0.53838** | 0.5592 | 0.5324 | 0.4953 |
| U-Net, 4-city, T-junctions 15 m, hysteresis | 0.53707 | 0.5544 | 0.5269 | 0.5090 |
| DINOv3 fold 0 alone, threshold 0.4 | 0.55579 | 0.5743 | 0.5574 | 0.5071 |
| 70% DINOv3 fold 0 + 30% U-Net, threshold 0.3 | 0.5583 | 0.5752 | 0.5588 | 0.5153 |
| 70% DINOv3 3 folds + 30% U-Net, threshold 0.3 | 0.56085 | 0.5779 | 0.5606 | 0.5186 |
| Same blend, core map, threshold 0.25, simplify 0.4 | 0.56174 | — | — | — |
| **Same blend, core map, threshold 0.22, spurs 2 m, T-junctions 12 m (main)** | **0.563** | 0.5803 | 0.5617 | 0.5217 |
| Same settings, plus a 4th DINOv3 trained on all tiles | 0.56273 | 0.5795 | 0.5584 | 0.5273 |
| 3-fold blend, threshold 0.19, spurs 1 m | 0.56264 | 0.5788 | 0.5586 | 0.5283 |

Local validation centreline F1 (1 m buffer, 8 flips and rotations):

| Model | Fold 0 | Fold 1 | Fold 2 |
| --- | --- | --- | --- |
| U-Net, 4-city pretraining | 0.4995 | 0.4938 | 0.4991 |
| **DINOv3** | **0.5151** | **0.5001** | **0.5097** |

**Where the error is.** On validation tiles, F1 rises from 0.50 at the 1 m tolerance to 0.70 at
2 m and 0.84 at 5 m. Most roads are found; the loss is centreline position. There is no fixed
offset to correct, and tiles without roads cause under 9% of false positives.

## Setup

Used: Windows 11, Python 3.11.5, NVIDIA RTX 3070 Laptop GPU (8 GB), CUDA 12.4 build of PyTorch.

```powershell
py -3.11 -m venv .venv
```
```powershell
.\.venv\Scripts\python -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
```
```powershell
.\.venv\Scripts\python -m pip install -r requirements.txt
```

For the notebooks, also install Jupyter and matplotlib:

```powershell
.\.venv\Scripts\python -m pip install jupyterlab matplotlib
```

Download `HOTOSM_Train.zip`, `HOTOSM_Test.zip` and `SampleSubmission.csv` from the Zindi Data tab
and extract them into `data/`. Images can be in any subfolder.

## Reproduce

### A. From the saved weights (recommended for code review)

Put these six checkpoints in place. They are not in git because of their size.

- `outputs/dino/dinoroad_vit_large_patch16_dinov3_512_f0_s42.pth`, and the same for `f1` and `f2`
- `outputs/sn3all_ft/unet_tu-efficientnet_b4_512_f0_s42.pth`, and the same for `f1` and `f2`

Prediction saves the averaged probabilities (`--save_probs`), so the line settings can be applied
later without running the models again (`--load_probs`).

**1. DINOv3 predictions**, one run per fold (about 40 minutes each on the laptop GPU):

```powershell
.\.venv\Scripts\python predict.py --ckpts outputs/dino/dinoroad_vit_large_patch16_dinov3_512_f0_s42.pth --post configs/post_core_t22_sp2_tj12.json --bs 8 --save_probs outputs/dino/test_probs_f0.npz --out outputs/check_dino_f0.csv
```
```powershell
.\.venv\Scripts\python predict.py --ckpts outputs/dino/dinoroad_vit_large_patch16_dinov3_512_f1_s42.pth --post configs/post_core_t22_sp2_tj12.json --bs 8 --save_probs outputs/dino/test_probs_f1.npz --out outputs/check_dino_f1.csv
```
```powershell
.\.venv\Scripts\python predict.py --ckpts outputs/dino/dinoroad_vit_large_patch16_dinov3_512_f2_s42.pth --post configs/post_core_t22_sp2_tj12.json --bs 8 --save_probs outputs/dino/test_probs_f2.npz --out outputs/check_dino_f2.csv
```

**2. U-Net predictions** (3 folds averaged in one run):

```powershell
.\.venv\Scripts\python predict.py --ckpts outputs/sn3all_ft/unet_tu-efficientnet_b4_512_f0_s42.pth outputs/sn3all_ft/unet_tu-efficientnet_b4_512_f1_s42.pth outputs/sn3all_ft/unet_tu-efficientnet_b4_512_f2_s42.pth --post configs/post_t3_tj8.json --bs 8 --save_probs outputs/sn3all_ft/test_probs.npz --out outputs/check_unet.csv
```

**3. Blend.** Average the DINOv3 folds, then mix 70/30 with the U-Net:

```powershell
.\.venv\Scripts\python scripts/blend_probs.py --probs outputs/dino/test_probs_f0.npz outputs/dino/test_probs_f1.npz outputs/dino/test_probs_f2.npz --weights 0.34 0.33 0.33 --out outputs/dino/test_probs_3fold.npz
```
```powershell
.\.venv\Scripts\python scripts/blend_probs.py --probs outputs/dino/test_probs_3fold.npz outputs/sn3all_ft/test_probs.npz --weights 0.7 0.3 --out outputs/dino/blend73_3fold.npz
```

**4. Main submission (0.563):**

```powershell
.\.venv\Scripts\python predict.py --load_probs outputs/dino/blend73_3fold.npz --post configs/post_core_t22_sp2_tj12.json --out outputs/submission_dino3_blend73_core_t22_sp2_tj12.csv
```

SHA-256: `e1fedd0d6ce554a66cfe016d09d5369d3b5bf3c310fbb4f05c0fdee594ea7241`

**5. Backup submission (0.53838):** needs step 2 only.

```powershell
.\.venv\Scripts\python predict.py --load_probs outputs/sn3all_ft/test_probs.npz --post configs/post_t3_tj8.json --out outputs/submission_sn3all_t3_tj8.csv
```

SHA-256: `65f2a481c06705a57d17990861fd75946e1466fbfa7b72ef0dd701c3d4ca5c92`

To check a file:

```powershell
Get-FileHash outputs/submission_dino3_blend73_core_t22_sp2_tj12.csv -Algorithm SHA256
```

### B. Train from scratch

**1. SpaceNet tiles.** From the public `spacenet-dataset` S3 bucket, get the SpaceNet 3 training
archives for `AOI_2_Vegas`, `AOI_3_Paris`, `AOI_4_Shanghai` and `AOI_5_Khartoum`. Only the
`PS-RGB` and `geojson_roads` folders are needed.

```powershell
.\.venv\Scripts\python scripts/prep_spacenet.py --src spacenet3/AOI_5_Khartoum --out sn3_all/khartoum --prefix SN3K
```
```powershell
.\.venv\Scripts\python scripts/prep_spacenet.py --src spacenet3/AOI_3_Paris --out sn3_all/paris --prefix SN3P
```
```powershell
.\.venv\Scripts\python scripts/prep_spacenet.py --src spacenet3/AOI_4_Shanghai --out sn3_all/shanghai --prefix SN3S
```
```powershell
.\.venv\Scripts\python scripts/prep_spacenet.py --src spacenet3/AOI_2_Vegas --out sn3_all/vegas --prefix SN3V
```
```powershell
.\.venv\Scripts\python scripts/merge_tiles.py sn3_all
```

Expected: 4 cities, 67,703 tiles.

**2. Pretrain the U-Net on SpaceNet** (about 4 hours). The original run was scheduled for 4 epochs
but was interrupted after 3, and the epoch-3 weights were used. `--stop_after 3` repeats that.

```powershell
.\.venv\Scripts\python train.py --data sn3_all --full --epochs 4 --stop_after 3 --workers 4 --width_m 2.5 --out outputs/sn3all_pre
```

**3. Fine-tune the U-Net**, once per fold with `--fold 0`, `1` and `2` (about 1 h 45 min each):

```powershell
.\.venv\Scripts\python train.py --fold 0 --epochs 16 --workers 3 --width_m 2.5 --init outputs/sn3all_pre/unet_tu-efficientnet_b4_512_full_s42.pth --out outputs/sn3all_ft
```

**4. Train DINOv3**, once per fold with `--fold 0`, `1` and `2` (about 4 hours each). It starts
from the public satellite weights, which download automatically (about 1.2 GB). It does not use
SpaceNet.

```powershell
.\.venv\Scripts\python train.py --arch dinoroad --encoder vit_large_patch16_dinov3 --fold 0 --epochs 12 --bs 4 --lr 3e-4 --enc_lr_mult 0.1 --workers 3 --width_m 2.5 --out outputs/dino
```

Add `--state_dir <folder>` to save after every epoch and resume after an interruption. Use a
separate folder for each run.

**5. Predict** as in part A.

### Reproducibility

Seeds are fixed at 42. The submitted models were trained with `cudnn.benchmark` on, so retraining
gives close but not identical weights; use the saved weights for an exact check. New runs can add
`--deterministic`, which is slower.

## Other experiments (not in the final submissions)

| Experiment | Result |
| --- | --- |
| 4th DINOv3 trained on all tiles (`--full`) | Public 0.56273, level with 0.563 |
| DINOv3 with SpaceNet pretraining | Fold 0 +0.001 local F1, lower APLS in the blend |
| DINOv3 trained at 768 px (`--size 768 --bs 2 --lr 2e-4`, 8 epochs) | Fold 0 F1 0.5125 vs 0.5151; no blend gain |
| Predicting at 640 px with 512 px models | Lower local F1 and APLS |
| Threshold 0.19, 1 m spurs | Public 0.56264, level with 0.563 |
| DINOv3 blend weight 0.6 or 0.8 instead of 0.7 | Lower locally |
| Moving lines onto the probability ridge | No change in local F1 |
| SAM ViT-B (`--arch samroad`) | Behind DINOv3 after 3 epochs, stopped |
| ConvNeXt-Tiny U-Net | Fold 0 F1 0.483, dropped |

## Files

| File | Role |
| --- | --- |
| `notebooks/1_train.ipynb`, `notebooks/2_predict_and_submit.ipynb` | Step-by-step training and submission notebooks |
| `src/data.py` | CSV and WKT parsing, training targets, augmentation |
| `src/model.py` | Models (U-Net, DINOv3, SAM), loss, test-time augmentation |
| `src/graph.py` | Probability map to road lines |
| `src/metric.py` | Local centreline F1 and an approximate APLS |
| `train.py` | Train one fold or all tiles, with resume |
| `predict.py` | Predict, save or load probabilities, write a submission |
| `tune_post.py` | Tune line extraction on validation predictions |
| `scripts/blend_probs.py` | Weighted average of saved probabilities |
| `scripts/prep_spacenet.py`, `scripts/merge_tiles.py` | Prepare SpaceNet tiles |
| `scripts/make_synthetic.py`, `scripts/bench.py` | Smoke-test data and speed test |
| `configs/post_core_t22_sp2_tj12.json` | Line settings, main submission |
| `configs/post_t3_tj8.json` | Line settings, backup submission |
| `configs/post_core_t25_tj8.json`, `post_core_t19_sp1_tj12.json`, `post_t4_tj8.json` | Settings of other submissions |

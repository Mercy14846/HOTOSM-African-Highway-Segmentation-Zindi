# HOTOSM African Highway Segmentation (Zindi)

Extracts road centrelines from 256×256 aerial tiles and writes them as
`MULTILINESTRING` in tile pixel coordinates.

- Challenge: <https://zindi.world/competitions/hotosm-african-highway-segmentation>
- Closes 13 December 2026, 22:55
- Author: Mercy14846

**Status (10 Dec 2026).** Best public score **0.563** (centreline F1 0.5803, APLS 0.5617, TOPO F1 0.5217),
from `submission_dino3_blend73_core_t22_sp2_tj12.csv`: 70% DINOv3 (3 folds) and 30% U-Net (3 folds), with lines
traced from the centreline core map at threshold 0.22 (`configs/post_core_t22_sp2_tj12.json`). Section A below
rebuilds it.

**Backup without DINOv3:** the U-Net alone, `submission_sn3all_t3_tj8.csv`, scored 0.53838.

## Data and pretrained models

| Source | Licence | Used for | In best submission |
| --- | --- | --- | --- |
| Challenge `Train` tiles | CC BY-SA 4.0 | Training and validation | Yes |
| SpaceNet 3 Roads: Khartoum, Paris, Shanghai, Las Vegas | CC BY-SA 4.0 | Pretraining the U-Net only | Yes |
| timm `efficientnet_b4` (ra2_in1k), ImageNet | Public weights | U-Net encoder start | Yes |
| timm `convnext_tiny` (in12k_ft_in1k), ImageNet | Public weights | Tested, dropped | No |
| timm `vit_large_patch16_dinov3.sat493m` (Meta) | DINOv3 License | DINOv3 encoder start | Yes |
| timm `samvit_base_patch16.sa1b` (Meta) | Apache 2.0 | Tested, paused | No |

**No test-area road labels were used.** Nothing here downloads OpenStreetMap, fAIr or
any other vector data for the test imagery, and test tiles are not matched or
geolocated. The organisers list SROADEX as allowed, but it is not used.

## Method

1. **Input.** Tiles are upsampled from 256 to 512 px so thin roads cover more pixels.
2. **Two models.** Both predict the same two maps: a 2.5 m wide road band and a 1.5 m
   centreline core, with widths set in metres using `metres_per_pixel`.
   - **DINOv3:** a ViT-L encoder with satellite-pretrained weights. The first 12 of its 24 blocks stay
     frozen. The decoder combines four encoder depths with a full-resolution branch.
   - **U-Net:** an EfficientNet-B4 encoder with scSE attention, pretrained on 67,703
     SpaceNet 3 tiles.
3. **Loss.** BCE + Dice + soft-clDice. clDice rewards connected centrelines.
4. **Validation.** 3 folds. Tiles are grouped in blocks of 200 consecutive IDs, so
   tiles likely to be neighbours stay in the same fold.
5. **Prediction.** Each model averages 8 flips and rotations, and each architecture averages
   its 3 folds. The final probabilities are 0.7 × DINOv3 + 0.3 × U-Net.
6. **Lines from predictions.** Use the centreline core map only, threshold at 0.22, thin to a
   skeleton, trace it as a graph, remove spurs under 2 m, join gaps up to 15 m, snap loose
   ends to the side of a road within 12 m (splitting that road so the joint is a graph node),
   extend ends to the tile border within 8 m, and simplify with a 0.4 px tolerance. Settings
   are in `configs/post_core_t22_sp2_tj12.json`.

The low threshold was chosen from public leaderboard feedback: local tuning preferred 0.4,
which broke roads apart and lowered APLS and TOPO. The local APLS estimate was later fixed
(predicted lines are now densified every 2 px before matching) and now agrees with the
leaderboard.

## Results

| Submission | Public score | Centreline F1 | APLS | TOPO F1 |
| --- | --- | --- | --- | --- |
| Thin 2.5 m targets, no SpaceNet (`w25_ensemble`) | 0.52310 | 0.5499 | 0.5281 | 0.4486 |
| Khartoum pretraining (`sn3_ensemble`) | 0.53129 | 0.5532 | 0.5353 | 0.4705 |
| 4-city pretraining, threshold 0.4 (`sn3all_ensemble`) | 0.52826 | 0.5595 | 0.5285 | 0.4498 |
| 4-city, threshold 0.3, T-junctions 8 m (`sn3all_t3_tj8`) | 0.53838 | 0.5592 | 0.5324 | 0.4953 |
| 4-city, threshold 0.3, T-junctions 15 m, hysteresis (`sn3all_t3_tj15_hys2`) | 0.53707 | 0.5544 | 0.5269 | 0.5090 |
| DINOv3 fold 0, threshold 0.4, T-junctions 8 m (`dino_f0_t4_tj8`) | 0.55579 | 0.5743 | 0.5574 | 0.5071 |
| 70% DINOv3 fold 0 + 30% U-Net, threshold 0.3, T-junctions 8 m (`dino_f0_blend37_t3_tj8`) | 0.5583 | 0.5752 | 0.5588 | 0.5153 |
| 70% DINOv3 3 folds + 30% U-Net, threshold 0.3, T-junctions 8 m (`dino3_blend73_t3_tj8`) | 0.56085 | 0.5779 | 0.5606 | 0.5186 |
| Same blend, core map, threshold 0.25, simplify 0.4 (`dino3_blend73_core_t25_tj8`) | 0.56174 | | | |
| **Same blend, core map, threshold 0.22, spurs 2 m, T-junctions 12 m (`dino3_blend73_core_t22_sp2_tj12`)** | **0.563** | 0.5803 | 0.5617 | 0.5217 |
| 4 DINOv3 (3 folds + all tiles) 70% + U-Net 30%, same settings (`dino4_blend73_core_t22_sp2_tj12`) | 0.56273 | 0.5795 | 0.5584 | 0.5273 |
| 3-fold blend, core map, threshold 0.19, spurs 1 m (`dino3_blend73_core_t19_sp1_tj12`) | 0.56264 | 0.5788 | 0.5586 | 0.5283 |

Local validation F1, with 8 flips and rotations:

| Model | Fold 0 | Fold 1 | Fold 2 |
| --- | --- | --- | --- |
| U-Net, 4-city pretraining | 0.4995 | 0.4938 | 0.4991 |
| **DINOv3** | **0.5151** | **0.5001** | **0.5097** |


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

Download `HOTOSM_Train.zip`, `HOTOSM_Test.zip` and `SampleSubmission.csv` from the Zindi Data
tab and extract them into `data/`. Images can be in any subfolder.

## Reproduce the best submission

### A. From the saved weights (recommended for code review)

Put these checkpoints in place. They are not in git because of their size.

- `outputs/dino/dinoroad_vit_large_patch16_dinov3_512_f0_s42.pth`, and the same for `f1` and `f2`
- `outputs/sn3all_ft/unet_tu-efficientnet_b4_512_f0_s42.pth`, and the same for `f1` and `f2`

Steps 1–4 rebuild the fold 0 blend (0.5583). "3-fold blend" then builds 0.56085, and
"Best submission" builds 0.563 from the same saved predictions.

**1. DINOv3 predictions** (40 minutes or more on the laptop GPU):

```powershell
.\.venv\Scripts\python predict.py --ckpts outputs/dino/dinoroad_vit_large_patch16_dinov3_512_f0_s42.pth --post configs/post_t3_tj8.json --bs 8 --save_probs outputs/dino/test_probs_f0.npz --out outputs/check_dino.csv
```

**2. U-Net predictions:**

```powershell
.\.venv\Scripts\python predict.py --ckpts outputs/sn3all_ft/unet_tu-efficientnet_b4_512_f0_s42.pth outputs/sn3all_ft/unet_tu-efficientnet_b4_512_f1_s42.pth outputs/sn3all_ft/unet_tu-efficientnet_b4_512_f2_s42.pth --post configs/post_t3_tj8.json --bs 8 --save_probs outputs/sn3all_ft/test_probs.npz --out outputs/check_unet.csv
```

**3. Blend them:**

```powershell
.\.venv\Scripts\python scripts/blend_probs.py --probs outputs/sn3all_ft/test_probs.npz outputs/dino/test_probs_f0.npz --weights 0.3 0.7 --out outputs/dino/blend37_f0.npz
```

**4. Write the submission:**

```powershell
.\.venv\Scripts\python predict.py --load_probs outputs/dino/blend37_f0.npz --post configs/post_t3_tj8.json --out outputs/submission_dino_f0_blend37_t3_tj8.csv
```

SHA-256 of the submitted file:
`7441883fbc988a166cce579cc1f5f04162289462f4ca8c33a82f0429d4bd258f`

**3-fold blend (0.56085):** repeat step 1 for folds 1 and 2, saving `test_probs_f1.npz` and `test_probs_f2.npz`. Then:

```powershell
.\.venv\Scripts\python scripts/blend_probs.py --probs outputs/dino/test_probs_f0.npz outputs/dino/test_probs_f1.npz outputs/dino/test_probs_f2.npz --weights 0.34 0.33 0.33 --out outputs/dino/test_probs_3fold.npz
```
```powershell
.\.venv\Scripts\python scripts/blend_probs.py --probs outputs/dino/test_probs_3fold.npz outputs/sn3all_ft/test_probs.npz --weights 0.7 0.3 --out outputs/dino/blend73_3fold.npz
```
```powershell
.\.venv\Scripts\python predict.py --load_probs outputs/dino/blend73_3fold.npz --post configs/post_t3_tj8.json --out outputs/submission_dino3_blend73_t3_tj8.csv
```

SHA-256: `bfe667e6b28dc62b0ccd62c4b57ac7908f4b5b2e62858d6b2a5a6bfddf0dc053`

**Best submission (0.563):** same blended predictions, new line extraction:

```powershell
.\.venv\Scripts\python predict.py --load_probs outputs/dino/blend73_3fold.npz --post configs/post_core_t22_sp2_tj12.json --out outputs/submission_dino3_blend73_core_t22_sp2_tj12.csv
```

SHA-256: `e1fedd0d6ce554a66cfe016d09d5369d3b5bf3c310fbb4f05c0fdee594ea7241`

The 0.56174 file uses `configs/post_core_t25_tj8.json` instead. SHA-256:
`80a7ed60990df1474e9277b6a3778cf3cfada65c262cea425e8dd7f6b35f8943`

**Backup submission (0.53838):** run step 2, then:

```powershell
.\.venv\Scripts\python predict.py --load_probs outputs/sn3all_ft/test_probs.npz --post configs/post_t3_tj8.json --out outputs/submission_sn3all_t3_tj8.csv
```

SHA-256: `65f2a481c06705a57d17990861fd75946e1466fbfa7b72ef0dd701c3d4ca5c92`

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

**2. Pretrain the U-Net** (about 4 hours). The original run was scheduled for 4 epochs but was interrupted after
3, and the epoch-3 weights were used. `--stop_after 3` repeats that.

```powershell
.\.venv\Scripts\python train.py --data sn3_all --full --epochs 4 --stop_after 3 --workers 4 --width_m 2.5 --out outputs/sn3all_pre
```

**3. Fine-tune the U-Net, 3 folds** (about 1 h 45 min each). Run once with each of `--fold 0`, `1` and `2`:

```powershell
.\.venv\Scripts\python train.py --fold 0 --epochs 16 --workers 3 --width_m 2.5 --init outputs/sn3all_pre/unet_tu-efficientnet_b4_512_full_s42.pth --out outputs/sn3all_ft
```

**4. Train DINOv3, folds 0, 1 and 2** (about 4 hours each; run with each `--fold`). It starts from the public satellite weights, which download
automatically (about 1.2 GB). It does not use SpaceNet.

```powershell
.\.venv\Scripts\python train.py --arch dinoroad --encoder vit_large_patch16_dinov3 --fold 0 --epochs 12 --bs 4 --lr 3e-4 --enc_lr_mult 0.1 --workers 3 --width_m 2.5 --out outputs/dino
```

Add `--state_dir <folder>` to save after every epoch and resume after an interruption. Use a separate
folder for each experiment.

**5. Predict** as in section A.

### Reproducibility

Seeds are fixed at 42. The submitted models were trained with `cudnn.benchmark` on, so
retraining gives close but not identical weights. Use the saved weights for an exact check.
New runs can add `--deterministic`, which is slower.

## Other experiments

- **DINOv3 on all tiles** (`--full`, 12 epochs, `--state_dir` to resume): blended as a fourth DINOv3
  model it scored 0.56273, level with the 3-fold blend (0.563), so it is not in the best submission.
- **DINOv3 with SpaceNet pretraining:** fold 0 gained only 0.001 local F1 and lowered APLS when
  blended, so it was dropped.
- **Larger inputs at prediction time** (640 px for a model trained at 512): lower local F1 and APLS, dropped.
- **DINOv3 trained at 768 px** (fold 0, 8 epochs, `--size 768 --bs 2 --lr 2e-4`): validation F1 0.5125 against
  0.5151 at 512 px, and adding it to the blend lowered the local APLS estimate, so it was not submitted.
- **Line settings around the best:** threshold 0.19 and 1 m spurs looked better locally but scored 0.56264,
  level with 0.563. Blend weights of 0.6 or 0.8 for DINOv3 were worse locally than 0.7.
- **SAM ViT-B** (`--arch samroad --encoder samvit_base_patch16`): paused after 3 epochs because it
  was behind DINOv3 at the same stage.
- **ConvNeXt-tiny U-Net:** dropped. Fold 0 F1 was 0.483.

## Files

| File | Role |
| --- | --- |
| `src/data.py` | CSV and WKT parsing, training targets, augmentation |
| `src/model.py` | Models, loss, test-time augmentation |
| `src/graph.py` | Probability map to road lines |
| `src/metric.py` | Local centreline F1 and an approximate APLS |
| `train.py` | Train one fold |
| `tune_post.py` | Tune line extraction on validation predictions |
| `predict.py` | Write a submission |
| `scripts/blend_probs.py` | Blend saved predictions |
| `configs/post_core_t22_sp2_tj12.json` | Line-extraction settings of the best submission |
| `configs/post_t3_tj8.json`, `post_core_t25_tj8.json`, `post_t4_tj8.json` | Settings of earlier submissions |
| `scripts/prep_spacenet.py`, `scripts/merge_tiles.py` | Prepare SpaceNet tiles |
| `scripts/make_synthetic.py`, `scripts/bench.py` | Smoke-test data and speed test |

## Before 12 December

- [ ] Final model and score filled in, other experiments tidied up
- [x] Final line-extraction settings saved in `configs/` (current best; update if the 4-model blend wins)
- [ ] Final weights backed up in a second place
- [ ] Section A run end to end in a fresh environment
- [ ] Disclosure post on the forum matches the table above

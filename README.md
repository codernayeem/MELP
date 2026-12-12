# MELP: Multi-Encoder fusion with Linear Projections

Face-voice association for the FLAG 2027 challenge (ICASSP 2027). MELP ranked first with **13.82%** mean EER on
the official evaluation set (FOP baseline: 35.32%).

Faces and voices are embedded by 12 frozen pretrained encoders. Two linear towers, trained with a same-gender
contrastive loss, map them into a shared 256-d space. A trial score is the cosine similarity plus small gender
and age agreement terms on standard lists.

| | Standard En | Standard Bn | Gender-constr. En | Gender-constr. Bn | Mean |
|---|---:|---:|---:|---:|---:|
| FOP baseline | 29.10 | 32.90 | 39.40 | 39.90 | 35.32 |
| **MELP** | **10.20** | **11.47** | **14.90** | **18.72** | **13.82** |

## Setup

Python 3.12 and one CUDA GPU.

```bash
python -m venv .venv && . .venv/bin/activate
pip install --index-url https://download.pytorch.org/whl/cu128 torch==2.10.0 torchaudio==2.10.0 torchvision==0.25.0
pip install -r requirements.txt
pip install "git+https://github.com/WildChlamydia/MiVOLO.git@37475e3f8818b5f22448003feec3e64b01bfb188" --no-deps
export FVM_DATA=/path/to/data     # downloads, features and outputs go here
```

Put the WeSpeaker VoxBlink2 model `voxblink2_samresnet100_ft.onnx` in `$FVM_DATA/models/wespeaker_vb2/`.
All other pretrained weights download automatically on first use.

## Score trial lists with the trained model

Only `checkpoints/model.pt` is needed. The list folder uses the challenge layout
(`ROOT/{no_gender,gender}/{English,Bangla}_*.txt`, lines `<pair_id> <voice_path> <face_path>`):

```bash
bash scripts/05_score.sh NAME /path/to/ROOT scores.zip
```

The zip holds one score file per list in the challenge format (lower score = more likely the same person).

## Train from scratch

| Step | Script | Time (RTX 4070) |
|---|---|---|
| 1. Download training data | `scripts/01_download.sh` | several hours |
| 2. Extract frozen features | `scripts/02_extract.sh` | about 12 h |
| 3. Train the towers | `scripts/03_train.sh [out.pt]` | about 15 min |
| 4. Validate on held-out identities | `scripts/04_validate.sh` | about 5 min |

Before step 1, add these by hand:

```
$FVM_DATA/raw/challenge/meta_file_train_set.csv        # FLAG 2027 training gender file
$FVM_DATA/raw/challenge/train_set/train_set/           # FLAG 2027 training set (train_English.txt + media)
$FVM_DATA/raw/youtube/_meta/                           # VoxBlink2 annotations (https://voxblink2.github.io/)
```

The FLAG 2027 data is provided by the challenge organizers. The other datasets (MAV-Celeb, VoxCeleb1/2,
VoxBlink2 clips) are downloaded by the script. Clips detected as Bengali are removed during extraction.

All settings are in `configs/system.yaml`. Step 4 retrains without 502 held-out identities and reports EER on
240 challenge-style lists (`results/validation_report.csv`).

## Layout

```
checkpoints/   trained model
configs/       system settings
fvmatch/       code: download, extract, train, validate, score
resources/     VoxBlink2 segment list, South Asian identity lists
results/       validation report
scripts/       steps 01-05
```

Raw media and extracted features are not redistributed. Pretrained encoders keep their own licenses.

## Citation

```bibtex
@inproceedings{nayeem2027melp,
  author    = {Nayeem, Md. and Shujon, Md. Shakhoyat Rahman and Mahim, Sheikh Md. Galib},
  title     = {{MELP}: Multi-encoder fusion with linear projections for cross-lingual and gender-constrained face-voice association},
  booktitle = {Proc. ICASSP},
  year      = {2027}
}
```

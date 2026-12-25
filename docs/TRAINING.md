# Training Guide (Google Colab & Local GPU)

## 1. Setup in Google Colab
```bash
!git clone https://github.com/SoumitDasgupta/NOISE-DRDO.git
%cd NOISE-DRDO
!pip install -e ".[dev,metrics,edge]"
```

## 2. Prepare `data/raw/` and Build Manifests
Place your downloaded datasets under `data/raw/` (`LibriSpeech/train-clean-100`, `UrbanSound8K`, `ESC-50`, `DEMAND`, `zenodo_gunshot`), then run:
```bash
!python scripts/build_manifest.py --raw-dir data/raw --out-dir data/manifests --seed 42
```
This writes `data/manifests/speech.csv` and `data/manifests/noise.csv` with POSIX paths, verifies zero speaker/clip/fold leakage, and prints split and class counts.

## 3. Overfit Sanity Check (8 clips, 300 steps)
```bash
!python scripts/overfit_check.py --steps 300
```

## 4. Full GPU Training
```bash
!python scripts/train.py \
  --model-config configs/model_base.yaml \
  --train-config configs/train.yaml \
  --epochs 80 \
  --batch-size 16 \
  --num-workers 4 \
  --seed 42
```

## 5. Resume Interrupted Training
```bash
!python scripts/train.py \
  --model-config configs/model_base.yaml \
  --train-config configs/train.yaml \
  --resume checkpoints/last.pt
```


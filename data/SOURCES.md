# Data Sources & Licensing Catalogue

> **Rule:** **Do NOT download any dataset until the team/lead confirms each source.** Files larger than 2 GB must be explicitly approved before downloading. Always verify licences before commercial or deployment use.

## 1. Clean Speech Sources

| Dataset | Licence | URL | Approx. Size | Planned Usage | Restrictions / Notes |
|---|---|---|---|---|---|
| **LibriSpeech** (`train-clean-100`, `dev-clean`, `test-clean`) | CC BY 4.0 | https://www.openslr.org/12 | ~6.3 GB (`train-clean-100`) / ~340 MB (`dev-clean` + `test-clean`) | Primary clean English speech for training, val, test | Attribution required (CC BY 4.0). Ask before downloading `train-clean-100` (> 2 GB). |
| **VCTK Corpus** | CC BY 4.0 | https://datashare.ed.ac.uk/handle/10283/3443 | ~10.9 GB | Multi-accent clean speech for speaker diversity | > 2 GB; attribution required. |
| **CMU ARCTIC** | Permissive (research/free) | http://www.festvox.org/cmu_arctic/ | ~100–300 MB per speaker | Optional small clean test set | Small, fast download for smoke tests. |
| **RescueSpeech** (SpeechBrain recipe) | Check per-subset licence (varies; research) | https://huggingface.co/datasets/speechbrain/RescueSpeech | Varies (~1–3 GB) | Real search-and-rescue / noisy-domain speech evaluation | Verify exact licence terms on Hugging Face before use. |

## 2. Noise & Impulsive Event Sources

| Dataset | Licence | URL | Approx. Size | Noise Classes Covered | Restrictions / Notes |
|---|---|---|---|---|---|
| **UrbanSound8K** | **Non-commercial** (research only) | https://urbansounddataset.weebly.com/urbansound8k.html | ~6 GB | `gun_shot`, `siren`, `engine_idling`, `drilling` | **Non-commercial licence**; > 2 GB; requires registration/terms acceptance. |
| **ESC-50** | CC BY-NC 3.0 (**Non-commercial**) | https://github.com/karolpiczak/ESC-50 | ~600 MB | `helicopter`, `siren`, `engine`, `airplane`, `wind`, `fireworks` | **Non-commercial (CC BY-NC)**; good for academic evaluation, not commercial distribution. |
| **MS-SNSD** | MIT | https://github.com/microsoft/MS-SNSD | ~1–2 GB | General stationary & non-stationary noise + clean speech | Permissive MIT licence. |
| **DEMAND** | CC BY-SA 3.0 | https://zenodo.org/records/1227121 | ~7 GB (16 kHz subset smaller) | Stationary / ambient vehicle & field noise | Share-Alike (CC BY-SA); > 2 GB full archive. |
| **FSD50K / Freesound** | Mixed CC (CC0, CC BY, CC BY-NC) | https://zenodo.org/records/4060432 | ~30 GB (full) | Helicopter, artillery, drones, vehicles, wind | **Filter by licence per clip**; avoid NC/ND if commercial compatibility is needed. > 2 GB full. |
| **MAD (Military Audio Dataset)** | Check dataset page (research) | https://www.kaggle.com/ (search MAD military audio) | < 2 GB (verify) | Military vehicles, gunfire, battlefield ambience | Verify Kaggle/dataset licence before use. |
| **Zenodo Gunshot / Gunfire Dataset** | Check Zenodo record (typically CC BY 4.0) | https://zenodo.org/ (gunshot audio records) | < 2 GB (verify) | Impulsive `gunshot` / `artillery` | Confirm exact Zenodo record ID & licence before download. |
| **Free Firearm Sound Library** | **CC0** (Public Domain) | https://www.fesliyanstudios.com/ / CC0 firearm packs | < 500 MB | Impulsive `gunshot` / firearm transients | CC0 permissive; verify exact archive URL & checksum. |

## 3. Noise Taxonomy
Every noise clip in `data/manifests/` is assigned one primary category and a fine-grained class label:
- **Stationary:** `engine`, `wind`, `vehicle`, `drilling`
- **Non-stationary:** `helicopter`, `siren`, `drone`, `airplane`
- **Impulsive:** `gunshot`, `artillery`, `explosion`, `fireworks`


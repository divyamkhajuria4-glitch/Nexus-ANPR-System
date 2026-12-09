# NEXUS ANPR

Automatic Number Plate Recognition (ANPR) on **recorded traffic video** using YOLOv8 vehicle detection, ByteTrack multi-object tracking, dedicated YOLO license-plate detection, EasyOCR / PaddleOCR / Tesseract OCR, and multi-frame consensus voting. Outputs an annotated MP4 video plus structured JSON and CSV reports.

## Architecture Overview

```text
Video Frame
   ├──► VehicleDetector (YOLOv8n + ByteTrack) ──► Vehicle tracks (car, bike, bus, truck)
   └──► PlateDetector (YOLO plate model)      ──► Plate boxes + IoU association to vehicles
                                                       │
                                                       ▼
                                          Adaptive Preprocessing
                                   (color, clahe; fallback: sharpen,
                                    bilateral, otsu, adaptive, perspective)
                                                       │
                                                       ▼
                                          OCR Engine (EasyOCR / PaddleOCR)
                                                       │
                                                       ▼
                                     Multi-Frame Consensus & EvidenceStore
                                  (weighted voting, Indian format validation,
                                   track deduplication, crop locking)
                                                       │
                                                       ▼
                               Outputs: annotated.mp4, results.json, results.csv,
                                        observations.csv, crops/
```

## 1. Environment Setup

* **Recommended Python version:** Python **3.11** (tested on Python 3.11.18, macOS Apple Silicon).
* **System tool:** `ffmpeg` (optional, recommended for browser/QuickTime-compatible H.264 video re-encoding).

```bash
# macOS (Homebrew)
brew install python@3.11 ffmpeg

git clone https://github.com/divyamkhajuria4-glitch/Nexus-ANPR-System.git
cd Nexus-ANPR-System
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
```

On Windows PowerShell:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

## 2. Dependencies

Install the core dependencies (for CUDA GPUs on Linux/Windows, install the matching PyTorch + torchvision build from [pytorch.org](https://pytorch.org/get-started/locally/) first):

```bash
pip install -r requirements.txt
python main.py check                      # verifies installed packages, device, and weights
```

Optional second OCR engine (PaddleOCR):

```bash
# Optional; skip if numpy/opencv pins conflict on your platform
pip install -r requirements-paddle.txt
```

## 3. Model Weight Setup (No Automatic Downloads at Runtime)

Large `.pt` model checkpoints are excluded from Git tracking (`.gitignore`). Nothing is ever downloaded automatically during `main.py run` or dashboard execution.

Place two PyTorch YOLO `.pt` files inside `models/weights/` (or pass `--vehicle-weights` / `--plate-weights` or configure them in `config.json`):

| File | Purpose | How to Obtain |
|---|---|---|
| `models/weights/yolov8n.pt` | COCO vehicle detector (`car`, `motorcycle`, `bus`, `truck`) | Official [Ultralytics assets releases](https://github.com/ultralytics/assets/releases), or run `python scripts/setup_models.py --download-vehicle` once with internet access. |
| `models/weights/license_plate_detector.pt` | Dedicated YOLO license-plate detector (class 0: `license_plate`) | Supply a YOLO `.pt` model trained for license plate detection (e.g. your own trained checkpoint or a verified open-source plate detector). |

Verify weight paths, SHA-256 checksums, and Ultralytics loadability:

```bash
python scripts/setup_models.py --verify
```

### OCR Model Setup (One-Time)

EasyOCR requires its recognition weights once before offline runs:

```bash
python main.py prepare-ocr
```

All subsequent `run` commands keep `allow_model_download=False`.

## 4. Running the Application

### Command Line Interface (CLI)

```bash
# Check environment, device, ffmpeg, and weights
python main.py check

# Run ANPR on a recorded video
python main.py run --video input/traffic.mp4

# Run on Apple Silicon MPS with frame stride 2
python main.py run --video input/traffic.mp4 --device mps --stride 2

# Limit frames or skip saving crops/video
python main.py run --video input/traffic.mp4 --max-frames 300 --no-crops

# Use a custom JSON config (see config.example.json)
python main.py run --video input/traffic.mp4 --config config.example.json
```

### Streamlit Web Dashboard

```bash
streamlit run app.py
```

The root `app.py` entry point delegates to `dashboard/app.py`. From the dashboard you can upload a video, configure detection/OCR/consensus settings, monitor progress, inspect cropped plate evidence, and browse saved runs.

## 5. Output Files & Results

Each run writes a timestamped folder under `output/<video>_<timestamp>/`:

| File | Content |
|---|---|
| `annotated.mp4` | Video with bold vehicle boxes + class labels (`car`, `bike`, `truck`, `bus`, `auto`), green confirmed plate boxes/labels, and orange unconfirmed plate boxes. |
| `results.json` | Run summary, config snapshot, per-frame detection timeline, and per-instance records with all OCR observations. |
| `results.csv` | Tabular summary with one row per plate instance (`CONFIRMED`, `UNCERTAIN`, `NO_READING`). |
| `observations.csv` | Every raw OCR read (engine, preprocessing variant, frame, raw/normalized text, confidences, vote eligibility). |
| `crops/` | Best original (unprocessed) plate crop image per instance, matched to the winning consensus text. |

## 6. Design Decisions

* **Raw OCR preservation & configurable normalization:** Raw OCR strings are always preserved unmodified in `OCRObservation.raw_text`, `results.json`, and `observations.csv`. By default (`ocr.enable_slot_normalization = False`), normalization only upper-cases text and strips whitespace/punctuation—characters such as `O`/`0` and `I`/`1` are **never** blindly substituted. Optional format- and position-validated slot normalization can be enabled via `ocr.enable_slot_normalization = True`, which only applies slot corrections when the resulting 10-character string validates against an Indian registration format and state code.
* **Whole-string weighted voting:** Within each frame, each distinct normalized text votes once (using the highest OCR confidence across engines/variants), weighted by `ocr_confidence * plate_det_confidence`.
* **Conservative confirmation:** A reading is marked `CONFIRMED` only when it matches an Indian registration format, reaches `min_support_frames` (default `3`), clears `min_vote_confidence` (`0.60`), achieves `min_weight_share` (`0.60`) and `min_margin_share` (`0.25`) over the runner-up, and has no unresolved confusable character disagreement against another valid format candidate.
* **Track-based identity & deduplication:** Plates are tracked via their associated ByteTrack vehicle ID (or an IoU orphan tracker when unassociated). At finalization, `EvidenceStore.deduplicate()` merges fragmented/unassociated tracks sharing the same Indian-format plate text, and `finalize_crops()` locks the saved crop to the winning plate text.
* **Adaptive preprocessing:** Runs `color` and `clahe` first; runs `sharpen`, `bilateral`, `otsu`, `adaptive`, and `perspective` only when the primary OCR confidence falls below `fallback_trigger_confidence` (`0.60`).
* **Annotated visualization:** `utils/visualization.py` renders uniform Sky Blue vehicle boxes with scaled thickness and class labels (`car`, `bike`, `truck`, `bus`, `auto`), alongside green confirmed / orange unconfirmed plate overlays.

## 7. Testing

Run the unit and integration test suite:

```bash
python -m pytest -q
# or:
python -m unittest discover -s tests -t .
```

* Tests using synthetic stubs (`tests/test_pipeline_stub.py`, `tests/test_consensus.py`, etc.) verify pipeline mechanics, tracking, consensus, exports, and visualization without requiring model weights or video files.
* `tests/test_e2e.py` tests real end-to-end video inference and is **automatically skipped** unless `input/sample.mp4` (or `NEXUS_E2E_VIDEO`) and both `.pt` weight files exist:

```bash
cp /path/to/traffic_clip.mp4 input/sample.mp4
python -m pytest tests/test_e2e.py -q -s
```

## 8. Troubleshooting

| Symptom | Fix |
|---|---|
| `vehicle weights not found at ...` | Place `yolov8n.pt` in `models/weights/` or run `python scripts/setup_models.py --download-vehicle`. |
| `plate weights not found at ...` | Place your trained `license_plate_detector.pt` in `models/weights/` or pass `--plate-weights`. |
| `EasyOCR could not start ... prepare-ocr` | Run `python main.py prepare-ocr` once with internet access. |
| ByteTrack / `lap` import error | Run `pip install "lapx>=0.5.9,<0.6"`. |
| MPS error mid-run on macOS | Falls back to CPU automatically, or pass `--device cpu`. |
| Annotated video won't play in browser | Install `ffmpeg` (`brew install ffmpeg`); without it, output falls back to `mp4v` encoding. |
| Slow processing on CPU | Use `--stride 2`, `--max-frames 300`, or `--device mps` (Apple Silicon) / `cuda`. |

"""Explicit, opt-in model weights setup and integrity verification for NEXUS ANPR.

This script is NEVER invoked automatically during ANPR inference. Run it manually
when setting up a fresh clone:

    python scripts/setup_models.py --verify
    python scripts/setup_models.py --download-vehicle
"""
from __future__ import annotations

import argparse
import hashlib
import shutil
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import WEIGHTS_DIR  # noqa: E402
from models.model_manager import ModelError, validate_weights_path  # noqa: E402


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def download_vehicle_weights(target: Path, force: bool = False) -> None:
    if target.exists() and not force:
        print(f"[skip] Vehicle weights already exist at {target}")
        return
    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise SystemExit("ultralytics is required. Run: pip install -r requirements.txt") from exc

    target.parent.mkdir(parents=True, exist_ok=True)
    print("Downloading official YOLOv8n COCO weights via Ultralytics...")
    YOLO("yolov8n.pt")
    downloaded = Path("yolov8n.pt")
    if downloaded.is_file():
        shutil.move(str(downloaded), str(target))
        print(f"[ok] Saved vehicle weights to {target}")
    else:
        raise SystemExit(
            "Ultralytics did not write yolov8n.pt to the current directory. "
            "Download yolov8n.pt from https://github.com/ultralytics/assets/releases "
            f"and place it at {target}."
        )


def verify_weights(vehicle_path: Path, plate_path: Path, load_check: bool = True) -> int:
    missing = 0
    for role, path in (("vehicle", vehicle_path), ("plate", plate_path)):
        try:
            resolved = validate_weights_path(path, role)
            size_mb = resolved.stat().st_size / (1024 * 1024)
            digest = sha256_file(resolved)
            print(f"[ok] {role:7s} | {resolved} ({size_mb:.2f} MB) | sha256={digest[:16]}...")
            if load_check:
                from ultralytics import YOLO
                model = YOLO(str(resolved))
                names = getattr(model, "names", {})
                print(f"     loaded classes: {names}")
        except ModelError as exc:
            print(f"[MISSING] {role}: {exc}")
            missing += 1
        except Exception as exc:
            print(f"[ERROR] {role} failed to load: {exc}")
            missing += 1
    return 1 if missing else 0


def main() -> int:
    parser = argparse.ArgumentParser(description="NEXUS ANPR explicit model weights setup & verifier")
    parser.add_argument("--download-vehicle", action="store_true",
                        help="Explicitly download official yolov8n.pt into models/weights/")
    parser.add_argument("--force", action="store_true", help="Overwrite existing yolov8n.pt")
    parser.add_argument("--no-load", action="store_true", help="Skip loading .pt files with Ultralytics")
    parser.add_argument("--verify", action="store_true", help="Verify weights (default action)")
    args = parser.parse_args()

    vehicle_path = WEIGHTS_DIR / "yolov8n.pt"
    plate_path = WEIGHTS_DIR / "license_plate_detector.pt"

    if args.download_vehicle:
        download_vehicle_weights(vehicle_path, force=args.force)

    return verify_weights(vehicle_path, plate_path, load_check=not args.no_load)


if __name__ == "__main__":
    sys.exit(main())

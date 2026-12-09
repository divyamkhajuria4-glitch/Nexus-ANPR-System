"""Dedicated license-plate detector (requires user-supplied plate weights)."""
from __future__ import annotations

import logging
from typing import Any, List, Tuple

import numpy as np

from config import Config
from models.model_manager import ModelError, ModelManager
from models.vehicle_detector import to_numpy
from records import BBox, PlateDet
from utils.device import DeviceContext

logger = logging.getLogger(__name__)

_PLATE_CLASS_NAMES = frozenset({
    "license plate",
    "licenseplate",
    "number plate",
    "numberplate",
    "plate",
    "registration plate",
})


def _is_plate_class_name(name: str) -> bool:
    normalized = " ".join(name.strip().lower().replace("_", " ").replace("-", " ").split())
    return normalized in _PLATE_CLASS_NAMES


_COCO_MARKER_CLASSES = frozenset({"person", "car", "truck", "bus"})


def _normalize_class_names(raw_names: Any) -> dict[int, str]:
    if isinstance(raw_names, dict):
        out: dict[int, str] = {}
        for k, v in raw_names.items():
            try:
                out[int(k)] = str(v)
            except (TypeError, ValueError):
                continue
        return out
    if isinstance(raw_names, (list, tuple)):
        return {i: str(v) for i, v in enumerate(raw_names)}
    return {}


def parse_plate_results(results: Any, class_ids: Any = None) -> List[PlateDet]:
    if not results:
        return []
    res = results[0]
    boxes = getattr(res, "boxes", None)
    if boxes is None or len(boxes) == 0:
        return []
    xyxy = to_numpy(boxes.xyxy).reshape(-1, 4)
    conf = to_numpy(boxes.conf).reshape(-1)
    cls = to_numpy(boxes.cls).reshape(-1).astype(int) if getattr(boxes, "cls", None) is not None else None
    out: List[PlateDet] = []
    for i in range(len(xyxy)):
        if class_ids is not None and cls is not None and int(cls[i]) not in class_ids:
            continue
        bbox = BBox(*[float(v) for v in xyxy[i]])
        if not bbox.is_finite() or bbox.area <= 0:
            continue
        out.append(PlateDet(bbox=bbox, confidence=float(conf[i])))
    return out


class PlateDetector:
    def __init__(self, manager: ModelManager, config: Config, device: DeviceContext) -> None:
        self._manager = manager
        self._cfg = config
        self._device = device

    def _resolve_plate_class_ids(self, model: Any) -> Tuple[int, ...]:
        class_map = _normalize_class_names(getattr(model, "names", None))
        configured = self._cfg.detection.plate_class_ids

        if configured is None:
            if not class_map:
                raise ModelError(
                    "Plate model class names are unavailable and detection.plate_class_ids is not set. "
                    "Supply a properly labelled plate-detector .pt file or explicitly configure detection.plate_class_ids."
                )
            plate_ids = tuple(cid for cid, name in class_map.items() if _is_plate_class_name(name))
            if not plate_ids:
                lower_names = {name.strip().lower() for name in class_map.values()}
                coco_hits = sorted(lower_names & _COCO_MARKER_CLASSES)
                if coco_hits:
                    raise ModelError(
                        f"Loaded plate model appears to be a general-object/COCO model "
                        f"(found classes {coco_hits} and no license-plate class). "
                        "Supply a dedicated plate-detector .pt file or explicitly configure a valid class mapping."
                    )
                raise ModelError(
                    f"Plate model class names {class_map} do not identify a license-plate class. "
                    "Supply a properly labelled plate-detector .pt file or explicitly configure detection.plate_class_ids."
                )
            return plate_ids

        configured_tuple = tuple(configured)
        if not configured_tuple:
            raise ModelError(
                "Configured detection.plate_class_ids is empty; provide at least one plate class ID "
                "or set it to None for automatic detection."
            )
        if not class_map:
            logger.warning(
                "Plate model class names are unavailable; using explicitly configured detection.plate_class_ids=%s.",
                configured_tuple,
            )
            return configured_tuple

        missing_ids = [cid for cid in configured_tuple if cid not in class_map]
        if missing_ids:
            raise ModelError(
                f"Configured detection.plate_class_ids {tuple(missing_ids)} not found in "
                f"plate model classes {class_map}."
            )

        non_plate = [
            (cid, class_map[cid])
            for cid in configured_tuple
            if not _is_plate_class_name(class_map[cid])
        ]
        if non_plate:
            raise ModelError(
                f"Configured detection.plate_class_ids includes non-plate class(es) {non_plate}. "
                "Non-plate classes cannot enter the plate OCR pipeline."
            )
        return configured_tuple

    def warmup(self) -> None:
        model = self._manager.get("plate")
        self._resolve_plate_class_ids(model)

    def reset(self) -> None:  # stateless; present so pipelines can treat detectors uniformly
        return None

    def detect(self, frame: np.ndarray) -> List[PlateDet]:
        model = self._manager.get("plate")
        plate_class_ids = self._resolve_plate_class_ids(model)
        det = self._cfg.detection

        def _run(device: str) -> Any:
            return model.predict(frame, conf=det.plate_conf, iou=det.plate_iou,
                                 imgsz=det.plate_imgsz, device=device, verbose=False)

        return parse_plate_results(self._device.run(_run), plate_class_ids)

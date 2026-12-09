import tempfile
import unittest
from pathlib import Path

import numpy as np

from config import Config, ModelConfig
from models.model_manager import ModelError, ModelManager, ModelNotFoundError, validate_weights_path
from models.plate_detector import PlateDetector
from records import BBox
from tests.stubs import FakeBoxes, FakeResult
from utils.device import DeviceContext


class WeightsValidationTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(lambda: __import__("shutil").rmtree(self.tmp, ignore_errors=True))

    def test_missing_file_gives_actionable_error(self):
        with self.assertRaises(ModelNotFoundError) as cm:
            validate_weights_path(self.tmp / "nope.pt", "plate")
        self.assertIn("nope.pt", str(cm.exception))
        self.assertIn("COCO model cannot detect plates", str(cm.exception))

    def test_wrong_extension_and_empty_file(self):
        bad = self.tmp / "m.onnx"; bad.write_bytes(b"x")
        with self.assertRaises(ModelError):
            validate_weights_path(bad, "vehicle")
        empty = self.tmp / "e.pt"; empty.write_bytes(b"")
        with self.assertRaises(ModelError):
            validate_weights_path(empty, "vehicle")

    def test_directory_rejected(self):
        d = self.tmp / "dir.pt"; d.mkdir()
        with self.assertRaises(ModelError):
            validate_weights_path(d, "vehicle")

    def test_valid_file_accepted(self):
        ok = self.tmp / "ok.pt"; ok.write_bytes(b"weights")
        self.assertEqual(validate_weights_path(ok, "vehicle"), ok.resolve())


class ModelManagerTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(lambda: __import__("shutil").rmtree(self.tmp, ignore_errors=True))
        (self.tmp / "v.pt").write_bytes(b"v")
        (self.tmp / "p.pt").write_bytes(b"p")
        self.cfg = ModelConfig(vehicle_weights=self.tmp / "v.pt", plate_weights=self.tmp / "p.pt")
        self.loads = []

    def loader(self, path):
        self.loads.append(path.name)
        return object()

    def test_lazy_and_cached(self):
        mm = ModelManager(self.cfg, self.loader)
        self.assertEqual(self.loads, [])                 # nothing loaded at construction
        a = mm.get("vehicle"); b = mm.get("vehicle")
        self.assertIs(a, b)
        self.assertEqual(self.loads, ["v.pt"])           # loaded exactly once
        self.assertFalse(mm.is_loaded("plate"))

    def test_release_clears_cache(self):
        mm = ModelManager(self.cfg, self.loader)
        mm.get("plate"); mm.release()
        self.assertFalse(mm.is_loaded("plate"))
        mm.get("plate")
        self.assertEqual(self.loads, ["p.pt", "p.pt"])

    def test_loader_never_called_for_missing_weights(self):
        cfg = ModelConfig(vehicle_weights=self.tmp / "missing.pt", plate_weights=self.tmp / "p.pt")
        mm = ModelManager(cfg, self.loader)
        with self.assertRaises(ModelNotFoundError):
            mm.get("vehicle")
        self.assertEqual(self.loads, [])                 # i.e. no download attempt can happen

    def test_loader_failure_wrapped(self):
        def broken(path): raise RuntimeError("corrupt")
        with self.assertRaises(ModelError) as cm:
            ModelManager(self.cfg, broken).get("vehicle")
        self.assertIn("corrupt", str(cm.exception))

    def test_unknown_role(self):
        with self.assertRaises(ValueError):
            ModelManager(self.cfg, self.loader).get("tank")


class PlateModelValidationTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(lambda: __import__("shutil").rmtree(self.tmp, ignore_errors=True))
        (self.tmp / "v.pt").write_bytes(b"v")
        (self.tmp / "p.pt").write_bytes(b"p")

    def _detector(self, names, plate_class_ids=None, predictions=None):
        cfg = Config()
        cfg.models = ModelConfig(vehicle_weights=self.tmp / "v.pt", plate_weights=self.tmp / "p.pt")
        cfg.detection.plate_class_ids = plate_class_ids

        class StubModel:
            def __init__(self, class_names, preds):
                self.names = class_names
                self._preds = preds or []

            def predict(self, *_args, **_kwargs):
                return self._preds

        mm = ModelManager(cfg.models, loader=lambda _path: StubModel(names, predictions))
        return PlateDetector(mm, cfg, DeviceContext("cpu")), mm

    def test_dedicated_plate_classes_accepted(self):
        for name in (
            "license_plate", "license plate", "license-plate", "licenseplate",
            "number_plate", "number plate", "numberplate", "plate",
            "registration_plate", "registration plate", "License_Plate",
        ):
            with self.subTest(name=name):
                det, mm = self._detector({0: name})
                det.warmup()
                self.assertTrue(mm.is_loaded("plate"))

    def test_unrelated_plate_substrings_and_ambiguous_classes_rejected(self):
        for name in ("dinner_plate", "ceramic_plate", "platelet", "template", "template_matching", "vehicle"):
            with self.subTest(name=name):
                det, _ = self._detector({0: name})
                with self.assertRaises(ModelError):
                    det.warmup()

    def test_coco_model_rejected_with_clear_error(self):
        det, _ = self._detector({0: "person", 2: "car", 5: "bus", 7: "truck"})
        with self.assertRaises(ModelError) as cm:
            det.warmup()
        self.assertIn("COCO", str(cm.exception))

    def test_missing_class_names_rejected_by_default_and_warned_when_configured(self):
        det_default, _ = self._detector(None, plate_class_ids=None)
        with self.assertRaises(ModelError):
            det_default.warmup()

        det_explicit, mm = self._detector(None, plate_class_ids=(0,))
        with self.assertLogs("models.plate_detector", level="WARNING") as logs:
            det_explicit.warmup()
        self.assertTrue(mm.is_loaded("plate"))
        self.assertTrue(any("unavailable" in msg.lower() for msg in logs.output))

    def test_invalid_or_non_plate_configured_class_ids_raise_error(self):
        det_missing, _ = self._detector({0: "license_plate"}, plate_class_ids=(1,))
        with self.assertRaises(ModelError) as cm:
            det_missing.warmup()
        self.assertIn("plate_class_ids", str(cm.exception))

        det_car, _ = self._detector({0: "car", 1: "license_plate"}, plate_class_ids=(0,))
        with self.assertRaises(ModelError) as cm_car:
            det_car.warmup()
        self.assertIn("non-plate", str(cm_car.exception).lower())

        for bad_name in ("vehicle", "motorcycle", "platelet", "template", "person", "truck", "bus"):
            with self.subTest(bad_name=bad_name):
                det_bad, _ = self._detector({0: bad_name, 1: "license_plate"}, plate_class_ids=(0,))
                with self.assertRaises(ModelError) as cm_bad:
                    det_bad.warmup()
                self.assertIn("0", str(cm_bad.exception))
                self.assertIn(bad_name, str(cm_bad.exception))

        for empty_ids in ((), []):
            with self.subTest(empty_ids=empty_ids):
                det_empty, _ = self._detector({0: "license_plate"}, plate_class_ids=empty_ids)
                with self.assertRaises(ModelError) as cm_empty:
                    det_empty.warmup()
                self.assertIn("empty", str(cm_empty.exception).lower())

        for good_name in ("license_plate", "number_plate", "plate", "registration_plate", "registration plate"):
            with self.subTest(good_name=good_name):
                det_ok, mm = self._detector({0: "car", 1: good_name}, plate_class_ids=(1,))
                det_ok.warmup()
                self.assertTrue(mm.is_loaded("plate"))

    def test_list_and_tuple_class_names_supported(self):
        for names in (["license_plate"], ("number plate",)):
            with self.subTest(names=names):
                det, mm = self._detector(names)
                det.warmup()
                self.assertTrue(mm.is_loaded("plate"))

    def test_multiclass_detect_filters_out_non_plate_detections(self):
        frame = np.zeros((100, 200, 3), dtype=np.uint8)
        boxes = FakeBoxes(
            np.array([[10, 10, 50, 25], [80, 20, 180, 90]], float),
            np.array([0.91, 0.95]),
            np.array([0, 1]),
        )
        # {0: "license_plate", 1: "car"} with default plate_class_ids=None -> keeps only class 0
        det1, _ = self._detector({0: "license_plate", 1: "car"}, predictions=[FakeResult(boxes)])
        out1 = det1.detect(frame)  # works even when called independently without warmup()
        self.assertEqual(len(out1), 1)
        self.assertEqual(out1[0].bbox, BBox(10, 10, 50, 25))

        # {0: "car", 1: "license_plate"} with default plate_class_ids=None -> keeps only class 1
        det2, _ = self._detector({0: "car", 1: "license_plate"}, predictions=[FakeResult(boxes)])
        out2 = det2.detect(frame)
        self.assertEqual(len(out2), 1)
        self.assertEqual(out2[0].bbox, BBox(80, 20, 180, 90))

        # {0: "car", 1: "license_plate"} with explicit plate_class_ids=(1,) -> keeps only class 1
        det3, _ = self._detector({0: "car", 1: "license_plate"}, plate_class_ids=(1,), predictions=[FakeResult(boxes)])
        out3 = det3.detect(frame)
        self.assertEqual(len(out3), 1)
        self.assertEqual(out3[0].bbox, BBox(80, 20, 180, 90))


if __name__ == "__main__":
    unittest.main()

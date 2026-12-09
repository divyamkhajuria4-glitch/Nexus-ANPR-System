"""Regression test using an actual cropped plate image expecting KA03NU7762."""
import unittest
from pathlib import Path

import cv2

from config import Config
from recognition.consensus import compute_consensus
from recognition.ocr_engine import EasyOCREngine, OCRRunner, OCRUnavailableError
from records import PlateStatus

FIXTURE = Path(__file__).resolve().parent / "fixtures" / "plate_ka03nu7762.png"


class KA03NU7762RegressionTests(unittest.TestCase):
    def test_actual_plate_image_recognizes_ka03nu7762_without_o_to_zero_hack(self):
        self.assertTrue(FIXTURE.is_file(), f"Missing fixture: {FIXTURE}")
        img = cv2.imread(str(FIXTURE))
        self.assertIsNotNone(img)

        cfg = Config()
        cfg.ocr.enable_slot_normalization = False  # No O->0 or I->1 substitution
        runner = OCRRunner([EasyOCREngine(cfg)], cfg)
        try:
            runner.warmup()
        except OCRUnavailableError as exc:
            self.skipTest(f"EasyOCR local models unavailable: {exc}")

        obs = runner.read_plate(img, frame_index=129, timestamp_s=2.58, det_conf=0.95)
        self.assertTrue(obs)

        # All primary variants extract KA03NU7762 while preserving distinct raw_text
        self.assertTrue(all(o.normalized_text == "KA03NU7762" for o in obs), obs)
        self.assertTrue(any(o.raw_text != o.normalized_text for o in obs))
        self.assertTrue(any(o.raw_text == "KA03NU7762" and o.ocr_confidence >= 0.85 for o in obs))

        # Single-image consensus: 100% share for KA03NU7762, but UNCERTAIN because only 1 frame (< 3)
        cons = compute_consensus(obs, cfg.consensus, final=True)
        self.assertEqual(cons.best_guess, "KA03NU7762")
        self.assertEqual(cons.support_frames, 1)
        self.assertEqual(cons.status, PlateStatus.UNCERTAIN)
        self.assertIsNone(cons.text)


if __name__ == "__main__":
    unittest.main()

import unittest

import numpy as np

from records import BBox, VehicleDet
from utils.visualization import _format_vehicle_label, _scale, draw_frame


class VisualizationTests(unittest.TestCase):
    def test_vehicle_label_normalization(self):
        self.assertEqual(_format_vehicle_label("car"), "car")
        self.assertEqual(_format_vehicle_label("motorcycle"), "bike")
        self.assertEqual(_format_vehicle_label("motorbike"), "bike")
        self.assertEqual(_format_vehicle_label("truck"), "truck")
        self.assertEqual(_format_vehicle_label("bus"), "bus")
        self.assertEqual(_format_vehicle_label("auto_rickshaw"), "auto")
        self.assertEqual(_format_vehicle_label(None), "vehicle")

    def test_scale_increases_thickness_for_high_res(self):
        _, box_720, _ = _scale(np.zeros((720, 1280, 3), dtype=np.uint8))
        _, box_2160, _ = _scale(np.zeros((2160, 3840, 3), dtype=np.uint8))
        self.assertGreaterEqual(box_720, 2)
        self.assertGreater(box_2160, box_720)

    def test_draw_frame_renders_vehicles_and_plates_without_mutation(self):
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        vehicles = [
            VehicleDet(BBox(50, 100, 300, 400), 0.9, 2, "car", 1),
            VehicleDet(BBox(400, 150, 550, 420), 0.85, 3, "motorcycle", 2),
        ]
        plates = [
            (BBox(120, 320, 240, 360), "KA03NU7762"),
            (BBox(440, 340, 510, 380), None),
        ]
        out = draw_frame(frame, vehicles, plates, [])
        self.assertEqual(out.shape, frame.shape)
        self.assertEqual(int(frame.sum()), 0)
        self.assertGreater(int(out.sum()), 0)


if __name__ == "__main__":
    unittest.main()

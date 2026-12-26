from types import SimpleNamespace

import numpy as np

from mot_track.detect import MAX_DET, NMS_IOU, boxes_from_result, detect_sequence


class _Arr:
    def __init__(self, a):
        self.a = np.asarray(a, dtype=np.float32)

    def cpu(self):
        return self

    def numpy(self):
        return self.a


def test_boxes_from_result_converts_xyxy_to_xywh_rows():
    boxes = SimpleNamespace(xyxy=_Arr([[10, 20, 40, 100], [0, 0, 5, 5]]), conf=_Arr([0.9, 0.2]))
    rows = boxes_from_result(SimpleNamespace(boxes=boxes), frame=7)
    assert rows.shape == (2, 6)
    assert rows[0].tolist() == [7, 10, 20, 30, 80, np.float32(0.9)]
    assert rows[1, 5] == np.float32(0.2)


def test_boxes_from_result_empty():
    boxes = SimpleNamespace(xyxy=_Arr(np.zeros((0, 4))), conf=_Arr([]))
    assert boxes_from_result(SimpleNamespace(boxes=boxes), frame=1).shape == (0, 6)


def test_detect_sequence_sets_nms_explicitly():
    """The cached boxes must not depend on the defaults of the installed ultralytics."""
    calls = []

    class FakeModel:
        def predict(self, img, **kwargs):
            calls.append(kwargs)
            boxes = SimpleNamespace(xyxy=_Arr([[10, 20, 30, 60]]), conf=_Arr([0.9]))
            return [SimpleNamespace(boxes=boxes)]

    seq = SimpleNamespace(frames=lambda: iter([(1, None), (2, None)]))
    rows, _ = detect_sequence(FakeModel(), seq, imgsz=1280, conf=0.05, device="cpu")
    assert rows[:, 0].tolist() == [1, 2]
    assert all(c["iou"] == NMS_IOU and c["max_det"] == MAX_DET for c in calls)

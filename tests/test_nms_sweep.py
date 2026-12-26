from mot_track.experiments import BYTE_GRID, SORT_GRID, best_runs, grid, search_space
from mot_track.nms_sweep import choose, source_name, to_markdown


def _row(hota):
    return {"params": {"a": 1}, "HOTA": hota, "IDF1": 50.0, "IDSW": 10}


def test_choose_uses_the_mean_of_both_trackers():
    # 0.5 is best for ByteTrack alone, but 0.6 has the higher mean.
    per_iou = {
        0.5: {"sort": _row(40.0), "bytetrack": _row(52.0)},
        0.6: {"sort": _row(45.0), "bytetrack": _row(51.0)},
    }
    assert choose(per_iou) == 0.6
    assert "| **0.6** | 48.00 |" in to_markdown(per_iou, 0.6)


def test_search_space_covers_both_grids_on_the_given_detections():
    space = search_space("boxes")
    assert len(space) == len(grid(SORT_GRID)) + len(grid(BYTE_GRID))
    assert {dets for _, dets, _ in space.values()} == {"boxes"}


def test_best_runs_picks_highest_hota_per_tracker():
    def run(tracker, hota):
        return {"tracker": tracker, "combined": {"HOTA": hota}}

    results = {"s1": run("sort", 1), "s2": run("sort", 2), "b1": run("bytetrack", 9)}
    assert best_runs(results) == {"sort": "s2", "bytetrack": "b1"}


def test_source_name():
    assert source_name(0.3) == "yolo11x-iou30"

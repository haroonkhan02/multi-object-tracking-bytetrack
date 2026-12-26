"""Choose the detector's NMS threshold on the tune halves.

NMS runs after the network, so one forward pass per frame gives the boxes for every threshold.
Each threshold then gets the full tracker grid from `experiments.py`. SORT and ByteTrack must see
the same boxes to stay comparable, so one threshold is chosen for both: the one with the highest
mean of the two best HOTA scores.

    mot-nms detect   # -> outputs/detections/yolo11x-iou<NN>/
    mot-nms tune     # -> reports/nms_tuning.{json,md}
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from .config import MODELS_DIR, REPORTS_DIR
from .dataset import Sequence, list_sequences
from .detect import MAX_DET, PERSON, boxes_from_result, det_cache_path, pick_device
from .experiments import best_runs, run_configs, search_space

MODEL = "yolo11x"
IOUS = (0.3, 0.4, 0.5, 0.6, 0.7, 0.8)
TRACKERS = ("sort", "bytetrack")


def source_name(iou: float) -> str:
    return f"{MODEL}-iou{round(100 * iou)}"


def sweep_predictor(ious: tuple[float, ...]):
    """An ultralytics predictor that applies NMS once per threshold to the same raw output."""
    from ultralytics.models.yolo.detect import DetectionPredictor

    class SweepPredictor(DetectionPredictor):
        def postprocess(self, preds, img, orig_imgs, **kwargs):
            raw = preds[0] if isinstance(preds, (list, tuple)) else preds
            self.sweep = {}
            for iou in ious:
                # NMS may edit its input, so every threshold gets its own copy.
                self.sweep[iou] = super().postprocess(raw.clone(), img, orig_imgs, iou=iou)[0]
            return [self.sweep[ious[0]]]

    return SweepPredictor


def detect(ious: tuple[float, ...] = IOUS) -> None:
    from ultralytics import YOLO

    model = YOLO(str(MODELS_DIR / f"{MODEL}.pt"))
    predictor = sweep_predictor(ious)
    for name in list_sequences():
        rows = {iou: [] for iou in ious}
        for frame, img in Sequence(name).frames():
            model.predict(
                img,
                predictor=predictor,
                imgsz=1280,
                conf=0.05,
                max_det=MAX_DET,
                classes=[PERSON],
                device=pick_device(),
                verbose=False,
            )
            for iou, result in model.predictor.sweep.items():
                rows[iou].append(boxes_from_result(result, frame))
        for iou, parts in rows.items():
            out = det_cache_path(source_name(iou), name)
            out.parent.mkdir(parents=True, exist_ok=True)
            np.save(out, np.concatenate(parts))
        print(name, {iou: sum(map(len, parts)) for iou, parts in rows.items()}, flush=True)


def tune_one(iou: float) -> dict:
    """Best grid point per tracker for one threshold, on the tune halves."""
    source = source_name(iou)
    results = run_configs(search_space(source), "tune", f"nms-{source}")
    return {
        t: {"params": results[k]["params"], **results[k]["combined"]}
        for t, k in best_runs(results).items()
    }


def choose(per_iou: dict[float, dict]) -> float:
    """Threshold with the highest mean HOTA of the two tuned trackers."""
    return max(per_iou, key=lambda i: np.mean([per_iou[i][t]["HOTA"] for t in TRACKERS]))


def to_markdown(per_iou: dict[float, dict], chosen: float) -> str:
    lines = [
        "# NMS threshold on the tune halves",
        "",
        f"{MODEL} boxes after NMS at each IoU threshold, first half of each MOT17 training "
        "sequence. Every row uses the best tracker parameters found by the full grid for that "
        "threshold. SORT and ByteTrack share one threshold, chosen by their mean HOTA.",
        "",
        "| NMS IoU | mean HOTA | SORT HOTA | SORT IDF1 | SORT IDSW "
        "| ByteTrack HOTA | ByteTrack IDF1 | ByteTrack IDSW |",
        "|" + "---|" * 8,
    ]
    for iou, r in sorted(per_iou.items()):
        cells = [f"**{iou}**" if iou == chosen else f"{iou}"]
        cells.append(f"{np.mean([r[t]['HOTA'] for t in TRACKERS]):.2f}")
        for t in TRACKERS:
            cells += [f"{r[t]['HOTA']:.2f}", f"{r[t]['IDF1']:.2f}", str(r[t]["IDSW"])]
        lines.append("| " + " | ".join(cells) + " |")
    lines += ["", "Best parameters at the chosen threshold:", ""]
    lines += [f"- {t}: `{json.dumps(per_iou[chosen][t]['params'])}`" for t in TRACKERS]
    return "\n".join(lines) + "\n"


def tune(ious: tuple[float, ...] = IOUS, workers: int = 3) -> float:
    with ProcessPoolExecutor(workers) as pool:
        per_iou = dict(zip(ious, pool.map(tune_one, ious), strict=True))
    chosen = choose(per_iou)
    payload = {"chosen": chosen, "per_iou": {str(i): r for i, r in per_iou.items()}}
    (REPORTS_DIR / "nms_tuning.json").write_text(json.dumps(payload, indent=1))
    (REPORTS_DIR / "nms_tuning.md").write_text(to_markdown(per_iou, chosen))
    print(to_markdown(per_iou, chosen))
    return chosen


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("stage", choices=["detect", "tune"])
    args = parser.parse_args(argv)
    detect() if args.stage == "detect" else tune()


if __name__ == "__main__":
    main()

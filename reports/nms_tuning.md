# NMS threshold on the tune halves

yolo11x boxes after NMS at each IoU threshold, first half of each MOT17 training sequence. Every row uses the best tracker parameters found by the full grid for that threshold. SORT and ByteTrack share one threshold, chosen by their mean HOTA.

| NMS IoU | mean HOTA | SORT HOTA | SORT IDF1 | SORT IDSW | ByteTrack HOTA | ByteTrack IDF1 | ByteTrack IDSW |
|---|---|---|---|---|---|---|---|
| 0.3 | 51.33 | 50.61 | 60.11 | 480 | 52.05 | 62.12 | 287 |
| **0.4** | 51.69 | 51.01 | 60.47 | 504 | 52.37 | 62.69 | 285 |
| 0.5 | 51.50 | 50.61 | 59.90 | 579 | 52.39 | 62.32 | 317 |
| 0.6 | 51.32 | 50.20 | 59.73 | 640 | 52.44 | 62.67 | 279 |
| 0.7 | 50.69 | 49.35 | 57.86 | 744 | 52.03 | 61.76 | 365 |
| 0.8 | 49.65 | 47.91 | 55.66 | 805 | 51.39 | 60.97 | 409 |

Best parameters at the chosen threshold:

- sort: `{"det_thresh": 0.2, "max_age": 30, "min_hits": 3}`
- bytetrack: `{"track_thresh": 0.2, "match_thresh": 0.95, "track_buffer": 30, "new_track_thresh": 0.3}`

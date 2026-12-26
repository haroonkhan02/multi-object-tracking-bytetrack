# Error analysis on the validation halves

54042 evaluated ground-truth boxes (second half of the seven MOT17 training sequences), matched to the tuned trackers with the CLEAR MOT rule at IoU 0.5. `dets >= t` is the share of boxes covered by a YOLO11x detection with score >= t (IoU >= 0.5), an upper bound on what a tracker using those boxes can recall. `IDSW/1k` is ID switches per 1000 boxes in the bin.

| tracker | recall | ID switches |
|---|---|---|
| SORT, tuned | 59.8 % | 360 |
| ByteTrack, tuned | 60.3 % | 215 |

## By visibility (annotated fraction of the person that is not occluded)

| bin | boxes | recall SORT, tuned | recall ByteTrack, tuned | recall dets >= 0.2 | recall dets >= 0.1 | recall any det | IDSW/1k SORT, tuned | IDSW/1k ByteTrack, tuned |
|---|---|---|---|---|---|---|---|---|
| 0.0-0.2 | 11576 | 17.4 | 20.2 | 37.4 | 40.3 | 42.2 | 11.1 | 7.9 |
| 0.2-0.4 | 8584 | 25.9 | 29.6 | 36.2 | 42.0 | 44.6 | 6.2 | 3.8 |
| 0.4-0.6 | 6951 | 54.0 | 52.3 | 58.3 | 64.9 | 66.8 | 7.6 | 5.3 |
| 0.6-0.8 | 5970 | 79.6 | 79.1 | 83.1 | 88.8 | 90.7 | 7.5 | 3.0 |
| 0.8-1.0 | 20961 | 93.4 | 92.3 | 95.5 | 96.6 | 97.0 | 3.8 | 1.7 |

## By box height

| bin | boxes | recall SORT, tuned | recall ByteTrack, tuned | recall dets >= 0.2 | recall dets >= 0.1 | recall any det | IDSW/1k SORT, tuned | IDSW/1k ByteTrack, tuned |
|---|---|---|---|---|---|---|---|---|
| 0-50 px | 1636 | 30.9 | 31.0 | 39.6 | 43.9 | 46.4 | 15.9 | 9.2 |
| 50-100 px | 7613 | 47.0 | 46.7 | 57.7 | 61.3 | 64.0 | 13.8 | 8.1 |
| 100-200 px | 27204 | 54.7 | 55.6 | 63.4 | 68.7 | 70.5 | 4.8 | 2.5 |
| >= 200 px | 17589 | 76.0 | 76.2 | 80.7 | 81.0 | 81.3 | 5.6 | 3.9 |

## By overlap with another person (max IoU with any other box in the frame)

| bin | boxes | recall SORT, tuned | recall ByteTrack, tuned | recall dets >= 0.2 | recall dets >= 0.1 | recall any det | IDSW/1k SORT, tuned | IDSW/1k ByteTrack, tuned |
|---|---|---|---|---|---|---|---|---|
| none | 12976 | 66.2 | 65.9 | 67.6 | 70.6 | 71.8 | 3.3 | 1.1 |
| 0-0.1 | 10007 | 66.3 | 66.2 | 68.5 | 71.6 | 73.0 | 5.6 | 3.7 |
| 0.1-0.3 | 14206 | 65.2 | 65.6 | 67.0 | 69.8 | 71.3 | 8.7 | 4.9 |
| > 0.3 | 16853 | 46.5 | 48.1 | 67.2 | 71.7 | 73.3 | 8.1 | 5.6 |

## ID switches by frames unmatched before the switch

Gap 0 means the person was matched in the previous frame and the ID jumped to another track (usually a swap between neighbours). Longer gaps are identities lost while the person was missed, typically during an occlusion.

| tracker | gap 0 | gap 1-10 | gap 11-30 | gap 31+ |
|---|---|---|---|---|
| SORT, tuned | 72 | 135 | 104 | 49 |
| ByteTrack, tuned | 28 | 77 | 73 | 37 |

## Per sequence

| sequence | camera | boxes | mean overlap | share vis < 0.4 | IDSW SORT, tuned | IDSW ByteTrack, tuned |
|---|---|---|---|---|---|---|
| MOT17-02 | static | 9913 | 0.318 | 60 % | 82 | 52 |
| MOT17-04 | static | 24226 | 0.198 | 35 % | 35 | 19 |
| MOT17-05 | moving | 3363 | 0.178 | 37 % | 63 | 41 |
| MOT17-09 | static | 2892 | 0.351 | 39 % | 24 | 23 |
| MOT17-10 | moving | 5946 | 0.155 | 21 % | 83 | 51 |
| MOT17-11 | moving | 4527 | 0.175 | 31 % | 26 | 15 |
| MOT17-13 | moving | 3175 | 0.148 | 18 % | 47 | 14 |

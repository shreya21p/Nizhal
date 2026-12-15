# Working real-video development demos

Open `out/working-demo/index.html`. These are two selected development examples, not an independent accuracy benchmark.

## Positive: following

- Actual BEHAVE camera excerpt: source seconds 240–264.
- Source markup: Following, participants IDs 0 and 1, [251.68, 255.36) seconds.
- Model: one short-following review candidate, tracker ID12 following ID11, first emitted at **253.60 seconds**.
- Model emission is **1.92 seconds after source event onset** and inside the labelled interval.
- In the exported 24-second replay, jump to **13.6 seconds** to see `REVIEW` and the real tracked people.
- Evaluation-only centroid association maps ID12 to reference ID1 and ID11 to reference ID0 with dominant-ID purity
  of 100% over 20 and 16 matched common frames respectively. No reference box is used for model inference.

The source paper/site describes Following as “being followed” without an explicit example fixing actor order.
An earlier evaluator inferred the opposite direction from the Approach example; that was not justified. The new
evaluation checks the original participant pair unordered and checks model direction separately against visible motion.
The human annotation boxes are loose/misaligned around this interval; standard IoU coverage is reported separately
(13.75% on this excerpt's common sampled frames), rather than presenting centroid ID agreement as localization accuracy.
This event hit does not imply perfect frame-level onset/offset classification: the candidate persists slightly beyond
the annotated end. The camera replay and complete model windows are available for inspection.

## Negative: companions

- Actual CAVIAR `Meet_WalkSplit` camera sequence, 24.96 seconds.
- Source scene: people meet, walk together, and split. The declared demonstration expectation is no persistent-following
  candidate; CAVIAR does not provide a dedicated stalking label.
- Improved model: **282 assessed short windows, zero review candidates**.
- This is an assessed negative example, rather than the previous pipeline's no-evidence result.

## Changes that made these demos work

YOLOv8s replaces YOLOv8n in this preset. Detector confidence is 0.05; ByteTrack now has compatible thresholds
(`track_high_thresh=0.10`, `track_low_thresh=0.03`, `new_track_thresh=0.10`, score fusion disabled). Previously,
lower-confidence detections could not initialize IDs under the default 0.25 tracker threshold. The lobby camera is
rotated by 270 degrees for inference, then boxes are mapped back to the original pixel coordinates. BEHAVE uses
its upright camera orientation. Original defaults remain available.

The optional short detector uses two seconds of co-visible motion and three consecutive positive windows. It requires
same-direction movement, a follower consistently behind the leader, low lateral separation, and a delayed path fit
substantially better than simultaneous proximity. It produces a **short-following review candidate**; it is not the
original 20-second persistent-following alert. The old scorer still reports zero alerts on these clips. No neural-network
fine-tuning or fight/fall classifier was added.

| Clip | Previous tracked-box coverage | Improved tracked-box coverage |
|---|---:|---:|
| Companions | 56/894 = 6.3% | 361/894 = 40.4% |
| Fight/chase | 62/773 = 8.0% | 378/773 = 48.9% |

These use the same source annotations, sampled frames and IoU≥0.3 matching. Coverage remains incomplete; it is
not precision or overall detection accuracy. Development-frame comparisons and settings were inspected during this
session, so results must not be labelled held-out test accuracy. No labels, actor IDs or event timestamps enter the
short detector. Ground truth is used only after predictions to evaluate the demos.

## Reproduce

```bash
# Reuse cached detections and rebuild the reviewed demos
python3 working_demo.py

# Re-extract with the installed video environment, then rebuild
/private/tmp/nizhal-video-venv/bin/python working_demo.py --extract

# Use the optional mode with another tracks file
python3 run.py --tracks tracks.json --mode short --out out/short --no-render
```

The pretrained weights are `data/yolov8s.pt` from
https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8s.pt. The working evaluation records its SHA-256.
Install project requirements in a native-filesystem environment if the temporary environment no longer exists.
All outputs remain local. An improved detector is not evidence of intent, and review candidates require human judgment.

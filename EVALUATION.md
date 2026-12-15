# Nizhal MVP evaluation

Measured on 14 December 2026. This is an operational offline prototype with substantial recall limitations,
not a validated stalking detector. The existing simulation, person tracker, movement scorer, replay and human-review
workflow are reused. No new model was trained.

Open [the local results page](out/evaluation/index.html) for individual reports, plots and replays.
Machine-readable results are in [out/evaluation/evaluation.json](out/evaluation/evaluation.json);
[evaluation_summary.json](evaluation_summary.json) keeps a compact snapshot in the repository.

## Simulation

Six constructed scenarios were evaluated at seeds 12–16 (30 cases). Seed 0 was used during development;
these are different random realizations of the same constructed scenarios, not independent real-world test scenes.
The path-copying requirement was introduced after inspecting false alerts in the seed-0 crowd case.

| Scenario | Cases | Result |
|---|---:|---|
| Delayed following around bends | 5 | Correct follower/leader pair detected in all 5 |
| Companions | 5 | No alerts |
| Opposite-direction walking | 5 | No alerts |
| Queue | 5 | No alerts |
| Original simulator's crowd with straight-path follower | 5 | Following pair missed |
| Sparse observations of a delayed follower | 5 | Following pair missed; insufficient continuous observations |

Directed-pair totals: **5 true positives, 0 false positives, 10 false negatives**.
Precision is 100% over just five predicted pairs; recall is **33.3%**, F1 **0.50**.
The conservative configuration trades sensitivity for fewer alerts. Sparse-track positives remain in the recall
denominator; they are not silently excluded. These figures do not establish real-world accuracy.

The existing proximity baseline, evaluated as unordered pairs, produced 10 true positives, 142 false positives and
5 false negatives (6.6% precision, 66.7% recall). It cannot identify follower direction, so its metric differs from
the main directed-pair metric.

## BEHAVE ground-truth trajectories

Downloaded Edinburgh BEHAVE Sequence0 and its annotations into `data/behave`. Preparation records SHA-256
hashes, validates video metadata and handles inclusive, one-based XML frame spans. See
[dataset inspection notes](data/behave/README.md).

The 448-second source video has six annotated IDs and one labelled Following interval lasting **3.68 seconds**.
Nizhal uses its existing 20-second evidence window and 10-second candidate overlap, plus conservative group
and multiple-leader suppression. **0/1 following events detected**; there were no alerts on 6.21 video minutes
covered by selected explicit negative labels. This zero false-alert result must be read alongside the missed positive.
The short event, observation gaps and full-clip suppression all limit sensitivity; the window mismatch alone does
not prove why every configuration would fail.

Scoring the annotated full clip took approximately **5.45 seconds**, excluding conversion, plotting and rendering.
No parameters were fitted to make this single brief event pass. Incomplete annotations mean unlabelled times and
participant pairs are unknown, not negative. A true detection requires the correct directed IDs and its first emission
inside the labelled event; emission time is scoring-window end. Missed events have no measurable detection delay.

## Video → YOLO → ByteTrack → scorer → replay

The actual 60-second video excerpt at [220, 280) seconds was processed using pretrained YOLOv8n,
Ultralytics 8.4.239, ByteTrack, CPU, 640-pixel inference size, confidence 0.25 and stride 5.
The 300 sampled frames took **28.53 seconds** including model loading, decoding and tracking, about 10.5 sampled
frames/second. Scoring added **0.22 seconds**; plots/replay export and environment setup are excluded.
This batch throughput does not establish live-system latency.

The detector generated 23 track IDs, of which 7 met the scorer's duration requirement. It produced no alerts and
missed the one following event. Diagnostic per-frame IoU assignment covered **470/864 annotated boxes (54.4%)**.
Detector IDs were associated to annotation IDs using IoU ≥0.3, at least five matching frames and dominant-ID purity
≥0.6, solely for evaluation. This is not official MOT accuracy or a detection precision estimate; ground truth is incomplete.
Fragmented IDs and missing detections around the short event are visible failure modes.

## Verification and practical next step

Twelve regression tests pass, covering annotation alignment, calibration forwarding, missing-observation gaps,
event timing, follower direction, negative examples, suppression, and detector-ID association. The original synthetic
CLI and report generation still run. Existing alert outputs intentionally change where invalid evidence is removed.

The next useful validation input is a small set of consented, staged 30–60 second fixed-camera clips with continuous
visible following, companions, queues and unrelated pedestrians. Reserve separate recordings and camera placements
for final evaluation. Improving continuity and crowded-scene recall is necessary before claiming a useful live pilot.

Full-clip scene classification, event rarity and multiple-leader suppression make the current analysis offline.
Replay and human confirmation/dismissal remain available; no external escalation is automated.

## Additional CAVIAR camera footage (15 December 2026)

[Open the real-camera gallery](out/camera-demo/index.html) for five further scenarios: fight/chase, a person falling,
companions walking and splitting up, crossing paths, and shared corridor walking. Original camera footage and the
existing tracking/scoring replay are provided side by side, with buttons that seek to source-labelled activities.
These are camera videos, not the synthetic bounding-box simulation.

The downloaded subset and provenance are documented in [data/caviar/README.md](data/caviar/README.md).
Videos are 25 FPS, 384×288 pixels, and exported to H.264 MP4. Actual decoded durations are 17.28, 40.32, 24.96,
15.32 and 94.40 seconds respectively. The MPEG container reports misleading frame counts, and seeking to zero
skips the opening frames in two sequences; decoding and replay now preserve the full opening footage.

CAVIAR's fight/fall labels are displayed as source annotations. No new action classifier was trained or added.
The gallery reports following-analysis coverage explicitly, including clips with insufficient continuous tracks for
the 20-second window. It does not report general anomaly accuracy from these examples. Three additional regression
tests cover the CAVIAR adapter, MPEG duration and frame-zero handling; all 15 tests pass.

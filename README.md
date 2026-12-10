# Nizhal standalone MVP

This folder is self-contained. It detects and tracks people with YOLOv8 + ByteTrack, converts tracks to ground-plane
coordinates, filters companions, scores delayed path copying, and produces a human-review replay. It detects a
movement pattern, not intent; alerts are not accusations.

## Install

```bash
cd nizhal
python -m pip install -r requirements.txt
```

## Test without video

```bash
python test_synth.py --seed 12
python run.py --synthetic --seed 12 --out out --play
```

## Use a video

```bash
python track.py /path/to/video.mp4 --weights yolov8n.pt --conf 0.25 --stride 1 --out out
python run.py --tracks out/tracks.json --video /path/to/video.mp4 --out out --play
python review.py out/report.json --export-markdown
```

The first YOLO run may download `yolov8n.pt`. Outputs are `out/tracks.json`, `out/overlay.mp4`, `out/report.json`, and
`out/evidence_plots.png`. Use `--device mps` on supported Apple Silicon or `--device 0` for CUDA. The replay controls
are SPACE pause/resume, `+`/`-` speed, `R` restart, and `Q`/ESC quit.

This is an MVP: camera calibration improves metric distances, and real footage must be validated for occlusions,
lighting, camera angle, and ID switches. It does not use faces or appearance re-identification.

The report now includes explicit flowchart decisions: queue/escalator-like scene, common-origin group/elevator-like
scene, narrow-corridor forced path, and followers who match multiple leaders. These are conservative heuristics and
are recorded as suppression reasons rather than hidden score changes. `review.py` is the operator step: it records
confirm/dismiss decisions and notes in `feedback.json`, and can write `review.md`. If a clip must be removed, use
`--archive-clip --clip path/to/clip.mp4`; it moves the clip into `out/archived_clips` so the action is recoverable.
No police call or external escalation is automated.

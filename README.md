# Nizhal standalone MVP

This folder is self-contained. It detects and tracks people with YOLOv8 + ByteTrack, converts tracks to ground-plane
coordinates, filters companions, scores delayed path copying, and produces a human-review replay. It detects a
movement pattern, not intent; alerts are not accusations.

## Run the working positive and negative demos

```bash
open out/working-demo/index.html
```

The new positive demo emits one **short-following review candidate** at 253.6 seconds in BEHAVE's labelled
following interval (251.68–255.36 seconds). It appears at **13.6 seconds in the exported replay**. The companions
demo has 282 assessed short windows and no candidate, matching its declared negative expectation.
See [WORKING_DEMOS.md](WORKING_DEMOS.md) for ground-truth matching, measured improvements and limitations.

To rebuild from cached detections: `python working_demo.py`.
To re-extract with YOLOv8s and the improved tracker: `python working_demo.py --extract` (video environment required).
This adds an optional short review mode; the original 20-second scorer remains the default.

## Watch the original camera footage gallery

```bash
open out/camera-demo/index.html
```

The CAVIAR gallery contains actual camera clips of fighting/chasing, a person falling, companions walking and
splitting up, crossing paths, and shared corridor walking. Each card has the original footage, a tracked replay,
and buttons to jump to dataset-labelled activities. Fight/fall labels come from CAVIAR's annotations; the current
Nizhal scorer evaluates following patterns and does not classify fights or falls.

To reproduce with video dependencies installed:

```bash
python camera_demo.py --download
```

In this session, the installed video environment is `/private/tmp/nizhal-video-venv/bin/python`.
The gallery exports H.264 MP4 videos for browser and QuickTime playback; OpenCV needs `avc1` encoder support.
Source URLs and hashes are recorded in `data/caviar/provenance.json`.

To inspect detection failures and the reasons behind zero following alerts, run:

```bash
python camera_audit.py --render
```

The gallery then shows annotated-person matching coverage, reference-versus-tracker images, and separate analysis
warnings. `NOT ASSESSED` means no eligible scoring windows; `INCONCLUSIVE` means every window was suppressed.
Neither status establishes an anomaly-free scene. See [CAMERA_AUDIT.md](CAMERA_AUDIT.md) for the measured audit.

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

## Reproduce the evaluated prototype

Commands work from this directory regardless of whether the checkout is named `Nizhal` or `nizhal`.

```bash
python behave.py --download
python evaluate.py --behave data/behave --render
python -m unittest test_mvp -v
```

Open `out/evaluation/index.html` for the local results page, with JSON reports, plots, and replays.
The benchmark reuses the existing simulator and scorer and evaluates six constructed scenarios across five seeds.
See [EVALUATION.md](EVALUATION.md) for measured results and limitations, and
[dataset notes](data/behave/README.md) for annotation interpretation and provenance.

For the video detector path, install `requirements.txt`, then run:

```bash
python track.py data/behave/1-11200.avi --weights data/yolov8n.pt --out out/behave-video --stride 5 --imgsz 640 --device cpu --start-frame 5500 --end-frame 7000
python evaluate.py --behave data/behave --video-tracks out/behave-video/tracks.json --render
```

Weights are downloaded automatically if absent; `data/yolov8n.pt` is the pretrained YOLOv8n model used for this run.
For a new video, the single command below performs extraction, scoring, plotting, and replay export:

```bash
python run.py --video /path/to/video.mp4 --weights data/yolov8n.pt --stride 5 --calib /path/to/camera-calibration.json --out out/new-video
```

Use calibration measured for the actual camera; BEHAVE's calibration applies only to its own camera.
Omit `--calib` to use the original approximate global pixel scale.

The scorer now explicitly suppresses windows with insufficient path copying, even if coincident turns/stops
would otherwise raise the score. Other fixes preserve the input/output workflow: calibration reaches the scorer,
long observation gaps remain invalid, events stay within observed segments, lag indices cannot wrap, stop times
use their midpoint, and overlapping alerts merge by directed pair. Replays display suppression decisions.

This is an **offline** prototype. Scene context, event rarity, and the multiple-leader suppression use the full clip;
the reported alert delay does not establish streaming latency. No model training or external service is required.

On this external drive, macOS `._` metadata files caused pip errors inside drive-local virtual environments.
The video run used `/private/tmp/nizhal-video-venv` with existing system scientific packages plus Ultralytics and LAP.
If that temporary environment is unavailable, recreate an environment on the Mac's native filesystem and install
the requirements there. Generated data and reports remain inside this repository.

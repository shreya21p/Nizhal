# Camera result audit — 15 December 2026

The user's interpretation was correct: the exported tracks miss people, and zero following alerts did not demonstrate
working anomaly detection. The downloaded clips provide footage; they do not add trained fight/fall recognition.

| Clip | Annotated person-box matching coverage | Following windows | Interpretation |
|---|---:|---:|---|
| Fight/chase | 8.0% | 0 | Not assessed; clip is also shorter than the 20-second window |
| Fall | 40.6% | 0 | Not assessed; no eligible candidate pair |
| Companions | 6.3% | 0 | Not assessed; only one track passes the duration filter |
| Crossing paths | 91.2% | 0 | Not assessed; clip is also shorter than the window |
| Corridor | 79.1% | 46 | All 46 windows suppressed; no unsuppressed scoring windows |

Coverage is diagnostic IoU matching (threshold 0.3) against available source person boxes at sampled frames,
not overall object-detection accuracy. Exported boxes require a ByteTrack ID, so this measures tracked detections;
unassigned detections are absent from the replay. Detection is person-only (`classes=[0]`), not all object classes.

Visual inspection at 14.0 seconds in the fight/chase clip found four annotated people and zero tracked boxes.
The companions frame at 8.0 seconds had five annotated people and one tracked box. These are genuine failures,
not successful negative predictions. Low-resolution overhead views, occlusion and tracking fragmentation require
further detector/tracker evaluation; the audit does not attribute every miss to a single cause.

The corridor's full-clip common-origin/group heuristic suppresses all 46 windows. Forty-five also fail the minimum
path-copying requirement. A clip-wide group decision can suppress unrelated pairs; its presence is not proof that
all visible people form one group. Changing the final alert threshold cannot restore missing tracks, create absent
scoring windows or provide fight/fall classification.

The gallery now exposes these warnings and includes annotation-versus-model comparison images. Replays display
`NO EVIDENCE` when there is no completed scoring window, rather than `MONITORING`. Analysis warnings are separate
from incident alerts; source annotation boxes remain separate from model predictions. Incident thresholds and model
weights were not changed for this audit. Run `python camera_audit.py --render` to refresh the audit from cached tracks.

Detailed outputs: `out/camera-demo/audit.json`, `detector_probe.json`, per-clip `inspection.json` and `report.json`.
The separate detector probe tests individual frames at confidence 0.2 and 0.05; these are diagnostic samples,
not a full dataset evaluation or a new production setting.

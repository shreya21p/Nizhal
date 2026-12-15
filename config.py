from dataclasses import dataclass

@dataclass(frozen=True)
class Cfg:
    dt: float = .2; min_track_s: float = 6.; max_gap_s: float = 1.; overlap_s: float = 10.
    candidate_radius_m: float = 8.; lag_min_s: float = 1.; lag_max_s: float = 15.; window_s: float = 20.; step_s: float = 2.
    stop_speed: float = .25; stop_s: float = 1.5; turn_deg: float = 40.; turn_window_s: float = 1.2; turn_speed: float = .4
    threshold: float = 6.; end_threshold: float = 3.; alpha: float = 3.; p0: float = .1
    queue_min_people: int = 3; queue_width_m: float = 2.5; corridor_width_m: float = 2.; common_origin_radius_m: float = 2.5
    follows_many_min_leaders: int = 2; queue_penalty: float = .1; corridor_penalty: float = .2
    min_trail_score: float = .25
    seed: int = 0

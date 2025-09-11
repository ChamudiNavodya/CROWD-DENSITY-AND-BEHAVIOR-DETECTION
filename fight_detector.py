# fight_detector.py
import cv2
import numpy as np
from collections import deque
from dataclasses import dataclass

@dataclass
class FightConfig:
    # frame resize for OF (speed)
    flow_w: int = 320
    flow_h: int = 180
    # window & cadence
    window_size: int = 20      # last N flow stats (~1.5–2 s if you process ~10–12 fps)
    step_every: int = 2        # compute OF every 2nd frame to save CPU
    # thresholds (tune on your camera; start here)
    mag_mean_thr: float = 1.8  # average flow magnitude
    dir_entropy_thr: float = 2.2  # direction entropy (0..~3.14)
    mag_variance_thr: float = 3.0 # variability of magnitude across pixels
    # persistence
    raise_frames: int = 6      # need ≥ this many positive votes in the window to alert
    clear_frames: int = 6

class FightDetector:
    """
    Heuristic 'fight/panic' detector using dense optical flow statistics.
    Flags abnormal when both motion magnitude and directional chaos are high.
    """
    def __init__(self, cfg: FightConfig | None = None):
        self.cfg = cfg or FightConfig()
        self.prev_gray = None
        self.frame_idx = 0
        self.stats = deque(maxlen=self.cfg.window_size)
        self.alert_state = False

    @staticmethod
    def _direction_entropy(angles_rad: np.ndarray, bins: int = 12) -> float:
        # angles in [0, 2π); histogram → entropy
        hist, _ = np.histogram(angles_rad, bins=bins, range=(0, 2*np.pi), density=True)
        hist = hist + 1e-9
        return float(-np.sum(hist * np.log(hist)) / np.log(bins)) * np.log(bins)  # natural units

    def _vote(self, mag_mean: float, dir_entropy: float, mag_var: float) -> int:
        vote = int(
            (mag_mean >= self.cfg.mag_mean_thr)
            and (dir_entropy >= self.cfg.dir_entropy_thr)
            and (mag_var >= self.cfg.mag_variance_thr)
        )
        return vote

    def process(self, frame_bgr: np.ndarray) -> tuple[str, float]:
        """
        Returns (label, confidence):
          - ("fight", conf) when abnormal
          - ("normal", conf) otherwise
        """
        self.frame_idx += 1
        # downscale & gray
        rsz = cv2.resize(frame_bgr, (self.cfg.flow_w, self.cfg.flow_h), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(rsz, cv2.COLOR_BGR2GRAY)

        if self.prev_gray is None:
            self.prev_gray = gray
            return "normal", 0.0

        # compute OF every "step_every" frames
        if self.frame_idx % self.cfg.step_every != 0:
            return ("fight", 0.0) if self.alert_state else ("normal", 0.0)

        flow = cv2.calcOpticalFlowFarneback(
            self.prev_gray, gray, None,
            pyr_scale=0.5, levels=3, winsize=15,
            iterations=3, poly_n=5, poly_sigma=1.2, flags=0
        )
        self.prev_gray = gray

        # magnitude & direction
        fx, fy = flow[...,0], flow[...,1]
        mag = np.sqrt(fx*fx + fy*fy)
        ang = (np.arctan2(fy, fx) + 2*np.pi) % (2*np.pi)

        mag_mean = float(np.mean(mag))
        mag_var  = float(np.var(mag))
        dir_ent  = self._direction_entropy(ang, bins=12)

        vote = self._vote(mag_mean, dir_ent, mag_var)
        self.stats.append(vote)

        pos = int(np.sum(self.stats))
        neg = len(self.stats) - pos

        # persistence
        if not self.alert_state and pos >= self.cfg.raise_frames:
            self.alert_state = True
        elif self.alert_state and neg >= self.cfg.clear_frames:
            self.alert_state = False

        # crude confidence proportional to positive ratio in window
        conf = pos / max(1, len(self.stats))
        return ( "fight", float(conf) ) if self.alert_state else ("normal", float(conf))

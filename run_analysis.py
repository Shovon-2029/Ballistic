"""
Football AI — full analysis pipeline.

Loads a match video, loads cached object tracks, recovers short
gaps in the ball trajectory using BallPredictor, draws styled
annotations, and writes the final annotated video to disk.
"""

from __future__ import annotations

import logging
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import cv2
import numpy as np


# ============================================================
# PROJECT
# ============================================================

PROJECT_ROOT = Path(r"D:\FootballAI")

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


# ============================================================
# IMPORTS
# ============================================================

from trackers.tracker import Tracker
from trackers.ball_predictor import BallPredictor
from utils.annotator import Annotator


BALL_TRACK_ID = 1


# ============================================================
# LOGGING
# ============================================================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(message)s",
    datefmt="%H:%M:%S",
)

log = logging.getLogger("football_ai")


# ============================================================
# CONFIG
# ============================================================

@dataclass(frozen=True)
class Config:

    project_root: Path = PROJECT_ROOT

    model_path: Path = (
        PROJECT_ROOT
        / "models"
        / "best.pt"
    )

    video_path: Path = (
        PROJECT_ROOT
        / "input_videos"
        / "video1.mp4"
    )

    track_path: Path = (
        PROJECT_ROOT
        / "data"
        / "video1_tracks.pkl"
    )

    output_dir: Path = (
        PROJECT_ROOT
        / "output_videos"
    )

    output_name: str = (
        "video1_full_analysis.mp4"
    )

    # Maximum missing sequence we will predict.
    max_gap: int = 25

    tracker_device: int = 0

    tracker_confidence: float = 0.1

    default_fps: float = 25.0

    @property
    def output_path(self) -> Path:
        return (
            self.output_dir
            / self.output_name
        )


# ============================================================
# VIDEO LOADING
# ============================================================

def load_video_frames(
    video_path: Path,
) -> tuple[list[np.ndarray], float]:

    if not video_path.exists():
        raise FileNotFoundError(
            f"Video not found: {video_path}"
        )

    cap = cv2.VideoCapture(
        str(video_path)
    )

    if not cap.isOpened():
        raise RuntimeError(
            f"Cannot open video: {video_path}"
        )

    fps = cap.get(
        cv2.CAP_PROP_FPS
    )

    frames: list[np.ndarray] = []

    try:

        while True:

            ok, frame = cap.read()

            if not ok:
                break

            frames.append(frame)

    finally:

        cap.release()

    if not frames:
        raise RuntimeError(
            f"Video contains no readable frames: "
            f"{video_path}"
        )

    log.info(
        "Loaded %d frames (%.2f fps)",
        len(frames),
        fps,
    )

    return frames, fps


# ============================================================
# VIDEO WRITING
# ============================================================

def write_video(
    frames: list[np.ndarray],
    output_path: Path,
    fps: float,
) -> None:

    if not frames:
        raise RuntimeError(
            "No frames available to write."
        )

    height, width = frames[0].shape[:2]

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    writer = cv2.VideoWriter(
        str(output_path),
        cv2.VideoWriter_fourcc(
            *"mp4v"
        ),
        fps,
        (width, height),
    )

    if not writer.isOpened():
        raise RuntimeError(
            f"Could not open video writer for: "
            f"{output_path}"
        )

    total = len(frames)

    log.info(
        "Writing %d frames to %s",
        total,
        output_path,
    )

    try:

        for i, frame in enumerate(
            frames,
            start=1,
        ):

            writer.write(frame)

            if (
                i % 50 == 0
                or i == total
            ):

                log.info(
                    "Writing: %d/%d",
                    i,
                    total,
                )

    finally:

        writer.release()


# ============================================================
# BALL GAP DETECTION
# ============================================================

def find_missing_ball_runs(
    ball_tracks: list[dict],
) -> list[tuple[int, int, int]]:
    """
    Return:

        (start_frame, end_frame, gap_length)

    for every consecutive sequence where
    the ball is missing.
    """

    runs: list[
        tuple[int, int, int]
    ] = []

    run_length = 0
    run_start: Optional[int] = None

    for i, frame in enumerate(
        ball_tracks
    ):

        if BALL_TRACK_ID not in frame:

            if run_length == 0:
                run_start = i

            run_length += 1

        elif run_length > 0:

            runs.append(
                (
                    run_start,
                    i - 1,
                    run_length,
                )
            )

            run_length = 0

    # Missing until the end
    if run_length > 0:

        runs.append(
            (
                run_start,
                len(ball_tracks) - 1,
                run_length,
            )
        )

    return runs


# ============================================================
# BALL RECOVERY
# ============================================================

def recover_missing_ball_positions(
    ball_tracks: list[dict],
    predictor: BallPredictor,
    max_gap: int,
) -> list[dict]:
    """
    Recover short ball gaps using the BallPredictor.

    A gap is only recovered when there is a real ball
    detection immediately before and immediately after it.
    """

    predicted = [
        dict(frame)
        for frame in ball_tracks
    ]

    runs = find_missing_ball_runs(
        predicted
    )

    recovered_frames = 0

    for start, end, length in runs:

        # Do not predict very long gaps.
        if length > max_gap:
            continue

        left = start - 1
        right = end + 1

        # Beginning/end gaps cannot be predicted
        # because one side is missing.
        if left < 0:
            continue

        if right >= len(predicted):
            continue

        # Need a real detection on both sides.
        if BALL_TRACK_ID not in predicted[left]:
            continue

        if BALL_TRACK_ID not in predicted[right]:
            continue

        predicted = predictor.predict_gap(
            predicted,
            left,
            right,
        )

        recovered_frames += length

    log.info(
        "Recovered %d ball frames",
        recovered_frames,
    )

    return predicted


# ============================================================
# BALL COVERAGE
# ============================================================

def report_ball_coverage(
    ball_tracks: list[dict],
) -> None:

    total = len(ball_tracks)

    detected = sum(
        1
        for frame in ball_tracks
        if BALL_TRACK_ID in frame
    )

    percentage = (
        detected / total * 100
        if total
        else 0.0
    )

    log.info(
        "Ball coverage: %d/%d (%.2f%%)",
        detected,
        total,
        percentage,
    )


# ============================================================
# MAIN PIPELINE
# ============================================================

def run(cfg: Config) -> Path:

    start_time = time.perf_counter()

    # --------------------------------------------------------
    # Prepare directories
    # --------------------------------------------------------

    cfg.track_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    cfg.output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    # --------------------------------------------------------
    # Load video
    # --------------------------------------------------------

    log.info(
        "Loading video..."
    )

    frames, fps = load_video_frames(
        cfg.video_path
    )

    if fps <= 0:

        log.warning(
            "Invalid FPS %.2f. "
            "Using %.1f FPS.",
            fps,
            cfg.default_fps,
        )

        fps = cfg.default_fps

    # --------------------------------------------------------
    # Initialize components
    # --------------------------------------------------------

    log.info(
        "Initializing tracker, "
        "ball predictor, and annotator..."
    )

    tracker = Tracker(
        model_path=cfg.model_path,
        device=cfg.tracker_device,
        confidence=cfg.tracker_confidence,
    )

    predictor = BallPredictor(
        max_gap=cfg.max_gap
    )

    annotator = Annotator()

    # --------------------------------------------------------
    # Load cached tracks
    # --------------------------------------------------------

    log.info(
        "Loading cached object tracks..."
    )

    tracks = tracker.get_object_tracks(
        frames,
        read_from_stub=True,
        stub_path=str(
            cfg.track_path
        ),
    )

    # --------------------------------------------------------
    # Original ball coverage
    # --------------------------------------------------------

    log.info(
        "Original ball coverage:"
    )

    report_ball_coverage(
        tracks["ball"]
    )

    # --------------------------------------------------------
    # Recover ball gaps
    # --------------------------------------------------------

    log.info(
        "Recovering short ball gaps..."
    )

    tracks["ball"] = (
        recover_missing_ball_positions(
            tracks["ball"],
            predictor,
            cfg.max_gap,
        )
    )

    # --------------------------------------------------------
    # Recovered coverage
    # --------------------------------------------------------

    log.info(
        "Recovered ball coverage:"
    )

    report_ball_coverage(
        tracks["ball"]
    )

    # --------------------------------------------------------
    # Styled annotation
    # --------------------------------------------------------

    log.info(
        "Creating styled annotations..."
    )

    annotated_frames = (
        annotator.draw_annotations(
            frames,
            tracks,
        )
    )

    # --------------------------------------------------------
    # Write final video
    # --------------------------------------------------------

    write_video(
        annotated_frames,
        cfg.output_path,
        fps,
    )

    # --------------------------------------------------------
    # Complete
    # --------------------------------------------------------

    elapsed = (
        time.perf_counter()
        - start_time
    )

    log.info("=" * 60)

    log.info(
        "FINAL VIDEO CREATED"
    )

    log.info(
        "Processing time: %.1f seconds",
        elapsed,
    )

    log.info(
        "Output: %s",
        cfg.output_path,
    )

    log.info("=" * 60)

    return cfg.output_path


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":

    run(Config())
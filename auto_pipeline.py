"""
Football AI - one-command automation pipeline.

Does NOT modify:
    tracker.py
    ball_predictor.py
    team_assigner.py
    player_ball_assigner.py
    annotator.py
    run_analysis.py

Usage:

    python auto_pipeline.py video2.mp4

or:

    python auto_pipeline.py D:\\FootballAI\\input_videos\\video2.mp4
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import cv2
import numpy as np


# ============================================================
# PROJECT
# ============================================================

PROJECT_ROOT = Path(r"D:\FootballAI")

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


from trackers.tracker import Tracker
from trackers.ball_predictor import BallPredictor
from utils.team_assigner import TeamAssigner
from utils.player_ball_assigner import PlayerBallAssigner
from utils.annotator import Annotator


BALL_TRACK_ID = 1
MAX_GAP = 25


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(message)s",
    datefmt="%H:%M:%S",
)

log = logging.getLogger("auto_pipeline")


# ============================================================
# ARGUMENTS
# ============================================================

def parse_args():
    parser = argparse.ArgumentParser(
        description="Football AI automatic analysis pipeline"
    )

    parser.add_argument(
        "video",
        help="Video filename inside input_videos or full video path",
    )

    parser.add_argument(
        "--force-track",
        action="store_true",
        help="Regenerate tracks even if a cache already exists",
    )

    return parser.parse_args()


# ============================================================
# PATHS
# ============================================================

def resolve_video_path(video_argument: str) -> Path:

    supplied = Path(video_argument)

    # Full/existing path
    if supplied.exists():
        return supplied.resolve()

    # Try project input_videos
    candidate = (
        PROJECT_ROOT
        / "input_videos"
        / video_argument
    )

    if candidate.exists():
        return candidate

    # Try adding .mp4
    if candidate.suffix == "":
        candidate_mp4 = candidate.with_suffix(".mp4")

        if candidate_mp4.exists():
            return candidate_mp4

    raise FileNotFoundError(
        f"Video not found: {video_argument}"
    )


def get_paths(video_path: Path):

    stem = video_path.stem

    track_path = (
        PROJECT_ROOT
        / "data"
        / f"{stem}_tracks.pkl"
    )

    output_path = (
        PROJECT_ROOT
        / "output_videos"
        / f"{stem}_analysis.mp4"
    )

    return track_path, output_path


# ============================================================
# VIDEO
# ============================================================

def load_video(video_path: Path):

    if not video_path.exists():
        raise FileNotFoundError(
            f"Video not found: {video_path}"
        )

    cap = cv2.VideoCapture(
        str(video_path)
    )

    if not cap.isOpened():
        raise RuntimeError(
            f"Could not open video: {video_path}"
        )

    fps = cap.get(
        cv2.CAP_PROP_FPS
    )

    frames = []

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
            "Video contains no readable frames."
        )

    if fps <= 0:
        fps = 25.0

    log.info(
        "Loaded %d frames at %.2f FPS",
        len(frames),
        fps,
    )

    return frames, fps


# ============================================================
# BALL GAP DETECTION
# ============================================================

def has_ball(frame_dict):

    if BALL_TRACK_ID not in frame_dict:
        return False

    entry = frame_dict[
        BALL_TRACK_ID
    ]

    return (
        isinstance(entry, dict)
        and entry.get("bbox") is not None
    )


def find_ball_gaps(ball_tracks):

    gaps = []

    last_valid = None

    for i, frame in enumerate(
        ball_tracks
    ):

        if has_ball(frame):

            if (
                last_valid is not None
                and i - last_valid > 1
            ):

                gaps.append(
                    (
                        last_valid,
                        i,
                    )
                )

            last_valid = i

    return gaps


# ============================================================
# BALL PREDICTION
# ============================================================

def recover_ball(
    ball_tracks,
):

    predictor = BallPredictor(
        max_gap=MAX_GAP,
    )

    gaps = find_ball_gaps(
        ball_tracks
    )

    recovered_before = sum(
        1
        for frame in ball_tracks
        if has_ball(frame)
    )

    for left, right in gaps:

        gap_length = (
            right
            - left
            - 1
        )

        if gap_length <= 0:
            continue

        if gap_length > MAX_GAP:
            continue

        try:

            result = predictor.predict_gap(
                ball_tracks,
                left,
                right,
            )

            if result is not None:
                ball_tracks = result

        except Exception as exc:

            log.warning(
                "Ball prediction failed for gap %d-%d: %s",
                left,
                right,
                exc,
            )

    recovered_after = sum(
        1
        for frame in ball_tracks
        if has_ball(frame)
    )

    log.info(
        "Ball coverage: %d/%d (%.2f%%)",
        recovered_after,
        len(ball_tracks),
        recovered_after
        / len(ball_tracks)
        * 100,
    )

    log.info(
        "Ball frames recovered: %d",
        recovered_after
        - recovered_before,
    )

    return ball_tracks


# ============================================================
# POSSESSION ASSIGNER COMPATIBILITY
# ============================================================

def create_ball_assigner():

    # Current temporal version
    try:
        return PlayerBallAssigner(
            max_player_ball_distance=90,
            confirm_frames=3,
            hold_frames=5,
        )
    except TypeError:
        pass

    # Refined version
    try:
        return PlayerBallAssigner(
            max_player_ball_distance=90,
            switch_margin=15,
            confirm_frames=2,
            hold_frames=2,
        )
    except TypeError:
        pass

    # Original Abdullah-style version
    return PlayerBallAssigner()


# ============================================================
# POSSESSION
# ============================================================

def assign_possession(
    tracks,
):

    ball_assigner = create_ball_assigner()

    team_ball_control = []

    total_frames = len(
        tracks["players"]
    )

    for frame_num in range(
        total_frames
    ):

        players = (
            tracks["players"][
                frame_num
            ]
        )

        ball = (
            tracks["ball"][
                frame_num
            ]
        )

        # Reset possession
        for player in players.values():
            player["has_ball"] = False

        ball_bbox = None

        if BALL_TRACK_ID in ball:

            ball_entry = ball[
                BALL_TRACK_ID
            ]

            if isinstance(
                ball_entry,
                dict,
            ):
                ball_bbox = ball_entry.get(
                    "bbox"
                )

        player_id = (
            ball_assigner.assign_ball_to_player(
                players,
                ball_bbox,
            )
        )

        if (
            player_id != -1
            and player_id in players
        ):

            players[
                player_id
            ]["has_ball"] = True

            team = players[
                player_id
            ].get("team")

            if team in (1, 2):
                team_ball_control.append(
                    team
                )
            else:
                team_ball_control.append(
                    0
                )

        else:
            team_ball_control.append(
                0
            )

    team_ball_control = np.asarray(
        team_ball_control,
        dtype=int,
    )

    return tracks, team_ball_control


# ============================================================
# TEAM ASSIGNMENT
# ============================================================

def assign_teams(
    frames,
    tracks,
):

    assigner = TeamAssigner()

    tracks = (
        assigner.assign_teams_to_tracks(
            frames,
            tracks,
        )
    )

    log.info(
        "Team assignment complete."
    )

    return tracks


# ============================================================
# TRACKS
# ============================================================

def load_or_create_tracks(
    frames,
    track_path,
    force_track=False,
):

    tracker = Tracker(
        model_path=(
            PROJECT_ROOT
            / "models"
            / "best.pt"
        ),
        device=0,
        confidence=0.1,
    )

    if (
        track_path.exists()
        and not force_track
    ):

        log.info(
            "Loading cached tracks: %s",
            track_path,
        )

        tracks = (
            tracker.get_object_tracks(
                frames,
                read_from_stub=True,
                stub_path=str(
                    track_path
                ),
            )
        )

    else:

        log.info(
            "Generating new tracks..."
        )

        track_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        tracks = (
            tracker.get_object_tracks(
                frames,
                read_from_stub=False,
                stub_path=str(
                    track_path
                ),
            )
        )

    return tracks


# ============================================================
# VIDEO OUTPUT
# ============================================================

def write_video(
    frames,
    output_path,
    fps,
):

    if not frames:
        raise RuntimeError(
            "No frames to write."
        )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    height, width = (
        frames[0].shape[:2]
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
            f"Could not create output video: "
            f"{output_path}"
        )

    try:

        total = len(frames)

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
                    "Writing %d/%d",
                    i,
                    total,
                )

    finally:
        writer.release()


# ============================================================
# REPORT
# ============================================================

def print_report(
    frames,
    tracks,
    team_ball_control,
):

    total_frames = len(frames)

    raw_ball = sum(
        1
        for frame in tracks["ball"]
        if has_ball(frame)
    )

    team1 = int(
        np.sum(
            team_ball_control == 1
        )
    )

    team2 = int(
        np.sum(
            team_ball_control == 2
        )
    )

    none = int(
        np.sum(
            team_ball_control == 0
        )
    )

    assigned = team1 + team2

    team1_pct = (
        team1
        / assigned
        * 100
        if assigned
        else 0
    )

    team2_pct = (
        team2
        / assigned
        * 100
        if assigned
        else 0
    )

    print()
    print("=" * 65)
    print("FOOTBALL AI ANALYSIS REPORT")
    print("=" * 65)

    print(
        f"Frames:               {total_frames}"
    )

    print(
        f"Raw ball coverage:    "
        f"{raw_ball}/{total_frames} "
        f"({raw_ball / total_frames * 100:.2f}%)"
    )

    predicted_ball = raw_ball

    print(
        f"Ball trajectory:      "
        f"{predicted_ball}/{total_frames} "
        f"({predicted_ball / total_frames * 100:.2f}%)"
    )

    print()
    print("POSSESSION")

    print(
        f"Team 1:               "
        f"{team1} frames "
        f"({team1_pct:.2f}% assigned)"
    )

    print(
        f"Team 2:               "
        f"{team2} frames "
        f"({team2_pct:.2f}% assigned)"
    )

    print(
        f"No possession:        "
        f"{none} frames "
        f"({none / total_frames * 100:.2f}% all)"
    )

    print(
        f"Assigned possession:  "
        f"{assigned} frames "
        f"({assigned / total_frames * 100:.2f}% all)"
    )

    print("=" * 65)


# ============================================================
# MAIN
# ============================================================

def main():

    args = parse_args()

    video_path = resolve_video_path(
        args.video
    )

    track_path, output_path = (
        get_paths(video_path)
    )

    log.info(
        "Input: %s",
        video_path,
    )

    log.info(
        "Track cache: %s",
        track_path,
    )

    log.info(
        "Output: %s",
        output_path,
    )

    # --------------------------------------------------------
    # 1. Load video
    # --------------------------------------------------------

    frames, fps = load_video(
        video_path
    )

    # --------------------------------------------------------
    # 2. Tracks
    # --------------------------------------------------------

    tracks = load_or_create_tracks(
        frames,
        track_path,
        force_track=args.force_track,
    )

    # --------------------------------------------------------
    # 3. Ball prediction
    # --------------------------------------------------------

    tracks["ball"] = recover_ball(
        tracks["ball"]
    )

    # --------------------------------------------------------
    # 4. Team assignment
    # --------------------------------------------------------

    tracks = assign_teams(
        frames,
        tracks,
    )

    # --------------------------------------------------------
    # 5. Possession
    # --------------------------------------------------------

    (
        tracks,
        team_ball_control,
    ) = assign_possession(
        tracks
    )

    # --------------------------------------------------------
    # 6. Styling
    # --------------------------------------------------------

    log.info(
        "Creating styled annotations..."
    )

    annotator = Annotator()

    annotated_frames = (
        annotator.draw_annotations(
            frames,
            tracks,
            team_ball_control=(
                team_ball_control
            ),
        )
    )

    # --------------------------------------------------------
    # 7. Write output
    # --------------------------------------------------------

    write_video(
        annotated_frames,
        output_path,
        fps,
    )

    # --------------------------------------------------------
    # 8. Report
    # --------------------------------------------------------

    print_report(
        annotated_frames,
        tracks,
        team_ball_control,
    )

    print()
    print(
        "FINAL VIDEO:"
    )
    print(output_path)
    print()


if __name__ == "__main__":
    main()
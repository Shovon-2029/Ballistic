"""
Drawing utilities for the football analysis pipeline.

Renders player/referee ellipses, ball markers, possession triangles,
and the team ball-control panel on top of raw video frames.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence

import cv2
import numpy as np

Color = tuple[int, int, int]  # BGR, OpenCV convention
BBox = Sequence[float]  # (x1, y1, x2, y2)

# ----------------------------------------------------------------
# Visual constants
# ----------------------------------------------------------------

COLOR_REFEREE: Color = (0, 255, 255)   # yellow
COLOR_BALL: Color = (0, 255, 0)        # green
COLOR_POSSESSION: Color = (0, 0, 255)  # red
COLOR_DEFAULT_PLAYER: Color = (0, 0, 255)
COLOR_LABEL_TEXT: Color = (0, 0, 0)
COLOR_PANEL_BG: Color = (255, 255, 255)

ELLIPSE_MIN_WIDTH = 20
ELLIPSE_HEIGHT_RATIO = 0.35
ELLIPSE_MIN_HEIGHT = 8

ID_BOX_WIDTH = 40
ID_BOX_HEIGHT = 20
ID_BOX_Y_OFFSET = 15
ID_TEXT_FONT = cv2.FONT_HERSHEY_SIMPLEX
ID_TEXT_SCALE = 0.6
ID_TEXT_THICKNESS = 2
ID_TEXT_X_PADDING = 12
ID_TEXT_SHIFT_FOR_3_DIGITS = 10

TRIANGLE_HALF_WIDTH = 10
TRIANGLE_HEIGHT = 20

PANEL_WIDTH = 380
PANEL_HEIGHT = 110
PANEL_MARGIN = 20
PANEL_MIN_Y = 70
PANEL_ALPHA = 0.4
PANEL_FONT = cv2.FONT_HERSHEY_SIMPLEX
PANEL_FONT_SCALE = 0.7
PANEL_TEXT_THICKNESS = 2


@dataclass
class BallControlStats:
    team1_pct: float
    team2_pct: float


class Annotator:
    """Draws all on-frame annotations for a tracked football video."""

    # ==============================================================
    # ELLIPSE (players / referees)
    # ==============================================================

    def draw_ellipse(
        self,
        frame: np.ndarray,
        bbox: BBox,
        color: Color,
        track_id: Optional[int] = None,
    ) -> np.ndarray:
        """Draw a ground-shadow ellipse under a bounding box, with an
        optional filled track-ID label beneath it."""
        x1, y1, x2, y2 = bbox
        x_center = int((x1 + x2) / 2)
        y_base = int(y2)
        width = max(int(x2 - x1), ELLIPSE_MIN_WIDTH)

        cv2.ellipse(
            frame,
            center=(x_center, y_base),
            axes=(width, max(int(ELLIPSE_HEIGHT_RATIO * width), ELLIPSE_MIN_HEIGHT)),
            angle=0,
            startAngle=-45,
            endAngle=235,
            color=color,
            thickness=2,
            lineType=cv2.LINE_4,
        )

        if track_id is not None:
            self._draw_id_label(frame, x_center, y_base, color, track_id)

        return frame

    def _draw_id_label(
        self,
        frame: np.ndarray,
        x_center: int,
        y_base: int,
        color: Color,
        track_id: int,
    ) -> None:
        """Draw the filled rectangle + centered number under an ellipse."""
        x1_rect = x_center - ID_BOX_WIDTH // 2
        x2_rect = x_center + ID_BOX_WIDTH // 2
        y1_rect = y_base - ID_BOX_HEIGHT // 2 + ID_BOX_Y_OFFSET
        y2_rect = y_base + ID_BOX_HEIGHT // 2 + ID_BOX_Y_OFFSET

        cv2.rectangle(
            frame,
            (int(x1_rect), int(y1_rect)),
            (int(x2_rect), int(y2_rect)),
            color,
            cv2.FILLED,
        )

        text_x = x1_rect + ID_TEXT_X_PADDING
        if track_id > 99:
            text_x -= ID_TEXT_SHIFT_FOR_3_DIGITS

        cv2.putText(
            frame,
            str(track_id),
            (int(text_x), int(y1_rect + 15)),
            ID_TEXT_FONT,
            ID_TEXT_SCALE,
            COLOR_LABEL_TEXT,
            ID_TEXT_THICKNESS,
        )

    # ==============================================================
    # TRIANGLE (ball / possession marker)
    # ==============================================================

    def draw_triangle(self, frame: np.ndarray, bbox: BBox, color: Color) -> np.ndarray:
        """Draw a filled, outlined triangle pointing down at a bbox's top-center."""
        x1, y1, x2, y2 = bbox
        x = int((x1 + x2) / 2)
        y = int(y1)

        points = np.array([
            [x, y],
            [x - TRIANGLE_HALF_WIDTH, y - TRIANGLE_HEIGHT],
            [x + TRIANGLE_HALF_WIDTH, y - TRIANGLE_HEIGHT],
        ])

        cv2.drawContours(frame, [points], 0, color, cv2.FILLED)
        cv2.drawContours(frame, [points], 0, COLOR_LABEL_TEXT, 2)
        return frame

    # ==============================================================
    # BALL CONTROL PANEL
    # ==============================================================

    def _compute_ball_control_stats(
        self,
        frame_num: int,
        team_ball_control: Optional[np.ndarray],
    ) -> Optional[BallControlStats]:
        if team_ball_control is None or len(team_ball_control) == 0:
            return None

        values = team_ball_control[: frame_num + 1]
        team1_frames = int(np.sum(values == 1))
        team2_frames = int(np.sum(values == 2))
        total = team1_frames + team2_frames

        if total == 0:
            return None

        return BallControlStats(
            team1_pct=team1_frames / total * 100,
            team2_pct=team2_frames / total * 100,
        )

    def draw_team_ball_control(
        self,
        frame: np.ndarray,
        frame_num: int,
        team_ball_control: Optional[np.ndarray],
    ) -> np.ndarray:

        if (
            team_ball_control is None
            or len(team_ball_control) == 0
        ):
            return frame

        # ----------------------------------------------------------
        # MATCH TOTAL
        # ----------------------------------------------------------

        values = team_ball_control[
            : frame_num + 1
        ]

        team1_total = int(
            np.sum(values == 1)
        )

        team2_total = int(
            np.sum(values == 2)
        )

        total_assigned = (
            team1_total +
            team2_total
        )

        if total_assigned > 0:
            team1_pct = (
                team1_total
                / total_assigned
                * 100
            )

            team2_pct = (
                team2_total
                / total_assigned
                * 100
            )
        else:
            team1_pct = 0.0
            team2_pct = 0.0

        # ----------------------------------------------------------
        # LAST 2 SECONDS
        # 25 FPS × 2 seconds = 50 frames
        # ----------------------------------------------------------

        window_size = 50

        start = max(
            0,
            frame_num - window_size + 1,
        )

        recent = team_ball_control[
            start : frame_num + 1
        ]

        team1_recent = int(
            np.sum(recent == 1)
        )

        team2_recent = int(
            np.sum(recent == 2)
        )

        recent_assigned = (
            team1_recent +
            team2_recent
        )

        if recent_assigned > 0:
            team1_recent_pct = (
                team1_recent
                / recent_assigned
                * 100
            )

            team2_recent_pct = (
                team2_recent
                / recent_assigned
                * 100
            )
        else:
            team1_recent_pct = 0.0
            team2_recent_pct = 0.0

        # ----------------------------------------------------------
        # CURRENT POSSESSION
        # ----------------------------------------------------------

        current_team = int(
            team_ball_control[frame_num]
        ) if frame_num < len(
            team_ball_control
        ) else 0

        if current_team == 1:
            current_text = "CURRENT: TEAM 1"
        elif current_team == 2:
            current_text = "CURRENT: TEAM 2"
        else:
            current_text = "CURRENT: NO POSSESSION"

        # ----------------------------------------------------------
        # PANEL
        # ----------------------------------------------------------

        height, width = frame.shape[:2]

        panel_width = 420
        panel_height = 175
        margin = 20

        x1 = max(
            width - panel_width - margin,
            10,
        )

        y1 = max(
            height - panel_height - margin,
            10,
        )

        x2 = width - margin
        y2 = height - margin

        overlay = frame.copy()

        cv2.rectangle(
            overlay,
            (x1, y1),
            (x2, y2),
            COLOR_PANEL_BG,
            cv2.FILLED,
        )

        cv2.addWeighted(
            overlay,
            0.45,
            frame,
            0.55,
            0,
            frame,
        )

        # ----------------------------------------------------------
        # CURRENT
        # ----------------------------------------------------------

        cv2.putText(
            frame,
            current_text,
            (x1 + 18, y1 + 28),
            PANEL_FONT,
            0.65,
            COLOR_LABEL_TEXT,
            PANEL_TEXT_THICKNESS,
            cv2.LINE_AA,
        )

        # ----------------------------------------------------------
        # LAST 2 SECONDS
        # ----------------------------------------------------------

        cv2.putText(
            frame,
            "LAST 2 SECONDS",
            (x1 + 18, y1 + 58),
            PANEL_FONT,
            0.48,
            COLOR_LABEL_TEXT,
            1,
            cv2.LINE_AA,
        )

        cv2.putText(
            frame,
            f"Team 1: {team1_recent_pct:.0f}%",
            (x1 + 18, y1 + 84),
            PANEL_FONT,
            0.52,
            COLOR_LABEL_TEXT,
            PANEL_TEXT_THICKNESS,
            cv2.LINE_AA,
        )

        cv2.putText(
            frame,
            f"Team 2: {team2_recent_pct:.0f}%",
            (x1 + 190, y1 + 84),
            PANEL_FONT,
            0.52,
            COLOR_LABEL_TEXT,
            PANEL_TEXT_THICKNESS,
            cv2.LINE_AA,
        )

        # ----------------------------------------------------------
        # MATCH TOTAL
        # ----------------------------------------------------------

        cv2.putText(
            frame,
            "MATCH TOTAL",
            (x1 + 18, y1 + 116),
            PANEL_FONT,
            0.48,
            COLOR_LABEL_TEXT,
            1,
            cv2.LINE_AA,
        )

        cv2.putText(
            frame,
            f"Team 1: {team1_pct:.2f}%",
            (x1 + 18, y1 + 145),
            PANEL_FONT,
            0.52,
            COLOR_LABEL_TEXT,
            PANEL_TEXT_THICKNESS,
            cv2.LINE_AA,
        )

        cv2.putText(
            frame,
            f"Team 2: {team2_pct:.2f}%",
            (x1 + 190, y1 + 145),
            PANEL_FONT,
            0.52,
            COLOR_LABEL_TEXT,
            PANEL_TEXT_THICKNESS,
            cv2.LINE_AA,
        )

        return frame

    # ==============================================================
    # FULL ANNOTATION
    # ==============================================================

    def draw_annotations(
        self,
        video_frames: list[np.ndarray],
        tracks: dict,
        team_ball_control: Optional[np.ndarray] = None,
    ) -> list[np.ndarray]:
        """
        Draw all annotations (players, referees, ball, possession,
        ball-control panel) across every frame.

        Expects `tracks` to contain "players", "referees", and "ball",
        each a list (indexed by frame number) of {track_id: info} dicts.
        """
        output_frames: list[np.ndarray] = []

        for frame_num, frame in enumerate(video_frames):
            frame = frame.copy()

            player_dict = tracks["players"][frame_num]
            ball_dict = tracks["ball"][frame_num]
            referee_dict = tracks["referees"][frame_num]

            frame = self._draw_players(frame, player_dict)
            frame = self._draw_referees(frame, referee_dict)
            frame = self._draw_ball(frame, ball_dict)
            frame = self.draw_team_ball_control(frame, frame_num, team_ball_control)

            output_frames.append(frame)

        return output_frames

    def _draw_players(self, frame: np.ndarray, player_dict: dict) -> np.ndarray:
        for track_id, player in player_dict.items():
            color = player.get("team_color", COLOR_DEFAULT_PLAYER)
            frame = self.draw_ellipse(frame, player["bbox"], color, track_id)

            if player.get("has_ball", False):
                frame = self.draw_triangle(frame, player["bbox"], COLOR_POSSESSION)

        return frame

    def _draw_referees(self, frame: np.ndarray, referee_dict: dict) -> np.ndarray:
        for referee in referee_dict.values():
            frame = self.draw_ellipse(frame, referee["bbox"], COLOR_REFEREE)
        return frame

    def _draw_ball(self, frame: np.ndarray, ball_dict: dict) -> np.ndarray:
        for ball in ball_dict.values():
            frame = self.draw_triangle(frame, ball["bbox"], COLOR_BALL)
        return frame
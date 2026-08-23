from __future__ import annotations

import math


class PlayerBallAssigner:
    """
    Temporally stable but responsive ball possession.

    - Avoids one-frame flicker.
    - Does not freeze possession for long periods.
    - Switches when another player is clearly closer.
    """

    def __init__(
        self,
        max_player_ball_distance=90,
        switch_margin=15,
        confirm_frames=2,
        hold_frames=2,
    ):
        self.max_player_ball_distance = max_player_ball_distance
        self.switch_margin = switch_margin
        self.confirm_frames = confirm_frames
        self.hold_frames = hold_frames

        self.current_player = -1

        self.candidate_player = -1
        self.candidate_count = 0

        self.lost_ball_count = 0

    @staticmethod
    def get_center_of_bbox(bbox):
        x1, y1, x2, y2 = bbox
        return (
            (x1 + x2) / 2.0,
            (y1 + y2) / 2.0,
        )

    @staticmethod
    def measure_distance(point1, point2):
        return math.hypot(
            point1[0] - point2[0],
            point1[1] - point2[1],
        )

    @classmethod
    def _foot_distance(cls, player_bbox, ball_position):
        x1, _, x2, y2 = player_bbox

        left_foot = (x1, y2)
        right_foot = (x2, y2)

        return min(
            cls.measure_distance(left_foot, ball_position),
            cls.measure_distance(right_foot, ball_position),
        )

    def _get_candidates(self, players, ball_bbox):
        if not players or ball_bbox is None:
            return []

        ball_position = self.get_center_of_bbox(ball_bbox)

        candidates = []

        for player_id, player in players.items():
            bbox = player.get("bbox")
            if bbox is None:
                continue

            distance = self._foot_distance(
                bbox,
                ball_position,
            )

            candidates.append(
                (player_id, distance)
            )

        candidates.sort(
            key=lambda item: item[1]
        )

        return candidates

    def assign_ball_to_player(self, players, ball_bbox):

        candidates = self._get_candidates(
            players,
            ball_bbox,
        )

        # --------------------------------------------------
        # Ball unavailable
        # --------------------------------------------------
        if not candidates:
            self.lost_ball_count += 1

            if (
                self.current_player != -1
                and self.lost_ball_count <= self.hold_frames
            ):
                return self.current_player

            self._clear_state()
            return -1

        best_player, best_distance = candidates[0]

        # --------------------------------------------------
        # Nobody plausibly has the ball
        # --------------------------------------------------
        if best_distance > self.max_player_ball_distance:
            self.lost_ball_count += 1

            if (
                self.current_player != -1
                and self.lost_ball_count <= self.hold_frames
            ):
                return self.current_player

            self._clear_state()
            return -1

        self.lost_ball_count = 0

        # --------------------------------------------------
        # Current player is still the best candidate
        # --------------------------------------------------
        if best_player == self.current_player:
            self.candidate_player = -1
            self.candidate_count = 0
            return self.current_player

        # --------------------------------------------------
        # Compare challenger to current possessor
        # --------------------------------------------------
        if self.current_player in players:

            ball_position = self.get_center_of_bbox(
                ball_bbox
            )

            current_bbox = players[
                self.current_player
            ].get("bbox")

            if current_bbox is not None:

                current_distance = self._foot_distance(
                    current_bbox,
                    ball_position,
                )

                # If challenger is not clearly better,
                # keep current player.
                if (
                    best_distance + self.switch_margin
                    >= current_distance
                ):
                    self.candidate_player = -1
                    self.candidate_count = 0
                    return self.current_player

        # --------------------------------------------------
        # Confirm new player for a few frames
        # --------------------------------------------------
        if best_player == self.candidate_player:
            self.candidate_count += 1
        else:
            self.candidate_player = best_player
            self.candidate_count = 1

        if self.candidate_count >= self.confirm_frames:
            self.current_player = best_player
            self.candidate_player = -1
            self.candidate_count = 0
            return self.current_player

        # Keep previous player only during confirmation.
        if self.current_player != -1:
            return self.current_player

        return -1

    def _clear_state(self):
        self.current_player = -1
        self.candidate_player = -1
        self.candidate_count = 0
        self.lost_ball_count = 0

    def reset(self):
        self._clear_state()
from __future__ import annotations

import cv2
import math


class SpeedAndDistanceEstimator:
    """
    Estimates player speed and distance using transformed
    field coordinates.

    Expected track structure:

        tracks["players"][frame_num][track_id]

    with:

        track["position_transformed"]

    Speed:
        km/h

    Distance:
        meters
    """

    def __init__(
        self,
        frame_window: int = 5,
        frame_rate: float = 25.0,
    ):
        self.frame_window = frame_window
        self.frame_rate = frame_rate

    # ----------------------------------------------------------
    # Distance between two field-coordinate points
    # ----------------------------------------------------------

    @staticmethod
    def measure_distance(point1, point2):
        return math.sqrt(
            (point2[0] - point1[0]) ** 2
            + (point2[1] - point1[1]) ** 2
        )

    # ----------------------------------------------------------
    # Add speed and distance
    # ----------------------------------------------------------

    def add_speed_and_distance_to_tracks(
        self,
        tracks,
    ):
        total_distance = {}

        for object_type, object_tracks in tracks.items():

            # Speed/distance is for players only.
            if object_type in (
                "ball",
                "referees",
            ):
                continue

            number_of_frames = len(
                object_tracks
            )

            total_distance[object_type] = {}

            for frame_num in range(
                0,
                number_of_frames,
                self.frame_window,
            ):

                last_frame = min(
                    frame_num + self.frame_window,
                    number_of_frames - 1,
                )

                elapsed_frames = (
                    last_frame - frame_num
                )

                if elapsed_frames <= 0:
                    continue

                time_elapsed = (
                    elapsed_frames
                    / self.frame_rate
                )

                start_tracks = (
                    object_tracks[frame_num]
                )

                end_tracks = (
                    object_tracks[last_frame]
                )

                for track_id in start_tracks:

                    # Player must still exist after the window.
                    if track_id not in end_tracks:
                        continue

                    start_info = (
                        start_tracks[track_id]
                    )

                    end_info = (
                        end_tracks[track_id]
                    )

                    start_position = (
                        start_info.get(
                            "position_transformed"
                        )
                    )

                    end_position = (
                        end_info.get(
                            "position_transformed"
                        )
                    )

                    if (
                        start_position is None
                        or end_position is None
                    ):
                        continue

                    # --------------------------------------------------
                    # Distance in transformed field coordinates.
                    # These coordinates are in meters.
                    # --------------------------------------------------

                    distance_covered = (
                        self.measure_distance(
                            start_position,
                            end_position,
                        )
                    )

                    # --------------------------------------------------
                    # Speed
                    # --------------------------------------------------

                    speed_meters_per_second = (
                        distance_covered
                        / time_elapsed
                    )

                    speed_km_per_hour = (
                        speed_meters_per_second
                        * 3.6
                    )

                    # --------------------------------------------------
                    # Accumulate distance
                    # --------------------------------------------------

                    if track_id not in (
                        total_distance[
                            object_type
                        ]
                    ):
                        total_distance[
                            object_type
                        ][track_id] = 0.0

                    total_distance[
                        object_type
                    ][track_id] += (
                        distance_covered
                    )

                    accumulated_distance = (
                        total_distance[
                            object_type
                        ][track_id]
                    )

                    # --------------------------------------------------
                    # Store values on frames in this window
                    # --------------------------------------------------

                    for frame_num_batch in range(
                        frame_num,
                        last_frame,
                    ):

                        if track_id not in (
                            object_tracks[
                                frame_num_batch
                            ]
                        ):
                            continue

                        track_info = (
                            object_tracks[
                                frame_num_batch
                            ][track_id]
                        )

                        track_info[
                            "speed"
                        ] = speed_km_per_hour

                        track_info[
                            "distance"
                        ] = accumulated_distance

        return tracks

    # ----------------------------------------------------------
    # Draw speed and distance
    # ----------------------------------------------------------

    def draw_speed_and_distance(
        self,
        frames,
        tracks,
    ):

        output_frames = []

        for frame_num, frame in enumerate(
            frames
        ):

            output = frame.copy()

            for object_type, object_tracks in (
                tracks.items()
            ):

                if object_type in (
                    "ball",
                    "referees",
                ):
                    continue

                if frame_num >= len(
                    object_tracks
                ):
                    continue

                for track_info in (
                    object_tracks[
                        frame_num
                    ].values()
                ):

                    speed = track_info.get(
                        "speed"
                    )

                    distance = track_info.get(
                        "distance"
                    )

                    bbox = track_info.get(
                        "bbox"
                    )

                    if (
                        speed is None
                        or distance is None
                        or bbox is None
                    ):
                        continue

                    x1, y1, x2, y2 = bbox

                    # Foot position.
                    x = int(
                        (x1 + x2) / 2
                    )

                    y = int(y2 + 40)

                    cv2.putText(
                        output,
                        f"{speed:.2f} km/h",
                        (x, y),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.5,
                        (0, 0, 0),
                        2,
                    )

                    cv2.putText(
                        output,
                        f"{distance:.2f} m",
                        (x, y + 20),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.5,
                        (0, 0, 0),
                        2,
                    )

            output_frames.append(
                output
            )

        return output_frames

    # ----------------------------------------------------------
    # Player summary
    # ----------------------------------------------------------

    def get_player_summary(
        self,
        tracks,
    ):
        """
        Return one final summary per player.
        """

        summary = {}

        for frame_players in (
            tracks["players"]
        ):

            for track_id, player in (
                frame_players.items()
            ):

                if track_id not in summary:

                    summary[track_id] = {
                        "track_id": track_id,
                        "max_speed": 0.0,
                        "distance": 0.0,
                        "team": player.get(
                            "team"
                        ),
                    }

                speed = player.get(
                    "speed",
                    0.0,
                )

                distance = player.get(
                    "distance",
                    0.0,
                )

                summary[track_id][
                    "max_speed"
                ] = max(
                    summary[track_id][
                        "max_speed"
                    ],
                    speed,
                )

                summary[track_id][
                    "distance"
                ] = max(
                    summary[track_id][
                        "distance"
                    ],
                    distance,
                )

        return list(
            summary.values()
        )
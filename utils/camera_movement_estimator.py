from __future__ import annotations

import os
import pickle

import cv2
import numpy as np


class CameraMovementEstimator:
    """
    Estimates camera movement between consecutive frames
    using Lucas-Kanade optical flow.

    Compatible with the current FootballAI project.
    """

    def __init__(self, frame):

        self.minimum_distance = 5.0

        self.lk_params = {
            "winSize": (15, 15),
            "maxLevel": 2,
            "criteria": (
                cv2.TERM_CRITERIA_EPS
                | cv2.TERM_CRITERIA_COUNT,
                10,
                0.03,
            ),
        }

        gray = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2GRAY,
        )

        # Your video is 1920x1080.
        # Use the same idea as Abdullah:
        # track features near the image edges.
        mask_features = np.zeros_like(gray)

        mask_features[:, :20] = 1
        mask_features[:, 900:1050] = 1

        self.features = {
            "maxCorners": 100,
            "qualityLevel": 0.3,
            "minDistance": 3,
            "blockSize": 7,
            "mask": mask_features,
        }

    # ==========================================================
    # ADD CAMERA-ADJUSTED POSITIONS
    # ==========================================================

    def add_adjusted_positions_to_tracks(
        self,
        tracks,
        camera_movement_per_frame,
    ):
        """
        Adds:

            position_adjusted

        to each tracked object.

        Existing 'position' values are preserved.
        """

        for object_type, object_tracks in tracks.items():

            for frame_num, frame_tracks in enumerate(
                object_tracks
            ):

                if frame_num >= len(
                    camera_movement_per_frame
                ):
                    continue

                camera_movement = (
                    camera_movement_per_frame[
                        frame_num
                    ]
                )

                dx, dy = camera_movement

                for track_id, track_info in (
                    frame_tracks.items()
                ):

                    position = track_info.get(
                        "position"
                    )

                    # If position was not already added,
                    # calculate it from the bbox.
                    if position is None:

                        bbox = track_info.get(
                            "bbox"
                        )

                        if bbox is None:
                            continue

                        x1, y1, x2, y2 = bbox

                        if object_type == "ball":

                            position = (
                                (x1 + x2) / 2.0,
                                (y1 + y2) / 2.0,
                            )

                        else:

                            position = (
                                (x1 + x2) / 2.0,
                                y2,
                            )

                    track_info[
                        "position_adjusted"
                    ] = (
                        position[0] - dx,
                        position[1] - dy,
                    )

        return tracks

    # ==========================================================
    # CAMERA MOVEMENT
    # ==========================================================

    def get_camera_movement(
        self,
        frames,
        read_from_stub=False,
        stub_path=None,
    ):
        """
        Estimate camera translation per frame.

        Returns:
            [
                [dx, dy],
                [dx, dy],
                ...
            ]
        """

        if (
            read_from_stub
            and stub_path is not None
            and os.path.exists(stub_path)
        ):

            with open(
                stub_path,
                "rb",
            ) as f:
                return pickle.load(f)

        if not frames:
            return []

        camera_movement = [
            [0.0, 0.0]
            for _ in frames
        ]

        old_gray = cv2.cvtColor(
            frames[0],
            cv2.COLOR_BGR2GRAY,
        )

        old_features = cv2.goodFeaturesToTrack(
            old_gray,
            **self.features,
        )

        if old_features is None:
            old_features = np.empty(
                (0, 1, 2),
                dtype=np.float32,
            )

        for frame_num in range(
            1,
            len(frames),
        ):

            frame_gray = cv2.cvtColor(
                frames[frame_num],
                cv2.COLOR_BGR2GRAY,
            )

            # Refresh features if none are available.
            if len(old_features) == 0:

                refreshed = cv2.goodFeaturesToTrack(
                    frame_gray,
                    **self.features,
                )

                if refreshed is not None:
                    old_features = refreshed

                old_gray = frame_gray
                continue

            new_features, status, _ = (
                cv2.calcOpticalFlowPyrLK(
                    old_gray,
                    frame_gray,
                    old_features,
                    None,
                    **self.lk_params,
                )
            )

            movement_x = 0.0
            movement_y = 0.0
            max_distance = 0.0

            if (
                new_features is not None
                and status is not None
            ):

                for new, old, valid in zip(
                    new_features,
                    old_features,
                    status,
                ):

                    if valid[0] != 1:
                        continue

                    new_point = new.ravel()
                    old_point = old.ravel()

                    dx = (
                        float(new_point[0])
                        - float(old_point[0])
                    )

                    dy = (
                        float(new_point[1])
                        - float(old_point[1])
                    )

                    distance = np.sqrt(
                        dx * dx + dy * dy
                    )

                    if distance > max_distance:

                        max_distance = distance
                        movement_x = dx
                        movement_y = dy

            if max_distance > self.minimum_distance:

                camera_movement[
                    frame_num
                ] = [
                    movement_x,
                    movement_y,
                ]

                # Refresh tracking features after
                # significant camera motion.
                refreshed = cv2.goodFeaturesToTrack(
                    frame_gray,
                    **self.features,
                )

                if refreshed is not None:
                    old_features = refreshed

            else:

                # Keep successfully tracked points.
                if (
                    new_features is not None
                    and status is not None
                ):

                    good_features = (
                        new_features[
                            status.flatten() == 1
                        ]
                    )

                    if len(good_features) >= 4:

                        old_features = (
                            good_features.reshape(
                                -1,
                                1,
                                2,
                            )
                        )

                    else:

                        refreshed = (
                            cv2.goodFeaturesToTrack(
                                frame_gray,
                                **self.features,
                            )
                        )

                        if refreshed is not None:
                            old_features = refreshed

            old_gray = frame_gray.copy()

        # Save stub if requested.
        if stub_path is not None:

            parent = os.path.dirname(
                stub_path
            )

            if parent:
                os.makedirs(
                    parent,
                    exist_ok=True,
                )

            with open(
                stub_path,
                "wb",
            ) as f:
                pickle.dump(
                    camera_movement,
                    f,
                )

        return camera_movement

    # ==========================================================
    # DEBUG VISUALIZATION
    # ==========================================================

    def draw_camera_movement(
        self,
        frames,
        camera_movement_per_frame,
    ):

        output_frames = []

        for frame_num, frame in enumerate(
            frames
        ):

            output = frame.copy()

            overlay = output.copy()

            cv2.rectangle(
                overlay,
                (0, 0),
                (500, 100),
                (255, 255, 255),
                cv2.FILLED,
            )

            cv2.addWeighted(
                overlay,
                0.6,
                output,
                0.4,
                0,
                output,
            )

            if frame_num < len(
                camera_movement_per_frame
            ):

                x_movement, y_movement = (
                    camera_movement_per_frame[
                        frame_num
                    ]
                )

            else:

                x_movement = 0.0
                y_movement = 0.0

            cv2.putText(
                output,
                f"Camera Movement X: {x_movement:.2f}",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 0, 0),
                2,
            )

            cv2.putText(
                output,
                f"Camera Movement Y: {y_movement:.2f}",
                (10, 65),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 0, 0),
                2,
            )

            output_frames.append(
                output
            )

        return output_frames
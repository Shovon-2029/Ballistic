from pathlib import Path
import os
import pickle

import cv2
import numpy as np
import pandas as pd

from ultralytics import YOLO
import supervision as sv


class Tracker:

    # Your model classes
    BALL = "ball"
    PLAYER = "player"
    GOALKEEPER = "goalkeeper"
    REFEREE = "referee"

    def __init__(
        self,
        model_path,
        device=0,
        confidence=0.1
    ):
        self.model = YOLO(str(model_path))

        self.device = device
        self.confidence = confidence

        # ByteTrack is used for players/referees.
        # Ball is handled separately.
        self.tracker = sv.ByteTrack()

    # ==========================================================
    # YOLO DETECTION
    # ==========================================================

    def detect_frames(
        self,
        frames,
        batch_size=4
    ):

        detections = []

        for i in range(
            0,
            len(frames),
            batch_size
        ):

            batch = frames[
                i:i + batch_size
            ]

            results = self.model.predict(
                batch,
                conf=self.confidence,
                device=self.device,
                verbose=False
            )

            detections.extend(results)

        return detections

    # ==========================================================
    # OBJECT TRACKING
    # ==========================================================

    def get_object_tracks(
        self,
        frames,
        read_from_stub=False,
        stub_path=None
    ):

        # ------------------------------------------------------
        # Load previously calculated tracks
        # ------------------------------------------------------

        if (
            read_from_stub
            and stub_path is not None
            and os.path.exists(stub_path)
        ):

            with open(
                stub_path,
                "rb"
            ) as f:

                return pickle.load(f)

        # ------------------------------------------------------
        # Run YOLO
        # ------------------------------------------------------

        detections = self.detect_frames(
            frames
        )

        tracks = {
            "players": [],
            "referees": [],
            "ball": []
        }

        # ------------------------------------------------------
        # Process every frame
        # ------------------------------------------------------

        for frame_num, detection in enumerate(
            detections
        ):

            class_names = detection.names

            class_ids = {
                name: class_id
                for class_id, name
                in class_names.items()
            }

            supervision_detections = (
                sv.Detections.from_ultralytics(
                    detection
                )
            )

            # --------------------------------------------------
            # Convert goalkeeper → player
            # --------------------------------------------------

            if (
                supervision_detections.class_id
                is not None
            ):

                for i, class_id in enumerate(
                    supervision_detections.class_id
                ):

                    if (
                        class_names[class_id]
                        == self.GOALKEEPER
                    ):

                        supervision_detections.class_id[i] = (
                            class_ids[self.PLAYER]
                        )

            # --------------------------------------------------
            # ByteTrack
            #
            # Used for players/referees.
            # --------------------------------------------------

            tracked = (
                self.tracker.update_with_detections(
                    supervision_detections
                )
            )

            tracks["players"].append({})
            tracks["referees"].append({})
            tracks["ball"].append({})

            # --------------------------------------------------
            # Players + referees
            # --------------------------------------------------

            for detection_item in tracked:

                bbox = (
                    detection_item[0]
                    .tolist()
                )

                class_id = detection_item[3]
                track_id = detection_item[4]

                if (
                    class_id
                    == class_ids[self.PLAYER]
                ):

                    tracks["players"][
                        frame_num
                    ][track_id] = {
                        "bbox": bbox
                    }

                elif (
                    class_id
                    == class_ids[self.REFEREE]
                ):

                    tracks["referees"][
                        frame_num
                    ][track_id] = {
                        "bbox": bbox
                    }

            # --------------------------------------------------
            # BALL
            #
            # IMPORTANT:
            # Do NOT use ByteTrack for the ball.
            #
            # We use fixed ID = 1.
            # --------------------------------------------------

            for detection_item in (
                supervision_detections
            ):

                bbox = (
                    detection_item[0]
                    .tolist()
                )

                class_id = detection_item[3]

                if (
                    class_id
                    == class_ids[self.BALL]
                ):

                    tracks["ball"][
                        frame_num
                    ][1] = {
                        "bbox": bbox
                    }

        # ------------------------------------------------------
        # Save tracks
        # ------------------------------------------------------

        if stub_path is not None:

            stub_path = Path(
                stub_path
            )

            stub_path.parent.mkdir(
                parents=True,
                exist_ok=True
            )

            with open(
                stub_path,
                "wb"
            ) as f:

                pickle.dump(
                    tracks,
                    f
                )

        return tracks

    # ==========================================================
    # BALL MOTION FILTER
    # ==========================================================

    def filter_ball_tracks(
        self,
        ball_tracks,
        max_distance=150
    ):
        """
        Remove detections that jump too far
        between consecutive frames.

        max_distance:
            Maximum allowed movement in pixels
            between consecutive frames.
        """

        filtered = []

        previous_center = None

        for frame in ball_tracks:

            # No ball detection
            if 1 not in frame:

                filtered.append({})

                continue

            bbox = frame[1]["bbox"]

            x1, y1, x2, y2 = bbox

            center = np.array([
                (x1 + x2) / 2,
                (y1 + y2) / 2
            ])

            # --------------------------------------------------
            # Check movement
            # --------------------------------------------------

            if previous_center is not None:

                distance = np.linalg.norm(
                    center
                    - previous_center
                )

                # Impossible jump
                if distance > max_distance:

                    filtered.append({})

                    continue

            # --------------------------------------------------
            # Accept detection
            # --------------------------------------------------

            filtered.append(frame)

            previous_center = center

        return filtered

    # ==========================================================
    # BALL INTERPOLATION
    # ==========================================================

    def interpolate_ball_positions(
        self,
        ball_positions
    ):

        # ------------------------------------------------------
        # Extract bounding boxes
        # ------------------------------------------------------

        positions = []

        for frame in ball_positions:

            if 1 in frame:

                positions.append(
                    frame[1]["bbox"]
                )

            else:

                positions.append(
                    [np.nan, np.nan, np.nan, np.nan]
                )

        # ------------------------------------------------------
        # Pandas interpolation
        # ------------------------------------------------------

        df = pd.DataFrame(
            positions,
            columns=[
                "x1",
                "y1",
                "x2",
                "y2"
            ]
        )

        df = df.interpolate(
            limit_direction="both"
        )

        # Fill anything remaining
        df = df.bfill()
        df = df.ffill()

        # ------------------------------------------------------
        # Convert back to track format
        # ------------------------------------------------------

        result = []

        for bbox in df.to_numpy():

            result.append({
                1: {
                    "bbox": bbox.tolist()
                }
            })

        return result

    # ==========================================================
    # CENTER OF BBOX
    # ==========================================================

    @staticmethod
    def get_center_of_bbox(
        bbox
    ):

        x1, y1, x2, y2 = bbox

        return (
            (x1 + x2) / 2,
            (y1 + y2) / 2
        )

    # ==========================================================
    # FOOT POSITION
    # ==========================================================

    @staticmethod
    def get_foot_position(
        bbox
    ):

        x1, y1, x2, y2 = bbox

        return (
            (x1 + x2) / 2,
            y2
        )

    # ==========================================================
    # ADD POSITIONS
    # ==========================================================

    def add_position_to_tracks(
        self,
        tracks
    ):

        for object_type, object_tracks in (
            tracks.items()
        ):

            for frame_num, frame_tracks in enumerate(
                object_tracks
            ):

                for (
                    track_id,
                    track_info
                ) in frame_tracks.items():

                    bbox = track_info["bbox"]

                    if object_type == "ball":

                        position = (
                            self.get_center_of_bbox(
                                bbox
                            )
                        )

                    else:

                        position = (
                            self.get_foot_position(
                                bbox
                            )
                        )

                    tracks[
                        object_type
                    ][frame_num][
                        track_id
                    ]["position"] = position

        return tracks
    def get_object_tracks_live(self, frame):
        """Run YOLO + ByteTrack on one live frame."""

        results = self.model.track(
            frame,
            persist=True,
            tracker=self.tracker_config,
            conf=0.1,
            verbose=False,
        )

        result = results[0]

        tracks = {
            "players": {},
            "ball": {},
            "referees": {},
        }

        if result.boxes is None:
            return tracks

        boxes = result.boxes

        for i in range(len(boxes)):

            cls_id = int(boxes.cls[i].item())

            bbox = boxes.xyxy[i].cpu().numpy().tolist()

            confidence = float(
                boxes.conf[i].item()
            )

            # 0 = ball
            # 1 = goalkeeper
            # 2 = player
            # 3 = referee

            if cls_id == 0:

                tracks["ball"][1] = {
                    "bbox": bbox,
                    "confidence": confidence,
                }

            elif cls_id in (1, 2):

                if boxes.id is None:
                    continue

                track_id = int(
                    boxes.id[i].item()
                )

                tracks["players"][track_id] = {
                    "bbox": bbox,
                    "confidence": confidence,
                }

            elif cls_id == 3:

                if boxes.id is None:
                    continue

                track_id = int(
                    boxes.id[i].item()
                )

                tracks["referees"][track_id] = {
                    "bbox": bbox,
                    "confidence": confidence,
                }

        return tracks
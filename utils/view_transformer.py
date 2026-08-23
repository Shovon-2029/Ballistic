from __future__ import annotations

import cv2
import numpy as np


class ViewTransformer:
    """
    Converts camera-adjusted image coordinates into
    field coordinates using a perspective transform.

    Coordinates are based on Abdullah's implementation.
    """

    def __init__(self):

        court_width = 68.0
        court_length = 23.32

        self.pixel_vertices = np.array(
            [
                [110, 1035],
                [265, 275],
                [910, 260],
                [1640, 915],
            ],
            dtype=np.float32,
        )

        self.target_vertices = np.array(
            [
                [0, court_width],
                [0, 0],
                [court_length, 0],
                [court_length, court_width],
            ],
            dtype=np.float32,
        )

        self.perspective_transformer = (
            cv2.getPerspectiveTransform(
                self.pixel_vertices,
                self.target_vertices,
            )
        )

    # ----------------------------------------------------------
    # Transform one point
    # ----------------------------------------------------------

    def transform_point(self, point):

        point = np.asarray(
            point,
            dtype=np.float32,
        )

        if point.shape != (2,):
            point = point.reshape(2)

        pixel_point = (
            int(point[0]),
            int(point[1]),
        )

        # Only transform points inside the calibrated
        # camera-view polygon.
        is_inside = (
            cv2.pointPolygonTest(
                self.pixel_vertices,
                pixel_point,
                False,
            )
            >= 0
        )

        if not is_inside:
            return None

        reshaped_point = point.reshape(
            1,
            1,
            2,
        )

        transformed_point = (
            cv2.perspectiveTransform(
                reshaped_point,
                self.perspective_transformer,
            )
        )

        return transformed_point.reshape(
            2
        )

    # ----------------------------------------------------------
    # Transform all tracked positions
    # ----------------------------------------------------------

    def add_transformed_position_to_tracks(
        self,
        tracks,
    ):

        for object_type, object_tracks in tracks.items():

            for frame_num, frame_tracks in enumerate(
                object_tracks
            ):

                for track_id, track_info in (
                    frame_tracks.items()
                ):

                    position = track_info.get(
                        "position_adjusted"
                    )

                    if position is None:
                        track_info[
                            "position_transformed"
                        ] = None
                        continue

                    transformed = self.transform_point(
                        position
                    )

                    if transformed is not None:

                        track_info[
                            "position_transformed"
                        ] = transformed.tolist()

                    else:

                        track_info[
                            "position_transformed"
                        ] = None

        return tracks
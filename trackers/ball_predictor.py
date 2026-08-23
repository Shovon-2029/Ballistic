import numpy as np


class BallPredictor:

    def __init__(self, max_gap=25):
        self.max_gap = max_gap

    def center(self, bbox):
        x1, y1, x2, y2 = bbox

        return np.array([
            (x1 + x2) / 2,
            (y1 + y2) / 2
        ], dtype=float)

    def make_bbox(self, center, width, height):
        cx, cy = center

        return [
            float(cx - width / 2),
            float(cy - height / 2),
            float(cx + width / 2),
            float(cy + height / 2)
        ]

    def predict_gap(
        self,
        ball_tracks,
        start,
        end
    ):
        """
        Predict ball positions between two
        reliable detections using constant velocity.
        """

        if start < 0 or end >= len(ball_tracks):
            return ball_tracks

        if 1 not in ball_tracks[start]:
            return ball_tracks

        if 1 not in ball_tracks[end]:
            return ball_tracks

        start_bbox = ball_tracks[start][1]["bbox"]
        end_bbox = ball_tracks[end][1]["bbox"]

        start_center = self.center(start_bbox)
        end_center = self.center(end_bbox)

        gap = end - start

        velocity = (
            end_center - start_center
        ) / gap

        start_width = (
            start_bbox[2] - start_bbox[0]
        )

        start_height = (
            start_bbox[3] - start_bbox[1]
        )

        end_width = (
            end_bbox[2] - end_bbox[0]
        )

        end_height = (
            end_bbox[3] - end_bbox[1]
        )

        for frame in range(
            start + 1,
            end
        ):

            steps = frame - start

            predicted_center = (
                start_center
                + velocity * steps
            )

            ratio = steps / gap

            width = (
                start_width
                + (end_width - start_width)
                * ratio
            )

            height = (
                start_height
                + (end_height - start_height)
                * ratio
            )

            ball_tracks[frame] = {
                1: {
                    "bbox": self.make_bbox(
                        predicted_center,
                        width,
                        height
                    ),
                    "predicted": True
                }
            }

        return ball_tracks
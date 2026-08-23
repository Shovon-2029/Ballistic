from __future__ import annotations

from typing import Dict

import cv2
import numpy as np
from sklearn.cluster import KMeans


class TeamAssigner:
    """
    Assign players to Team 1 / Team 2 using jersey-color clustering.

    Compatible with the current FootballAI track structure:

        tracks["players"][frame_num][track_id]["bbox"]

    Adds:

        player["team"]
        player["team_color"]
    """

    def __init__(self):
        self.team_colors = {}
        self.player_team_dict = {}
        self.kmeans = None

    # ==========================================================
    # K-MEANS FOR ONE PLAYER CROP
    # ==========================================================

    def get_clustering_model(self, image):

        image_2d = image.reshape(
            -1,
            3
        )

        # Need enough pixels
        if len(image_2d) < 2:
            return None

        kmeans = KMeans(
            n_clusters=2,
            init="k-means++",
            n_init=1,
            random_state=42,
        )

        kmeans.fit(image_2d)

        return kmeans

    # ==========================================================
    # PLAYER COLOR
    # ==========================================================

    def get_player_color(
        self,
        frame,
        bbox,
    ):

        x1, y1, x2, y2 = map(
            int,
            bbox
        )

        h, w = frame.shape[:2]

        # Clamp bbox to image
        x1 = max(0, min(x1, w - 1))
        x2 = max(0, min(x2, w))

        y1 = max(0, min(y1, h - 1))
        y2 = max(0, min(y2, h))

        if x2 <= x1 or y2 <= y1:
            return None

        image = frame[
            y1:y2,
            x1:x2
        ]

        if image.size == 0:
            return None

        # Upper half = jersey area
        top_half_image = image[
            0:int(image.shape[0] / 2),
            :
        ]

        if top_half_image.size == 0:
            return None

        # ------------------------------------------------------
        # Cluster pixels inside player crop
        # ------------------------------------------------------

        kmeans = self.get_clustering_model(
            top_half_image
        )

        if kmeans is None:
            return None

        labels = kmeans.labels_

        clustered_image = labels.reshape(
            top_half_image.shape[0],
            top_half_image.shape[1]
        )

        # ------------------------------------------------------
        # Find the non-player cluster using corners
        # ------------------------------------------------------

        corner_clusters = [
            clustered_image[0, 0],
            clustered_image[0, -1],
            clustered_image[-1, 0],
            clustered_image[-1, -1],
        ]

        non_player_cluster = max(
            set(corner_clusters),
            key=corner_clusters.count
        )

        player_cluster = (
            1 - non_player_cluster
        )

        player_color = (
            kmeans.cluster_centers_[
                player_cluster
            ]
        )

        return player_color.astype(
            np.float32
        )

    # ==========================================================
    # INITIAL TEAM COLOR CLUSTERING
    # ==========================================================

    def assign_team_color(
        self,
        frame,
        player_detections,
    ):

        player_colors = []

        for (
            _,
            player_detection
        ) in player_detections.items():

            bbox = player_detection["bbox"]

            player_color = (
                self.get_player_color(
                    frame,
                    bbox
                )
            )

            if player_color is not None:
                player_colors.append(
                    player_color
                )

        if len(player_colors) < 2:
            raise RuntimeError(
                "Not enough valid player colors "
                "to create two team clusters."
            )

        player_colors = np.asarray(
            player_colors,
            dtype=np.float32
        )

        # ------------------------------------------------------
        # Cluster player colors into two teams
        # ------------------------------------------------------

        kmeans = KMeans(
            n_clusters=2,
            init="k-means++",
            n_init=10,
            random_state=42,
        )

        kmeans.fit(
            player_colors
        )

        self.kmeans = kmeans

        self.team_colors[1] = (
            kmeans.cluster_centers_[0]
        )

        self.team_colors[2] = (
            kmeans.cluster_centers_[1]
        )

    # ==========================================================
    # PLAYER TEAM
    # ==========================================================

    def get_player_team(
        self,
        frame,
        player_bbox,
        player_id,
    ):

        # ------------------------------------------------------
        # IMPORTANT:
        # Keep the same ByteTrack player assigned
        # to the same team.
        # ------------------------------------------------------

        if player_id in self.player_team_dict:

            return self.player_team_dict[
                player_id
            ]

        if self.kmeans is None:

            raise RuntimeError(
                "Team colors have not been initialized. "
                "Call assign_team_color() first."
            )

        player_color = (
            self.get_player_color(
                frame,
                player_bbox
            )
        )

        if player_color is None:

            # Conservative fallback
            # Use Team 1 if no color is available.
            team_id = 1

        else:

            team_id = int(
                self.kmeans.predict(
                    player_color.reshape(
                        1,
                        -1
                    )
                )[0]
            ) + 1

        # ------------------------------------------------------
        # Store permanently by track ID
        # ------------------------------------------------------

        self.player_team_dict[
            player_id
        ] = team_id

        return team_id

    # ==========================================================
    # ASSIGN TEAMS TO YOUR TRACKS
    # ==========================================================

    def assign_teams_to_tracks(
        self,
        frames,
        tracks,
        reference_frame=0,
    ):
        """
        Assign Team 1 / Team 2 to all player tracks.

        Uses one reference frame to determine team colors,
        then keeps the result stable by player track ID.
        """

        if len(frames) == 0:
            raise ValueError(
                "No frames supplied."
            )

        reference_frame = max(
            0,
            min(
                reference_frame,
                len(frames) - 1
            )
        )

        # ------------------------------------------------------
        # Build team color clusters using reference frame
        # ------------------------------------------------------

        reference_players = (
            tracks["players"][
                reference_frame
            ]
        )

        if len(reference_players) < 2:

            # Find another frame with enough players
            found = False

            for i, player_dict in enumerate(
                tracks["players"]
            ):

                if len(player_dict) >= 2:

                    reference_frame = i
                    reference_players = (
                        player_dict
                    )

                    found = True
                    break

            if not found:

                raise RuntimeError(
                    "Could not find a frame with "
                    "at least two players."
                )

        self.assign_team_color(
            frames[reference_frame],
            reference_players,
        )

        # ------------------------------------------------------
        # Assign every player using track ID
        # ------------------------------------------------------

        for frame_num, frame in enumerate(
            frames
        ):

            for (
                track_id,
                player
            ) in tracks[
                "players"
            ][frame_num].items():

                team_id = self.get_player_team(
                    frame,
                    player["bbox"],
                    track_id,
                )

                player["team"] = team_id

                # BGR colors used by your annotator.py
                if team_id == 1:

                    player["team_color"] = (
                        255,
                        0,
                        0,
                    )

                else:

                    player["team_color"] = (
                        0,
                        0,
                        255,
                    )

        return tracks
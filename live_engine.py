from trackers.tracker import Tracker
from utils.team_assigner import TeamAssigner
from utils.player_ball_assigner import PlayerBallAssigner


class FootballLiveEngine:

    def __init__(self):

        self.tracker = Tracker(
            model_path="models/best.pt"
        )

        self.team_assigner = TeamAssigner()

        self.ball_assigner = PlayerBallAssigner()

        self.team_initialized = False

        self.team1_frames = 0
        self.team2_frames = 0
        self.no_possession_frames = 0
        self.total_frames = 0

    def process_frame(self, frame):

        self.total_frames += 1

        tracks = self.tracker.get_object_tracks_live(
            frame
        )

        players = tracks["players"]

        # -----------------------------
        # TEAM ASSIGNMENT
        # -----------------------------

        if len(players) >= 2:

            if not self.team_initialized:

                try:

                    self.team_assigner.assign_team_color(
                        frame,
                        players
                    )

                    self.team_initialized = True

                except Exception:

                    pass

            if self.team_initialized:

                for player_id, player in players.items():

                    try:

                        team = (
                            self.team_assigner
                            .get_player_team(
                                frame,
                                player["bbox"],
                                player_id
                            )
                        )

                        player["team"] = team

                        if team == 1:

                            player["team_color"] = (
                                255, 0, 0
                            )

                        else:

                            player["team_color"] = (
                                0, 0, 255
                            )

                    except Exception:

                        continue

        # -----------------------------
        # BALL
        # -----------------------------

        ball = tracks["ball"].get(1)

        ball_bbox = None

        if ball:

            ball_bbox = ball["bbox"]

        # -----------------------------
        # POSSESSION
        # -----------------------------

        possessor = (
            self.ball_assigner
            .assign_ball_to_player(
                players,
                ball_bbox
            )
        )

        for player_id, player in players.items():

            player["has_ball"] = (
                player_id == possessor
            )

        if possessor != -1:

            player = players.get(possessor)

            if player:

                team = player.get("team")

                if team == 1:

                    self.team1_frames += 1

                elif team == 2:

                    self.team2_frames += 1

        else:

            self.no_possession_frames += 1

        return tracks
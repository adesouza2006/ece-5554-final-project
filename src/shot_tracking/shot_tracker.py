"""Single-ball shot heuristics for a stationary camera.

Run from the IDE or use --help for video, handedness, and zone settings.
"""
import argparse
from dataclasses import dataclass, field
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def inside(point, rectangle):
    x, y = point
    x1, y1, x2, y2 = rectangle
    return x1 <= x <= x2 and y1 <= y <= y2


@dataclass
class ShotTracker:
    handedness: str = "right"
    missing_frames: int = 2
    require_net_motion: bool = False
    net_motion_window: int = 6
    shooter_boundary: float | None = None
    rim_zone: tuple | None = None
    safe_zone: tuple | None = None
    ready: bool = False
    active: bool = False
    confirmed: bool = False
    last_ball: tuple | None = None
    missing: int = 0
    pending: bool = False
    gap_started: int = -1000000
    last_net_motion: int = -1000000
    outcomes: list = field(default_factory=list)

    def in_shooter_zone(self, ball):
        if self.handedness == "right":
            return ball[0] <= self.shooter_boundary
        return ball[0] >= self.shooter_boundary

    def finish(self, incomplete=False):
        outcome = "make" if self.confirmed else ("uncertain" if incomplete else "miss")
        record = {"attempt": len(self.outcomes) + 1, "outcome": outcome}
        self.outcomes.append(record)
        self.active = False
        self.confirmed = False
        self.pending = False
        self.missing = 0
        return record

    def update(self, ball, frame_number, net_moved=False):
        """Call exactly once per frame, including frames with no detections."""
        if net_moved:
            self.last_net_motion = frame_number
        if ball is None:
            if self.active and self.last_ball is not None:
                self.missing += 1
                if self.missing == self.missing_frames:
                    self.pending = inside(self.last_ball, self.rim_zone)
                    self.gap_started = frame_number - self.missing + 1
            return None

        if self.in_shooter_zone(ball):
            record = self.finish() if self.active else None
            self.ready = True
            self.last_ball = ball
            self.missing = 0
            self.pending = False
            return record

        if self.ready and not self.active:
            self.active = True
            self.ready = False
            self.confirmed = False

        if self.active and self.pending:
            motion_matches = (
                self.gap_started - self.net_motion_window
                <= self.last_net_motion <= frame_number
                and frame_number - self.last_net_motion <= self.net_motion_window
            )
            if inside(ball, self.safe_zone) and (
                not self.require_net_motion or motion_matches
            ):
                self.confirmed = True
            # A reappearance consumes this gap. Later gaps can qualify again.
            self.pending = False

        self.last_ball = ball
        self.missing = 0
        return None


def make_zones(rim, width, height, margin, depth):
    x1, y1, x2, y2 = rim
    rim_width = max(x2 - x1, 1)
    proximity = (
        max(0, x1 - margin * rim_width), max(0, y1 - margin * rim_width),
        min(width - 1, x2 + margin * rim_width),
        min(height - 1, y2 + margin * rim_width),
    )
    underneath = (
        max(0, x1), min(height - 1, y2), min(width - 1, x2),
        min(height - 1, y2 + depth * rim_width),
    )
    return proximity, underneath


def parse_tracking_args(description=__doc__):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--video", help="Video path; prompts for a name in data/raw if omitted")
    parser.add_argument("--weights", default="weights.pt")
    parser.add_argument("--handedness", choices=["right", "left"],
                        help="Prompts if omitted. Right: shooter zone left of initial ball; left: opposite")
    parser.add_argument("--ball-class", type=int, default=0)
    parser.add_argument("--rim-class", type=int, default=1)
    parser.add_argument("--confidence", type=float, default=0.25)
    parser.add_argument("--missing-frames", type=int, default=2)
    parser.add_argument("--rim-margin", type=float, default=0.35,
                        help="Proximity padding in rim widths")
    parser.add_argument("--safe-depth", type=float, default=1.5,
                        help="Confirmation zone depth in rim widths")
    parser.add_argument("--require-net-motion", action="store_true")
    parser.add_argument("--motion-threshold", type=float, default=0.05,
                        help="Fraction of net crop pixels changing by over 25 gray levels")
    parser.add_argument("--step", action="store_true", help="Press a key for each frame")
    parser.add_argument("--no-display", action="store_true")
    args = parser.parse_args()
    if args.handedness is None:
        answers = {"r": "right", "right": "right", "righty": "right",
                   "l": "left", "left": "left", "lefty": "left"}
        while args.handedness is None:
            answer = input("Are you a lefty or righty? (L/R): ").strip().lower()
            args.handedness = answers.get(answer)
            if args.handedness is None:
                print("Please enter L for lefty or R for righty.")
    if args.video is None:
        while True:
            video_name = input("Video name (from data/raw, .mp4/.mov optional): ").strip().strip('"')
            if not video_name:
                print("Enter a video name.")
                continue
            raw_directory = PROJECT_ROOT / "data" / "raw"
            if video_name.lower().endswith((".mp4", ".mov")):
                candidates = [raw_directory / video_name]
            else:
                candidates = [raw_directory / f"{video_name}{extension}"
                              for extension in (".mp4", ".mov")]
            prompted_path = next((path for path in candidates if path.is_file()), None)
            if prompted_path is None:
                print("Video not found. Tried: " + ", ".join(str(path) for path in candidates))
                continue
            args.video = str(prompted_path)
            break
    if args.missing_frames < 1 or args.rim_margin < 0 or args.safe_depth <= 0:
        parser.error("Missing frames and safe depth must be positive; margin must be nonnegative")
    args.video = PROJECT_ROOT / args.video
    args.weights = PROJECT_ROOT / args.weights
    if not args.video.is_file() or not args.weights.is_file():
        parser.error("Video or weights file does not exist")
    return args


class ShotTrackingSession:
    """Run detection and keep tracker state across video frames."""

    def __init__(self, args):
        from ultralytics import YOLO

        self.args = args
        self.model = YOLO(str(args.weights))
        print(f"Model classes: {self.model.names}")
        if args.ball_class not in self.model.names or args.rim_class not in self.model.names:
            raise ValueError("Ball/rim class IDs are not present in the model")
        self.tracker = ShotTracker(args.handedness, args.missing_frames, args.require_net_motion)
        self.previous_net = None
        self.attempts_with_frames = []
        self.frame_number = -1
        self.start_frame = None

    def predict_frame(self, frame, pose_result=None):
        """Process one decoded frame and return a preview when enabled."""
        result, = self.model.predict(source=frame, conf=self.args.confidence, verbose=False)
        return self.process_result(result, pose_result)

    def process_result(self, result, pose_result=None):
        import cv2
        import numpy as np

        self.frame_number += 1
        frame_number = self.frame_number
        args = self.args
        tracker = self.tracker
        ball = None
        rim = None
        ball_confidence = rim_confidence = -1.0
        # Only extract detections here. State updates happen after this loop.
        for box in result.boxes:
            class_id = int(box.cls.item())
            confidence = float(box.conf.item())
            if class_id == args.ball_class and confidence > ball_confidence:
                x, y, _, _ = box.xywh[0].tolist()
                ball = (x, y)
                ball_confidence = confidence
            elif class_id == args.rim_class and confidence > rim_confidence:
                rim = tuple(box.xyxy[0].tolist())
                rim_confidence = confidence

        height, width = result.orig_img.shape[:2]
        # Freeze geometry once both objects are visible: stationary camera assumption.
        if tracker.shooter_boundary is None and ball is not None and rim is not None:
            # Allow dribbling/movement toward the basket within an extra
            # 25% of the initial shooter-side zone's width.
            if args.handedness == "right":
                tracker.shooter_boundary = min(width - 1, ball[0] * 1.25)
            else:
                tracker.shooter_boundary = max(0, ball[0] - 0.25 * (width - 1 - ball[0]))
            tracker.rim_zone, tracker.safe_zone = make_zones(
                rim, width, height, args.rim_margin, args.safe_depth)
            print("Zones initialized from ball and rim detections.")

        motion_fraction = 0.0
        record = None
        if tracker.shooter_boundary is not None:
            x1, y1, x2, y2 = map(int, tracker.safe_zone)
            net = result.orig_img[y1:y2, x1:x2]
            if net.size:
                gray = cv2.GaussianBlur(cv2.cvtColor(net, cv2.COLOR_BGR2GRAY), (5, 5), 0)
                if self.previous_net is not None:
                    difference = cv2.absdiff(gray, self.previous_net)
                    motion_fraction = float(np.mean(difference > 25))
                self.previous_net = gray
            was_active = tracker.active
            record = tracker.update(ball, frame_number,
                                    motion_fraction > args.motion_threshold)
            if tracker.active and not was_active:
                self.start_frame = frame_number
        if record:
            self.attempts_with_frames.append(dict(record, start_frame=self.start_frame, end_frame=frame_number))
            print(f"Attempt {record['attempt']}: {record['outcome'].upper()}")

        if not args.no_display:
            frame = result.plot()
            if pose_result is not None:
                from src.form_analysis.pose_test import draw_pose_landmarks

                draw_pose_landmarks(frame, pose_result)
            if tracker.shooter_boundary is not None:
                boundary = int(tracker.shooter_boundary)
                shooter = ((0, 0, boundary, height - 1) if args.handedness == "right"
                           else (boundary, 0, width - 1, height - 1))
                for rectangle, color, label in [
                    (shooter, (255, 180, 0), "Shooter"),
                    (tracker.rim_zone, (0, 200, 255), "Near rim"),
                    (tracker.safe_zone, (0, 255, 0), "Under rim"),
                ]:
                    a, b, c, d = map(int, rectangle)
                    cv2.rectangle(frame, (a, b), (c, d), color, 2)
                    cv2.putText(frame, label, (a + 4, max(16, b + 16)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
            state = ("MAKE CONFIRMED" if tracker.confirmed else
                     "SHOT ACTIVE" if tracker.active else
                     "READY" if tracker.ready else "WAITING FOR INITIAL BALL / RIM")
            makes = sum(r['outcome'] == 'make' for r in tracker.outcomes)
            makes += int(tracker.active and tracker.confirmed)
            attempts = len(tracker.outcomes) + int(tracker.active)
            percentage = f"{100 * makes / attempts:.1f}%" if attempts else "--"
            lines = [
                state,
                f"Makes / attempts: {makes}/{attempts} ({percentage})",
                f"Net-region motion: {motion_fraction:.1%}",
            ]
            font = cv2.FONT_HERSHEY_SIMPLEX
            scale = 0.60
            text_width = max(cv2.getTextSize(line, font, scale, 1)[0][0]
                             for line in lines)
            # Fit the panel to narrow videos as well as landscape footage.
            scale *= min(1.0, max(1, width - 40) / max(1, text_width))
            text_width = max(cv2.getTextSize(line, font, scale, 1)[0][0]
                             for line in lines)
            line_height = cv2.getTextSize("Ag", font, scale, 1)[0][1] + 12
            panel_width = text_width + 24
            panel_height = line_height * len(lines) + 16
            left = max(0, width - panel_width - 10)
            top = 10
            cv2.rectangle(frame, (left, top),
                          (width - 10, top + panel_height), (25, 25, 25), -1)
            for index, line in enumerate(lines):
                cv2.putText(frame, line,
                            (left + 12, top + 8 + (index + 1) * line_height - 6),
                            font, scale, (255, 255, 255), 1, cv2.LINE_AA)
            return frame
        return None

    def finish(self):
        tracker = self.tracker
        if tracker.active:
            record = tracker.finish(incomplete=True)
            self.attempts_with_frames.append(dict(record, start_frame=self.start_frame, end_frame=self.frame_number))
            print(f"Attempt {record['attempt']}: {record['outcome'].upper()} (clip ended/stopped)")
        if tracker.shooter_boundary is None:
            print("No initialization: ball and rim must be detected together at least once.")
        print(f"Results: {tracker.outcomes}")
        makes = sum(record['outcome'] == 'make' for record in tracker.outcomes)
        attempts = len(tracker.outcomes)
        percentage = f"{100 * makes / attempts:.1f}%" if attempts else "--"
        print(f"Makes / attempts: {makes}/{attempts} ({percentage})")
        return self.attempts_with_frames


def run_tracking(args):
    """Run the standalone tracker and return outcomes with inclusive video frame bounds."""
    session = ShotTrackingSession(args)
    if not args.no_display:
        preview_tracking(session)
        return session.finish()

    results = session.model.predict(source=str(args.video), stream=True,
                                    conf=args.confidence, verbose=False)
    try:
        for result in results:
            session.process_result(result)
    finally:
        results.close()
    return session.finish()


def preview_tracking(session):
    import cv2
    import mediapipe as mp
    from src.form_analysis.pose_test import PoseLandmarker, options
    from src.video_preview import PreviewRecording

    cap = cv2.VideoCapture(str(session.args.video))
    timestamp_ms = -1
    try:
        if not cap.isOpened():
            raise ValueError(f"Could not open video: {session.args.video}")
        with PreviewRecording(cap.get(cv2.CAP_PROP_FPS)) as preview:
            with PoseLandmarker.create_from_options(options) as landmarker:
                while True:
                    ok, frame = cap.read()
                    if not ok:
                        break
                    timestamp_ms = max(timestamp_ms + 1, int(cap.get(cv2.CAP_PROP_POS_MSEC)))
                    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                    pose = landmarker.detect_for_video(image, timestamp_ms)
                    preview.add_frame(session.predict_frame(frame, pose))
            preview.play("Shot tracker (Q to quit)", step=session.args.step)
    finally:
        cap.release()


def main():
    run_tracking(parse_tracking_args())


if __name__ == "__main__":
    if not __package__:
        import sys

        sys.path.insert(0, str(PROJECT_ROOT))
    main()

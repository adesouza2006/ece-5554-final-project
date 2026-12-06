"""Combine pose analysis and shot tracking for a single video."""

import sys
from pathlib import Path

# Support running the file directly from the IDE as well as with python -m.
if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.shot_tracking.shot_tracker import ShotTrackingSession, parse_tracking_args


SHOOTING_LANDMARKS = {
    "left": {"shoulder": 11, "elbow": 13, "wrist": 15, "hip": 23, "knee": 25,
             "ankle": 27, "heel": 29, "foot_index": 31},
    "right": {"shoulder": 12, "elbow": 14, "wrist": 16, "hip": 24, "knee": 26,
              "ankle": 28, "heel": 30, "foot_index": 32},
}


def match_attempts(shots, attempts, fps):
    """Pair each tracked attempt to at most one pose release using video frames."""
    matches = {}
    previous_end = -1
    # Release can precede the ball crossing the expanded shooter boundary.
    lead_frames = round(0.5 * fps)
    for attempt in attempts:
        start = attempt["start_frame"]
        end = attempt["end_frame"]
        earliest = max(previous_end + 1, start - lead_frames)
        candidates = [
            index for index, shot in enumerate(shots)
            if index not in matches and earliest <= shot["release"] <= end
        ]
        if candidates:
            index = min(candidates, key=lambda i: abs(shots[i]["release"] - start))
            matches[index] = attempt
        previous_end = end
    return matches


def result_lines(shots, attempts, fps):
    matches = match_attempts(shots, attempts, fps)
    lines = []
    for index, shot in enumerate(shots):
        attempt = matches.get(index)
        outcome = attempt["outcome"] if attempt else "uncertain"
        category = f"{shot['form'].capitalize()} {outcome}" if outcome in ("make", "miss") else "Uncertain"
        print(f"Shot {index + 1}: {category}")
        lines.extend(shot["lines"])
        if attempt:
            lines.append(f"  Tracker attempt {attempt['attempt']}: {outcome}")
        else:
            lines.append("  No matching tracker attempt")
        lines.extend([f"  RESULT: {category}", ""])

    matched_numbers = {attempt["attempt"] for attempt in matches.values()}
    for attempt in attempts:
        if attempt["attempt"] not in matched_numbers:
            line = f"Tracker attempt {attempt['attempt']}: {attempt['outcome']} (no matching pose release)"
            print(line)
            lines.append(line)

    makes = sum(attempt["outcome"] == "make" for attempt in attempts)
    total = len(attempts)
    percentage = f"{makes / total:.1%}" if total else "--"
    lines.append(f"Makes / attempts: {makes}/{total} ({percentage})")
    return lines


def main():
    args = parse_tracking_args(__doc__)
    from src.form_analysis.pose_test import analyze_form

    tracking = ShotTrackingSession(args)
    pose_result = analyze_form(
        str(args.video), SHOOTING_LANDMARKS[args.handedness],
        display=not args.no_display, step=args.step, track_frame=tracking.predict_frame,
    )
    if pose_result is None:
        print("Stopped during the shot tracker preview.")
        return
    shots, fps = pose_result
    attempts = tracking.finish()
    lines = result_lines(shots, attempts, fps)
    if not args.no_display:
        show_results(lines)


def show_results(lines):
    import cv2
    import numpy as np

    window = "Results (Q to close)"
    visible_rows = min(16, max(1, len(lines)))
    last_top_row = max(0, len(lines) - visible_rows)
    top_row = 0
    drawn_row = None

    def set_top_row(value):
        nonlocal top_row
        top_row = value

    def scroll_wheel(event, x, y, flags, userdata):
        if event == cv2.EVENT_MOUSEWHEEL:
            # OpenCV packs the signed wheel delta into the upper 16 bits.
            delta = ((flags >> 16) + 32768) % 65536 - 32768
            if delta:
                target = top_row - 3 if delta > 0 else top_row + 3
                cv2.setTrackbarPos("Scroll", window, max(0, min(last_top_row, target)))

    cv2.namedWindow(window)
    try:
        cv2.moveWindow(window, 50, 50)
        if last_top_row:
            cv2.createTrackbar("Scroll", window, 0, last_top_row, set_top_row)
            cv2.setMouseCallback(window, scroll_wheel)

        line_space = 28
        while True:
            if drawn_row != top_row:
                drawn_row = top_row
                frame = np.zeros((line_space * (visible_rows + 1), 1000, 3), np.uint8)
                for index, line in enumerate(lines[top_row:top_row + visible_rows], start=1):
                    cv2.putText(frame, line, (20, line_space * index),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
                cv2.imshow(window, frame)
            if cv2.waitKey(30) & 0xFF in (ord("q"), ord("Q"), 27):
                break
            try:
                if cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                    break
            except cv2.error:
                break  # On Windows, closing the window can invalidate its handle.
    finally:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

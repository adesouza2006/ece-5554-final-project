"""Combine pose analysis and shot tracking for a single video."""

import sys
from pathlib import Path

# Support running the file directly from the IDE as well as with python -m.
if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.shot_tracking.shot_tracker import parse_tracking_args, run_tracking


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

    pose_result = analyze_form(
        str(args.video), SHOOTING_LANDMARKS[args.handedness], display=not args.no_display
    )
    if pose_result is None:
        print("Stopped during the pose preview.")
        return
    shots, fps = pose_result
    attempts = run_tracking(args)
    lines = result_lines(shots, attempts, fps)
    if args.no_display:
        return

    import cv2
    import numpy as np

    line_space = 30
    results_img = np.zeros((line_space * (len(lines) + 1), 1000, 3), np.uint8)
    for index, line in enumerate(lines, start=1):
        cv2.putText(results_img, line, (20, line_space * index),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)

    cv2.namedWindow("Results")
    cv2.moveWindow("Results", 50, 50)
    cv2.imshow("Results", results_img)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

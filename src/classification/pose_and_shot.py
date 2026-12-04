import numpy as np
import cv2
from pathlib import Path

from src.form_analysis.pose_test import analyze_form
from src.shot_tracking.make_miss_test import detect_outcome

#finding the main project folder from this file's location (src/classification -> 2 folders up)
#so the video path works no matter where the program is run from
#source: https://docs.python.org/3/library/pathlib.html
project_root = Path(__file__).resolve().parents[2]

video_name = input("Enter the video file name (in data/raw): ")
video_path = str(project_root / "data" / "raw" / video_name.strip())
print("video path:", video_path)

#maps for left and right body parts (landmark index numbers)
#odd = left side, even = right side
left = {"shoulder": 11, "elbow": 13, "wrist": 15, "hip": 23, "knee": 25, "ankle": 27, "heel": 29, "foot_index": 31}
right = {"shoulder": 12, "elbow": 14, "wrist": 16, "hip": 24, "knee": 26, "ankle": 28, "heel": 30, "foot_index": 32}

#asking user which arm the player shoots with (right/left)
#and is not case sensitive
shooting_side = {}
while True:
    answer = input("Is the player shooting with the right or left arm? Enter R or L: ")
    answer = answer.strip().upper()
    if answer == "R":
        shooting_side = right
        print("shooting side: right")
        break
    elif answer == "L":
        shooting_side = left
        print("shooting side: left")
        break
    else:
        print("Please enter R or L.")

#calling the functions that analyze player form and analyze if the ball goes in or not
#the pose part finds every shot (release frame) in the video and checks the form of each one
#the shot part uses those release frames to check make/miss for each shot
shots, fps = analyze_form(video_path, shooting_side)

releases = []
for shot in shots:
    releases.append(shot["release"])

outcomes, outcome_lines = detect_outcome(video_path, releases, fps)

#combining form and outcome for each shot into one of the four categories from the proposal
all_lines = []
for s in range(len(shots)):
    form = shots[s]["form"]
    outcome = outcomes[s]

    if form == "good" and outcome == "make":
        category = "Good make"
    elif form == "good" and outcome == "miss":
        category = "Good miss"
    elif form == "bad" and outcome == "make":
        category = "Bad make"
    else:
        category = "Bad miss"

    print("shot " + str(s + 1) + ": " + category)

    #putting this shot's form lines, outcome, and category together for the results window
    all_lines = all_lines + shots[s]["lines"]
    all_lines.append("  " + outcome_lines[s])
    all_lines.append("  RESULT: " + category)
    all_lines.append("")

#making a blank black image tall enough for all the lines and writing each line on it
#source: https://docs.opencv.org/4.x/dc/da5/tutorial_py_drawing_functions.html
line_space = 30
results_img = np.zeros((line_space * (len(all_lines) + 1), 1000, 3), np.uint8)

for i in range(len(all_lines)):
    y = line_space * (i + 1)
    cv2.putText(results_img, all_lines[i], (20, y),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)

#showing the results window until a key is pressed
#source: https://docs.opencv.org/4.x/d7/dfc/group__highgui.html
cv2.namedWindow("Results")
cv2.moveWindow("Results", 50, 50)
cv2.imshow("Results", results_img)
cv2.waitKey(0)
cv2.destroyAllWindows()
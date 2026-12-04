from pathlib import Path
import numpy as np
import cv2

from src.form_analysis.pose_test import analyze_form
from src.shot_tracking.make_miss_test import detect_outcome

#finding the main project folder from this file's location (src/classification -> 2 folders up)
#so the video path works no matter where the program is run from
#source: https://docs.python.org/3/library/pathlib.html
project_root = Path(__file__).resolve().parents[2]

video_name = input("Enter the video file name (do full name with '.mp4'): ")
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

#calling the functions that analyze player form and analyze
#if the ball goes in or not.
form, form_lines = analyze_form(video_path, shooting_side)
outcome, outcome_lines = detect_outcome(video_path)

#combining form and outcome into one of the four categories from the proposal
if form == "good" and outcome == "make":
    category = "Good make"
elif form == "good" and outcome == "miss":
    category = "Good miss"
elif form == "bad" and outcome == "make":
    category = "Bad make"
else:
    category = "Bad miss"

#putting all the result lines together
all_lines = form_lines + outcome_lines + ["", "RESULT: " + category]

#making a blank black image tall enough for all the lines and writing each line on it
#source: https://docs.opencv.org/4.x/dc/da5/tutorial_py_drawing_functions.html
line_space = 40
results_img = np.zeros((line_space * (len(all_lines) + 1), 800, 3), np.uint8)

for i in range(len(all_lines)):
    y = line_space * (i + 1)
    cv2.putText(results_img, all_lines[i], (20, y),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)

#showing the results window until a key is pressed
cv2.imshow("Results", results_img)
cv2.waitKey(0)
cv2.destroyAllWindows()
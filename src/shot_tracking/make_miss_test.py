from ultralytics import YOLO
import cv2

#loading the trained yolo model (class 0 = basketball, class 1 = rim)
#source: https://docs.ultralytics.com/modes/predict/
model = YOLO("weights.pt")


#checking ONE shot: going through the ball centers from start to end (frame indices) to see
#if the ball goes into the rim from the top and comes out the bottom
#higher = smaller y, so the ball is above the rim when its y-val. is smaller than the rim's top
#the ball also has to be b/w the left and right sides of the rim
#frames where the ball wasn't found (None) are skipped
def check_window(start, end, ball_x, ball_y, rim_left_val, rim_top_val, rim_right_val, rim_bottom_val):
    above_rim = False
    outcome = "miss"
    make_ind = -1

    #the ball comes in on an arc so when it's above the rim it's usually still off to the side
    #giving extra room on each side (half the rim's width) just for the above check
    rim_margin = (rim_right_val - rim_left_val) / 2

    for i in range(start, end):
        if ball_y[i] is None:
            continue

        inside_rim = ball_x[i] > rim_left_val and ball_x[i] < rim_right_val
        near_rim = ball_x[i] > rim_left_val - rim_margin and ball_x[i] < rim_right_val + rim_margin

        #ball is above the rim and close to it
        if near_rim and ball_y[i] < rim_top_val:
            above_rim = True

        #ball was above the rim before and now it's below the rim while still lined up with it
        if above_rim and inside_rim and ball_y[i] > rim_bottom_val:
            outcome = "make"
            make_ind = i
            break

    return outcome, make_ind


#runs yolo on the video, then checks make/miss for each shot
#releases = list of release frames for each shot (from the pose part)
#fps = frames per sec. of the video (from the pose part)
#returns a list w/ "make" or "miss" for each shot, and lines of text for the results window
def detect_outcome(video_path, releases, fps):
    #lists for the ball center at each frame
    #if the ball isn't found in a frame, None is appended so the indices still line up w/ the frames
    ball_x = []
    ball_y = []

    #lists for the rim box sides at each frame (only when yolo is sure it's the rim)
    rim_left = []
    rim_top = []
    rim_right = []
    rim_bottom = []

    #only keeping the rim if yolo's confidence is above this
    rim_threshold = 0.5

    #runs yolo on each frame of the video
    #stream=True gives back one frame's result at a time
    #source: https://docs.ultralytics.com/modes/predict/
    results = model.predict(
        source=video_path,
        stream=True,
        verbose=False,
    )

    #making the video window and putting it in the same spot on the screen as the pose video
    #source: https://docs.opencv.org/4.x/d7/dfc/group__highgui.html
    cv2.namedWindow("Shot tracking")
    cv2.moveWindow("Shot tracking", 50, 50)

    for result in results:

        #showing the frame with yolo's ball and rim boxes drawn on it
        #source: https://docs.ultralytics.com/modes/predict/#working-with-results
        annotated_frame = result.plot()

        #rescaling it to be half the og. size (same as the pose video)
        height = annotated_frame.shape[0]
        width = annotated_frame.shape[1]
        resize_width = int(width) // 2
        resize_height = int(height) // 2
        annotated_frame = cv2.resize(annotated_frame, (resize_width, resize_height))

        #going through every box yolo found in this frame and keeping the most
        #confident basketball and rim
        ball_conf = 0
        ball_box = None
        rim_conf = 0
        rim_box = None

        for box in result.boxes:
            cls = int(box.cls[0])
            conf = float(box.conf[0])

            #corners of the box in pixels (top left x, top left y, bottom right x, bottom right y)
            x1, y1, x2, y2 = box.xyxy[0].tolist()

            if cls == 0 and conf > ball_conf:
                ball_conf = conf
                ball_box = [x1, y1, x2, y2]

            if cls == 1 and conf > rim_conf:
                rim_conf = conf
                rim_box = [x1, y1, x2, y2]

        #appending the center of the ball for this frame
        if ball_box is not None:
            ball_x.append((ball_box[0] + ball_box[2]) / 2)
            ball_y.append((ball_box[1] + ball_box[3]) / 2)
        else:
            ball_x.append(None)
            ball_y.append(None)

        #appending the rim box sides if yolo is sure it's the rim
        if rim_box is not None and rim_conf > rim_threshold:
            rim_left.append(rim_box[0])
            rim_top.append(rim_box[1])
            rim_right.append(rim_box[2])
            rim_bottom.append(rim_box[3])

        #writing the live ball and rim values on the bottom right of the video
        #(same spot as the angle values on the pose video)
        #source: https://docs.opencv.org/4.x/dc/da5/tutorial_py_drawing_functions.html
        text_x = resize_width - 330
        if ball_box is not None:
            cv2.putText(annotated_frame, "ball: (" + str(int(ball_x[-1])) + ", " + str(int(ball_y[-1])) + ")",
                        (text_x, resize_height - 100), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2, cv2.LINE_4)
        else:
            cv2.putText(annotated_frame, "ball: not found", (text_x, resize_height - 100),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2, cv2.LINE_4)
        cv2.putText(annotated_frame, "ball conf: " + str(round(ball_conf, 2)), (text_x, resize_height - 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2, cv2.LINE_4)
        cv2.putText(annotated_frame, "rim conf: " + str(round(rim_conf, 2)), (text_x, resize_height - 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2, cv2.LINE_4)

        #showing the frame, and 'q' quits the video early
        #source: https://docs.opencv.org/4.x/dd/d43/tutorial_py_video_display.html
        cv2.imshow("Shot tracking", annotated_frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cv2.destroyAllWindows()

    #finding the avg. rim position for the whole clip
    #since the camera doesn't move, the rim stays in the same place
    if len(rim_left) == 0:
        raise ValueError("No rim found in the clip.")

    total = 0
    for x in rim_left:
        total = total + x
    rim_left_val = total / len(rim_left)

    total = 0
    for y in rim_top:
        total = total + y
    rim_top_val = total / len(rim_top)

    total = 0
    for x in rim_right:
        total = total + x
    rim_right_val = total / len(rim_right)

    total = 0
    for y in rim_bottom:
        total = total + y
    rim_bottom_val = total / len(rim_bottom)

    print("rim box: ", rim_left_val, rim_top_val, rim_right_val, rim_bottom_val)

    #checking each shot in its own window of frames
    #the window starts at the shot's release and ends 3 sec. later (about how long the ball takes
    #to get to the rim and through the net) or at the next shot's release, whichever comes first
    #so one shot's make can't be counted for another shot
    outcomes = []
    outcome_lines = []
    for s in range(len(releases)):
        start = releases[s]
        end = start + int(fps * 3)
        if s + 1 < len(releases) and releases[s + 1] < end:
            end = releases[s + 1]
        if end > len(ball_y):
            end = len(ball_y)

        outcome, make_ind = check_window(start, end, ball_x, ball_y,
                                         rim_left_val, rim_top_val, rim_right_val, rim_bottom_val)
        outcomes.append(outcome)

        print("shot " + str(s + 1) + " (frames " + str(start) + " to " + str(end) + "): " + outcome
              + ", index: " + str(make_ind))
        outcome_lines.append("SHOT " + str(s + 1) + " OUTCOME: " + outcome)

    return outcomes, outcome_lines
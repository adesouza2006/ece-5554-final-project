from pathlib import Path

import numpy as np
import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

#drawing the points on the frames/video
#source (from mediapipe doc.): https://colab.research.google.com/github/googlesamples/mediapipe/blob/main/examples/pose_landmarker/python/%5BMediaPipe_Python_Tasks%5D_Pose_Landmarker.ipynb
from mediapipe.tasks.python.vision import drawing_utils
from mediapipe.tasks.python.vision import drawing_styles

#sample code from MediaPipe "Pose Landmarker" documentation
#using 'video' mode so it goes through every frame in order and doesn't skip any
#keeps track of the person from one frame to the next
#each frame needs a timestamp that's bigger than the last one
#sets up the pose landmarker model
#source: https://developers.google.com/edge/mediapipe/solutions/vision/pose_landmarker#video_4
BaseOptions = mp.tasks.BaseOptions
PoseLandmarker = mp.tasks.vision.PoseLandmarker
PoseLandmarkerOptions = mp.tasks.vision.PoseLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode

options = PoseLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=str(
        Path(__file__).resolve().parents[2] / "pose_landmarker_heavy.task"
    )),
    running_mode=VisionRunningMode.VIDEO,
    num_poses=1,
)


#finding every shot in the video
#each shot has a release where the shooting wrist goes above the nose, so every group of frames in a row
#where the wrist is above the nose is one shot, and the release is the frame in that group where the wrist
#is the highest (smallest y-val. b/c higher = smaller y)
#if two releases are less than 2 sec. apart they're the same shot (wrist wobbling at the top), so only
#the higher one is kept
#frames where no person was found (None) are skipped
def find_releases(wrist_y, nose_y, fps):
    releases = []
    min_gap = int(fps * 2)

    in_shot = False
    best_ind = -1
    best_y = 1

    for i in range(len(wrist_y)):
        above_nose = wrist_y[i] is not None and nose_y[i] is not None and wrist_y[i] < nose_y[i]

        if above_nose:
            #start of a new group, or the wrist is higher than before in this group
            if not in_shot or wrist_y[i] < best_y:
                best_y = wrist_y[i]
                best_ind = i
            in_shot = True

        elif in_shot:
            #end of the group, saving its release
            releases.append(best_ind)
            in_shot = False
            best_y = 1

    #if the video ends while the wrist is still above the nose
    if in_shot:
        releases.append(best_ind)

    #keeping only releases that are at least 2 sec. apart (keeping the higher wrist)
    kept = []
    for r in releases:
        if len(kept) > 0 and r - kept[-1] < min_gap:
            if wrist_y[r] < wrist_y[kept[-1]]:
                kept[-1] = r
        else:
            kept.append(r)

    #if the wrist never went above the nose (ex. a very low release), using the highest wrist
    #in the whole clip as the one shot so the clip still gets analyzed
    if len(kept) == 0:
        wrist_y_min = 1
        for i in range(len(wrist_y)):
            if wrist_y[i] is not None and wrist_y[i] < wrist_y_min:
                wrist_y_min = wrist_y[i]
                best_ind = i
        if best_ind != -1:
            kept.append(best_ind)

    return kept


#checking the form of ONE shot using its release frame
#returns "good" or "bad" and the lines of text for the results window
def check_shot(wrist_ind, shot_num, knee_bend_ang, elbow_bend_ang, foot_index_y, torso_ang,
               wrist_y, nose_y, shoulder_y, torso_len, fps, height):

    release_elbow = elbow_bend_ang[wrist_ind]
    release_torso = torso_ang[wrist_ind]

    #finding the setup frame
    #the deepest crouch (smallest knee angle) right before the release is the setup position
    #only looking at the frames in a window before the release (2 sec.) so a crouch from
    #dribbling or stepping into the shot (or the last shot's landing) isn't picked by mistake
    window_frames = int(fps * 2)
    start = wrist_ind - window_frames
    if start < 0:
        start = 0

    #traversing through the knee bend angle values in the window and finding the smallest angle
    #frames where no person was found (None) are skipped
    knee_ind = wrist_ind
    knee_ang_min = 180
    for i in range(start, wrist_ind + 1):
        if knee_bend_ang[i] is None:
            continue
        if knee_bend_ang[i] < knee_ang_min:
            knee_ang_min = knee_bend_ang[i]
            knee_ind = i

    elbow_ang = elbow_bend_ang[knee_ind]
    torso_lean = torso_ang[knee_ind]

    #determining the jump height
    #at the setup (deepest crouch) the feet are on the floor, so the index toe y-val. around that frame
    #is used as the floor
    #averaging a few frames around the setup (2 before and 2 after) so one shaky frame doesn't throw it off
    total = 0
    num = 0
    for i in range(knee_ind - 2, knee_ind + 3):
        if i >= 0 and i < len(foot_index_y) and foot_index_y[i] is not None:
            total = total + foot_index_y[i]
            num = num + 1
    base_val = total / num

    #finding height by subtracting the index toe pos. vals. at the release frame from the base_val.
    #then converting to pixels so it's in the same units as the torso length
    jump_dist = (base_val - foot_index_y[wrist_ind]) * height

    #finding jump height in terms of torso length so it works no matter how far
    #the player is from the camera or how tall they are
    jump_height = jump_dist / torso_len[wrist_ind]

    #finding how high the shooting wrist is above the shoulder at release
    #shoulder y minus wrist y b/c higher = smaller y (positive means the wrist is above the shoulder)
    #converting to pixels and dividing by torso length so it's scaled like the jump height
    wrist_dist = (shoulder_y[wrist_ind] - wrist_y[wrist_ind]) * height
    wrist_above_shoulder = wrist_dist / torso_len[wrist_ind]

    #traversing through all the frames from the release and counting how many frames the
    #player holds their follow-through (arm stays straight and wrist stays above the shoulder)
    #once the elbow angle goes under 160 deg., the wrist drops below the shoulder, or the person
    #isn't found, the follow-through is over so it stops counting
    follow_frames = 0
    for i in range(wrist_ind, len(elbow_bend_ang)):
        if elbow_bend_ang[i] is None:
            break
        if elbow_bend_ang[i] >= 160 and wrist_y[i] < shoulder_y[i]:
            follow_frames = follow_frames + 1
        else:
            break

    print("----- shot " + str(shot_num) + " -----")
    print("setup form")
    print("index: ", knee_ind)
    print("knee angle", knee_ang_min)
    print("elbow angle", elbow_ang)
    print("torso angle", torso_lean)

    print("release form")
    print("index: ", wrist_ind)
    print("elbow angle at release", release_elbow)
    print("torso angle at release", release_torso)
    print("jump height", jump_height)
    print("wrist height above shoulder", wrist_above_shoulder)
    print("follow-through frames", follow_frames)

    #checking release height: shooting wrist should be above the nose at release
    #higher = smaller y
    if wrist_y[wrist_ind] < nose_y[wrist_ind]:
        print("release height: wrist above nose")
    else:
        print("release height: wrist not above nose")

    #core checks (all 3 have to pass)
    #using if-statements and going through each value and comparing to threshold vals. from rubric
    req_count = 0

    if elbow_ang >= 75 and elbow_ang <= 105:
        req_count = req_count + 1

    if torso_lean < 20 and release_torso < 20:
        req_count = req_count + 1

    if jump_height >= 0.05:
        req_count = req_count + 1

    #other checks (at least 2 have to pass)
    #using if-statements and going through each value and comparing to threshold vals. from rubric
    count = 0

    if knee_ang_min < 150:
        count = count + 1

    if release_elbow >= 160:
        count = count + 1

    if wrist_y[wrist_ind] < nose_y[wrist_ind]:
        count = count + 1

    if follow_frames >= 9:
        count = count + 1

    print("core:", req_count, "/ 3 pass")
    print("other:", count, "/ 4 pass")

    if req_count == 3 and count >= 2:
        form = "good"
        print("Good Form")
    else:
        form = "bad"
        print("Bad Form")

    #saving the results as lines of text so they can be shown in the results window
    form_lines = []
    form_lines.append("SHOT " + str(shot_num) + " - setup frame " + str(knee_ind) + ", release frame " + str(wrist_ind))
    form_lines.append("  knee: " + str(round(knee_ang_min, 1)) + "  elbow: " + str(round(elbow_ang, 1))
                      + "  torso: " + str(round(torso_lean, 1)) + " deg")
    form_lines.append("  release elbow: " + str(round(release_elbow, 1)) + "  release torso: "
                      + str(round(release_torso, 1)) + " deg")
    form_lines.append("  jump: " + str(round(jump_height, 2)) + "  wrist above shoulder: "
                      + str(round(wrist_above_shoulder, 2)) + "  follow-through: " + str(follow_frames))
    form_lines.append("  core: " + str(req_count) + "/3  other: " + str(count) + "/4  FORM: " + form)

    return form, form_lines


def analyze_form(video_path, shooting_side, *, display=True):
    """Return (shots, fps), or None if the user quits the pose preview."""
    #reads in video file and uses the model to display points for "body locations"
    # Open the video file
    #source: https://opencv.org/reading-and-writing-videos-using-opencv/
    cap = cv2.VideoCapture(video_path)
    
    # Check if the video was opened successfully
    if not cap.isOpened():
        print("Error: Could not open video file.")
    else:
        print("Video file opened successfully!")

    # #maps for left and right body parts (landmark index numbers)
    # #odd = left side, even = right side
    # left = {"shoulder": 11, "elbow": 13, "wrist": 15, "hip": 23, "knee": 25, "ankle": 27, "heel": 29, "foot_index": 31}
    # right = {"shoulder": 12, "elbow": 14, "wrist": 16, "hip": 24, "knee": 26, "ankle": 28, "heel": 30, "foot_index": 32}

    # #asking user which arm the player shoots with (right/left)
    # #and is not case sensitive
    # shooting_side = {}
    # while True:
    #     answer = input("Is the player shooting with the right or left arm? Enter R or L: ")
    #     answer = answer.strip().upper()
    #     if answer == "R":
    #         shooting_side = right
    #         print("shooting side: right")
    #         break
    #     elif answer == "L":
    #         shooting_side = left
    #         print("shooting side: left")
    #         break
    #     else:
    #         print("Please enter R or L.")

    #lists for setup form
    #lists that hold all the angle values for knee/elbow bend and index toe point y-values
    knee_bend_ang = []
    elbow_bend_ang = []
    foot_index_y = []
    torso_ang = []

    #lists for release form
    wrist_y = []
    nose_y = []
    shoulder_y = []
    torso_len = []

    #function that annotates the points on the frame/video
    #source (from mediapipe doc.): https://colab.research.google.com/github/googlesamples/mediapipe/blob/main/examples/pose_landmarker/python/%5BMediaPipe_Python_Tasks%5D_Pose_Landmarker.ipynb#scrollTo=s3E6NFV-00Qt
    def draw_landmarks_on_video(rgb_frame, result):
        pose_landmarks_list = result.pose_landmarks
        annotated_frame = np.copy(rgb_frame[:, :, :3])

        pose_landmark_style = drawing_styles.get_default_pose_landmarks_style()
        pose_connection_style = drawing_utils.DrawingSpec(color=(0, 255, 0), thickness=2)

        for pose_landmarks in pose_landmarks_list:
            drawing_utils.draw_landmarks(
                image=annotated_frame,
                landmark_list=pose_landmarks,
                connections=vision.PoseLandmarksConnections.POSE_LANDMARKS,
                landmark_drawing_spec=pose_landmark_style,
                connection_drawing_spec=pose_connection_style)

        return annotated_frame

    #changing output window size b/c it's too big for my screen
    #getting width and height from input video
    width = cap.get(cv2.CAP_PROP_FRAME_WIDTH)
    height = cap.get(cv2.CAP_PROP_FRAME_HEIGHT)

    #getting the frame rate (frames per sec.) to know how many frames are in 2 sec.
    #source: https://docs.opencv.org/4.x/d4/d15/group__videoio__flags__base.html
    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps == 0:
        fps = 30

    #decoding frames (acceptable input form for pose landmarker)

    #making the video window and putting it in the same spot on the screen as the shot video
    #source: https://docs.opencv.org/4.x/d7/dfc/group__highgui.html
    window_name = "Annotated video (Q to quit)"
    quit_requested = False
    if display:
        cv2.namedWindow(window_name)
        cv2.moveWindow(window_name, 50, 50)

    with PoseLandmarker.create_from_options(options) as landmarker:
        while True:

            #ret var. is a boolean that tells if the frame was read properly
            #it returns false if it was not.
            #frame var. is the actual image that was read in from the video
            #it is returned as an array that holds pixel values that rep. the frame
            ret, frame = cap.read()
            if not ret:
                print("End of video or error reading frame.")
                break

            #in OpenCV, images are read in BGR not RGB
            #converting to RGB
            #source: https://opencv.org/color-spaces-in-opencv/#h-rgb-red-green-blue-color-space
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            #creating a mediapipe object to pass into the model (detect func.)
            #have to wrap numpy array with "mp.Image()"" func.
            #source(s): https://developers.google.com/edge/mediapipe/solutions/vision/pose_landmarker#livestream_4
            #https://developers.google.com/edge/mediapipe/solutions/prepare_data#vision
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

            #timestamp tells model how long it has been between frames so the model can logically
            #determine where the points could be for each "body location"
            # Synchronous: processes every frame in order with monotonic timestamps (no frame drops)
            #current pos. of video in ms
            #source: https://docs.opencv.org/3.3.1/d4/d15/group__videoio__flags__base.html#ggaeb8dd9c89c10a5c63c139bf7c4f5704da7c2fa550ba270713fca1405397b90ae0
            timestamp_ms = cap.get(cv2.CAP_PROP_POS_MSEC)

            #converting to int because "detect_for_video" func. "timestamp_ms" is of type 'int'
            # detect_for_video(
            #     image: mp.Image,
            #     timestamp_ms: int,
            #     image_processing_options: Optional[mp.tasks.vision.ImageProcessingOptions] = None
            # ) -> mp.tasks.vision.PoseLandmarkerResult
            #source: https://developers.google.com/edge/api/mediapipe/python/mp/tasks/vision/PoseLandmarker#detect_for_video
            timestamp_ms = int(timestamp_ms)

            #runs the 'pose landmarker' on the frame
            #source: https://developers.google.com/edge/mediapipe/solutions/vision/pose_landmarker#video_4
            result = landmarker.detect_for_video(mp_image, timestamp_ms)

            #calculating angle values for knee bend and elbow bend at each frame (up until jump)
            #appending to a list to be compared to later
            if len(result.pose_landmarks) > 0:            
                #calculating knee bend
                #for the knee bend, at each frame, we have to look at the lines from hip to knee and knee to ankle
                #these lines would have to be vectors in order to determine the theta in b/w them. there is no way
                #to tell the theta b/w both by lengths alone b/c the distance b/w both lengths determines
                #if it's acute or obtuse.
                #create an array that holds three values
                knee_points = np.zeros((3, 2))

                #x,y of hip; x,y of knee, x,y of ankle
                hip = result.pose_landmarks[0][shooting_side["hip"]]
                knee = result.pose_landmarks[0][shooting_side["knee"]]
                ankle = result.pose_landmarks[0][shooting_side["ankle"]]

                #for each frame get x and y values of each, convert each to pixel, then put in respective index
                knee_points[0] = [hip.x * width, hip.y * height]
                knee_points[1] = [knee.x * width, knee.y * height]
                knee_points[2] = [ankle.x * width, ankle.y * height]

                #making the vectors knee_to_hip and knee_to_ankle
                knee_to_hip = knee_points[0] - knee_points[1]
                knee_to_ankle = knee_points[2] - knee_points[1]

                #then using vector math, calculating angle (using dot product) and appending 
                #that value in knee_bend_ang
                #source: https://tutorial.math.lamar.edu/classes/calcii/dotproduct.aspx
                a_dot_b = np.dot(knee_to_hip, knee_to_ankle)
                a_mag = np.linalg.norm(knee_to_hip)
                b_mag = np.linalg.norm(knee_to_ankle)
                denom = a_mag * b_mag
                cos_theta = a_dot_b / denom

                #to avoid issues w/ rounding
                cos_theta = np.clip(cos_theta, -1, 1)

                #finding inverse cosine, converting to deg., and appending to respective list
                knee_theta = np.degrees(np.arccos(cos_theta))
                knee_bend_ang.append(knee_theta)

                #calculating elbow bend
                #array with points
                elbow_points = np.zeros((3, 2))
                shoulder = result.pose_landmarks[0][shooting_side["shoulder"]]
                elbow = result.pose_landmarks[0][shooting_side["elbow"]]
                wrist = result.pose_landmarks[0][shooting_side["wrist"]]

                #converting points to pixels and putting in indices
                elbow_points[0] = [shoulder.x * width, shoulder.y * height]
                elbow_points[1] = [elbow.x * width, elbow.y * height]
                elbow_points[2] = [wrist.x * width, wrist.y * height]

                #making vectors
                elbow_to_shoulder = elbow_points[0] - elbow_points[1]
                elbow_to_wrist = elbow_points[2] - elbow_points[1]

                #doing vector math to determine theta
                elbow_dot = np.dot(elbow_to_shoulder, elbow_to_wrist)
                elbow_mag_a = np.linalg.norm(elbow_to_shoulder)
                elbow_mag_b = np.linalg.norm(elbow_to_wrist)
                elbow_denom = elbow_mag_a * elbow_mag_b
                elbow_cos = elbow_dot / elbow_denom
                elbow_cos = np.clip(elbow_cos, -1, 1)
                elbow_theta = np.degrees(np.arccos(elbow_cos))

                #appending to respective list
                elbow_bend_ang.append(elbow_theta)

                #calculating torso angle
                #angle b/w the torso (hip to shoulder) and straight up
                torso_points = np.zeros((2, 2))

                #converting points to pixels and putting in indices
                torso_points[0] = [hip.x * width, hip.y * height]
                torso_points[1] = [shoulder.x * width, shoulder.y * height]

                #making vectors
                hip_to_shoulder = torso_points[1] - torso_points[0]
                straight_up = np.array([0, -1])

                #doing vector math to determine theta
                torso_dot = np.dot(hip_to_shoulder, straight_up)
                torso_mag_a = np.linalg.norm(hip_to_shoulder)
                torso_mag_b = np.linalg.norm(straight_up)
                torso_denom = torso_mag_a * torso_mag_b
                torso_cos = torso_dot / torso_denom
                torso_cos = np.clip(torso_cos, -1, 1)
                torso_theta = np.degrees(np.arccos(torso_cos))

                #appending to respective list
                torso_ang.append(torso_theta)            
                
                #also appending the index toe y-value to determine when the player jumps in the air
                #this tells us at which index the knee bend and elbow bend we want to analyze is at
                foot_index_y.append(result.pose_landmarks[0][shooting_side["foot_index"]].y)

                #appending wrist/nose y-vals. to find when player's in release form
                #also checking release height
                #noting down shoulder points to see if wrist stays above shoulder
                wrist_y.append(wrist.y)
                nose_y.append(result.pose_landmarks[0][0].y)
                shoulder_y.append(shoulder.y)
                #saving torso length (hip to shoulder, in pixels) to scale the jump height
                #and wrist height so body size and distance from the camera don't matter
                torso_len.append(torso_mag_a)

            #if no person was found in this frame, appending None to every list so the index
            #still means the same frame here and in the shot part (yolo appends something every frame)
            else:
                knee_bend_ang.append(None)
                elbow_bend_ang.append(None)
                torso_ang.append(None)
                foot_index_y.append(None)
                wrist_y.append(None)
                nose_y.append(None)
                shoulder_y.append(None)
                torso_len.append(None)

            if not display:
                continue

            #annotating frame
            annotated_frame = draw_landmarks_on_video(rgb_frame, result)

            #rescaling it to be half the og. size
            resize_width = int(width) // 2
            resize_height = int(height) // 2
            annotated_frame = cv2.resize(annotated_frame, (resize_width, resize_height))

            #since mediapipe obj. uses RGB, we have to convert back to BGR for OpenCV
            #to output video with correct colors
            annotated_frame = cv2.cvtColor(annotated_frame, cv2.COLOR_RGB2BGR)

            #writing the live angle values on the bottom right of the video
            #only if a person was found in this frame (otherwise the angles weren't calculated)
            #source: https://docs.opencv.org/4.x/dc/da5/tutorial_py_drawing_functions.html
            if len(result.pose_landmarks) > 0:
                text_x = resize_width - 330
                cv2.putText(annotated_frame, "knee: " + str(int(knee_theta)) + " deg", (text_x, resize_height - 100),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2, cv2.LINE_4)
                cv2.putText(annotated_frame, "elbow: " + str(int(elbow_theta)) + " deg", (text_x, resize_height - 60),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2, cv2.LINE_4)
                cv2.putText(annotated_frame, "torso: " + str(int(torso_theta)) + " deg", (text_x, resize_height - 20),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2, cv2.LINE_4)
            
            #showing frames with annotations (pose landmarks)
            #source: https://opencv.org/read-display-and-write-an-image-using-opencv/
            cv2.imshow(window_name, annotated_frame)
            # Briefly process window events and check for a quit key.
            if cv2.waitKey(1) & 0xFF in (ord("q"), ord("Q")):
                quit_requested = True
                break


            # #testing
            # #returns the timestamp and the number of people found at the timestamp in the frame
            # print(timestamp_ms, len(result.pose_landmarks))
            

    if display:
        cv2.destroyAllWindows()
    # Release the video capture object
    cap.release()

    if quit_requested:
        return None


    #making sure a person was found in enough frames to analyze
    found = 0
    for y in foot_index_y:
        if y is not None:
            found = found + 1
    if found < 10:
        raise ValueError("Person was only found in " + str(found) + " frames, not enough to analyze.")

    #finding every shot (release frame) in the video
    releases = find_releases(wrist_y, nose_y, fps)
    print("shots found:", len(releases), "at frames", releases)

    #checking the form of each shot and saving the results
    #each shot is saved as a dictionary w/ its release frame, form result, and lines of text
    shots = []
    for s in range(len(releases)):
        form, form_lines = check_shot(releases[s], s + 1, knee_bend_ang, elbow_bend_ang, foot_index_y, torso_ang,
                                      wrist_y, nose_y, shoulder_y, torso_len, fps, height)
        shots.append({"release": releases[s], "form": form, "lines": form_lines})

    return shots, fps

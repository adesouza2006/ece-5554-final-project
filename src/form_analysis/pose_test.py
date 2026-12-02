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
    base_options=BaseOptions(model_asset_path="pose_landmarker_heavy.task"),
    running_mode=VisionRunningMode.VIDEO,
    num_poses=1,
)


#reads in video file and uses the model to display points for "body locations"
# Open the video file
#source: https://opencv.org/reading-and-writing-videos-using-opencv/
cap = cv2.VideoCapture("data/raw/clip.mp4")
 
# Check if the video was opened successfully
if not cap.isOpened():
    print("Error: Could not open video file.")
else:
    print("Video file opened successfully!")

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

#decoding frames (acceptable input form for pose landmarker)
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

        #annotating frame
        annotated_frame = draw_landmarks_on_video(rgb_frame, result)

        #rescaling it to be half the og. size
        resize_width = int(width) // 2
        resize_height = int(height) // 2
        annotated_frame = cv2.resize(annotated_frame, (resize_width, resize_height))

        #since mediapipe obj. uses RGB, we have to convert back to BGR for OpenCV
        #to output video with correct colors
        annotated_frame = cv2.cvtColor(annotated_frame, cv2.COLOR_RGB2BGR)

        #showing frames with annotations (pose landmarks)
        #source: https://opencv.org/read-display-and-write-an-image-using-opencv/
        cv2.imshow("Annotated video", annotated_frame)
        cv2.waitKey(1)  # Wait for a key press to close the window


        # #testing
        # #returns the timestamp and the number of people found at the timestamp in the frame
        # print(timestamp_ms, len(result.pose_landmarks))
        

cv2.destroyAllWindows()  # Close the window 
# Release the video capture object
cap.release()


#knee bend (< 150 def.)
#torso (< 20 deg.)
#ball dip

#knee bend angle, elbow angle, torso lean for analysis
#have to find best form position and that is generally when the knees are bent the most
#therefore, at the point prior to the jump (when the y-value changes), we will take note 
#of the values for the elbow bend/torso lean when the knees are bent the most.
#traversing through y-vals. of index toe and finding index before y-val. changes (start of jump)
#finding avg. of the first few frames to determine the base y-val. before the jump
#base_val = 0
frames = 10
total = 0
for i in range(frames):
    total = total + foot_index_y[i]

base_val = total / frames

#if the player's distance from their index toe y-val. to the base y-val. is greater
#than the threshold, that means that the player is in the air (jump)
threshold = 0.01
index = len(foot_index_y)

#traversing through all index toe y-vals.
for i, y in enumerate(foot_index_y):
    distance = base_val - y

    #if distance is greater than threshold, setting "index" to 'i' to know how many
    #values to check in the lists
    if distance > threshold:
        index = i
        break

#traversing through all the knee bend angle values up until the player jumps
#and finding the smallest angle (when knees are most bent)
#also noting down the index of that angle as that frame also has the elbow bend
#and torso lean that will be used for analysis
knee_ind = 0
knee_ang_min = 180
for i in range(index):
    if knee_bend_ang[i] < knee_ang_min:
        knee_ang_min = knee_bend_ang[i]
        knee_ind = i

elbow_ang = elbow_bend_ang[knee_ind]
torso_lean = torso_ang[knee_ind]

#traversing through all the wrist y-values from when the player jumps until the end
#and finding the smallest y-value (when the shooting wrist is the highest)
#also noting down the index of that y-value as that frame also has the elbow bend,
#torso lean, and toe height that will be used for analysis
if index >= len(wrist_y):
    index = 0
if not wrist_y:
    raise ValueError("No pose landmarks detected in the clip.")

wrist_ind = index
wrist_y_min = 1

for i in range(index, len(wrist_y)):
    if wrist_y[i] < wrist_y_min:
        wrist_y_min = wrist_y[i]
        wrist_ind = i

release_elbow = elbow_bend_ang[wrist_ind]
release_torso = torso_ang[wrist_ind]

#determining the jump height
#we know when the frames when the player is on the floor b/c of the 'base_val' var.
#we also know the that the max height the player reaches is when they shoot the ball
#aka the release position (found by using the frame for highest wrist pos.)
#finding height by subtracting the index toe pos. vals. at the release frame from the base_val.
jump_dist = base_val - foot_index_y[wrist_ind]

#finding body height (nose to toe) at the start when the player is standing
total = 0
for i in range(10):
    total = total + (foot_index_y[i] - nose_y[i])
body_height = total / 10

#finding jump height in terms of body height b/c the location of the player in the frame
#can make the distance seem smaller since it's calcuated by pixels
jump_height = jump_dist / body_height

#traversing through all the frames from the release until the end and counting how many
#frames the player holds their follow-through (arm stays straight and wrist stays above the shoulder)
#once the elbow angle goes under 160 deg. or the wrist drops below the shoulder, the
#follow-through is over so it stops counting
follow_frames = 0
for i in range(wrist_ind, len(elbow_bend_ang)):
    if elbow_bend_ang[i] >= 160 and wrist_y[i] < shoulder_y[i]:
        follow_frames = follow_frames + 1
    else:
        break

print("setup form")
print("index: ", knee_ind)
print("knee angle", knee_ang_min)
print("elbow angle", elbow_ang)
print("torso angle", torso_lean)

print("release form")
print("elbow angle at release", release_elbow)
print("torso angle at release", release_torso)
print("jump height", jump_height)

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

if jump_height >= 0.02:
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
    print("Good Form")
else:
    print("Bad Form")

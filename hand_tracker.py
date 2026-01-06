import cv2 
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import time
import math 

model_path = 'hand_landmarker.task'

# Model Setup
BaseOptions = python.BaseOptions
HandLandmarker = vision.HandLandmarker
HandLandmarkerOption = vision.HandLandmarkerOptions
VisionRunningMode = vision.RunningMode 

options = HandLandmarkerOption(
    base_options = BaseOptions(model_asset_path = model_path),
    num_hands = 2,
    running_mode = VisionRunningMode.VIDEO,)

landmarker = HandLandmarker.create_from_options(options)

colors = [(88, 205, 54), (152, 79, 255), (245, 218, 66)]
edges = [(0,1), (1,2), (2,3), (3,4), 
         (0,5),(5,6), (6,7), (7,8),
         (5,9), (9,10), (10,11), (11,12),
         (9,13), (13,14), (14,15), (15,16),
          (0,17), (13,17), (17,18), (18,19),(19,20)]
# draw landmarks with edges
def draw_landmarks(img, results):
    results_list = results.hand_landmarks
    height, width, _ = img.shape

    for hand in results_list:
        for edge in edges:
            pt1 = (int(hand[edge[0]].x*width), int(hand[edge[0]].y*height))
            pt2 = (int(hand[edge[1]].x*width), int(hand[edge[1]].y*height))
            cv2.line(img, pt1,pt2, colors[2], 2)
            
            angle  = -math.degrees(math.atan2((pt2[1]-pt1[1]),(pt2[0]-pt1[0])))
            if angle < 0:
                angle += 360
            cv2.putText(img, f"({edge[0]}-{edge[1]}): {str(round(angle,2))}", (int((pt1[0]+pt2[0])/2), int((pt1[1]+pt2[1])/2)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,0,0), 1)
        for region in hand:
            cv2.circle(img, (int(region.x*width), int(region.y*height)), 5, colors[1], -1)
    return img

# VideoCapture
cap = cv2.VideoCapture(1)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame,1)
    frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame)

    timestamp_ms = int(time.time() * 1000)
    hand_landmark_result = landmarker.detect_for_video(mp_image, timestamp_ms)
    frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
    frame = draw_landmarks(frame, hand_landmark_result)


    cv2.imshow("hand_tracker", frame)

    if cv2.waitKey(1) == ord('q'):
        break

cap.release()
cv2.destroyAllWindows() 
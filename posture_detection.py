from ultralytics import YOLO
import cv2
import numpy as np
import time

# Load YOLO Pose model
model = YOLO("yolov8n-pose.pt")

# Webcam
cap = cv2.VideoCapture(0)

# Posture monitoring
bad_posture_counter = 0
popup_shown = False

# Sitting monitoring
sitting_start_time = None
sitting_alert_shown = False

sitting_duration = 0
minutes = 0

SITTING_LIMIT = 30 # 2 * 60 * 60 / 30 sec for testing

while True:

    ret, frame = cap.read()

    if not ret:
        print("Failed to read frame")
        break

    posture = "No Person Detected"

    results = model(frame, verbose=False)

    annotated_frame = results[0].plot()

    if len(results[0].keypoints.xy) > 0:

        points = results[0].keypoints.xy[0]

        # ----------------------------------
        # Sitting Detection
        # ----------------------------------
        sitting = True

        # ----------------------------------
        # Posture Detection
        # ----------------------------------
        nose = points[0]

        left_shoulder = points[5]
        right_shoulder = points[6]

        shoulder_center_x = ( left_shoulder[0] + right_shoulder[0] ) / 2

        distance = abs( nose[0] - shoulder_center_x )

        shoulder_width = abs( right_shoulder[0] - left_shoulder[0] )

        if shoulder_width == 0:
            shoulder_width = 1

        ratio = distance / shoulder_width

        nose_y = nose[1]

        shoulder_center_y = ( left_shoulder[1] + right_shoulder[1] ) / 2

        height_ratio = abs( nose_y - shoulder_center_y ) / shoulder_width

        shoulder_tilt = abs( left_shoulder[1] - right_shoulder[1] ) / shoulder_width

        # ----------------------------------
        # Posture Classification
        # ----------------------------------
        if (ratio > 0.15 or shoulder_tilt > 0.08 or height_ratio < 0.35):

            posture = "Bad Posture"
            bad_posture_counter += 1

        else:

            posture = "Good Posture"
            bad_posture_counter = 0

            if popup_shown:
                try:
                    cv2.destroyWindow("POSTURE ALERT")
                except:
                    pass

            popup_shown = False

        print(
            f"Offset={distance:.1f} | "
            f"Ratio={ratio:.2f} | "
            f"Height={height_ratio:.2f} | "
            f"Tilt={shoulder_tilt:.2f} | "
            f"{posture}"
        )

        # ----------------------------------
        # Sitting Timer
        # ----------------------------------
        if sitting:

            if sitting_start_time is None:
                sitting_start_time = time.time()

            sitting_duration = (time.time() - sitting_start_time )

            minutes = int(sitting_duration / 60 )

        else:

            sitting_start_time = None
            sitting_duration = 0
            minutes = 0
            sitting_alert_shown = False

        # ----------------------------------
        # Sitting Alert
        # ----------------------------------
        if (sitting_duration > SITTING_LIMIT and not sitting_alert_shown):

            cv2.namedWindow( "SITTING ALERT", cv2.WINDOW_NORMAL )

            alert_img = ( 255 * np.ones( (200, 500, 3), dtype=np.uint8 ) )

            cv2.putText(alert_img, "PROLONGED SITTING!",(50, 80),
                cv2.FONT_HERSHEY_SIMPLEX,1.2,(0, 0, 255),3)

            cv2.putText(alert_img, "Please stand up and stretch",(40, 140),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8,(0, 0, 0),2)

            cv2.imshow("SITTING ALERT", alert_img)

            sitting_alert_shown = True

        # ----------------------------------
        # Bad Posture Alert
        # ----------------------------------
        if (bad_posture_counter > 30 and not popup_shown):

            cv2.namedWindow( "POSTURE ALERT", cv2.WINDOW_NORMAL )

            alert_img = (255 * np.ones((200, 500, 3), dtype=np.uint8) )

            cv2.putText(alert_img,"BAD POSTURE!",(50, 80),
                cv2.FONT_HERSHEY_SIMPLEX,1.2,(0, 0, 255),3 )

            cv2.putText(alert_img, "Please sit upright",(40, 140),
                cv2.FONT_HERSHEY_SIMPLEX,0.8,(0, 0, 0),2)

            cv2.imshow("POSTURE ALERT", alert_img )

            popup_shown = True

    else:

        sitting_start_time = None
        sitting_duration = 0
        minutes = 0
        sitting_alert_shown = False

        try:
            cv2.destroyWindow("SITTING ALERT")
        except:
            pass

    # ----------------------------------
    # Display Status
    # ----------------------------------
    cv2.putText(annotated_frame,posture,(20, 50),
        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0)
        if posture == "Good Posture"
        else (0, 0, 255), 2)

    cv2.imshow("YOLOv8 Posture Detection", annotated_frame )

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()

 


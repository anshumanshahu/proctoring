
import cv2
import mediapipe as mp
import numpy as np
import time
from pathlib import Path
from collections import deque
from datetime import datetime

# ==========================================
# CONFIGURATION
# ==========================================

MODEL_PATH = Path("models/face_landmarker.task")
SNAPSHOT_DIR = Path("snapshots")

SNAPSHOT_DIR.mkdir(exist_ok=True)

CAMERA_INDEX = 0

CALIBRATION_FRAMES = 100
SMOOTHING_FRAMES = 9

# Eye sensitivity
EYE_HORIZONTAL_THRESHOLD = 0.18
EYE_VERTICAL_THRESHOLD = 0.16

# Head sensitivity
HEAD_YAW_THRESHOLD = 18
HEAD_PITCH_THRESHOLD = 10

# Snapshot duration
HORIZONTAL_HOLD_SECONDS = 1.5
VERTICAL_HOLD_SECONDS = 1.5

SNAPSHOT_COOLDOWN = 3.0

# solvePnP pitch sign:
# If UP/DOWN is reversed, change this to -1
HEAD_PITCH_DOWN_SIGN = 1

if not MODEL_PATH.exists():
    raise FileNotFoundError(f"Model not found: {MODEL_PATH}")


# ==========================================
# MEDIAPIPE SETUP
# ==========================================

BaseOptions = mp.tasks.BaseOptions
FaceLandmarker = mp.tasks.vision.FaceLandmarker
FaceLandmarkerOptions = mp.tasks.vision.FaceLandmarkerOptions
RunningMode = mp.tasks.vision.RunningMode

options = FaceLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=str(MODEL_PATH)),
    running_mode=RunningMode.VIDEO,
    num_faces=1
)

LEFT_IRIS = [468, 469, 470, 471, 472]
RIGHT_IRIS = [473, 474, 475, 476, 477]

LEFT_EYE = [33, 133, 159, 145]
RIGHT_EYE = [362, 263, 386, 374]

HEAD_IDS = [1, 152, 33, 263, 61, 291]

MODEL_POINTS = np.array([
    (0.0, 0.0, 0.0),
    (0.0, -330.0, -65.0),
    (-225.0, 170.0, -135.0),
    (225.0, 170.0, -135.0),
    (-150.0, -150.0, -125.0),
    (150.0, -150.0, -125.0)
], dtype=np.float64)


# ==========================================
# EYE GAZE DETECTION
# ==========================================

def get_iris_position(landmarks, iris_ids, eye_ids):

    iris = np.mean(
        [[landmarks[i].x, landmarks[i].y] for i in iris_ids],
        axis=0
    )

    corner1 = landmarks[eye_ids[0]]
    corner2 = landmarks[eye_ids[1]]

    upper = landmarks[eye_ids[2]]
    lower = landmarks[eye_ids[3]]

    horizontal = (
        (iris[0] - corner1.x) /
        (corner2.x - corner1.x + 1e-6)
    )

    vertical = (
        (iris[1] - upper.y) /
        (lower.y - upper.y + 1e-6)
    )

    return horizontal, vertical, iris


# ==========================================
# OPENCV HEAD POSE
# ==========================================

def get_head_pose(landmarks, width, height):

    image_points = np.array([
        (landmarks[i].x * width, landmarks[i].y * height)
        for i in HEAD_IDS
    ], dtype=np.float64)

    focal = width

    camera_matrix = np.array([
        [focal, 0, width / 2],
        [0, focal, height / 2],
        [0, 0, 1]
    ], dtype=np.float64)

    success, rotation_vector, translation_vector = cv2.solvePnP(
        MODEL_POINTS,
        image_points,
        camera_matrix,
        np.zeros((4, 1)),
        flags=cv2.SOLVEPNP_ITERATIVE
    )

    if not success:
        return None

    rotation_matrix, _ = cv2.Rodrigues(rotation_vector)

    angles = cv2.RQDecomp3x3(rotation_matrix)[0]

    yaw = float(angles[1])
    pitch = float(angles[0])
    roll = float(angles[2])

    return yaw, pitch, roll


# ==========================================
# CALIBRATION AND SMOOTHING
# ==========================================

eye_x_history = deque(maxlen=SMOOTHING_FRAMES)
eye_y_history = deque(maxlen=SMOOTHING_FRAMES)

yaw_history = deque(maxlen=SMOOTHING_FRAMES)
pitch_history = deque(maxlen=SMOOTHING_FRAMES)

calibration_samples = []

baseline_eye_x = None
baseline_eye_y = None

baseline_yaw = None
baseline_pitch = None


# ==========================================
# MOVEMENT TIMERS
# ==========================================

movement_start = {}
last_snapshot_time = {}

last_snapshot_message = ""
last_snapshot_message_time = 0


# ==========================================
# SNAPSHOT FUNCTION
# ==========================================

def save_snapshot(frame, direction, eye_status, head_status):

    global last_snapshot_message
    global last_snapshot_message_time

    timestamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S_%f"
    )

    filename = SNAPSHOT_DIR / f"{direction}_{timestamp}.jpg"

    saved_frame = frame.copy()

    cv2.putText(
        saved_frame,
        f"MOVEMENT: {direction}",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 0, 255),
        2
    )

    cv2.putText(
        saved_frame,
        f"EYE: {eye_status} | HEAD: {head_status}",
        (20, 80),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 255, 0),
        2
    )

    cv2.putText(
        saved_frame,
        timestamp,
        (20, 120),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (255, 255, 255),
        1
    )

    if cv2.imwrite(str(filename), saved_frame):

        last_snapshot_message = f"SNAPSHOT SAVED: {direction}"
        last_snapshot_message_time = time.monotonic()

        print(f"[SNAPSHOT SAVED] {filename}")


# ==========================================
# MOVEMENT SNAPSHOT CONTROLLER
# ==========================================

def process_movement(direction, frame, eye_status, head_status):

    global last_snapshot_time

    now = time.monotonic()

    if direction not in ["LEFT", "RIGHT", "UP", "DOWN"]:

        movement_start.clear()
        return "NORMAL"

    # Different duration for horizontal and vertical
    if direction in ["LEFT", "RIGHT"]:
        required_duration = HORIZONTAL_HOLD_SECONDS
    else:
        required_duration = VERTICAL_HOLD_SECONDS

    # Reset timers for other directions
    for key in list(movement_start.keys()):
        if key != direction:
            del movement_start[key]

    # Start timer
    if direction not in movement_start:
        movement_start[direction] = now

    duration = now - movement_start[direction]

    cooldown_ready = (
        now - last_snapshot_time.get(direction, 0)
        >= SNAPSHOT_COOLDOWN
    )

    if duration >= required_duration and cooldown_ready:

        save_snapshot(
            frame,
            direction,
            eye_status,
            head_status
        )

        last_snapshot_time[direction] = now

        # Reset timer to avoid repeated captures
        movement_start[direction] = now

    return f"{direction} - {duration:.1f}s"


# ==========================================
# CAMERA
# ==========================================

cap = cv2.VideoCapture(CAMERA_INDEX)

if not cap.isOpened():
    raise RuntimeError("Webcam not available")

start_time = time.monotonic()
last_timestamp = -1

try:

    with FaceLandmarker.create_from_options(options) as detector:

        while True:

            ret, frame = cap.read()

            if not ret:
                break

            frame = cv2.flip(frame, 1)

            height, width = frame.shape[:2]

            rgb = cv2.cvtColor(
                frame,
                cv2.COLOR_BGR2RGB
            )

            mp_image = mp.Image(
                image_format=mp.ImageFormat.SRGB,
                data=rgb
            )

            timestamp = max(
                int((time.monotonic() - start_time) * 1000),
                last_timestamp + 1
            )

            last_timestamp = timestamp

            result = detector.detect_for_video(
                mp_image,
                timestamp
            )

            status = "NO FACE"
            eye_status = "UNKNOWN"
            head_status = "UNKNOWN"

            if result.face_landmarks:

                landmarks = result.face_landmarks[0]

                # --------------------------
                # EYE TRACKING
                # --------------------------

                lx, ly, left_iris = get_iris_position(
                    landmarks, LEFT_IRIS, LEFT_EYE
                )

                rx, ry, right_iris = get_iris_position(
                    landmarks, RIGHT_IRIS, RIGHT_EYE
                )

                eye_x_history.append((lx + rx) / 2)
                eye_y_history.append((ly + ry) / 2)

                gaze_x = float(np.median(eye_x_history))
                gaze_y = float(np.median(eye_y_history))

                # --------------------------
                # HEAD TRACKING
                # --------------------------

                head_pose = get_head_pose(
                    landmarks, width, height
                )

                if head_pose is not None:

                    yaw, pitch, roll = head_pose

                    yaw_history.append(yaw)
                    pitch_history.append(pitch)

                    smooth_yaw = float(np.median(yaw_history))
                    smooth_pitch = float(np.median(pitch_history))

                else:
                    smooth_yaw = None
                    smooth_pitch = None

                # --------------------------
                # DRAW IRIS
                # --------------------------

                for iris in [left_iris, right_iris]:

                    cv2.circle(
                        frame,
                        (int(iris[0] * width),
                         int(iris[1] * height)),
                        5,
                        (255, 0, 255),
                        -1
                    )

                # --------------------------
                # CALIBRATION
                # --------------------------

                if baseline_eye_y is None:

                    if smooth_yaw is not None:

                        calibration_samples.append((
                            gaze_x,
                            gaze_y,
                            smooth_yaw,
                            smooth_pitch
                        ))

                    count = len(calibration_samples)

                    cv2.putText(
                        frame,
                        f"CALIBRATING: {count}/{CALIBRATION_FRAMES}",
                        (20, 180),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        (0, 255, 255),
                        2
                    )

                    if count >= CALIBRATION_FRAMES:

                        baseline = np.median(
                            np.array(calibration_samples),
                            axis=0
                        )

                        baseline_eye_x = float(baseline[0])
                        baseline_eye_y = float(baseline[1])

                        baseline_yaw = float(baseline[2])
                        baseline_pitch = float(baseline[3])

                        print("[INFO] Calibration completed")

                    status = "CALIBRATING"

                else:

                    # --------------------------
                    # RELATIVE MOVEMENT
                    # --------------------------

                    eye_dx = gaze_x - baseline_eye_x
                    eye_dy = gaze_y - baseline_eye_y

                    head_yaw = smooth_yaw - baseline_yaw
                    head_pitch = (
                        smooth_pitch - baseline_pitch
                    ) * HEAD_PITCH_DOWN_SIGN

                    # --------------------------
                    # EYE CLASSIFICATION
                    # --------------------------

                    if eye_dx < -EYE_HORIZONTAL_THRESHOLD:
                        eye_status = "LEFT"

                    elif eye_dx > EYE_HORIZONTAL_THRESHOLD:
                        eye_status = "RIGHT"

                    elif eye_dy > EYE_VERTICAL_THRESHOLD:
                        eye_status = "DOWN"

                    elif eye_dy < -EYE_VERTICAL_THRESHOLD:
                        eye_status = "UP"

                    else:
                        eye_status = "CENTER"

                    # --------------------------
                    # HEAD CLASSIFICATION
                    # --------------------------

                    if head_yaw > HEAD_YAW_THRESHOLD:
                        head_status = "LEFT"

                    elif head_yaw < -HEAD_YAW_THRESHOLD:
                        head_status = "RIGHT"

                    elif head_pitch > HEAD_PITCH_THRESHOLD:
                        head_status = "DOWN"

                    else:
                        # Head-pose UP detection disabled.
                        # Eye-based UP detection remains enabled.
                        head_status = "CENTER"

                    # --------------------------
                    # COMBINED DETECTION
                    # --------------------------

                    # Head movement has priority
                    if head_status != "CENTER":

                        direction = head_status

                    elif eye_status != "CENTER":

                        direction = eye_status

                    else:

                        direction = "NORMAL"

                    # --------------------------
                    # SNAPSHOT CONTROL
                    # --------------------------

                    status = process_movement(
                        direction,
                        frame,
                        eye_status,
                        head_status
                    )

                    # --------------------------
                    # DISPLAY VALUES
                    # --------------------------

                    cv2.putText(
                        frame,
                        f"Eye: {eye_status}",
                        (20, 220),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        (255, 255, 255),
                        2
                    )

                    cv2.putText(
                        frame,
                        f"Head: {head_status}",
                        (20, 255),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        (255, 255, 255),
                        2
                    )

                    cv2.putText(
                        frame,
                        f"Eye Delta X: {eye_dx:.3f} Y: {eye_dy:.3f}",
                        (20, 290),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.5,
                        (255, 255, 0),
                        2
                    )

                    cv2.putText(
                        frame,
                        f"Head Yaw: {head_yaw:.1f} Pitch: {head_pitch:.1f}",
                        (20, 325),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.5,
                        (255, 255, 0),
                        2
                    )

            # --------------------------
            # FINAL DISPLAY
            # --------------------------

            color = (
                (0, 255, 0)
                if status in ["NORMAL", "CALIBRATING"]
                else (0, 0, 255)
            )

            cv2.putText(
                frame,
                f"STATUS: {status}",
                (20, 45),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.75,
                color,
                2
            )

            if time.monotonic() - last_snapshot_message_time < 2:

                cv2.putText(
                    frame,
                    last_snapshot_message,
                    (20, 130),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 255, 0),
                    2
                )

            cv2.putText(
                frame,
                "Press Q to quit",
                (20, height - 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                1
            )

            cv2.imshow(
                "Hire2Me - Eye + Head Proctoring",
                frame
            )

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

finally:

    cap.release()
    cv2.destroyAllWindows()

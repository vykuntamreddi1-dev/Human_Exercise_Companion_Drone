import math
import threading
import time
import cv2
import numpy as np
import mediapipe as mp

from flask import Flask, Response, request
from controller import Robot


# ==========================================================
# 1. CONFIGURATION
# ==========================================================

state = {
    "flying": False,
    "landing": False,
    "takeoff_requested": False,
    "tracking": True,
    "latest_jpeg": None
}

lock = threading.Lock()

app = Flask(__name__)


# ==========================================================
# 2. VISUAL CALIBRATION
# ==========================================================

# IMPORTANT:
# These are EXAMPLE values.
# Calibrate them with the drone at the desired geometry:
# 2m horizontally from the standing person,
# 1m vertically above the person's head.

TARGET_SHOULDER_PX = 100.0
TARGET_NOSE_Y = 0.55

# Camera image reference
# Nose y is normalized from 0.0 (top) to 1.0 (bottom).

# Visual controller gains
K_DISTANCE = 0.12
K_CENTER = 0.5
K_HEAD = 0.35

# Maximum commands
MAX_PITCH = 0.07
MAX_YAW_RATE = 0.15

# Direction calibration
PITCH_SIGN = 1.0
YAW_SIGN = 1.0
HEAD_ALTITUDE_SIGN = 1.0

# Detection
VISIBILITY_LIMIT = 0.55
DETECTION_CONFIRM_FRAMES = 5
MAX_LOST_FRAMES = 15

# Flight altitude
TAKEOFF_ALTITUDE = 2.7

MIN_ALTITUDE = 0.5
MAX_ALTITUDE = 3.5

# Flight controller gains
K_VERTICAL_THRUST = 68.5
K_VERTICAL_P = 3.0

K_ROLL_P = 50.0
K_PITCH_P = 30.0
K_YAW_P = 6.0


# ==========================================================
# 3. MEDIAPIPE INITIALIZATION
# ==========================================================

mp_pose = mp.solutions.pose
mp_draw = mp.solutions.drawing_utils

pose = mp_pose.Pose(
    static_image_mode=False,
    model_complexity=1,
    smooth_landmarks=True,
    enable_segmentation=False,
    min_detection_confidence=0.6,
    min_tracking_confidence=0.6
)


# ==========================================================
# 4. HELPER FUNCTIONS
# ==========================================================

def clamp(value, low, high):
    return max(low, min(high, value))


def smooth(old, new, alpha=0.12):
    return old + alpha * (new - old)


# ==========================================================
# 5. HUMAN KEYPOINT DETECTION
# ==========================================================

def detect_human_keypoints(image):

    height, width = image.shape[:2]

    rgb = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2RGB
    )

    results = pose.process(rgb)

    if results.pose_landmarks is None:
        return None

    landmarks = results.pose_landmarks.landmark

    # Important body landmarks
    nose = landmarks[mp_pose.PoseLandmark.NOSE.value]

    left_eye = landmarks[
        mp_pose.PoseLandmark.LEFT_EYE.value
    ]

    right_eye = landmarks[
        mp_pose.PoseLandmark.RIGHT_EYE.value
    ]

    left_ear = landmarks[
        mp_pose.PoseLandmark.LEFT_EAR.value
    ]

    right_ear = landmarks[
        mp_pose.PoseLandmark.RIGHT_EAR.value
    ]

    left_shoulder = landmarks[
        mp_pose.PoseLandmark.LEFT_SHOULDER.value
    ]

    right_shoulder = landmarks[
        mp_pose.PoseLandmark.RIGHT_SHOULDER.value
    ]

    left_hip = landmarks[
        mp_pose.PoseLandmark.LEFT_HIP.value
    ]

    right_hip = landmarks[
        mp_pose.PoseLandmark.RIGHT_HIP.value
    ]

    # Verify essential landmarks
    essential = [
        nose,
        left_shoulder,
        right_shoulder
    ]

    if any(
        point.visibility < VISIBILITY_LIMIT
        for point in essential
    ):
        return None

    # Shoulder width in image pixels
    shoulder_width = abs(
        left_shoulder.x - right_shoulder.x
    ) * width

    # Human horizontal centre
    center_x = (
        left_shoulder.x + right_shoulder.x
    ) / 2.0

    # Normalized horizontal error
    center_error = center_x - 0.5

    return {
        "nose_x": nose.x,
        "nose_y": nose.y,

        "eye_y": (
            left_eye.y + right_eye.y
        ) / 2.0,

        "ear_y": (
            left_ear.y + right_ear.y
        ) / 2.0,

        "shoulder_width": shoulder_width,

        "center_error": center_error,

        "shoulder_y": (
            left_shoulder.y + right_shoulder.y
        ) / 2.0,

        "hip_y": (
            left_hip.y + right_hip.y
        ) / 2.0,

        "landmarks": results.pose_landmarks
    }


# ==========================================================
# 6. VISUAL DISTANCE CONTROLLER
# ==========================================================

def distance_controller(person):

    if person is None:
        return 0.0

    observed_width = person["shoulder_width"]

    if observed_width < 5:
        return 0.0

    # Smaller shoulder width means greater distance.
    # Larger shoulder width means smaller distance.

    distance_error = (
        TARGET_SHOULDER_PX - observed_width
    ) / TARGET_SHOULDER_PX

    pitch_target = (
        PITCH_SIGN * K_DISTANCE * distance_error
    )

    return clamp(
        pitch_target,
        -MAX_PITCH,
        MAX_PITCH
    )


# ==========================================================
# 7. HUMAN ALIGNMENT CONTROLLER
# ==========================================================

def alignment_controller(person):

    if person is None:
        return 0.0

    error = person["center_error"]

    yaw_target = (
        YAW_SIGN * K_CENTER * error
    )

    return clamp(
        yaw_target,
        -MAX_YAW_RATE,
        MAX_YAW_RATE
    )


# ==========================================================
# 8. VERTICAL POSITION CONTROLLER
# ==========================================================

def vertical_visual_error(person):

    if person is None:
        return 0.0

    # Positive means nose is lower in the image.
    return person["nose_y"] - TARGET_NOSE_Y


# ==========================================================
# 9. FLASK VIDEO STREAM
# ==========================================================

@app.route("/stream")
def video_stream():

    def generate():

        while True:

            with lock:
                frame = state["latest_jpeg"]

            if frame is not None:

                yield (
                    b"--frame\r\n"
                    b"Content-Type: image/jpeg\r\n"
                    b"Content-Length: "
                    + str(len(frame)).encode()
                    + b"\r\n\r\n"
                    + frame
                    + b"\r\n"
                )

            time.sleep(0.05)

    return Response(
        generate(),
        mimetype="multipart/x-mixed-replace; boundary=frame"
    )


# ==========================================================
# 10. MOBILE COMMANDS
# ==========================================================

@app.route("/command", methods=["GET", "POST"])
def command():

    cmd = (
        request.args.get("cmd")
        or request.form.get("cmd")
        or request.get_data(as_text=True)
    ).strip().upper()

    with lock:

        if cmd == "START":

            state["flying"] = True
            state["landing"] = False
            state["takeoff_requested"] = True
            state["tracking"] = True

        elif cmd == "HOLD":

            state["tracking"] = False

        elif cmd == "RESUME":

            state["tracking"] = True

        elif cmd == "STOP":

            state["landing"] = True
            state["tracking"] = False

        else:
            return "Invalid command", 400

    return "OK: " + cmd, 200


def run_server():

    app.run(
        host="0.0.0.0",
        port=8080,
        threaded=True,
        use_reloader=False
    )


# ==========================================================
# 11. MAIN WEBOTS DRONE CONTROLLER
# ==========================================================

def main():

    robot = Robot()

    timestep = int(robot.getBasicTimeStep())
    dt = timestep / 1000.0

    # ---------------- SENSORS ----------------

    camera = robot.getDevice("camera")
    camera.enable(timestep)

    imu = robot.getDevice("inertial unit")
    imu.enable(timestep)

    gyro = robot.getDevice("gyro")
    gyro.enable(timestep)

   
    # ---------------- MOTORS ----------------

    fl = robot.getDevice("front left propeller")
    fr = robot.getDevice("front right propeller")
    rl = robot.getDevice("rear left propeller")
    rr = robot.getDevice("rear right propeller")

    motors = [fl, fr, rl, rr]

    for motor in motors:
        motor.setPosition(float("inf"))
        motor.setVelocity(0.0)

    # ---------------- SERVER ----------------

    threading.Thread(
        target=run_server,
        daemon=True
    ).start()

    # ---------------- VARIABLES ----------------

    ground_altitude = None
    target_altitude = None

    detection_count = 0
    lost_count = 0

    filtered_pitch = 0.0
    filtered_yaw = 0.0

    initialized = False

    # ==================================================
    # MAIN LOOP
    # ==================================================

    while robot.step(timestep) != -1:

        distance_sensor = robot.getDevice("altitude_sensor")
distance_sensor.enable(timestep)

        # ----------------------------------------------
        # A. READ COMMANDS
        # ----------------------------------------------

        with lock:

            flying = state["flying"]
            landing = state["landing"]
            tracking = state["tracking"]
            takeoff_requested = state["takeoff_requested"]

        # ----------------------------------------------
        # B. TAKEOFF
        # ----------------------------------------------

        if takeoff_requested:

            target_altitude = (
                ground_altitude + TAKEOFF_ALTITUDE
            )

            with lock:
                state["takeoff_requested"] = False

        if not flying:

            for motor in motors:
                motor.setVelocity(0.0)

            continue

        if target_altitude is None:
            target_altitude = altitude

        # ----------------------------------------------
        # C. CONTROLLED LANDING
        # ----------------------------------------------

        if landing:

            target_altitude = (
                ground_altitude + 0.1
            )

            if altitude <= ground_altitude + 0.15:

                for motor in motors:
                    motor.setVelocity(0.0)

                with lock:
                    state["flying"] = False
                    state["landing"] = False

                continue

        # ----------------------------------------------
        # D. CAMERA PROCESSING
        # ----------------------------------------------

        person = None

        raw_image = camera.getImage()

        if raw_image:

            width = camera.getWidth()
            height = camera.getHeight()

            bgra = np.frombuffer(
                raw_image,
                np.uint8
            ).reshape((height, width, 4))

            image = cv2.cvtColor(
                bgra,
                cv2.COLOR_BGRA2BGR
            )

            if tracking and not landing:

                person = detect_human_keypoints(image)

            if person is not None:

                detection_count += 1
                lost_count = 0

                # Draw all 33 body landmarks
                mp_draw.draw_landmarks(
                    image,
                    person["landmarks"],
                    mp_pose.POSE_CONNECTIONS
                )

                # Display face reference points
                for key in [
                    "nose_x",
                    "eye_y",
                    "ear_y"
                ]:
                    pass

                nose_point = (
                    int(person["nose_x"] * width),
                    int(person["nose_y"] * height)
                )

                cv2.circle(
                    image,
                    nose_point,
                    7,
                    (0, 255, 255),
                    -1
                )

                cv2.putText(
                    image,
                    "HUMAN KEYPOINTS DETECTED",
                    (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (0, 255, 0),
                    2
                )

                cv2.putText(
                    image,
                    "Shoulder width: "
                    + str(int(person["shoulder_width"])),
                    (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (255, 255, 0),
                    2
                )

            else:

                detection_count = 0
                lost_count += 1

            # Display tracking status
            if detection_count >= DETECTION_CONFIRM_FRAMES:

                status = "HUMAN TRACKING"

            else:

                status = "SEARCH / HOVER"

            cv2.putText(
                image,
                status,
                (10, height - 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2
            )

            success, jpeg = cv2.imencode(
                ".jpg",
                image,
                [int(cv2.IMWRITE_JPEG_QUALITY), 75]
            )

            if success:

                with lock:
                    state["latest_jpeg"] = jpeg.tobytes()

        # ----------------------------------------------
        # E. VISUAL CONTROL
        # ----------------------------------------------

        valid_person = (
            person is not None
            and detection_count >= DETECTION_CONFIRM_FRAMES
            and lost_count == 0
            and tracking
            and not landing
        )

        if valid_person:

            # Horizontal distance approximation
            pitch_target = distance_controller(person)

            # Face/body horizontal alignment
            yaw_target = alignment_controller(person)

            # Vertical head position correction
            head_error = vertical_visual_error(person)

            target_altitude -= (
                HEAD_ALTITUDE_SIGN
                * K_HEAD
                * head_error
                * dt
            )

            target_altitude = clamp(
                target_altitude,
                ground_altitude + MIN_ALTITUDE,
                ground_altitude + MAX_ALTITUDE
            )

        else:

            # Stop visual movement if person is lost.
            # Keep the previous altitude target.
            pitch_target = 0.0
            yaw_target = 0.0

        # ----------------------------------------------
        # F. SMOOTH CONTROL COMMANDS
        # ----------------------------------------------

        filtered_pitch = smooth(
            filtered_pitch,
            pitch_target
        )

        filtered_yaw = smooth(
            filtered_yaw,
            yaw_target
        )

        # ----------------------------------------------
        # G. IMU / GYRO
        # ----------------------------------------------

        roll, pitch, yaw = imu.getRollPitchYaw()

        roll_vel, pitch_vel, yaw_vel = gyro.getValues()

        # ----------------------------------------------
        # H. ALTITUDE CONTROLLER
        # ----------------------------------------------

        altitude_error = clamp(
            target_altitude - altitude,
            -1.0,
            1.0
        )

        vertical_input = (
            K_VERTICAL_P
            * math.pow(altitude_error, 3.0)
        )

        # ----------------------------------------------
        # I. ATTITUDE CONTROLLER
        # ----------------------------------------------

        roll_input = (
            K_ROLL_P * clamp(roll, -1.0, 1.0)
            + roll_vel
        )

        pitch_error = pitch - filtered_pitch

        pitch_input = (
            K_PITCH_P * clamp(
                pitch_error,
                -1.0,
                1.0
            )
            + pitch_vel
        )

        # ----------------------------------------------
        # J. YAW CONTROLLER
        # ----------------------------------------------

        yaw_input = clamp(
            (filtered_yaw - yaw_vel) * K_YAW_P,
            -6.0,
            6.0
        )

        # ----------------------------------------------
        # K. MOTOR MIXER
        # ----------------------------------------------

        base_thrust = (
            K_VERTICAL_THRUST + vertical_input
        )

        front_left = clamp(
            base_thrust
            - roll_input
            + pitch_input
            - yaw_input,
            0.0,
            450.0
        )

        front_right = clamp(
            base_thrust
            + roll_input
            + pitch_input
            + yaw_input,
            0.0,
            450.0
        )

        rear_left = clamp(
            base_thrust
            - roll_input
            - pitch_input
            + yaw_input,
            0.0,
            450.0
        )

        rear_right = clamp(
            base_thrust
            + roll_input
            - pitch_input
            - yaw_input,
            0.0,
            450.0
        )

        # Webots propeller directions
        fl.setVelocity(front_left)
        fr.setVelocity(-front_right)
        rl.setVelocity(-rear_left)
        rr.setVelocity(rear_right)


# ==========================================================
# 12. START PROGRAM
# ==========================================================

if __name__ == "__main__":
    main()

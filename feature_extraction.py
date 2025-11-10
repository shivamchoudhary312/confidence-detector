import mediapipe as mp
import numpy as np

mp_pose = mp.solutions.pose

def extract_features(image):
    """Extract body pose features from an image."""
    with mp_pose.Pose(static_image_mode=True, min_detection_confidence=0.5) as pose:
        results = pose.process(image)

        if not results.pose_landmarks:
            return None  # No person detected

        landmarks = results.pose_landmarks.landmark

        # Extract necessary points (example)
        nose = landmarks[mp_pose.PoseLandmark.NOSE]
        left_eye = landmarks[mp_pose.PoseLandmark.LEFT_EYE]
        right_eye = landmarks[mp_pose.PoseLandmark.RIGHT_EYE]
        left_shoulder = landmarks[mp_pose.PoseLandmark.LEFT_SHOULDER]
        right_shoulder = landmarks[mp_pose.PoseLandmark.RIGHT_SHOULDER]
        left_hip = landmarks[mp_pose.PoseLandmark.LEFT_HIP]
        right_hip = landmarks[mp_pose.PoseLandmark.RIGHT_HIP]
        left_wrist = landmarks[mp_pose.PoseLandmark.LEFT_WRIST]
        right_wrist = landmarks[mp_pose.PoseLandmark.RIGHT_WRIST]

        # Example feature calculations
        eye_shoulder_y_ratio = abs(left_eye.y - right_eye.y) / abs(left_shoulder.y - right_shoulder.y + 1e-5)
        shoulder_y_diff = abs(left_shoulder.y - right_shoulder.y)
        wrist_distance_x = abs(left_wrist.x - right_wrist.x)
        shoulder_span = abs(left_shoulder.x - right_shoulder.x)
        body_lean_x = (left_shoulder.x + right_shoulder.x)/2 - (left_hip.x + right_hip.x)/2

        # Create feature vector (17 features total)
        features = np.array([
            eye_shoulder_y_ratio,
            shoulder_y_diff,
            wrist_distance_x,
            wrist_distance_x / (shoulder_span + 1e-5),
            nose.x - ((left_eye.x + right_eye.x) / 2),
            shoulder_span,
            left_hip.y - left_shoulder.y,
            body_lean_x,
            (left_shoulder.x + right_shoulder.x)/2,
            (left_hip.x + right_hip.x)/2,
            np.arctan((left_shoulder.y - right_shoulder.y) / (left_shoulder.x - right_shoulder.x + 1e-5)),
            abs(left_eye.x - right_eye.x),
            np.arctan((left_eye.y - right_eye.y) / (left_eye.x - right_eye.x + 1e-5)),
            abs(left_eye.x - right_eye.x) / (shoulder_span + 1e-5),
            np.arctan((left_shoulder.y - right_shoulder.y) / (left_shoulder.x - right_shoulder.x + 1e-5)),
            np.sign(nose.x - ((left_eye.x + right_eye.x)/2)),  # head_direction
            wrist_distance_x / (shoulder_span + 1e-5)
        ])

        return features

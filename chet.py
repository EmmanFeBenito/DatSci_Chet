import cv2
import mediapipe as mp
import numpy as np
import time

# --- Configuration ---
# OFFSET CALIBRATION (Enter the values you saw in Step 1 here)
# If you saw Pitch: 22, enter 22 below.
PITCH_OFFSET = 0  
YAW_OFFSET = 0    

# Thresholds (How far you can move from that offset)
YAW_THRESHOLD = 25    # Increased slightly for leniency
PITCH_THRESHOLD = 20  

# Time thresholds
LOOK_AWAY_TIME_LIMIT = 2.0 
MISSING_TIME_LIMIT = 2.0

# --- Initialize MediaPipe Face Mesh ---
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(
    min_detection_confidence=0.5, 
    min_tracking_confidence=0.5,
    max_num_faces=2  # We detect up to 2 to catch a second person
)

# --- Camera Setup ---
cap = cv2.VideoCapture(0) # 0 is usually the default webcam

# --- State Variables ---
start_look_away_time = None
start_missing_time = None
warning_text = ""

def get_head_pose(landmarks, frame_w, frame_h):
    """
    Calculates the head pose (pitch, yaw, roll) using 2D landmarks 
    and a generic 3D face model.
    """
    # 2D Image Points (from MediaPipe)
    face_2d = []
    # 3D Model Points (Generic human face)
    face_3d = []
    
    # Specific landmarks for PnP (Nose, Chin, Eyes, Mouth)
    # MediaPipe Indices: Nose: 1, Chin: 152, Left Eye: 33, Right Eye: 263, Left Mouth: 61, Right Mouth: 291
    keypoints = [1, 152, 33, 263, 61, 291]
    
    for idx in keypoints:
        lm = landmarks[idx]
        x, y = int(lm.x * frame_w), int(lm.y * frame_h)
        face_2d.append([x, y])
        
        # Approximate 3D model points
        if idx == 1: face_3d.append([0, -1.12, 0])      # Nose
        if idx == 152: face_3d.append([0, -14.25, -5])  # Chin
        if idx == 33: face_3d.append([-4.5, 3.92, -5])  # Left Eye Corner
        if idx == 263: face_3d.append([4.5, 3.92, -5])  # Right Eye Corner
        if idx == 61: face_3d.append([-3, -6.55, -5])   # Left Mouth Corner
        if idx == 291: face_3d.append([3, -6.55, -5])   # Right Mouth Corner

    face_2d = np.array(face_2d, dtype=np.float64)
    face_3d = np.array(face_3d, dtype=np.float64)

    # Camera Matrix (Approximate focal length)
    focal_length = 1 * frame_w
    cam_matrix = np.array([[focal_length, 0, frame_h / 2],
                           [0, focal_length, frame_w / 2],
                           [0, 0, 1]])

    # Distortion Matrix (Assuming no lens distortion)
    dist_matrix = np.zeros((4, 1), dtype=np.float64)

    # Solve PnP
    success, rot_vec, trans_vec = cv2.solvePnP(face_3d, face_2d, cam_matrix, dist_matrix)

    # Convert Rotation Vector to Rotation Matrix
    rmat, jac = cv2.Rodrigues(rot_vec)

    # --- FIX STARTS HERE ---
    # We unpack only the first return value (angles), ignoring the rest
    # cv2.RQDecomp3x3 returns a tuple of 6 items in current OpenCV versions
    angles, mtxR, mtxQ, Qx, Qy, Qz = cv2.RQDecomp3x3(rmat)
    # --- FIX ENDS HERE ---

    # Pitch: x (Up/Down), Yaw: y (Left/Right), Roll: z (Tilt)
    x = angles[0] * 360
    y = angles[1] * 360
    
    return x, y

try:
    while cap.isOpened():
        success, image = cap.read()
        if not success:
            print("Ignoring empty camera frame.")
            continue

        # Flip image for selfie-view and convert to RGB
        image = cv2.cvtColor(cv2.flip(image, 1), cv2.COLOR_BGR2RGB)
        image.flags.writeable = False
        
        img_h, img_w, img_c = image.shape
        results = face_mesh.process(image)

        # Convert back to BGR for drawing
        image.flags.writeable = True
        image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

        current_time = time.time()
        status_message = "Status: Normal"
        color = (0, 255, 0) # Green

        # --- Detection Logic ---
        
        if not results.multi_face_landmarks:
            # CASE 1: No Face Detected
            if start_missing_time is None:
                start_missing_time = current_time
            
            elapsed = current_time - start_missing_time
            if elapsed > MISSING_TIME_LIMIT:
                status_message = "WARNING: STUDENT MISSING"
                color = (0, 0, 255) # Red
                print(f"[LOG] Alert: Student left camera view ({elapsed:.1f}s)")
        
        else:
            start_missing_time = None # Reset missing timer
            
            # CASE 2: Multiple Faces Detected
            if len(results.multi_face_landmarks) > 1:
                status_message = "WARNING: MULTIPLE PEOPLE DETECTED"
                color = (0, 0, 255)
                print("[LOG] Alert: Second person detected in frame!")
            
            else:
                # CASE 3: Looking Away (Head Pose)
                face_landmarks = results.multi_face_landmarks[0]
                pitch, yaw = get_head_pose(face_landmarks.landmark, img_w, img_h)
                
                # Calculate relative position (Current - Offset)
                rel_pitch = pitch - PITCH_OFFSET
                rel_yaw = yaw - YAW_OFFSET

                # Display raw angles for debugging
                cv2.putText(image, f"Raw Pitch: {int(pitch)}", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 1)
                cv2.putText(image, f"Raw Yaw: {int(yaw)}", (10, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 1)

                # Check thresholds against the RELATIVE values
                if abs(rel_pitch) > PITCH_THRESHOLD or abs(rel_yaw) > YAW_THRESHOLD:
                    if start_look_away_time is None:
                        start_look_away_time = current_time
                    
                    elapsed = current_time - start_look_away_time
                    if elapsed > LOOK_AWAY_TIME_LIMIT:
                        status_message = "WARNING: LOOKING AWAY"
                        color = (0, 165, 255) # Orange
                        print(f"[LOG] Alert: Looking away for {elapsed:.1f}s")
                else:
                    start_look_away_time = None # Reset timer if looking back

        # --- Display Warning on Screen ---
        # Add a background rectangle for the text
        cv2.rectangle(image, (0, 0), (img_w, 50), (30, 30, 30), -1)
        cv2.putText(image, status_message, (10, 35), cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)

        cv2.imshow('Exam Proctoring System', image)

        if cv2.waitKey(5) & 0xFF == 27: # Press 'Esc' to exit
            break

finally:
    cap.release()
    cv2.destroyAllWindows()
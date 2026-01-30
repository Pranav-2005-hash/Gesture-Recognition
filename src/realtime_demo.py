import os
import cv2
import numpy as np
import mediapipe as mp
from tensorflow.keras.models import load_model

from config import MODELS_DIR

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

# Initialize MediaPipe Hands once (reuse for efficiency)
hands = mp_hands.Hands(static_image_mode=False, max_num_hands=1, min_detection_confidence=0.5)

def extract_hand_landmarks(image):
    """Extract 63 landmark coordinates (21 points * 3 coords) from image"""
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    results = hands.process(image_rgb)
    if results.multi_hand_landmarks:
        landmarks = results.multi_hand_landmarks[0]
        coords = []
        for lm in landmarks.landmark:
            coords.extend([lm.x, lm.y, lm.z])
        return np.array(coords), results.multi_hand_landmarks
    else:
        return None, None

def main():
    model_path = os.path.join(MODELS_DIR, "landmark_model.h5")
    class_names_path = os.path.join(MODELS_DIR, "class_names.npy")

    if not os.path.exists(model_path):
        raise FileNotFoundError("Trained model not found. Train first: python3 train_model.py")
    if not os.path.exists(class_names_path):
        raise FileNotFoundError("class_names.npy not found in models/.")
    
    model = load_model(model_path)
    class_names = np.load(class_names_path, allow_pickle=True)

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("Cannot open webcam")

    last_prediction = ""
    
    # Smoothing buffer
    prediction_buffer = []
    BUFFER_SIZE = 5

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Flip for selfie-view
        frame = cv2.flip(frame, 1)

        # Extract landmarks
        landmarks, hand_landmarks_list = extract_hand_landmarks(frame)
        
        if landmarks is not None:
            # Predict using landmarks
            input_data = landmarks.reshape(1, -1)  # (1, 63)
            preds = model.predict(input_data, verbose=0)
            class_id = np.argmax(preds[0])
            conf = preds[0][class_id]
            
            # Add to buffer
            prediction_buffer.append(class_id)
            if len(prediction_buffer) > BUFFER_SIZE:
                prediction_buffer.pop(0)
                
            # Majority vote
            if prediction_buffer:
                counts = np.bincount(prediction_buffer)
                majority_class_id = np.argmax(counts)
                majority_label = class_names[majority_class_id]
                pred_label = f"{majority_label} ({conf:.2f})"
                last_prediction = pred_label
            
            # Draw hand landmarks
            for hand_lm in hand_landmarks_list:
                mp_drawing.draw_landmarks(frame, hand_lm, mp_hands.HAND_CONNECTIONS)
        else:
            last_prediction = "No hand detected"

        # Show prediction on screen
        cv2.putText(
            frame,
            f"Pred: {last_prediction}",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2,
            cv2.LINE_AA,
        )

        cv2.imshow("ISL Real-time Landmark", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

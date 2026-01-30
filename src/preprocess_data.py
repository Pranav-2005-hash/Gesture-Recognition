import os
import numpy as np
import cv2
import mediapipe as mp
from sklearn.model_selection import train_test_split
from config import RAW_DATA_DIR, PROCESSED_DIR, SEQUENCE_LENGTH

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(static_image_mode=True, max_num_hands=1, min_detection_confidence=0.5)

def extract_hand_landmarks(image):
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    results = hands.process(image_rgb)
    if results.multi_hand_landmarks:
        landmarks = results.multi_hand_landmarks[0]
        coords = []
        for lm in landmarks.landmark:
            coords.extend([lm.x, lm.y, lm.z])
        return np.array(coords)
    else:
        return np.zeros(21 * 3)  # 21 landmarks * 3 coords

def collect_class_images():
    class_to_files = {}
    for class_name in sorted(os.listdir(RAW_DATA_DIR)):
        class_path = os.path.join(RAW_DATA_DIR, class_name)
        if not os.path.isdir(class_path):
            continue
        files = []
        for fname in os.listdir(class_path):
            if fname.lower().endswith((".jpg", ".jpeg", ".png")):
                files.append(os.path.join(class_path, fname))
        files.sort()  # ensure deterministic ordering
        if files:
            class_to_files[class_name] = files
    return class_to_files

def build_dataset(class_to_files):
    class_names = sorted(class_to_files.keys())
    class_to_idx = {c: i for i, c in enumerate(class_names)}

    sequences = []
    labels = []
    
    total_files = sum(len(files) for files in class_to_files.values())
    processed = 0

    for class_name, files in class_to_files.items():
        idx = class_to_idx[class_name]
        landmarks_list = []
        print(f"Processing class '{class_name}' ({len(files)} images)...")
        for i, f in enumerate(files):
            img = cv2.imread(f)
            if img is None:
                continue
            lm = extract_hand_landmarks(img)
            landmarks_list.append(lm)
            processed += 1
            if (i + 1) % 50 == 0:
                print(f"  {class_name}: {i+1}/{len(files)} images | Total: {processed}/{total_files}")
        
        # Create sequences of SEQUENCE_LENGTH
        for i in range(0, len(landmarks_list) - SEQUENCE_LENGTH + 1, SEQUENCE_LENGTH):
            seq = landmarks_list[i:i+SEQUENCE_LENGTH]
            sequences.append(seq)
            labels.append(idx)

    X = np.array(sequences)  # (N, SEQUENCE_LENGTH, 63)
    y = np.array(labels)
    return X, y, class_names

def main():
    print("Collecting images ...")
    class_to_files = collect_class_images()
    print(f"Found classes: {list(class_to_files.keys())}")

    print("Building dataset with hand landmarks ...")
    X, y, class_names = build_dataset(class_to_files)
    print("Data shape:", X.shape, "Labels shape:", y.shape)

    # save
    np.save(os.path.join(PROCESSED_DIR, "sequences.npy"), X)
    np.save(os.path.join(PROCESSED_DIR, "labels.npy"), y)
    np.save(os.path.join(PROCESSED_DIR, "class_names.npy"), np.array(class_names))

    print("Saved data, labels and class_names in 'processed/'.")

if __name__ == "__main__":
    main()

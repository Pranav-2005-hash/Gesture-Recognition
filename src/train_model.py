import os
import numpy as np
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, Flatten
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping
from sklearn.model_selection import train_test_split

from config import PROCESSED_DIR, MODELS_DIR, BATCH_SIZE, EPOCHS

def load_data():
    X = np.load(os.path.join(PROCESSED_DIR, "sequences.npy"))  # (N, 1, 63) landmarks
    y = np.load(os.path.join(PROCESSED_DIR, "labels.npy"))     # (N,)
    class_names = np.load(os.path.join(PROCESSED_DIR, "class_names.npy"), allow_pickle=True)

    # Flatten sequences: (N, 1, 63) -> (N, 63)
    X = X.reshape(X.shape[0], -1)
    
    num_classes = len(class_names)
    y_cat = to_categorical(y, num_classes=num_classes)

    X_train, X_val, y_train, y_val = train_test_split(
        X, y_cat, test_size=0.2, random_state=42, stratify=y
    )
    return X_train, X_val, y_train, y_val, class_names, num_classes


def build_model(num_classes, input_dim):
    model = Sequential()
    model.add(Dense(256, activation='relu', input_shape=(input_dim,)))
    model.add(Dropout(0.3))
    model.add(Dense(128, activation='relu'))
    model.add(Dropout(0.3))
    model.add(Dense(64, activation='relu'))
    model.add(Dense(num_classes, activation='softmax'))

    model.compile(
        loss="categorical_crossentropy",
        optimizer="adam",
        metrics=["accuracy"],
    )
    model.summary()
    return model


def main():
    X_train, X_val, y_train, y_val, class_names, num_classes = load_data()
    print(f"Training data shape: {X_train.shape}")
    
    model = build_model(num_classes, X_train.shape[1])

    ckpt_path = os.path.join(MODELS_DIR, "landmark_model.h5")  # Landmark-based model
    checkpoint = ModelCheckpoint(
        ckpt_path, monitor="val_accuracy", save_best_only=True, verbose=1
    )
    early_stop = EarlyStopping(
        monitor="val_loss", patience=10, restore_best_weights=True, verbose=1
    )

    history = model.fit(
        X_train,
        y_train,
        validation_data=(X_val, y_val),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        callbacks=[checkpoint, early_stop],
    )

    # save final model and class names
    model.save(ckpt_path)
    np.save(os.path.join(MODELS_DIR, "class_names.npy"), class_names)
    print("Training complete. Model and class names saved.")


if __name__ == "__main__":
    main()

"""
Real-time face recognition loop for the home security system.

On startup this trains (or loads a cached) LBPH face recognizer from the
images captured by src/enroll_faces.py, then opens the webcam and, for
every frame, detects faces (Haar Cascade) and classifies each one as a
known person or "Unknown" using the trained model.

To avoid a single blurry/misdetected frame triggering a false alert, an
identity must be seen for many consecutive frames in a row before the
system "confirms" it and acts (simulated door unlock / intruder alert).

Run it from the project root as a module:
    python -m src.recognize
"""

import os

import cv2
import numpy as np

from src.mailer import send_alert

# --- Paths -------------------------------------------------------------
KNOWN_FACES_DIR = os.path.join("database", "known_faces")
MODEL_PATH = os.path.join("database", "trained_model.yml")
# Sidecar file mapping the integer labels LBPH uses internally back to
# the person's name (LBPH itself only ever works with int labels).
LABELS_PATH = os.path.join("database", "labels.yml")

# --- Tunable constants ---------------------------------------------------
# Size every face crop is resized to before training/predicting, must match
# the size used during enrollment (see src/enroll_faces.py FACE_SAVE_SIZE).
FACE_SIZE = (200, 200)

# LBPH's predict() returns a "confidence" that is really a *distance*
# between the live face and the closest match in the trained model.
# IMPORTANT: this is the opposite of most ML metrics you may have seen
# (e.g. softmax probability, accuracy) where higher = better.
# For LBPH, LOWER confidence = MORE confident match (0 would be a perfect,
# identical image). So "confidence < threshold" means "close enough to call
# it a match", not "more than X% sure".
CONFIDENCE_THRESHOLD = 70

# Number of consecutive frames the same identity must be seen for before
# we treat it as "confirmed" and act on it (unlock door / raise alert).
CONSECUTIVE_FRAMES_REQUIRED = 30


def load_face_detector():
    """Load OpenCV's pretrained Haar Cascade for frontal face detection."""
    cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    return cv2.CascadeClassifier(cascade_path)


def needs_retraining():
    """
    Decide whether the cached model is stale.

    Returns True if there is no trained model yet, or if anything under
    database/known_faces/ (a new person folder, or new/changed images)
    has been modified more recently than the model file - in which case
    we should retrain rather than use a stale model.
    """
    if not os.path.exists(MODEL_PATH) or not os.path.exists(LABELS_PATH):
        return True

    model_mtime = os.path.getmtime(MODEL_PATH)

    # Walk every folder/file under known_faces and compare modification
    # times against the model's. Any newer file/folder means retrain.
    for root, dirs, files in os.walk(KNOWN_FACES_DIR):
        if os.path.getmtime(root) > model_mtime:
            return True
        for filename in files:
            file_path = os.path.join(root, filename)
            if os.path.getmtime(file_path) > model_mtime:
                return True

    return False


def gather_training_data():
    """
    Walk database/known_faces/<name>/*.jpg and build the parallel lists
    LBPH's train() expects: face images (grayscale) and integer labels.

    Returns (images, labels, label_to_name) where label_to_name maps the
    integer label back to the person's folder/display name.
    """
    images = []
    labels = []
    label_to_name = {}

    if not os.path.isdir(KNOWN_FACES_DIR):
        return images, labels, label_to_name

    # Sort so label ids are assigned in a stable, repeatable order.
    person_names = sorted(
        name
        for name in os.listdir(KNOWN_FACES_DIR)
        if os.path.isdir(os.path.join(KNOWN_FACES_DIR, name))
    )

    for label_id, person_name in enumerate(person_names):
        label_to_name[label_id] = person_name
        person_dir = os.path.join(KNOWN_FACES_DIR, person_name)

        for filename in os.listdir(person_dir):
            if not filename.lower().endswith((".jpg", ".jpeg", ".png")):
                continue
            image_path = os.path.join(person_dir, filename)
            face_image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
            if face_image is None:
                continue
            # Ensure every training image is the same size LBPH was set up for.
            face_image = cv2.resize(face_image, FACE_SIZE)
            images.append(face_image)
            labels.append(label_id)

    return images, labels, label_to_name


def save_label_map(label_to_name):
    """Persist the int-label -> name mapping alongside the trained model."""
    with open(LABELS_PATH, "w") as f:
        for label_id, name in label_to_name.items():
            f.write(f"{label_id},{name}\n")


def load_label_map():
    """Read back the int-label -> name mapping saved by save_label_map()."""
    label_to_name = {}
    with open(LABELS_PATH, "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            label_id_str, name = line.split(",", 1)
            label_to_name[int(label_id_str)] = name
    return label_to_name


def train_recognizer():
    """
    Train a fresh LBPH (Local Binary Patterns Histograms) face recognizer
    from every image under database/known_faces/, then cache the trained
    model + label map to disk so future runs can skip retraining.
    """
    print("Training face recognizer from database/known_faces/ ...")
    images, labels, label_to_name = gather_training_data()

    if not images:
        print("Warning: no enrolled faces found under database/known_faces/. "
              "Run src/enroll_faces.py first to register people.")

    recognizer = cv2.face.LBPHFaceRecognizer_create()
    if images:
        recognizer.train(images, np.array(labels))

    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
    recognizer.write(MODEL_PATH)
    save_label_map(label_to_name)
    print(f"Training complete. {len(images)} images across {len(label_to_name)} people.")

    return recognizer, label_to_name


def load_or_train_recognizer():
    """Load the cached model if it's still fresh, otherwise retrain it."""
    recognizer = cv2.face.LBPHFaceRecognizer_create()

    if needs_retraining():
        return train_recognizer()

    recognizer.read(MODEL_PATH)
    label_to_name = load_label_map()
    print(f"Loaded cached model from {MODEL_PATH} ({len(label_to_name)} known people).")
    return recognizer, label_to_name


def identify_face(recognizer, label_to_name, gray_frame, face_box):
    """
    Crop+resize one detected face and run it through LBPH predict().

    Returns the person's name if the match is confident enough, otherwise
    the string "Unknown".
    """
    (x, y, w, h) = face_box
    face_crop = gray_frame[y : y + h, x : x + w]
    face_resized = cv2.resize(face_crop, FACE_SIZE)

    # predict() returns (label, confidence). For LBPH, confidence is a
    # distance score: lower means the live face is "closer" to that
    # person's trained samples, i.e. lower = more confident match.
    label, confidence = recognizer.predict(face_resized)

    if confidence < CONFIDENCE_THRESHOLD:
        return label_to_name.get(label, "Unknown")
    return "Unknown"


def draw_face_label(frame, face_box, name):
    """Draw a rectangle around the face plus a name banner, color-coded
    green for known people and red for "Unknown"."""
    (x, y, w, h) = face_box
    color = (0, 255, 0) if name != "Unknown" else (0, 0, 255)

    cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
    # Filled banner above the box so the label text is readable on any background.
    cv2.rectangle(frame, (x, y - 25), (x + w, y), color, cv2.FILLED)
    cv2.putText(
        frame, name, (x + 4, y - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1
    )


def main():
    recognizer, label_to_name = load_or_train_recognizer()
    face_detector = load_face_detector()

    capture = cv2.VideoCapture(0)
    if not capture.isOpened():
        print("Error: could not access the webcam. Check that it's connected and not in use by another app.")
        return

    # --- Consecutive-frame identity tracking state ---
    # We only track/confirm the "primary" face (the first one detected each
    # frame) - this mirrors a typical single-entrance home security camera.
    current_identity = None
    consecutive_count = 0
    alert_sent_for_current = False

    print("Recognition started. Press 'q' to quit.")

    try:
        while True:
            ret, frame = capture.read()
            if not ret:
                print("Error: failed to read a frame from the webcam.")
                break

            gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = face_detector.detectMultiScale(
                gray_frame, scaleFactor=1.1, minNeighbors=5, minSize=(80, 80)
            )

            if len(faces) == 0:
                # Nobody in frame right now - reset tracking so a later
                # appearance starts a fresh consecutive-frame count.
                current_identity = None
                consecutive_count = 0
                alert_sent_for_current = False
                cv2.putText(
                    frame, "No face detected", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2,
                )
            else:
                # Identify and draw every detected face for the live preview.
                names_this_frame = []
                for face_box in faces:
                    name = identify_face(recognizer, label_to_name, gray_frame, face_box)
                    draw_face_label(frame, face_box, name)
                    names_this_frame.append(name)

                # Track consecutive frames using only the primary (first) face.
                primary_name = names_this_frame[0]
                if primary_name == current_identity:
                    consecutive_count += 1
                else:
                    current_identity = primary_name
                    consecutive_count = 1
                    alert_sent_for_current = False

                # Once the same identity has held steady for enough frames,
                # treat it as confirmed and act on it (once, via debounce).
                if (
                    consecutive_count >= CONSECUTIVE_FRAMES_REQUIRED
                    and not alert_sent_for_current
                ):
                    if current_identity == "Unknown":
                        send_alert("intruder")
                    else:
                        print(f"Door unlocked for {current_identity}")
                        send_alert("door_unlocked", current_identity)
                    # Debounce: don't re-send until this identity changes
                    # (e.g. person leaves frame, or someone else appears).
                    alert_sent_for_current = True

            cv2.imshow("Home Security - Recognition (press 'q' to quit)", frame)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                print("Recognition stopped by user.")
                break
    finally:
        capture.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

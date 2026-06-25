"""
Enrollment script for the home security system.

This script registers a new "authorized" person by capturing a series of
face images from the laptop webcam and saving them under
database/known_faces/<name>/ as numbered, grayscale, 200x200 .jpg files.

These saved images are later used by src/recognize.py to recognize the
person and distinguish them from unknown visitors.

Run it from the project root as a module, e.g.:
    python -m src.enroll_faces --name "Meenakshy"
"""

import argparse
import os

import cv2

# Number of face images we want to collect per person.
TARGET_CAPTURE_COUNT = 30

# Size each saved face crop is resized to, so all training images are
# consistent in shape regardless of how close/far the person was to the camera.
FACE_SAVE_SIZE = (200, 200)

# Root folder where every enrolled person's face images are stored,
# one subfolder per person (named after them).
KNOWN_FACES_DIR = os.path.join("database", "known_faces")


def parse_args():
    """Read the --name command-line argument, e.g. --name "Meenakshy"."""
    parser = argparse.ArgumentParser(
        description="Enroll a new authorized person by capturing face images from the webcam."
    )
    parser.add_argument(
        "--name",
        required=True,
        help="Full name of the person to enroll (used as the folder name).",
    )
    return parser.parse_args()


def load_face_detector():
    """
    Load OpenCV's pretrained Haar Cascade classifier for frontal face detection.

    Haar Cascades are a classic, lightweight face-detection technique built
    into OpenCV - good enough for this project's purpose of just finding
    "is there a face here, and where" in each webcam frame.
    """
    cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    return cv2.CascadeClassifier(cascade_path)


def main():
    args = parse_args()
    person_name = args.name.strip()

    # Folder for this specific person's images, e.g. database/known_faces/Meenakshy/
    person_dir = os.path.join(KNOWN_FACES_DIR, person_name)
    os.makedirs(person_dir, exist_ok=True)

    face_detector = load_face_detector()

    # Open the default laptop webcam (device index 0).
    capture = cv2.VideoCapture(0)
    if not capture.isOpened():
        # No webcam found / accessible - fail gracefully instead of crashing.
        print("Error: could not access the webcam. Check that it's connected and not in use by another app.")
        return

    captured_count = 0
    print(f"Starting enrollment for '{person_name}'. Press 'c' to capture a face, 'q' to quit early.")

    try:
        while captured_count < TARGET_CAPTURE_COUNT:
            ret, frame = capture.read()
            if not ret:
                print("Error: failed to read a frame from the webcam.")
                break

            # Haar Cascade face detection works on grayscale images.
            gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = face_detector.detectMultiScale(
                gray_frame, scaleFactor=1.1, minNeighbors=5, minSize=(80, 80)
            )

            display_frame = frame.copy()

            if len(faces) == 0:
                # Let the user know nothing was detected in this frame,
                # but keep the preview running rather than crashing/exiting.
                cv2.putText(
                    display_frame,
                    "No face detected",
                    (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 0, 255),
                    2,
                )
            else:
                # Use the first detected face in the frame for this round.
                (x, y, w, h) = faces[0]
                cv2.rectangle(display_frame, (x, y), (x + w, y + h), (0, 255, 0), 2)

            # Show a running counter of how many images have been captured so far.
            cv2.putText(
                display_frame,
                f"Captured: {captured_count}/{TARGET_CAPTURE_COUNT}",
                (10, display_frame.shape[0] - 15),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 0),
                2,
            )

            cv2.imshow("Enroll Face - press 'c' to capture, 'q' to quit", display_frame)

            key = cv2.waitKey(1) & 0xFF

            if key == ord("q"):
                # Early exit requested by the user.
                print("Enrollment stopped early by user.")
                break

            if key == ord("c"):
                if len(faces) == 0:
                    # Nothing to save this frame - prompt the user to try again.
                    print("No face detected - move into frame and press 'c' again.")
                    continue

                # Crop just the face region out of the grayscale frame.
                (x, y, w, h) = faces[0]
                face_crop = gray_frame[y : y + h, x : x + w]

                # Resize to a fixed size so every saved image is consistent.
                face_resized = cv2.resize(face_crop, FACE_SAVE_SIZE)

                # Save as a numbered .jpg, e.g. 0.jpg, 1.jpg, ...
                image_path = os.path.join(person_dir, f"{captured_count}.jpg")
                cv2.imwrite(image_path, face_resized)

                captured_count += 1
                print(f"Captured image {captured_count}/{TARGET_CAPTURE_COUNT} -> {image_path}")
    finally:
        # Always release the webcam and close the preview window,
        # even if we exited early or hit an error.
        capture.release()
        cv2.destroyAllWindows()

    print(f"Captured {captured_count} images for {person_name}")


if __name__ == "__main__":
    main()

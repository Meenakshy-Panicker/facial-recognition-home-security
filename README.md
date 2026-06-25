# Facial Recognition for Home Security

> A college minor project demonstrating an end-to-end facial recognition pipeline for home security: enroll authorized faces, recognize them in real time from a webcam, and trigger simulated door-unlock / intruder-alert email notifications.

## Overview

In an era where home security is paramount, this project presents a practical approach to enhancing residential safety through computer vision. It implements an intelligent facial recognition system that handles data collection, face detection, model training, real-time recognition, and alerting.

The system identifies authorized individuals and promptly triggers a security response upon detecting an unauthorized person — in this case, simulating a door unlock for known faces and sending an intruder alert email for unknown ones. Challenges such as lighting variation and recognition accuracy are addressed using a Haar Cascade detector paired with an LBPH (Local Binary Patterns Histograms) recognizer, with consecutive-frame confirmation to avoid acting on a single flickery misdetection.

## Features

- **Face enrollment** — capture and save an authorized person's face images from a webcam (`enroll_faces.py`)
- **Automatic model training** — trains an LBPH recognizer from enrolled faces and retrains automatically when new people/images are added
- **Real-time recognition** — live webcam loop with on-screen bounding boxes and name labels
- **Debounced alerting** — requires ~30 consecutive consistent frames before acting, preventing false triggers from flicker
- **Email notifications** — sends a "Door Unlocked" email for known faces and an "Intruder Alert" email for unknown faces
- **Config via `.env`** — credentials are never hardcoded; loaded and validated at startup via `python-dotenv`

## Tech Stack

| Component | Technology |
|---|---|
| Face detection | OpenCV Haar Cascade (`haarcascade_frontalface_default.xml`) |
| Face recognition | OpenCV LBPH (`cv2.face.LBPHFaceRecognizer_create`) |
| Image/array handling | OpenCV, NumPy |
| Alternative recognition utilities | `face_recognition` |
| Email alerts | Python `smtplib` (Gmail SMTP_SSL) |
| Config management | `python-dotenv` |

## Setup

1. Clone the repository:
   ```bash
   git clone <repo-url>
   cd facial-recognition-home-security
   ```

2. Create and activate a virtual environment:
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

4. Copy `.env.example` to `.env` and fill in your values:
   ```bash
   cp .env.example .env
   ```
   - `SENDER_EMAIL` — the Gmail address alerts will be sent from
   - `SENDER_APP_PASSWORD` — a Gmail **App Password** (Google Account > Security > App Passwords; requires 2-Step Verification), not your real account password
   - `RECEIVER_EMAIL` — the address that should receive alert emails

## Usage

1. **Enroll at least one authorized person** before running recognition:
   ```bash
   python -m src.enroll_faces --name "Jane Doe"
   ```
   This opens your webcam, detects your face, and saves 30 cropped face images under `database/known_faces/Jane Doe/`. Press `c` to capture, `q` to stop early.

2. **Run real-time recognition:**
   ```bash
   python -m src.recognize
   ```
   This trains (or loads a cached) LBPH model, opens the webcam, and classifies each detected face as a known person or "Unknown". Press `q` to quit.
   - A known face held steadily for ~30 frames logs `Door unlocked for <name>` and sends a "Door Unlocked" email.
   - An unknown face held steadily for ~30 frames sends an "Intruder Alert" email.

> **Note:** This is a college minor project demo, not a production-hardened security system. It has no anti-spoofing protection (a printed photo or video can fool it), no encryption of stored face data, and is not intended to be relied on for real home security.

## Future Work

- **Anti-spoofing techniques** — liveness detection to prevent the system from being fooled by photos, videos, or masks
- **Smart home integration** — connecting the recognition pipeline to real smart locks, alarms, and IoT devices instead of the current simulated unlock/alert
- **Improved accuracy** — exploring CNN-based recognition for higher accuracy under varied lighting conditions
- **Remote monitoring** — a dashboard or mobile notifications for homeowners beyond email alerts

## Project Structure

```
facial-recognition-home-security/
├── README.md
├── requirements.txt
├── .env.example
├── .gitignore
├── src/
│   ├── config.py          # loads & validates env vars
│   ├── enroll_faces.py     # webcam face capture/enrollment
│   ├── recognize.py        # training + real-time recognition loop
│   ├── mailer.py            # email alert sending
│   └── utils.py
├── database/
│   └── known_faces/         # one subfolder per enrolled person (gitignored)
└── tests/
    └── test_mailer.py
```

## License

MIT — see [LICENSE](LICENSE).

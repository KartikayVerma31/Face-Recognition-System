# Face Recognition System

A local, webcam-based facial recognition demo built with **Python**, **OpenCV**, **dlib**, and **NumPy**. It lets an operator enroll a named person from several live camera captures, then identifies enrolled faces in real time. Face embeddings and names remain in a local file; the application does not save video, snapshots, or recognition events.

## Prerequisites

- Windows 10/11 and a working webcam.
- Python **3.10 or 3.11** installed from [python.org](https://www.python.org/downloads/), with **Add Python to PATH** selected. Confirm with `python --version`.
- The project uses `dlib-bin`, a prebuilt Windows distribution that exposes the standard `dlib` Python module. This avoids compiling dlib locally. If you replace it with the source `dlib` package, install the latest **C++ Build Tools** workload and CMake first.

## Setup

Run these commands in PowerShell from the project folder:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python scripts\download_models.py
```

The final command downloads the official dlib 5-point landmark and face-recognition ResNet model files into `models/`. They are intentionally excluded from Git.

## Use

Enroll a person. Omit `--name` to be prompted interactively.

```powershell
python main.py enroll --name "Ada Lovelace"
```

The webcam window shows capture quality. Keep exactly one face visible, then press **Space** to collect each valid sample. Twelve samples are required. Press **Q** or **Esc** to cancel without saving. To overwrite a person with the same name:

```powershell
python main.py enroll --name "Ada Lovelace" --replace
```

To prevent accidental duplicate labels, enrollment is blocked when the new face is very similar to an existing identity. Review the label first; use `--allow-similar-face` only when the enrollment is intentional.

Start real-time recognition:

```powershell
python main.py recognize
```

Each detected face is labelled with the nearest enrolled identity when its Euclidean embedding distance is at or below the configured threshold; otherwise it is labelled `Unknown`. Press **Q** or **Esc** to quit.

Manage local enrollments:

```powershell
python main.py list
python main.py delete "Incorrect Name"
```

The delete command asks for confirmation. Add `--yes` only for a non-interactive deletion.

## Configuration and data

Edit [`config.py`](config.py) to select a different camera, tune frame scaling, enrollment sample count, face-size/blur requirements, detection frequency, or match threshold. On Windows the defaults request a 1280 x 720, 30-FPS DirectShow preview while a background worker runs dlib recognition every three frames on a 50%-scale copy, keeping the preview clear and responsive. Start at the default threshold of `0.55` and tune it only with consented, representative test subjects.

Enrolled records are stored at `data/identities.json` as name, averaged 128-dimensional embedding, sample count, and timestamp. Treat this file as sensitive biometric data; back it up and delete it manually if enrollment consent is withdrawn.

## Testing

Install the development dependencies, then execute the unit tests:

```powershell
python -m pip install -r requirements-dev.txt
python -m pytest -q
```

For manual acceptance testing, enroll at least two people under normal lighting, verify each is recognized, verify an unenrolled person is `Unknown`, and verify simultaneous faces are independently labelled.

## Limitations and responsible use

This is a consent-based educational demo, not an access-control or identity-proofing system. It has no liveness or anti-spoofing protection, so it can be fooled by a photo or replay. Do not use it to make high-impact decisions or collect biometric data without appropriate notice, consent, retention controls, and legal review.

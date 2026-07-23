"""Interactive OpenCV enrollment and recognition modes."""
from __future__ import annotations

import time
from concurrent.futures import Future, ThreadPoolExecutor

import cv2
import numpy as np

import config
from enrollment import average_embeddings, validate_capture
from matching import MatchResult, find_best_match
from models import FaceEngine, FaceObservation, open_camera, resize_for_processing
from storage import Identity, IdentityStore


def _draw_face(frame: np.ndarray, face: FaceObservation, label: str, color: tuple[int, int, int]) -> None:
    cv2.rectangle(frame, (face.left, face.top), (face.right, face.bottom), color, 3)
    font_scale = max(0.65, min(1.0, frame.shape[0] / 720))
    thickness = 2
    (text_width, text_height), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)
    text_top = max(0, face.top - text_height - baseline - 12)
    text_bottom = text_top + text_height + baseline + 10
    cv2.rectangle(frame, (face.left, text_top), (face.left + text_width + 12, text_bottom), (0, 0, 0), cv2.FILLED)
    cv2.putText(
        frame,
        label,
        (face.left + 6, text_bottom - baseline - 5),
        cv2.FONT_HERSHEY_SIMPLEX,
        font_scale,
        color,
        thickness,
        cv2.LINE_AA,
    )


def _scale_face(face: FaceObservation, factor: float) -> FaceObservation:
    """Map a detection from a reduced processing frame to the displayed frame."""
    left = int(round(face.left * factor))
    top = int(round(face.top * factor))
    right = int(round(face.right * factor))
    bottom = int(round(face.bottom * factor))
    return FaceObservation(
        left=left,
        top=top,
        right=right,
        bottom=bottom,
        embedding=face.embedding,
        width=right - left + 1,
        height=bottom - top + 1,
        blur_variance=face.blur_variance,
    )


def _recognize_frame(
    engine: FaceEngine, frame: np.ndarray, identities: list[Identity], display_scale: float
) -> list[tuple[FaceObservation, MatchResult]]:
    """Run the expensive dlib work off the UI thread and return display coordinates."""
    return [
        (_scale_face(face, display_scale), find_best_match(face.embedding, identities))
        for face in engine.observe(frame)
    ]


def _open_window() -> None:
    # Keep pixels at their native camera size instead of stretching the preview.
    cv2.namedWindow(config.WINDOW_NAME, cv2.WINDOW_AUTOSIZE)


def enroll(name: str, replace: bool = False, allow_similar_face: bool = False) -> None:
    """Collect operator-triggered high-quality samples and persist their average."""
    engine = FaceEngine()
    store = IdentityStore()
    # Validate duplicates before making the operator collect samples.
    existing_identities = store.load()
    if any(item.name.casefold() == name.strip().casefold() for item in existing_identities) and not replace:
        raise RuntimeError(f"'{name.strip()}' is already enrolled. Run again with --replace to overwrite it.")

    camera = open_camera()
    samples: list[np.ndarray] = []
    _open_window()
    try:
        while True:
            ok, raw_frame = camera.read()
            if not ok:
                raise RuntimeError("Webcam frame capture failed. Close other camera applications and try again.")
            frame = resize_for_processing(raw_frame)
            faces = engine.observe(frame)
            display = frame.copy()

            decision = validate_capture(faces)
            status = decision.message
            if len(faces) > 1:
                color = (0, 0, 255)
                for face in faces:
                    _draw_face(display, face, "Multiple faces", color)
            elif len(faces) == 0:
                color = (0, 0, 255)
            else:
                face = faces[0]
                color = (0, 255, 0) if decision.can_capture else (0, 165, 255)
                _draw_face(display, face, status, color)

            cv2.putText(
                display,
                f"Enrolling {name.strip()}: {len(samples)}/{config.ENROLLMENT_REQUIRED_SAMPLES}",
                (12, 28),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                3,
                cv2.LINE_AA,
            )
            cv2.putText(display, "SPACE capture | Q cancel", (12, display.shape[0] - 18), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
            cv2.imshow(config.WINDOW_NAME, display)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                print("Enrollment cancelled; no data was saved.")
                return
            if key == ord(" "):
                if not decision.can_capture:
                    print(f"Capture rejected: {decision.message}.")
                else:
                    samples.append(faces[0].embedding)
                    print(f"Captured sample {len(samples)}/{config.ENROLLMENT_REQUIRED_SAMPLES}.")
                    if len(samples) >= config.ENROLLMENT_REQUIRED_SAMPLES:
                        averaged = average_embeddings(samples)
                        other_identities = [
                            identity
                            for identity in existing_identities
                            if identity.name.casefold() != name.strip().casefold()
                        ]
                        duplicate = find_best_match(
                            averaged, other_identities, threshold=config.DUPLICATE_FACE_THRESHOLD
                        )
                        if duplicate.identity is not None and not allow_similar_face:
                            print(
                                f"Enrollment blocked: this face is very similar to '{duplicate.identity.name}' "
                                f"(distance {duplicate.distance:.2f}). Use --allow-similar-face only if intentional."
                            )
                            return
                        store.enroll(name, averaged, len(samples), replace=replace)
                        print(f"Enrolled '{name.strip()}' with {len(samples)} samples in {store.path}.")
                        return
    finally:
        camera.release()
        cv2.destroyAllWindows()


def recognize() -> None:
    """Display a clear live preview while dlib recognition runs in a worker thread."""
    store = IdentityStore()
    identities = store.load()
    if not identities:
        raise RuntimeError("No enrolled identities found. Run 'python main.py enroll' first.")
    engine = FaceEngine()
    camera = open_camera()
    frame_number = 0
    results: list[tuple[FaceObservation, MatchResult]] = []
    pending: Future[list[tuple[FaceObservation, MatchResult]]] | None = None
    last_time = time.perf_counter()
    fps = 0.0
    _open_window()
    try:
        with ThreadPoolExecutor(max_workers=1, thread_name_prefix="face-recognition") as executor:
            while True:
                ok, raw_frame = camera.read()
                if not ok:
                    raise RuntimeError("Webcam frame capture failed. Close other camera applications and try again.")

                if pending is not None and pending.done():
                    try:
                        results = pending.result()
                    except Exception as error:  # Keep the camera preview usable if dlib rejects one frame.
                        print(f"Recognition frame skipped: {error}")
                    pending = None
                if pending is None and frame_number % config.DETECTION_INTERVAL == 0:
                    processing_frame = resize_for_processing(raw_frame)
                    pending = executor.submit(
                        _recognize_frame, engine, processing_frame, identities, 1 / config.FRAME_SCALE
                    )
                frame_number += 1

                # Display the full camera frame; only the worker sees the reduced version.
                display = raw_frame.copy()
                for face, match in results:
                    label = match.name if match.distance is None else f"{match.name} ({match.distance:.2f})"
                    _draw_face(display, face, label, (0, 255, 0) if match.identity else (0, 165, 255))
                now = time.perf_counter()
                instantaneous = 1 / max(now - last_time, 1e-6)
                fps = 0.9 * fps + 0.1 * instantaneous if fps else instantaneous
                last_time = now
                cv2.putText(display, f"FPS: {fps:.1f} | Q quit", (16, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 3, cv2.LINE_AA)
                cv2.imshow(config.WINDOW_NAME, display)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    return
    finally:
        camera.release()
        cv2.destroyAllWindows()

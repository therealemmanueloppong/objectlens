"""Show an object to the camera and ObjectLens tells you what it is. Wrong? Press t and teach it.

    python -m objectlens.app                  live webcam
    python -m objectlens.app --image a.jpg    one picture, saves a.detected.jpg
    python -m objectlens.app --video clip.mp4 a video file
"""

import argparse
import subprocess
import time
from pathlib import Path

import cv2

from objectlens.announcer import Announcer
from objectlens.recognizer import Recognizer

BOX_COLOR = (80, 220, 100)
TAUGHT_COLOR = (255, 170, 60)
TEXT_COLOR = (0, 0, 0)


def draw(frame, recognitions, fps, banner_lines):
    for found in recognitions:
        color = TAUGHT_COLOR if found.taught else BOX_COLOR
        cv2.rectangle(frame, (found.left, found.top), (found.right, found.bottom), color, 2)
        caption = f"{found.label} {found.confidence:.0%}" + (" (taught)" if found.taught else "")
        (text_width, text_height), _ = cv2.getTextSize(caption, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        label_top = max(found.top - text_height - 8, 0)
        cv2.rectangle(frame, (found.left, label_top), (found.left + text_width + 6, label_top + text_height + 8), color, -1)
        cv2.putText(frame, caption, (found.left + 3, label_top + text_height + 2), cv2.FONT_HERSHEY_SIMPLEX, 0.6, TEXT_COLOR, 2)
        if found.alternatives:
            cv2.putText(frame, "or " + ", ".join(found.alternatives[:3]), (found.left + 3, found.bottom - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
    cv2.putText(frame, f"{fps:.0f} FPS", (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    for row, line in enumerate(banner_lines[-3:]):
        cv2.putText(frame, line, (10, frame.shape[0] - 14 - 28 * row), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    return frame


def announce(message, speak):
    print(message, flush=True)
    if speak:
        subprocess.Popen(["say", message], stderr=subprocess.DEVNULL)


def teach(recognizer, frame):
    """Correct a mistake: name the object nearest the middle of the picture and it is remembered for good."""
    print("\nTeach mode. Keep the object in the middle of the camera.", flush=True)
    name = input("What is this object called? (just press Enter to cancel) ").strip()
    if not name:
        print("cancelled")
        return
    saved = recognizer.teach_nearest_to_centre(frame, name)
    print(f"Learned '{name}' from {saved} looks. Taught so far: {', '.join(recognizer.memory.known_names())}" if saved else "No object found in the middle of the picture, try again.")


def forget(recognizer):
    taught = recognizer.memory.known_names()
    if not taught:
        print("Nothing taught yet.")
        return
    print("\nTaught objects:", ", ".join(taught), flush=True)
    name = input("Which one should I forget? (Enter to cancel) ").strip()
    if name:
        print(f"forgot {recognizer.memory.forget(name)} looks of '{name}'")


def run_picture(recognizer, image_path):
    frame = cv2.imread(image_path)
    if frame is None:
        raise SystemExit(f"Could not read {image_path}")
    detections = recognizer.recognize(frame, name_limit=None)
    for found in detections:
        others = f"  or {', '.join(found.alternatives)}" if found.alternatives else ""
        print(f"{found.label:18s} {found.confidence:.0%}  box=({found.left},{found.top})-({found.right},{found.bottom}){others}")
    output = str(Path(image_path).with_suffix(".detected.jpg"))
    cv2.imwrite(output, draw(frame, detections, 0, []))
    print("saved", output)


def run_stream(recognizer, source, speak, show, max_frames):
    capture = cv2.VideoCapture(source)
    if not capture.isOpened():
        raise SystemExit("Could not open the camera or video. On macOS allow camera access for your terminal in System Settings, Privacy & Security, Camera.")
    announcer = Announcer()
    banner_lines = []
    frame_count = 0
    last_time = time.time()
    fps = 0.0
    while True:
        got_frame, frame = capture.read()
        if not got_frame:
            break
        detections = recognizer.recognize(frame)
        newly_seen, just_left = announcer.update([found.label for found in detections])
        for label in newly_seen:
            message = f"I see a {label}"
            announce(message, speak)
            banner_lines.append(message)
        for label in just_left:
            print(f"{label} is gone", flush=True)
        now = time.time()
        fps = 0.9 * fps + 0.1 / max(now - last_time, 1e-6) if frame_count else 1 / max(now - last_time, 1e-6)
        last_time = now
        frame_count += 1
        if show:
            clean_frame = frame.copy()
            cv2.imshow("ObjectLens (q quit, t teach, x forget, s save)", draw(frame, detections, fps, banner_lines))
            key = cv2.waitKey(1) & 0xFF
            if key == ord("t"):
                teach(recognizer, clean_frame)
            if key == ord("x"):
                forget(recognizer)
            if key == ord("q"):
                break
            if key == ord("s"):
                name = f"snapshot_{int(now)}.jpg"
                cv2.imwrite(name, frame)
                print("saved", name)
        if max_frames and frame_count >= max_frames:
            break
    capture.release()
    cv2.destroyAllWindows()
    print(f"{frame_count} frames, last smoothed rate {fps:.1f} FPS")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--image", help="detect objects in one picture")
    parser.add_argument("--video", help="detect objects in a video file")
    parser.add_argument("--camera", type=int, default=0, help="camera number (default 0)")
    parser.add_argument("--help-taught", action="store_true", help="list the objects you have taught it")
    parser.add_argument("--speak", action="store_true", help="say each new object out loud (macOS)")
    parser.add_argument("--headless", action="store_true", help="no window, print only")
    parser.add_argument("--frames", type=int, default=0, help="stop after this many frames")
    arguments = parser.parse_args()

    recognizer = Recognizer()
    if arguments.help_taught:
        print("Taught objects:", ", ".join(recognizer.memory.known_names()) or "none yet")
    elif arguments.image:
        run_picture(recognizer, arguments.image)
    else:
        source = arguments.video if arguments.video else arguments.camera
        run_stream(recognizer, source, arguments.speak, not arguments.headless, arguments.frames)


if __name__ == "__main__":
    main()

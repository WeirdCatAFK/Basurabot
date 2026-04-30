import glob
import os
import cv2
from ultralytics import YOLO

def find_best_model():
    """Return the most recently trained model, falling back to the base weights."""
    patterns = [
        os.path.join("runs", "detect", "basurabot_yolo11*", "weights", "best.pt"),
        os.path.join(os.path.expanduser("~"), "runs", "detect", "basurabot_yolo11*", "weights", "best.pt"),
    ]
    candidates = [f for p in patterns for f in glob.glob(p)]
    if candidates:
        return max(candidates, key=os.path.getmtime)
    return "yolo11n.pt"

def main():
    model_path = find_best_model()
    print(f"Loading model: {model_path}")
    model = YOLO(model_path)

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("Could not open webcam (device 0)")

    print("Press Q to quit.")
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        results = model(frame, verbose=False)
        annotated = results[0].plot()

        cv2.imshow("Basurabot - Trash Detector", annotated)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()

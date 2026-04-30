from ultralytics import YOLO
import os
import torch

def train_model():
    # Load a model
    model = YOLO("yolo11n.pt")  # load a pretrained model

    # Use the prepared data.yaml
    data_path = os.path.join(os.getcwd(), "dataset", "data.yaml")

    device = 0 if torch.cuda.is_available() else "cpu"
    print(f"Training on: {'GPU' if device == 0 else 'CPU'}")

    # Train the model
    results = model.train(
        data=data_path,
        epochs=50,
        imgsz=640,
        batch=16,
        name="basurabot_yolo11",
        device=device,
    )

if __name__ == "__main__":
    train_model()

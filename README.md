# Basurabot

YOLOv11-based trash detector that classifies waste into 6 broad categories: **Plastic, Glass, Metal, Paper/Cardboard, Organic, Other**.

The model is trained on a merged dataset of ~9,300 images sourced from the [TACO Trash Dataset](http://tacodataset.org/) (Kaggle) and two supplementary Roboflow Universe datasets. All source labels are remapped to the 6 broad classes to give the model enough examples per class.

## Requirements

- NVIDIA GPU with CUDA support (tested on RTX 2050)
- [Miniconda](https://docs.conda.io/projects/miniconda/) or Anaconda
- A free [Kaggle](https://www.kaggle.com/) account (for the API key)
- A free [Roboflow](https://app.roboflow.com/) account (for the API key)

## Setup

```bash
# Create the conda environment
conda create -n basurabot python=3.12 -y
conda activate basurabot

# Install PyTorch with CUDA 12.4
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124

# Install project dependencies
pip install ultralytics kagglehub scikit-learn opencv-python roboflow pyyaml
```

Place your Kaggle credentials in `kaggle.json` at the project root:

```json
{"username": "your_username", "key": "your_api_key"}
```

Set your Roboflow API key as an environment variable:

```bash
# Windows (PowerShell)
$env:ROBOFLOW = "your_roboflow_api_key"

# Linux / macOS
export ROBOFLOW=your_roboflow_api_key
```

## Workflow

Run the four scripts in order:

```bash
# 1. Download TACO from Kaggle (~2 GB)
python download_dataset.py

# 2. Download supplementary Roboflow datasets (~300 MB)
python download_roboflow.py

# 3. Merge everything, remap to 6 broad classes, write train/val split
python prepare_data.py

# 4. Train YOLOv11 on the merged dataset (GPU auto-detected)
python train_yolo.py
```

Training output is saved to `runs/detect/basurabot_yolo11*/`.

## Live camera demo

Once the model is trained:

```bash
python camera_test.py
```

Opens your webcam and runs real-time detection. Press **Q** to quit. The script automatically picks up the latest trained model from `runs/detect/`.

## Web demo

FastAPI backend that streams the raw and annotated webcam feeds side by side, plus live FPS and per-class detection counts.

```bash
conda activate basurabot && set BASURABOT_DEVICE=cuda && python app.py
```

Then open [http://localhost:8000](http://localhost:8000). Drop `BASURABOT_DEVICE=cpu` to use CUDA once the GPU is free.

## Project layout

| File                     | Role                                              |
| ------------------------ | ------------------------------------------------- |
| `download_dataset.py`  | Downloads TACO from Kaggle                        |
| `download_roboflow.py` | Downloads two Roboflow trash datasets             |
| `prepare_data.py`      | Merges all datasets and remaps to 6 broad classes |
| `train_yolo.py`        | Trains YOLOv11 (auto-detects GPU)                 |
| `camera_test.py`       | Live webcam inference                             |
| `yolo11n.pt`           | Pretrained YOLOv11 nano weights (starting point)  |

## Tweaking the model

- **More epochs / bigger model:** edit `train_yolo.py` — change `epochs=` or swap `yolo11n.pt` for `yolo11s.pt` / `yolo11m.pt`.
- **Different broad classes:** edit `BROAD_CLASSES` and `TACO_REMAP` at the top of `prepare_data.py`, then re-run `prepare_data.py` and `train_yolo.py`.
- **Add more datasets:** drop additional YOLO-format datasets into `roboflow_datasets/` — `prepare_data.py` will pick them up automatically and remap their classes via keyword matching.

"""
Downloads two supplementary trash datasets from Roboflow Universe.
Requires a free Roboflow API key: https://app.roboflow.com/ -> Settings -> API Keys
"""
import os
import sys

try:
    from roboflow import Roboflow
except ImportError:
    print("Installing roboflow package...")
    os.system("conda run -n basurabot pip install roboflow")
    from roboflow import Roboflow

API_KEY = os.environ.get("ROBOFLOW_API_KEY") or os.environ.get("ROBOFLOW", "")

if not API_KEY:
    API_KEY = input("Enter your Roboflow API key: ").strip()

if not API_KEY:
    print("Error: No API key provided.")
    sys.exit(1)

rf = Roboflow(api_key=API_KEY)

DATASETS = [
    # ~2,176 images, 10 well-labeled classes
    ("fyp-bfx3h", "yolov8-trash-detections", 4),
    # ~2,500 images, general trash categories
    ("trash-annotations", "trash-detection-kcsnu", 5),
]

os.makedirs("roboflow_datasets", exist_ok=True)

for workspace, project_name, version in DATASETS:
    print(f"\nDownloading {workspace}/{project_name} v{version}...")
    project = rf.workspace(workspace).project(project_name)
    dataset = project.version(version).download("yolov8", location=f"roboflow_datasets/{project_name}")
    print(f"Saved to: roboflow_datasets/{project_name}")

print("\nAll Roboflow datasets downloaded.")

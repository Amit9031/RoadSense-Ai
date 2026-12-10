import os
import json
from pathlib import Path
from ultralytics import YOLO

BASE_DIR = Path(__file__).resolve().parent
DATASET_DIR = BASE_DIR / "dataset"
MODEL_PATH = BASE_DIR / "models" / "best.pt"
OUTPUT_DIR = BASE_DIR / "static" / "predictions"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Update data.yaml with absolute paths
data_yaml_path = DATASET_DIR / "data.yaml"
data_yaml_content = f"""path: {DATASET_DIR.as_posix()}
train: train/images
val: valid/images

nc: 1
names: ['pothole']
"""
with open(data_yaml_path, "w") as f:
    f.write(data_yaml_content)

print("="*60)
print("   ROADSENSE AI — MODEL EVALUATION & PREDICTION REPORT")
print("="*60)
print(f"[*] Dataset: Hugging Face / Roboflow Benchmark (100 train, 100 val)")
print(f"[*] Weights: {MODEL_PATH}")

model = YOLO(str(MODEL_PATH))

# 1. Evaluate on genuine validation set
runs_dir = BASE_DIR / "runs"
print("\n[+] Running model validation on genuine road images...")
metrics = model.val(
    data=str(data_yaml_path),
    imgsz=640,
    batch=8,
    split='val',
    project=str(runs_dir),
    name='eval',
    exist_ok=True,
    verbose=False
)

precision = float(metrics.box.p[0])
recall = float(metrics.box.r[0])
map50 = float(metrics.box.map50)
map95 = float(metrics.box.map)

print("\n" + "-"*45)
print("       OFFICIAL MODEL ACCURACY METRICS")
print("-"*45)
print(f" • Precision (P)    : {precision*100:.2f}%")
print(f" • Recall (R)       : {recall*100:.2f}%")
print(f" • mAP @ 0.50       : {map50*100:.2f}%")
print(f" • mAP @ 0.50:0.95  : {map95*100:.2f}%")
print(f" • Model Backbone   : YOLOv8s (11.1M Parameters)")
print("-"*45)

# 2. Run predictions on 3 genuine validation images
valid_images = list((DATASET_DIR / "valid" / "images").glob("*.jpg"))[:3]
predictions_summary = []

print("\n[+] Running inference on real test road hazards:")
for i, img_path in enumerate(valid_images, 1):
    save_dest = OUTPUT_DIR / f"prediction_sample_{i}.jpg"
    results = model.predict(source=str(img_path), conf=0.20, save=True, project=str(OUTPUT_DIR), name=f"sample_{i}", exist_ok=True)
    
    r = results[0]
    boxes = r.boxes
    det_list = []
    for b in boxes:
        conf = float(b.conf[0].item())
        box_coords = [round(float(x), 1) for x in b.xyxy[0].tolist()]
        det_list.append({"conf": round(conf, 3), "box": box_coords})
    
    print(f"\n Image {i}: {img_path.name}")
    print(f"  -> Detections found: {len(boxes)}")
    for j, d in enumerate(det_list, 1):
        print(f"     Hazard #{j}: Class=pothole | Confidence={d['conf']*100:.1f}% | Coordinates={d['box']}")
    
    predictions_summary.append({
        "image": img_path.name,
        "count": len(boxes),
        "detections": det_list
    })

# Save results JSON
results_json_path = BASE_DIR / "static" / "predictions" / "metrics_summary.json"
with open(results_json_path, "w") as f:
    json.dump({
        "precision": precision,
        "recall": recall,
        "map50": map50,
        "map95": map95,
        "test_predictions": predictions_summary
    }, f, indent=2)

print(f"\n[+] Visual predictions and summary saved to {OUTPUT_DIR}")
print("="*60)

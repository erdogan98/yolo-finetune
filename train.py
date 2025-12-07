# train_kite_rider.py
import torch
print(f"CUDA available: {torch.cuda.is_available()}")
print(f"Device count: {torch.cuda.device_count()}")

from ultralytics import YOLO

# Load pre-trained model
#yolov8s.pt for better accuracy
#yolov8n.pt for faster inference
#yolo12n.pt for best accuracy
# you get the idea i think 12n/12s will be good enough after fine-tuning

model = YOLO('yolov8n.pt')

# Train the model
results = model.train(
    data='kite_rider.yaml', #config file
    epochs=100,
    imgsz=640,
    batch=16,
    name='kite_rider_model',
    patience=20,  # Early stopping patience
    device='mps',     # Changed from device=1 to device='cpu' if you're on CUDA 'cuda'
    workers=8,    # Data loading workers
    project='kite_detection',
    exist_ok=True,
    close_mosaic=10,  # Disable mosaic augmentation in last 10 epochs
    augment=True,
    hsv_h=0.015,  # HSV-Hue augmentation
    hsv_s=0.7,    # HSV-Saturation augmentation
    hsv_v=0.4,    # HSV-Value augmentation
    degrees=10.0, # Rotation augmentation
    translate=0.1, # Translation augmentation
    scale=0.5,    # Scale augmentation
    shear=2.0,    # Shear augmentation
    perspective=0.001, # Perspective augmentation
    flipud=0.0,   # Vertical flip
    fliplr=0.5,   # Horizontal flip
    mosaic=1.0,   # Mosaic augmentation
    mixup=0.1,    # Mixup augmentation
)
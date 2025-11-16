from ultralytics import YOLO

model=YOLO('yolov8n.pt')

results=model.train(
    data='armeta_config.yaml',
    epochs=50,
    imgsz=640,
    batch=8,
    name='armeta_yolov8n_run1'
)

print("Training completed. Results in runs/detect/armeta_yolov8n_run1")
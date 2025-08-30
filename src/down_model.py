from ultralytics import YOLO

# 加载 YOLOv8s 模型（会自动下载 yolov8s.pt 如果本地不存在）
model = YOLO("yolov8s.pt")

print("Model downloaded and loaded successfully!")
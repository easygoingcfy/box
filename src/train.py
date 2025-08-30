from ultralytics import YOLO

from config import PRETRAINED_MODEL, DATASET_CONFIG

def train():
    model = YOLO(PRETRAINED_MODEL)
    results = model.train(
        data=DATASET_CONFIG,
        epochs=50,
        imgsz=640,
        batch=16
    )
    print('训练完成，权重保存在:', results.save_dir)

if __name__ == '__main__':
    train()

from ultralytics import YOLO
import cv2
from config import PRETRAINED_MODEL

def infer(image_path):
    model = YOLO(PRETRAINED_MODEL)
    results = model(image_path)
    results.show()  # 显示识别结果
    print(results)

if __name__ == '__main__':
    infer('D:/repos/box_1/data/images/test/your_test_image.jpg')

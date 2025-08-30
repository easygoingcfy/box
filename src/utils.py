import os

def check_dataset():
    assert os.path.exists('../data/dataset.yaml'), '数据集配置文件不存在'
    assert os.path.exists('../models/yolov8.pt'), '预训练模型不存在'

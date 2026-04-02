# -*- coding:utf-8 -*-
from ultralytics import YOLO
import os

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"


def main():
    mode = "train"
    cbamyaml_path = r"yolov8n-cbam.yaml"
    yolov8yaml_path = r"ultralytics/cfg/models/v8/yolov8n.yaml"
    yaml_path = cbamyaml_path
    data_path = r"mydata.yaml"
    epoch = 100
    batch = 16
    workers = 0
    device = "0"

    # val
    model_path = r'best.pt'
    if mode == "train":
        model = YOLO(yaml_path).load('yolov8n.pt')
        model.train(data=data_path, epochs=epoch, batch=batch, workers=workers, device=device)  # 训练模型
    else:
        batch = batch * 2
        model = YOLO(model_path)
        model.val(data=data_path, batch=batch, workers=workers)


if __name__ == '__main__':
    main()

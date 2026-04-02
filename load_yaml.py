# -*- coding:utf-8 -*-
from ultralytics import YOLO,RTDETR
import os

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"


def main():
    yaml_path = r'yolov8n-cbam.yaml'
    model = YOLO(yaml_path)


if __name__ == '__main__':
    main()

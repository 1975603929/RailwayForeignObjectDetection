from ultralytics import YOLO

# 加载自己训练好的模型
model = YOLO(r'D:\yolov8\runs\detect\train\weights\best.pt')

# 打开本地摄像头进行检测
results = model.predict(source=0, show=True, conf=0.5)
# source=0 表示使用默认摄像头，show=True 会实时显示检测画面，conf=0.5 是置信度阈值
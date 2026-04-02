import sys
from PySide6.QtWidgets import QApplication, QWidget, QVBoxLayout, QHBoxLayout, QLabel, QPushButton, QFileDialog, \
    QTextEdit, QSlider
from PySide6.QtGui import QPixmap
from ultralytics import YOLO
import cv2
from PySide6.QtCore import Qt


class ObjectDetectionGUI(QWidget):
    def __init__(self):
        super().__init__()
        self.init_ui()
        self.model = None
        self.confidence_threshold = 0.5

    def init_ui(self):
        # 原文件展示区
        self.original_label = QLabel("原文件展示区")
        self.original_image = QLabel()
        self.original_image.setFixedSize(400, 300)

        # 检测区
        self.detection_label = QLabel("检测区")
        self.detection_image = QLabel()
        self.detection_image.setFixedSize(400, 300)

        # 日志文本框
        self.log_text = QTextEdit()
        self.log_text.setReadOnly(True)

        # 按钮区
        self.load_model_button = QPushButton("加载模型")
        self.load_model_button.clicked.connect(self.load_model)

        self.upload_file_button = QPushButton("文件上传")
        self.upload_file_button.clicked.connect(self.upload_file)

        self.start_detection_button = QPushButton("开始检测")
        self.start_detection_button.clicked.connect(self.start_detection)

        self.confidence_slider = QSlider()
        self.confidence_slider.setOrientation(Qt.Horizontal)
        self.confidence_slider.setRange(0, 100)
        self.confidence_slider.setValue(50)
        self.confidence_slider.valueChanged.connect(self.update_confidence_threshold)

        # 布局设置
        image_layout = QHBoxLayout()
        original_layout = QVBoxLayout()
        original_layout.addWidget(self.original_label)
        original_layout.addWidget(self.original_image)
        image_layout.addLayout(original_layout)

        detection_layout = QVBoxLayout()
        detection_layout.addWidget(self.detection_label)
        detection_layout.addWidget(self.detection_image)
        image_layout.addLayout(detection_layout)

        button_layout = QHBoxLayout()
        button_layout.addWidget(self.load_model_button)
        button_layout.addWidget(self.upload_file_button)
        button_layout.addWidget(self.start_detection_button)
        button_layout.addWidget(self.confidence_slider)

        main_layout = QVBoxLayout()
        main_layout.addLayout(image_layout)
        main_layout.addLayout(button_layout)
        main_layout.addWidget(self.log_text)

        self.setLayout(main_layout)
        self.setWindowTitle("目标检测")

    def load_model(self):
        file_path, _ = QFileDialog.getOpenFileName(self, "选择模型文件", "", "PyTorch模型文件 (*.pt)")
        if file_path:
            try:
                self.model = YOLO(file_path)
                self.log_text.append(f"模型 {file_path} 加载成功")
            except Exception as e:
                self.log_text.append(f"模型加载失败: {e}")

    def upload_file(self):
        file_path, _ = QFileDialog.getOpenFileName(self, "选择文件", "", "图像文件 (*.jpg *.png);;视频文件 (*.mp4)")
        if file_path:
            self.file_path = file_path
            if file_path.endswith(('.jpg', '.png')):
                self.display_image(self.file_path, self.original_image)
            else:
                self.log_text.append("暂不支持视频文件展示，仅可检测")

    def start_detection(self):
        if hasattr(self, 'file_path') and self.model:
            try:
                results = self.model(self.file_path, conf=self.confidence_threshold)[0]
                if self.file_path.endswith(('.jpg', '.png')):
                    img = cv2.imread(self.file_path)
                else:
                    cap = cv2.VideoCapture(self.file_path)
                    ret, img = cap.read()
                    cap.release()
                    if not ret:
                        self.log_text.append("无法读取视频帧")
                        return
                for result in results.boxes.data.tolist():
                    x1, y1, x2, y2, score, class_id = result
                    if score >= self.confidence_threshold:
                        cv2.rectangle(img, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)
                        label = f"{results.names[int(class_id)]} {score:.2f}"
                        cv2.putText(img, label, (int(x1), int(y1 - 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
                self.display_image_from_cv(img, self.detection_image)
                self.log_text.append("检测完成")
            except Exception as e:
                self.log_text.append(f"检测过程中出现错误: {e}")

    def display_image(self, file_path, label):
        pixmap = QPixmap(file_path)
        if not pixmap.isNull():
            label.setPixmap(pixmap)
            label.setScaledContents(True)
        else:
            self.log_text.append(f"无法加载图像: {file_path}")

    def display_image_from_cv(self, cv_image, label):
        try:
            height, width, channel = cv_image.shape
            bytes_per_line = 3 * width
            from PySide6.QtGui import QImage
            q_image = QPixmap.fromImage(
                QImage(cv_image.data, width, height, bytes_per_line, QImage.Format_RGB888).rgbSwapped())
            label.setPixmap(q_image)
            label.setScaledContents(True)
        except Exception as e:
            self.log_text.append(f"显示图像时出现错误: {e}")

    def update_confidence_threshold(self):
        self.confidence_threshold = self.confidence_slider.value() / 100.0
        self.log_text.append(f"置信度阈值更新为: {self.confidence_threshold}")


if __name__ == "__main__":
    app = QApplication(sys.argv)
    gui = ObjectDetectionGUI()
    gui.show()
    sys.exit(app.exec())

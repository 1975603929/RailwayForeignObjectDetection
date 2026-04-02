import sys
import PySide6
print(PySide6.__file__)
print(sys.path)
from PySide6.QtMultimedia import QMediaPlayer, QMediaContent
import os
from PySide6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QLabel, QLineEdit, QPushButton, QTextEdit, QFileDialog
)
from PySide6.QtGui import QPixmap
from PySide6.QtMultimedia import QMediaPlayer, QMediaContent
from PySide6.QtMultimediaWidgets import QVideoWidget  # 从这里导入QVideoWidget
from PySide6.QtCore import QThread, Signal, QObject
from ultralytics import YOLO


class DetectionWorker(QObject):
    finished = Signal()
    result_ready = Signal(object)

    def __init__(self, model, file_path, threshold):
        super().__init__()
        self.model = model
        self.file_path = file_path
        self.threshold = threshold

    def run(self):
        if self.model and self.file_path:
            results = self.model(self.file_path, conf=self.threshold)
            self.result_ready.emit(results)
        self.finished.emit()


class YOLOVisualizer(QMainWindow):
    def __init__(self):
        super().__init__()

        self.setWindowTitle('YOLO Visualizer')
        self.setGeometry(100, 100, 800, 600)

        self.model = None
        self.uploaded_file = None
        self.media_player = QMediaPlayer()

        self.initUI()

    def initUI(self):
        main_widget = QWidget()
        main_layout = QVBoxLayout()
        self.setCentralWidget(main_widget)
        main_widget.setLayout(main_layout)

        upper_layout = QHBoxLayout()
        main_layout.addLayout(upper_layout)

        self.original_display = QLabel('Original Video/Image')
        self.original_display.setFixedSize(300, 300)
        upper_layout.addWidget(self.original_display)

        self.detection_display = QLabel('Detection Results')
        self.detection_display.setFixedSize(300, 300)
        upper_layout.addWidget(self.detection_display)

        self.log_text = QTextEdit()
        main_layout.addWidget(self.log_text)

        load_model_button = QPushButton('加载模型')
        load_model_button.clicked.connect(self.load_model)
        main_layout.addWidget(load_model_button)

        self.confidence_threshold = QLineEdit()
        self.confidence_threshold.setPlaceholderText('输入置信度阈值')
        main_layout.addWidget(self.confidence_threshold)

        upload_button = QPushButton('文件上传')
        upload_button.clicked.connect(self.upload_file)
        main_layout.addWidget(upload_button)

        start_detection_button = QPushButton('开始检测')
        start_detection_button.clicked.connect(self.start_detection)
        main_layout.addWidget(start_detection_button)

        stop_button = QPushButton('停止')
        stop_button.clicked.connect(self.stop_detection)
        main_layout.addWidget(stop_button)

        self.media_player.positionChanged.connect(self.update_video_frame)

    def load_model(self):
        file_path, _ = QFileDialog.getOpenFileName(self, '选择模型文件', '', 'PT Files (*.pt)')
        if file_path:
            try:
                self.model = YOLO(file_path)
                self.log_text.append(f'成功加载模型: {file_path}')
            except Exception as e:
                self.log_text.append(f'加载模型失败: {str(e)}')

    def upload_file(self):
        file_path, _ = QFileDialog.getOpenFileName(self, '选择目标文件', '', 'All Files (*)')
        if file_path:
            self.uploaded_file = file_path
            self.log_text.append(f'成功上传文件: {file_path}')
            if file_path.lower().endswith(('.jpg', '.jpeg', '.png')):
                pixmap = QPixmap(file_path)
                self.original_display.setPixmap(pixmap.scaled(self.original_display.size(), aspectRatioMode=Qt.KeepAspectRatio))
            elif file_path.lower().endswith(('.mp4', '.avi')):
                video_widget = QVideoWidget()
                self.original_display.setLayout(QVBoxLayout())
                self.original_display.layout().addWidget(video_widget)
                self.media_player.setVideoOutput(video_widget)
                self.media_player.setMedia(QMediaContent(QUrl.fromLocalFile(file_path)))
                self.media_player.play()

    def start_detection(self):
        threshold_text = self.confidence_threshold.text()
        if threshold_text:
            try:
                threshold = float(threshold_text)
                if self.model and self.uploaded_file:
                    self.thread = QThread()
                    self.worker = DetectionWorker(self.model, self.uploaded_file, threshold)
                    self.worker.moveToThread(self.thread)
                    self.thread.started.connect(self.worker.run)
                    self.worker.finished.connect(self.thread.quit)
                    self.worker.finished.connect(self.worker.deleteLater)
                    self.thread.finished.connect(self.thread.deleteLater)
                    self.worker.result_ready.connect(self.update_detection_result)
                    self.thread.start()
                else:
                    self.log_text.append('请先加载模型和上传文件')
            except ValueError:
                self.log_text.append('请输入有效的置信度阈值')
        else:
            self.log_text.append('请输入置信度阈值')

    def update_video_frame(self, position):
        if self.model and self.uploaded_file:
            threshold_text = self.confidence_threshold.text()
            if threshold_text:
                try:
                    threshold = float(threshold_text)
                    frame = self.media_player.currentVideoFrame()
                    if not frame.isNull():
                        # 将QVideoFrame转换为QPixmap，这里只是简单示例，实际转换可能更复杂
                        pixmap = QPixmap.fromImage(frame.toImage())
                        temp_file = 'temp.jpg'
                        pixmap.save(temp_file)
                        results = self.model(temp_file, conf=threshold)
                        # 这里添加更新检测结果显示的代码，例如显示检测后的图片
                        self.log_text.append(f'视频帧检测完成，置信度阈值: {threshold}')
                except ValueError:
                    self.log_text.append('请输入有效的置信度阈值')

    def update_detection_result(self, results):
        # 这里根据检测结果更新检测显示区，例如显示检测后的图片
        if results:
            # 假设results有方法获取检测后的图片路径，这里只是示例
            detected_image_path ='result.jpg'
            pixmap = QPixmap(detected_image_path)
            self.detection_display.setPixmap(pixmap.scaled(self.detection_display.size(), aspectRatioMode=Qt.KeepAspectRatio))
            self.log_text.append('检测结果更新')

    def stop_detection(self):
        self.log_text.append('检测已停止')
        self.media_player.pause()
        if hasattr(self, 'thread') and self.thread.isRunning():
            self.thread.terminate()


if __name__ == '__main__':
    app = QApplication(sys.argv)
    window = YOLOVisualizer()
    window.show()
    sys.exit(app.exec())
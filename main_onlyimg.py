import sys
import cv2
import os
from datetime import datetime
from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QLabel, QPushButton, QVBoxLayout, QHBoxLayout,
    QWidget, QFileDialog, QTextEdit, QScrollArea, QMessageBox, QGroupBox, QGridLayout
)
from PyQt5.QtCore import Qt, QThread, pyqtSignal
from PyQt5.QtGui import QImage, QPixmap
from ultralytics import YOLO


class DetectionWorker(QThread):
    """检测工作线程"""
    detection_finished = pyqtSignal(object, str)  # 检测结果和图片路径

    def __init__(self, model, image_path):
        super().__init__()
        self.model = model
        self.image_path = image_path

    def run(self):
        try:
            # 读取图片
            image = cv2.imread(self.image_path)
            if image is None:
                return

            # 进行检测
            results = self.model.predict(self.image_path)
            self.detection_finished.emit(results[0], self.image_path)
        except Exception as e:
            print(f"检测错误: {e}")


class WaterQualityImageDetection(QMainWindow):
    def __init__(self):
        super().__init__()
        self.model = None
        self.current_image_path = None
        self.detection_results = None
        self.original_image = None  # 保存原始图片
        self.init_ui()
        self.load_model()

    def init_ui(self):
        """初始化用户界面"""
        self.setWindowTitle("基于深度学习的铁路异物检测系统 - 图片检测版")
        self.setGeometry(100, 100, 1200, 800)

        # 创建主窗口部件
        main_widget = QWidget()
        self.setCentralWidget(main_widget)

        # 创建主布局
        main_layout = QHBoxLayout(main_widget)

        # 左侧布局 - 图片显示区域
        left_layout = QVBoxLayout()

        # 图片显示区域
        self.image_group = QGroupBox("图片显示区域")
        image_layout = QVBoxLayout()

        # 创建图片显示标签
        self.image_label = QLabel()
        self.image_label.setAlignment(Qt.AlignCenter)
        self.image_label.setMinimumSize(600, 400)
        self.image_label.setStyleSheet("border: 2px dashed #aaa; background-color: #f0f0f0;")
        self.image_label.setText("点击'加载图片'选择要检测的图片")
        self.image_label.setScaledContents(True)  # 重要：允许内容缩放

        # 创建滚动区域
        self.scroll_area = QScrollArea()
        self.scroll_area.setWidget(self.image_label)
        self.scroll_area.setWidgetResizable(True)
        self.scroll_area.setHorizontalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        self.scroll_area.setVerticalScrollBarPolicy(Qt.ScrollBarAsNeeded)

        image_layout.addWidget(self.scroll_area)
        self.image_group.setLayout(image_layout)
        left_layout.addWidget(self.image_group)

        # 创建右侧widget来包含右侧布局
        right_widget = QWidget()
        right_widget.setFixedWidth(350)  # 设置固定宽度
        right_layout = QVBoxLayout(right_widget)

        # 控制按钮组
        control_group = QGroupBox("控制面板")
        control_layout = QGridLayout()

        self.load_btn = QPushButton("📁 加载图片")
        self.load_btn.setFixedHeight(40)
        self.load_btn.clicked.connect(self.load_image)

        self.detect_btn = QPushButton("🔍 开始检测")
        self.detect_btn.setFixedHeight(40)
        self.detect_btn.clicked.connect(self.start_detection)
        self.detect_btn.setEnabled(False)

        self.save_btn = QPushButton("💾 保存结果")
        self.save_btn.setFixedHeight(40)
        self.save_btn.clicked.connect(self.save_result)
        self.save_btn.setEnabled(False)

        self.clear_btn = QPushButton("🗑️ 清空")
        self.clear_btn.setFixedHeight(40)
        self.clear_btn.clicked.connect(self.clear_all)

        # 添加显示原图按钮
        self.show_original_btn = QPushButton("🖼️ 显示原图")
        self.show_original_btn.setFixedHeight(40)
        self.show_original_btn.clicked.connect(self.show_original)
        self.show_original_btn.setEnabled(False)

        control_layout.addWidget(self.load_btn, 0, 0)
        control_layout.addWidget(self.detect_btn, 0, 1)
        control_layout.addWidget(self.save_btn, 1, 0)
        control_layout.addWidget(self.clear_btn, 1, 1)
        control_layout.addWidget(self.show_original_btn, 2, 0, 1, 2)  # 跨两列
        control_group.setLayout(control_layout)

        # 检测结果显示
        result_group = QGroupBox("检测结果")
        result_layout = QVBoxLayout()

        self.result_text = QTextEdit()
        self.result_text.setMaximumHeight(150)
        self.result_text.setReadOnly(True)
        result_layout.addWidget(self.result_text)
        result_group.setLayout(result_layout)

        # 日志显示
        log_group = QGroupBox("系统日志")
        log_layout = QVBoxLayout()

        self.log_text = QTextEdit()
        self.log_text.setReadOnly(True)
        log_layout.addWidget(self.log_text)
        log_group.setLayout(log_layout)

        # 添加到右侧布局
        right_layout.addWidget(control_group)
        right_layout.addWidget(result_group)
        right_layout.addWidget(log_group)

        # 添加到主布局
        main_layout.addLayout(left_layout, 3)
        main_layout.addWidget(right_widget, 1)  # 使用widget而不是layout

        # 设置样式
        self.setStyleSheet("""
            QGroupBox {
                font-weight: bold;
                border: 2px solid #cccccc;
                border-radius: 5px;
                margin-top: 1ex;
                padding-top: 10px;
            }
            QGroupBox::title {
                subcontrol-origin: margin;
                left: 10px;
                padding: 0 5px 0 5px;
            }
            QPushButton {
                background-color: #4CAF50;
                color: white;
                border: none;
                border-radius: 5px;
                font-weight: bold;
            }
            QPushButton:hover {
                background-color: #45a049;
            }
            QPushButton:disabled {
                background-color: #cccccc;
            }
        """)

    def load_model(self):
        """加载YOLOv8模型"""
        try:
            model_path = 'runs/detect/yolov8-train/weights/best.pt'
            self.model = YOLO(model_path)
            self.log_text.append(f"✅ 模型加载成功: {model_path}")
        except Exception as e:
            self.log_text.append(f"❌ 模型加载失败: {str(e)}")
            QMessageBox.critical(self, "错误", f"模型加载失败: {str(e)}")

    def load_image(self):
        """加载图片"""
        file_path, _ = QFileDialog.getOpenFileName(
            self, "选择图片文件", "",
            "图片文件 (*.png *.jpg *.jpeg *.bmp *.tiff);;所有文件 (*)"
        )

        if file_path:
            self.current_image_path = file_path
            # 保存原始图片
            self.original_image = cv2.imread(file_path)
            if self.original_image is not None:
                self.display_image(self.original_image, is_detection_result=False)
                self.detect_btn.setEnabled(True)
                self.show_original_btn.setEnabled(True)
                self.log_text.append(f"📂 已加载图片: {os.path.basename(file_path)}")
                self.log_text.append(f"🖼️ 图片尺寸: {self.original_image.shape[1]}x{self.original_image.shape[0]}")
            else:
                self.log_text.append(f"❌ 无法读取图片: {file_path}")
                QMessageBox.critical(self, "错误", "无法读取选中的图片文件！")

    def display_image(self, image, is_detection_result=False):
        """显示图片 - 修正版本"""
        try:
            if image is None:
                self.log_text.append("❌ 图片为空，无法显示")
                return

            # 确保图片是numpy数组格式
            if isinstance(image, str):
                image = cv2.imread(image)

            # 复制图片避免修改原图
            display_image = image.copy()

            self.log_text.append(f"🔍 显示图片 - 检测结果: {is_detection_result}")
            self.log_text.append(f"📐 图片尺寸: {display_image.shape}")

            # 如果是BGR格式，转换为RGB
            if len(display_image.shape) == 3 and display_image.shape[2] == 3:
                display_image = cv2.cvtColor(display_image, cv2.COLOR_BGR2RGB)

            # 获取图片尺寸
            h, w = display_image.shape[:2]
            ch = display_image.shape[2] if len(display_image.shape) == 3 else 1

            # 创建QImage
            if ch == 3:
                bytes_per_line = ch * w
                q_image = QImage(display_image.data, w, h, bytes_per_line, QImage.Format_RGB888)
            else:
                q_image = QImage(display_image.data, w, h, w, QImage.Format_Grayscale8)

            # 创建QPixmap
            pixmap = QPixmap.fromImage(q_image)

            # 获取显示区域的大小
            scroll_size = self.scroll_area.size()
            available_width = scroll_size.width() - 20  # 留一些边距
            available_height = scroll_size.height() - 20  # 留一些边距

            # 设置最小尺寸确保图片可见
            if available_width < 200:
                available_width = 600
            if available_height < 200:
                available_height = 400

            self.log_text.append(f"📺 显示区域大小: {available_width}x{available_height}")

            # 缩放图片以适应显示区域，保持纵横比
            scaled_pixmap = pixmap.scaled(
                available_width, available_height,
                Qt.KeepAspectRatio,
                Qt.SmoothTransformation
            )

            # 更新图片标签
            self.image_label.setPixmap(scaled_pixmap)
            self.image_label.resize(scaled_pixmap.size())

            # 更新滚动区域
            self.scroll_area.setWidget(self.image_label)

            self.log_text.append(f"✅ 图片显示成功！缩放后尺寸: {scaled_pixmap.width()}x{scaled_pixmap.height()}")

        except Exception as e:
            error_msg = f"❌ 图片显示错误: {str(e)}"
            self.log_text.append(error_msg)
            print(error_msg)  # 同时打印到控制台
            import traceback
            traceback.print_exc()

    def show_original(self):
        """显示原始图片（无检测结果）"""
        if self.original_image is not None:
            self.display_image(self.original_image, is_detection_result=False)
            self.log_text.append("🖼️ 显示原始图片")

    def start_detection(self):
        """开始检测"""
        if self.model is None:
            QMessageBox.warning(self, "警告", "模型未加载成功！")
            return

        if self.current_image_path is None:
            QMessageBox.warning(self, "警告", "请先加载图片！")
            return

        self.log_text.append("🔍 开始检测...")
        self.detect_btn.setEnabled(False)

        # 创建检测工作线程
        self.worker = DetectionWorker(self.model, self.current_image_path)
        self.worker.detection_finished.connect(self.on_detection_finished)
        self.worker.start()

    def on_detection_finished(self, results, image_path):
        """检测完成回调"""
        self.detection_results = results
        self.process_detection_results(results)

        # 绘制检测结果并显示
        if self.original_image is not None:
            image_with_detection = self.draw_detections(self.original_image.copy())
            self.display_image(image_with_detection, is_detection_result=True)

        self.detect_btn.setEnabled(True)
        self.save_btn.setEnabled(True)
        self.log_text.append("✅ 检测完成！")

    def process_detection_results(self, results):
        """处理检测结果"""
        self.result_text.clear()

        self.log_text.append(f"📊 处理检测结果...")

        if hasattr(results, 'boxes') and results.boxes is not None:
            self.log_text.append(f"📦 检测框数量: {len(results.boxes)}")
        else:
            self.log_text.append("📦 没有检测到任何目标")

        if results.boxes is None or len(results.boxes) == 0:
            self.result_text.append("未检测到任何目标")
            return

        detections = results.boxes
        self.result_text.append(f"检测到 {len(detections)} 个目标:\n")

        # 处理每个检测框
        for i, box in enumerate(detections):
            try:
                # 获取检测框数据
                xyxy = box.xyxy[0].cpu().numpy()  # 确保在CPU上
                x1, y1, x2, y2 = map(int, xyxy)
                conf = float(box.conf[0])
                cls = int(box.cls[0])
                label = self.model.names[cls]

                # 显示目标的识别结果
                self.result_text.append(
                    f"目标 {i + 1}: {label}\n"
                    f"  置信度: {conf:.2f}\n"
                    f"  位置: ({x1}, {y1}) - ({x2}, {y2})\n"
                )

                self.log_text.append(f"🎯 目标 {i + 1}: {label} ({conf:.2f}) at ({x1},{y1})-({x2},{y2})")

            except Exception as e:
                self.log_text.append(f"❌ 处理第{i + 1}个检测结果时出错: {str(e)}")

        self.result_text.append(f"\n=== 检测完成 ===")

    def draw_detections(self, image):
        """在图片上绘制检测结果"""
        if self.detection_results is None or self.detection_results.boxes is None:
            self.log_text.append("⚠️ 没有检测结果可绘制")
            return image

        drawn_count = 0
        self.log_text.append(f"🎨 开始绘制 {len(self.detection_results.boxes)} 个检测框...")

        for i, box in enumerate(self.detection_results.boxes):
            try:
                # 获取检测框数据
                xyxy = box.xyxy[0].cpu().numpy()  # 确保在CPU上
                x1, y1, x2, y2 = map(int, xyxy)
                conf = float(box.conf[0])
                cls = int(box.cls[0])
                label = self.model.names[cls]

                # 根据标签选择颜色
                if label == "Floatonwaters":
                    color = (0, 255, 0)  # 绿色 (BGR格式)
                else:  # Waterqualityisdangerous
                    color = (0, 0, 255)  # 红色 (BGR格式)

                # 绘制边框 - 使用更粗的线条
                thickness = 3
                cv2.rectangle(image, (x1, y1), (x2, y2), color, thickness)

                # 绘制标签
                label_text = f"{label} {conf:.2f}"
                font_scale = 0.8
                text_thickness = 2

                # 获取文本大小
                (text_width, text_height), baseline = cv2.getTextSize(
                    label_text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, text_thickness
                )

                # 绘制文本背景
                text_bg_y1 = max(0, y1 - text_height - 10)
                text_bg_y2 = y1
                text_bg_x2 = min(image.shape[1], x1 + text_width + 10)

                cv2.rectangle(
                    image,
                    (x1, text_bg_y1),
                    (text_bg_x2, text_bg_y2),
                    color, -1
                )

                # 绘制文本
                text_y = max(text_height, y1 - 5)
                cv2.putText(
                    image, label_text, (x1 + 5, text_y),
                    cv2.FONT_HERSHEY_SIMPLEX, font_scale, (255, 255, 255), text_thickness
                )

                drawn_count += 1
                self.log_text.append(f"✏️ 绘制第{i + 1}个检测框: {label} at ({x1},{y1})-({x2},{y2})")

            except Exception as e:
                self.log_text.append(f"❌ 绘制第{i + 1}个检测框时出错: {str(e)}")

        self.log_text.append(f"🎨 完成绘制 {drawn_count} 个检测框")
        return image

    def save_result(self):
        """保存检测结果"""
        if self.current_image_path is None or self.detection_results is None:
            QMessageBox.warning(self, "警告", "没有可保存的检测结果！")
            return

        # 选择保存路径
        save_path, _ = QFileDialog.getSaveFileName(
            self, "保存检测结果",
            f"save/detection_result_{datetime.now().strftime('%Y%m%d_%H%M%S')}.jpg",
            "图片文件 (*.jpg *.png);;所有文件 (*)"
        )

        if save_path:
            try:
                # 读取原图并绘制检测结果
                image = cv2.imread(self.current_image_path)
                image_with_detection = self.draw_detections(image)

                # 保存图片
                cv2.imwrite(save_path, image_with_detection)

                # 保存检测报告
                report_path = save_path.rsplit('.', 1)[0] + '_report.txt'
                with open(report_path, 'w', encoding='utf-8') as f:
                    f.write(f"检测报告\n")
                    f.write(f"检测时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
                    f.write(f"原始图片: {os.path.basename(self.current_image_path)}\n")
                    f.write(f"检测结果图片: {os.path.basename(save_path)}\n\n")
                    f.write(self.result_text.toPlainText())

                self.log_text.append(f"💾 检测结果已保存到: {save_path}")
                self.log_text.append(f"📄 检测报告已保存到: {report_path}")
                QMessageBox.information(self, "保存成功", f"检测结果已保存到:\n{save_path}")

            except Exception as e:
                self.log_text.append(f"❌ 保存失败: {str(e)}")
                QMessageBox.critical(self, "保存失败", f"保存失败: {str(e)}")

    def clear_all(self):
        """清空所有内容"""
        self.current_image_path = None
        self.detection_results = None
        self.original_image = None
        self.image_label.clear()
        self.image_label.setText("点击'加载图片'选择要检测的图片")
        self.result_text.clear()
        self.detect_btn.setEnabled(False)
        self.save_btn.setEnabled(False)
        self.show_original_btn.setEnabled(False)
        self.log_text.append("🗑️ 已清空所有内容")


def main():
    app = QApplication(sys.argv)
    window = WaterQualityImageDetection()
    window.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()

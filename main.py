# -*- coding: utf-8 -*-
"""蜜蜂检测系统 - 基于YOLOv8 (带结果展示界面)"""

import os
import cv2
import torch
# 修复：在导入列表中添加 OptionMenu
from tkinter import Tk, Button, Label, filedialog, messagebox, Toplevel, Frame, Text, Scrollbar, StringVar, OptionMenu
from PIL import Image, ImageTk
import json
from collections import Counter
import shutil
from pathlib import Path
import threading
import glob
import time
import numpy as np

# =============== 导入 Ultralytics YOLOv8 并禁用自动同步 ===============
try:
    from ultralytics import YOLO
    from ultralytics import settings

    # 禁用自动同步和在线检查，防止下载
    settings.update({'sync': False})
except ImportError:
    raise ImportError("请先安装 ultralytics: pip install ultralytics")


class BeeDetectionApp:
    def __init__(self, root):
        self.root = root
        self.root.title("蜜蜂检测系统")
        self.root.geometry("400x350")  # 调整高度以适应下拉菜单
        self.root.resizable(False, False)

        # 项目路径
        self.project_path = None
        self.model_path = None
        self.dataset_path = None

        # YOLO结构文件路径 - 保留作为备选（如果没找到.pt文件）
        # self.yaml_file_path = "yolov8n.yaml"  # 不再硬编码，改为在需要时动态查找或提示

        # 训练结果
        self.training_results = None

        # 图像处理方法选择
        self.image_processing_method = "高斯滤波"  # 默认方法

        # 创建界面
        self.create_widgets()

    def create_widgets(self):
        Label(self.root, text="蜜蜂检测系统", font=("微软雅黑", 14)).pack(pady=20)
        Button(self.root, text="训练模型 (迁移学习/从头训练)", width=30, height=2, command=self.train_model).pack(
            pady=5)
        Button(self.root, text="使用模型检测", width=30, height=2, command=self.detect_with_model).pack(pady=5)
        Button(self.root, text="图像预处理", width=30, height=2, command=self.preprocess_images).pack(pady=5)

        # 图像处理方法选择
        Label(self.root, text="图像处理方法:", font=("微软雅黑", 10)).pack(pady=(10, 0))
        methods = ["高斯滤波", "中值滤波", "直方图均衡化", "锐化", "边缘检测"]
        # 修复：使用已正确导入的 StringVar
        self.method_var = StringVar(value=self.image_processing_method)
        # 修复：确保 OptionMenu 被正确导入
        method_menu = OptionMenu(self.root, self.method_var, *methods)
        method_menu.config(width=20)
        method_menu.pack(pady=5)

    def preprocess_images(self):
        """图像预处理功能"""
        folder = filedialog.askdirectory(title="请选择包含图片的数据集文件夹")
        if not folder:
            messagebox.showwarning("取消", "未选择文件夹")
            return

        # 获取选择的图像处理方法
        self.image_processing_method = self.method_var.get()

        # 在新线程中处理图像
        threading.Thread(target=self.process_images, args=(folder,)).start()

    def process_images(self, folder):
        """处理数据集中的所有图像并保存到新文件夹"""
        try:
            # --- 修改部分：为每种方法创建独立的、全英文命名的文件夹 ---
            # 定义方法到英文名称的映射
            method_to_english_name = {
                "高斯滤波": "gaussian_blur",
                "中值滤波": "median_blur",
                "直方图均衡化": "histogram_equalization",
                "锐化": "sharpening",
                "边缘检测": "edge_detection"
            }
            # 获取选择的方法对应的英文名称
            english_method_name = method_to_english_name.get(self.image_processing_method, "unknown_method")

            # 生成输出文件夹路径
            processed_folder = os.path.join(os.path.dirname(folder),
                                            f"{os.path.basename(folder)}_{english_method_name}")
            # --- 修改部分结束 ---

            os.makedirs(processed_folder, exist_ok=True)

            # 查找图片文件
            supported_ext = ('.jpg', '.jpeg', '.png')
            image_files = [f for f in os.listdir(folder) if f.lower().endswith(supported_ext)]

            if not image_files:
                messagebox.showerror("错误", "未找到任何图片文件")
                return

            # 复制JSON文件（如果存在）
            json_files = [f for f in os.listdir(folder) if f.lower().endswith('.json')]
            for json_file in json_files:
                shutil.copy2(os.path.join(folder, json_file), os.path.join(processed_folder, json_file))

            # 处理每张图片
            for i, img_file in enumerate(image_files):
                img_path = os.path.join(folder, img_file)
                output_path = os.path.join(processed_folder, img_file)

                # 读取图像
                img = cv2.imread(img_path)
                if img is None:
                    continue

                # 应用选择的图像处理方法
                processed_img = self.apply_image_processing(img, self.image_processing_method)

                # 保存处理后的图像
                cv2.imwrite(output_path, processed_img)

                # 更新进度（每10张图片更新一次）
                if i % 10 == 0:
                    progress = (i + 1) / len(image_files) * 100
                    print(f"处理进度 ({self.image_processing_method}): {progress:.1f}%")

            messagebox.showinfo("完成",
                                f"图像处理 ({self.image_processing_method}) 完成！处理后的数据集保存在: {processed_folder}")

        except Exception as e:
            import traceback
            error_msg = f"图像处理失败：\n{str(e)}\n\n{traceback.format_exc()}"
            print(error_msg)
            messagebox.showerror("处理错误", error_msg)

    def apply_image_processing(self, img, method):
        """应用选择的图像处理方法"""
        if method == "高斯滤波":
            # 高斯滤波 - 平滑图像，减少噪声
            return cv2.GaussianBlur(img, (5, 5), 0)

        elif method == "中值滤波":
            # 中值滤波 - 有效去除椒盐噪声
            return cv2.medianBlur(img, 5)

        elif method == "直方图均衡化":
            # 直方图均衡化 - 增强对比度
            if len(img.shape) == 3:
                # 彩色图像，转换为YUV空间并在Y通道上应用均衡化
                yuv = cv2.cvtColor(img, cv2.COLOR_BGR2YUV)
                yuv[:, :, 0] = cv2.equalizeHist(yuv[:, :, 0])
                return cv2.cvtColor(yuv, cv2.COLOR_YUV2BGR)
            else:
                # 灰度图像
                return cv2.equalizeHist(img)

        elif method == "锐化":
            # 锐化 - 使用拉普拉斯算子增强边缘
            kernel = np.array([[-1, -1, -1],
                               [-1, 9, -1],
                               [-1, -1, -1]])
            return cv2.filter2D(img, -1, kernel)

        elif method == "边缘检测":
            # 边缘检测 - 使用Canny算法
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            edges = cv2.Canny(gray, 100, 200)
            # 将边缘检测结果与原图结合
            edges_colored = cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)
            return cv2.addWeighted(img, 0.8, edges_colored, 0.2, 0)

        else:
            # 默认返回原图
            return img

    def train_model(self):
        self.root.withdraw()
        folder = filedialog.askdirectory(title="请选择包含图片、标签JSON和可选.pt模型的数据集文件夹")
        if not folder:
            messagebox.showwarning("取消", "未选择文件夹")
            self.root.deiconify()
            return

        # 检查是否有处理后的数据集 (检查所有可能的方法文件夹)
        parent_dir = os.path.dirname(folder)
        base_name = os.path.basename(folder)
        processed_folders = [d for d in os.listdir(parent_dir) if
                             d.startswith(f"{base_name}_") and os.path.isdir(os.path.join(parent_dir, d))]

        use_processed = False
        selected_processed_folder = None
        if processed_folders:
            # 如果有多个处理后的文件夹，让用户选择一个
            if len(processed_folders) == 1:
                # 只有一个，直接询问是否使用
                result = messagebox.askyesno("选择数据集",
                                             f"检测到处理后的数据集: {processed_folders[0]}\n是否使用此数据集进行训练?")
                if result:
                    use_processed = True
                    selected_processed_folder = os.path.join(parent_dir, processed_folders[0])
            else:
                # 多个处理后的文件夹，弹出选择框（简化处理：这里只选择第一个）
                # 更好的方式是创建一个选择对话框，但为简化，我们只用第一个
                result = messagebox.askyesno("选择数据集",
                                             f"检测到多个处理后的数据集: {', '.join(processed_folders)}\n是否使用其中一个 ({processed_folders[0]}) 进行训练?")
                if result:
                    use_processed = True
                    selected_processed_folder = os.path.join(parent_dir, processed_folders[0])

        if use_processed and selected_processed_folder:
            folder = selected_processed_folder

        # 在新线程中处理数据和训练
        threading.Thread(target=self.process_and_train, args=(folder,)).start()

    def detect_with_model(self):
        self.root.withdraw()
        model_path = filedialog.askopenfilename(
            title="选择训练好的 YOLOv8 模型 (.pt)",
            filetypes=[("Model Files", "*.pt")]
        )

        if not model_path:
            messagebox.showwarning("取消", "未选择模型")
            self.root.deiconify()
            return

        img_folder = filedialog.askdirectory(title="选择包含蜜蜂图片的文件夹")
        if not img_folder:
            messagebox.showwarning("取消", "未选择图片文件夹")
            self.root.deiconify()
            return

        # 检查是否有处理后的数据集 (检查所有可能的方法文件夹)
        parent_dir = os.path.dirname(img_folder)
        base_name = os.path.basename(img_folder)
        processed_folders = [d for d in os.listdir(parent_dir) if
                             d.startswith(f"{base_name}_") and os.path.isdir(os.path.join(parent_dir, d))]

        use_processed = False
        selected_processed_folder = None
        if processed_folders:
            # 如果有多个处理后的文件夹，让用户选择一个
            if len(processed_folders) == 1:
                # 只有一个，直接询问是否使用
                result = messagebox.askyesno("选择数据集",
                                             f"检测到处理后的数据集: {processed_folders[0]}\n是否使用此数据集进行检测?")
                if result:
                    use_processed = True
                    selected_processed_folder = os.path.join(parent_dir, processed_folders[0])
            else:
                # 多个处理后的文件夹，弹出选择框（简化处理：这里只选择第一个）
                result = messagebox.askyesno("选择数据集",
                                             f"检测到多个处理后的数据集: {', '.join(processed_folders)}\n是否使用其中一个 ({processed_folders[0]}) 进行检测?")
                if result:
                    use_processed = True
                    selected_processed_folder = os.path.join(parent_dir, processed_folders[0])

        if use_processed and selected_processed_folder:
            img_folder = selected_processed_folder

        # 在新线程中进行检测
        threading.Thread(target=self.detect_images, args=(model_path, img_folder)).start()

    def process_and_train(self, folder):
        """处理数据并训练模型"""
        try:
            self.dataset_path = folder
            self.project_path = os.path.dirname(folder)

            # 检查是否有标注文件
            json_files = [f for f in os.listdir(folder) if f.lower().endswith('.json')]
            if not json_files:
                messagebox.showerror("错误", "未找到 .json 标签文件")
                self.root.deiconify()
                return

            json_path = os.path.join(folder, json_files[0])

            # 解析JSON标注文件
            image_to_count, coco_data = self.parse_json_annotations(json_path)

            if not coco_data:
                messagebox.showerror("错误", "JSON 中不含 COCO 格式的 annotations，无法用于目标检测训练")
                self.root.deiconify()
                return

            # 转换COCO到YOLO格式
            temp_dir = os.path.join(folder, "yolo_dataset")
            yaml_path = self.convert_coco_to_yolo(coco_data, temp_dir, folder)

            # --- 修改部分：查找.pt文件进行迁移学习 ---
            model_to_train = None
            pt_files = list(Path(folder).glob("*.pt"))

            if pt_files:
                # 如果找到.pt文件，使用第一个进行迁移学习
                model_to_train = str(pt_files[0])
                print(f"找到预训练模型文件: {model_to_train}，将进行迁移学习。")
            else:
                # 如果没找到.pt文件，提示用户选择或使用默认结构
                # 为了简化，我们在这里直接使用 yolov8n.pt 作为默认的预训练模型（需要网络下载一次）
                # 或者提示用户放入.pt文件
                # 为避免弹窗导致线程阻塞，这里直接使用 yolov8n.pt
                # --- 修改建议1：尝试使用 yolov8s.pt (Small) 模型以获得更好的性能 ---
                # model_to_train = "yolov8n.pt" # 原始 Nano 模型
                model_to_train = "yolov8s.pt"  # 修改为 Small 模型
                print("未找到.pt文件，将尝试加载 yolov8s.pt 进行迁移学习（首次运行需联网下载)。")

            # --- 修改部分结束 ---

            # 训练模型 - 使用找到的.pt模型文件进行迁移学习，或使用默认模型
            self.training_results = self.train_yolo_model(model_to_train, yaml_path, folder)

            # 保存最佳模型
            self.save_best_model(folder)

            # 显示训练结果
            self.root.after(0, self.show_training_results, folder)

        except Exception as e:
            import traceback
            error_msg = f"训练失败：\n{str(e)}\n\n{traceback.format_exc()}"
            print(error_msg)
            messagebox.showerror("训练错误", error_msg)
            self.root.deiconify()

    def detect_images(self, model_path, img_folder):
        """使用模型检测图像"""
        try:
            # 加载模型
            model = YOLO(model_path, verbose=False)
            device = 'cuda' if torch.cuda.is_available() else 'cpu'
            print(f"使用设备: {device}")
            model.to(device)

            # 查找图片文件
            supported_ext = ('.jpg', '.jpeg', '.png')
            image_files = [os.path.join(img_folder, f) for f in os.listdir(img_folder)
                           if f.lower().endswith(supported_ext)]

            if not image_files:
                messagebox.showwarning("警告", "未找到任何图片")
                self.root.deiconify()
                return

            # 创建递增的输出目录
            output_dir = self.get_next_output_dir(img_folder, "predictions")
            os.makedirs(output_dir, exist_ok=True)

            # 检查是否有JSON标注文件
            json_files = [f for f in os.listdir(img_folder) if f.lower().endswith('.json')]
            has_ground_truth = bool(json_files)
            ground_truth_data = {}

            if has_ground_truth:
                json_path = os.path.join(img_folder, json_files[0])
                ground_truth_data, _ = self.parse_json_annotations(json_path)
                print(f"找到标注文件: {json_files[0]}, 将进行准确率评估")

            # 处理每张图片
            detection_results = {}
            sample_image_path = None  # 保存一个样本图片路径用于显示
            for img_path in image_files:
                img_cv = cv2.imread(img_path)
                if img_cv is None:
                    continue

                # 推理
                results = model(img_cv, verbose=False)
                result = results[0]

                # 获取检测数量
                pred_count = len(result.boxes) if result.boxes is not None else 0
                filename = os.path.basename(img_path)
                detection_results[filename] = pred_count

                # 绘制检测框
                if result.boxes is not None:
                    boxes = result.boxes.xyxy.cpu().numpy().astype(int)
                    confs = result.boxes.conf.cpu().numpy() if result.boxes.conf is not None else [1.0] * len(boxes)

                    for (x1, y1, x2, y2), conf in zip(boxes, confs):
                        cv2.rectangle(img_cv, (x1, y1), (x2, y2), (0, 255, 0), 2)
                        label = f"Bee {conf:.2f}"
                        cv2.putText(img_cv, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

                # 保存结果图片
                output_path = os.path.join(output_dir, filename)
                cv2.imwrite(output_path, img_cv)

                # 保存第一个图片路径作为样本
                if sample_image_path is None:
                    sample_image_path = output_path

            # 保存检测结果到文本文件
            results_file = os.path.join(output_dir, "detection_results.txt")
            with open(results_file, 'w', encoding='utf-8') as f:
                f.write("图片文件名,检测数量\n")
                for filename, count in detection_results.items():
                    f.write(f"{filename},{count}\n")

            # 如果有标注文件，进行准确率评估
            evaluation_results = None
            if has_ground_truth:
                evaluation_results = self.evaluate_detection(detection_results, ground_truth_data)
                eval_file = os.path.join(output_dir, "evaluation_results.txt")
                with open(eval_file, 'w', encoding='utf-8') as f:
                    f.write("检测评估结果\n")
                    f.write("=" * 50 + "\n\n")

                    f.write(f"评估图片数量: {evaluation_results['total_images']}\n")
                    f.write(f"总蜜蜂数量 (预测): {evaluation_results['total_predicted']}\n")
                    f.write(f"总蜜蜂数量 (真实): {evaluation_results['total_actual']}\n")
                    f.write(f"平均绝对误差 (MAE): {evaluation_results['mae']:.4f}\n")
                    f.write(f"均方根误差 (RMSE): {evaluation_results['rmse']:.4f}\n")
                    f.write(f"准确率 (完全匹配): {evaluation_results['accuracy']:.2f}%\n")
                    f.write(f"平均误差 (ME): {evaluation_results['me']:.4f}\n\n")

                    f.write("每张图片的详细结果:\n")
                    f.write("文件名,预测数量,真实数量,误差\n")
                    for img_name, result in evaluation_results['detailed_results'].items():
                        f.write(f"{img_name},{result['predicted']},{result['actual']},{result['error']}\n")

                print(f"评估结果已保存到: {eval_file}")

            # 显示检测结果
            self.root.after(0, self.show_detection_results, output_dir, evaluation_results, sample_image_path)

        except Exception as e:
            import traceback
            error_msg = f"检测失败：\n{str(e)}\n\n{traceback.format_exc()}"
            print(error_msg)
            messagebox.showerror("检测错误", error_msg)
            self.root.deiconify()

    def show_training_results(self, folder):
        """显示训练结果"""
        # 创建结果显示窗口
        result_window = Toplevel(self.root)
        result_window.title("训练结果")
        result_window.geometry("800x600")
        result_window.resizable(True, True)

        # 创建主框架
        main_frame = Frame(result_window)
        main_frame.pack(fill="both", expand=True, padx=10, pady=10)

        # 标题
        title_label = Label(main_frame, text="训练完成", font=("微软雅黑", 16, "bold"))
        title_label.pack(pady=10)

        # 结果显示区域
        result_frame = Frame(main_frame)
        result_frame.pack(fill="both", expand=True, pady=10)

        # 左侧文本信息
        text_frame = Frame(result_frame)
        text_frame.pack(side="left", fill="both", expand=True, padx=(0, 10))

        # 创建文本框和滚动条
        text_scrollbar = Scrollbar(text_frame)
        text_scrollbar.pack(side="right", fill="y")

        result_text = Text(text_frame, wrap="word", yscrollcommand=text_scrollbar.set)
        result_text.pack(side="left", fill="both", expand=True)
        text_scrollbar.config(command=result_text.yview)

        # 添加训练结果信息
        result_text.insert("end", "训练结果摘要\n")
        result_text.insert("end", "=" * 50 + "\n\n")

        # 查找最佳模型
        model_dir = os.path.join(folder, self.current_run_name)
        weights_dir = os.path.join(model_dir, 'weights')
        best_model_path = os.path.join(weights_dir, 'best.pt') if os.path.exists(weights_dir) else "未找到"

        result_text.insert("end", f"训练完成时间: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
        result_text.insert("end", f"训练轮次: 50\n")
        result_text.insert("end", f"最佳模型保存位置: {best_model_path}\n")
        result_text.insert("end", f"项目文件夹: {folder}\n\n")

        # 如果有训练结果，显示更多信息
        if self.training_results:
            result_text.insert("end", "训练指标:\n")
            for key, value in self.training_results.items():
                if isinstance(value, (int, float)):
                    result_text.insert("end", f"{key}: {value:.4f}\n")
                else:
                    result_text.insert("end", f"{key}: {value}\n")

        result_text.config(state="disabled")

        # 右侧图片区域（如果有训练曲线图）
        image_frame = Frame(result_frame)
        image_frame.pack(side="right", fill="both", expand=True)

        # 尝试显示训练曲线图
        results_dir = os.path.join(folder, self.current_run_name)
        results_plot_path = os.path.join(results_dir, "results.png")

        if os.path.exists(results_plot_path):
            try:
                img = Image.open(results_plot_path)
                img.thumbnail((400, 300))
                photo = ImageTk.PhotoImage(img)

                image_label = Label(image_frame, image=photo)
                image_label.image = photo  # 保持引用
                image_label.pack(pady=10)

                Label(image_frame, text="训练曲线图", font=("微软雅黑", 12)).pack()
            except Exception as e:
                Label(image_frame, text="无法加载训练曲线图", fg="red").pack(pady=10)
        else:
            Label(image_frame, text="无训练曲线图可用", fg="gray").pack(pady=10)

        # 关闭按钮
        Button(main_frame, text="关闭", command=result_window.destroy,
               width=20, height=2, bg="#4CAF50", fg="white").pack(pady=20)

        # 显示窗口
        self.root.deiconify()

    def show_detection_results(self, output_dir, evaluation_results, sample_image_path):
        """显示检测结果"""
        # 创建结果显示窗口
        result_window = Toplevel(self.root)
        result_window.title("检测结果")
        result_window.geometry("900x700")
        result_window.resizable(True, True)

        # 创建主框架
        main_frame = Frame(result_window)
        main_frame.pack(fill="both", expand=True, padx=10, pady=10)

        # 标题
        title_label = Label(main_frame, text="检测完成", font=("微软雅黑", 16, "bold"))
        title_label.pack(pady=10)

        # 结果显示区域
        result_frame = Frame(main_frame)
        result_frame.pack(fill="both", expand=True, pady=10)

        # 左侧文本信息
        text_frame = Frame(result_frame)
        text_frame.pack(side="left", fill="both", expand=True, padx=(0, 10))

        # 创建文本框和滚动条
        text_scrollbar = Scrollbar(text_frame)
        text_scrollbar.pack(side="right", fill="y")

        result_text = Text(text_frame, wrap="word", yscrollcommand=text_scrollbar.set)
        result_text.pack(side="left", fill="both", expand=True)
        text_scrollbar.config(command=result_text.yview)

        # 添加检测结果信息
        result_text.insert("end", "检测结果摘要\n")
        result_text.insert("end", "=" * 50 + "\n\n")

        result_text.insert("end", f"检测完成时间: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
        result_text.insert("end", f"结果保存位置: {output_dir}\n\n")

        # 如果有评估结果，显示评估信息
        if evaluation_results:
            result_text.insert("end", "评估结果:\n")
            result_text.insert("end", f"评估图片数量: {evaluation_results['total_images']}\n")
            result_text.insert("end", f"总蜜蜂数量 (预测): {evaluation_results['total_predicted']}\n")
            result_text.insert("end", f"总蜜蜂数量 (真实): {evaluation_results['total_actual']}\n")
            result_text.insert("end", f"平均绝对误差 (MAE): {evaluation_results['mae']:.4f}\n")
            result_text.insert("end", f"均方根误差 (RMSE): {evaluation_results['rmse']:.4f}\n")
            result_text.insert("end", f"准确率 (完全匹配): {evaluation_results['accuracy']:.2f}%\n")
            result_text.insert("end", f"平均误差 (ME): {evaluation_results['me']:.4f}\n\n")

            # 添加一些样本结果
            result_text.insert("end", "样本检测结果:\n")
            count = 0
            for img_name, result in evaluation_results['detailed_results'].items():
                if count < 5:  # 只显示前5个结果
                    result_text.insert("end",
                                       f"{img_name}: 预测={result['predicted']}, 真实={result['actual']}, 误差={result['error']}\n")
                    count += 1
                else:
                    break
        else:
            result_text.insert("end", "无标注文件，无法进行准确率评估\n")

        result_text.config(state="disabled")

        # 右侧图片区域
        image_frame = Frame(result_frame)
        image_frame.pack(side="right", fill="both", expand=True)

        # 显示样本图片
        if sample_image_path and os.path.exists(sample_image_path):
            try:
                img = Image.open(sample_image_path)
                img.thumbnail((400, 300))
                photo = ImageTk.PhotoImage(img)

                image_label = Label(image_frame, image=photo)
                image_label.image = photo  # 保持引用
                image_label.pack(pady=10)

                Label(image_frame, text="检测结果示例", font=("微软雅黑", 12)).pack()
            except Exception as e:
                Label(image_frame, text="无法加载示例图片", fg="red").pack(pady=10)
        else:
            Label(image_frame, text="无示例图片可用", fg="gray").pack(pady=10)

        # 关闭按钮
        Button(main_frame, text="关闭", command=result_window.destroy,
               width=20, height=2, bg="#4CAF50", fg="white").pack(pady=20)

        # 显示窗口
        self.root.deiconify()

    def evaluate_detection(self, detection_results, ground_truth_data):
        """评估检测结果的准确率"""
        total_images = 0
        total_predicted = 0
        total_actual = 0
        total_error = 0
        total_abs_error = 0
        total_squared_error = 0
        exact_matches = 0

        detailed_results = {}

        for filename, pred_count in detection_results.items():
            # 获取真实数量
            actual_count = ground_truth_data.get(filename, 0)

            # 计算误差
            error = pred_count - actual_count
            abs_error = abs(error)
            squared_error = error ** 2

            # 更新统计
            total_images += 1
            total_predicted += pred_count
            total_actual += actual_count
            total_error += error
            total_abs_error += abs_error
            total_squared_error += squared_error

            if pred_count == actual_count:
                exact_matches += 1

            # 保存详细结果
            detailed_results[filename] = {
                'predicted': pred_count,
                'actual': actual_count,
                'error': error
            }

        # 计算评估指标
        mae = total_abs_error / total_images if total_images > 0 else 0
        rmse = np.sqrt(total_squared_error / total_images) if total_images > 0 else 0
        accuracy = (exact_matches / total_images * 100) if total_images > 0 else 0
        me = total_error / total_images if total_images > 0 else 0

        return {
            'total_images': total_images,
            'total_predicted': total_predicted,
            'total_actual': total_actual,
            'mae': mae,
            'rmse': rmse,
            'accuracy': accuracy,
            'me': me,
            'detailed_results': detailed_results
        }

    def parse_json_annotations(self, json_path):
        """解析JSON标注文件"""
        with open(json_path, 'r', encoding='utf-8') as f:
            data = json.load(f)

        image_to_count = {}
        coco_data = None

        if 'images' in data and 'annotations' in data:
            print("解析 COCO/Roboflow 格式...")
            img_id_to_name = {img['id']: os.path.basename(img['file_name']) for img in data['images']}
            ann_counter = Counter(ann['image_id'] for ann in data['annotations'])
            for img_id, cnt in ann_counter.items():
                fname = img_id_to_name.get(img_id)
                if fname:
                    image_to_count[fname] = cnt
            coco_data = data
        elif isinstance(data, dict):
            print("解析简单字典格式...")
            for k, v in data.items():
                fname = os.path.basename(k)
                if fname.lower().endswith(('.jpg', '.jpeg', '.png')) and isinstance(v, (int, float)):
                    image_to_count[fname] = int(v)
        else:
            raise ValueError("不支持的 JSON 格式")

        return image_to_count, coco_data

    def convert_coco_to_yolo(self, coco_data, output_dir, dataset_root_dir):
        """将COCO格式转换为YOLO格式"""
        from sklearn.model_selection import train_test_split

        # 创建目录结构
        paths_to_create = [
            Path(output_dir) / "images" / "train",
            Path(output_dir) / "images" / "val",
            Path(output_dir) / "labels" / "train",
            Path(output_dir) / "labels" / "val"
        ]
        for p in paths_to_create:
            p.mkdir(parents=True, exist_ok=True)

        # 创建图像ID到信息的映射
        img_id_to_info = {img['id']: img for img in coco_data['images']}

        # 所有类别映射到0（蜜蜂）
        cat_id_to_cls = {cat['id']: 0 for cat in coco_data['categories']}

        # 按图像ID分组标注
        anns_by_image = {}
        for ann in coco_data['annotations']:
            img_id = ann['image_id']
            if img_id not in anns_by_image:
                anns_by_image[img_id] = []
            anns_by_image[img_id].append(ann)

        # 分割训练集和验证集
        image_ids = list(anns_by_image.keys())
        train_ids, val_ids = train_test_split(image_ids, test_size=0.2, random_state=42)

        # 处理分割集
        def process_split(ids, img_dest_folder, lbl_dest_folder, split_name):
            copied_count = 0
            for img_id in ids:
                img_info = img_id_to_info.get(img_id)
                if not img_info:
                    continue

                src_img_rel_path = img_info['file_name']
                src_img_path = os.path.join(dataset_root_dir, src_img_rel_path)
                src_img_path = os.path.normpath(src_img_path)

                if not os.path.exists(src_img_path):
                    continue

                dst_img_path = img_dest_folder / os.path.basename(src_img_path)
                try:
                    # 使用硬链接而不是复制以减少I/O开销
                    if os.name == 'nt':  # Windows
                        shutil.copy2(src_img_path, dst_img_path)
                    else:  # Unix-like
                        os.link(src_img_path, dst_img_path)
                    copied_count += 1
                except Exception:
                    # 如果硬链接失败，回退到复制
                    shutil.copy2(src_img_path, dst_img_path)
                    copied_count += 1

                # 创建标签文件
                txt_path = lbl_dest_folder / (Path(dst_img_path).stem + ".txt")
                try:
                    with open(txt_path, 'w') as f:
                        for ann in anns_by_image.get(img_id, []):
                            if 'bbox' not in ann:
                                continue
                            x, y, w, h = ann['bbox']
                            img_width = img_info['width']
                            img_height = img_info['height']
                            if img_width <= 0 or img_height <= 0:
                                continue

                            # 转换为YOLO格式
                            x_center = (x + w / 2) / img_width
                            y_center = (y + h / 2) / img_height
                            w_norm = w / img_width
                            h_norm = h / img_height
                            cls_id = cat_id_to_cls.get(ann['category_id'], 0)

                            # 确保值在有效范围内
                            x_center = max(0.0, min(1.0, x_center))
                            y_center = max(0.0, min(1.0, y_center))
                            w_norm = max(0.0, min(1.0, w_norm))
                            h_norm = max(0.0, min(1.0, h_norm))

                            f.write(f"{cls_id} {x_center:.6f} {y_center:.6f} {w_norm:.6f} {h_norm:.6f}\n")
                except Exception:
                    pass
            print(f"分割集 '{split_name}' 处理完成，成功处理了 {copied_count} 张图片")

        # 处理训练集和验证集
        process_split(train_ids, Path(output_dir) / "images" / "train", Path(output_dir) / "labels" / "train", "train")
        process_split(val_ids, Path(output_dir) / "images" / "val", Path(output_dir) / "labels" / "val", "val")

        # 创建YAML配置文件
        yaml_path = Path(output_dir) / "data.yaml"
        train_path_abs = (Path(output_dir) / "images" / "train").resolve()
        val_path_abs = (Path(output_dir) / "images" / "val").resolve()

        with open(yaml_path, 'w') as f:
            f.write(f"""train: {train_path_abs}
val: {val_path_abs}

nc: 1
names: ['bee']
""")
        print(f"YOLO 数据集配置文件已生成: {yaml_path}")
        return str(yaml_path)

    def get_next_run_name(self, base_path, base_name):
        """获取下一个可用的运行名称"""
        i = 1
        while True:
            run_name = f"{base_name}{i}"
            run_path = os.path.join(base_path, run_name)
            if not os.path.exists(run_path):
                return run_name
            i += 1

    def get_next_output_dir(self, base_path, base_name):
        """获取下一个可用的输出目录"""
        i = 1
        while True:
            output_dir = os.path.join(base_path, f"{base_name}{i}")
            if not os.path.exists(output_dir):
                return output_dir
            i += 1

    def train_yolo_model(self, model_path_or_name, data_yaml_path, project_path):
        """训练YOLO模型 - 使用.pt模型文件进行迁移学习或从预定义模型加载"""
        # 加载模型 (可以是.pt文件路径或模型名称如 'yolov8n.pt')
        model = YOLO(model_path_or_name)

        # --- 修改建议2：调整训练参数以提升效果 ---
        # 1. 增加训练轮数
        epochs = 100  # 修改：从 50 增加到 100
        # 2. 保持图像尺寸不变
        imgsz = 640
        # 3. 保持批次大小不变 (显存控制)
        batch_size = 16
        # 4. 增加早停耐心度以匹配更多 epochs
        patience = 20  # 修改：从 10 增加到 20

        # 5. 调整学习率和优化器参数 (可选，但通常有效)
        optimizer = 'AdamW'  # 保持不变
        lr0 = 0.0005  # 修改：降低初始学习率，适合迁移学习微调
        # 6. 可以尝试稍微增加权重衰减
        weight_decay = 0.001  # 修改：增加权重衰减

        # 7. 确保启用 Warmup (YOLOv8 默认通常会启用，但显式设置更保险)
        warmup_epochs = 3.0  # 默认值通常是 3.0
        warmup_momentum = 0.8  # 默认值通常是 0.8
        warmup_bias_lr = 0.1  # 默认值通常是 0.1

        # --- 其他参数保持不变 ---
        # 获取下一个可用的运行名称
        run_name = self.get_next_run_name(project_path, "bee_detector")
        self.current_run_name = run_name  # 保存当前运行名称供后续使用

        print(f"开始训练... (Epochs: {epochs}, Image Size: {imgsz}, Batch Size: {batch_size})")
        device_to_use = 'cuda' if torch.cuda.is_available() else 'cpu'
        print(f"训练将使用设备: {device_to_use}")

        # 添加延迟以减少初始化时的资源竞争
        time.sleep(2)

        # 训练模型 - 这将根据加载的模型（.pt）进行迁移学习
        results = model.train(
            data=data_yaml_path,
            epochs=epochs,
            imgsz=imgsz,
            batch=batch_size,
            name=run_name,
            project=project_path,
            patience=patience,
            save=True,
            exist_ok=True,
            device=device_to_use,
            verbose=False,
            workers=4,
            optimizer=optimizer,  # 显式指定优化器
            lr0=lr0,  # 修改后的学习率
            weight_decay=weight_decay,  # 修改后的权重衰减
            cos_lr=True,
            close_mosaic=10,
            # 数据增强参数保持不变
            hsv_h=0.015,
            hsv_s=0.7,
            hsv_v=0.4,
            degrees=10.0,
            translate=0.2,
            scale=0.9,
            shear=2.0,
            perspective=0.001,
            flipud=0.5,
            fliplr=0.5,
            mosaic=1.0,
            mixup=0.2,
            copy_paste=0.2,
            # 显式设置 Warmup 参数
            warmup_epochs=warmup_epochs,
            warmup_momentum=warmup_momentum,
            warmup_bias_lr=warmup_bias_lr,
        )

        # 返回训练结果
        return {
            'epochs': epochs,
            'imgsz': imgsz,
            'batch_size': batch_size,
            'device': device_to_use,
            'run_name': run_name,
            'base_model': model_path_or_name,  # 记录用于训练的基础模型
            'lr0': lr0,  # 返回使用的初始学习率
            'weight_decay': weight_decay,  # 返回使用的权重衰减
        }

    def save_best_model(self, project_path):
        """保存最佳模型到项目文件夹"""
        # 查找最佳模型
        model_dir = os.path.join(project_path, self.current_run_name)
        weights_dir = os.path.join(model_dir, 'weights')

        if os.path.exists(weights_dir):
            best_model_path = os.path.join(weights_dir, 'best.pt')
            if os.path.exists(best_model_path):
                # 获取下一个可用的模型文件名
                i = 1
                while True:
                    save_path = os.path.join(project_path, f'best_bee_model{i}.pt')
                    if not os.path.exists(save_path):
                        break
                    i += 1

                # 复制到项目根目录
                shutil.copy(best_model_path, save_path)
                print(f"最佳模型已保存到: {save_path}")


if __name__ == '__main__':
    root = Tk()
    app = BeeDetectionApp(root)
    root.mainloop()





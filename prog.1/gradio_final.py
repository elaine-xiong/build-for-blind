import gradio as gr
import torch
import cv2
import numpy as np
from ultralytics import YOLO
from torchvision import transforms
from PIL import Image
import pandas as pd

# 加载 YOLOv8 目标检测模型
yolo_model = YOLO("yolov8n.pt")  # 你可以换成 yolov8m.pt 或 yolov8l.pt 以提高精度

# 加载 MiDaS 深度估计模型
midas = torch.hub.load("intel-isl/MiDaS", "MiDaS_small", trust_repo=True)
midas.eval()

# 预处理函数
transform = transforms.Compose([
    transforms.Resize((384, 384)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5], std=[0.5]),
])

def estimate_depth(image):
    """ 使用 MiDaS 进行单目深度估计 """
    img = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    img = transform(img).unsqueeze(0)

    with torch.no_grad():
        prediction = midas(img)

    depth_map = prediction.squeeze().numpy()
    depth_map = cv2.normalize(depth_map, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)

    return depth_map

def detect_objects(image):
    """ 使用 YOLO 进行目标检测 """
    results = yolo_model(image)
    return results[0]  # 取第一帧检测结果

def analyze_image(image):
    """ 处理输入图像：深度值分析、目标检测 + 深度排序 """
    # 计算深度图
    depth_map = estimate_depth(image)
    
    # 获取目标检测结果
    results = detect_objects(image)

    # 获取图像的宽高
    depth_h, depth_w = depth_map.shape[:2]

    # 记录所有物体的中心点深度值及其位置
    depth_values = []

    # 获取检测到的物体并进行深度值计算
    for box in results.boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0])  # 获取检测框坐标
        label = results.names[int(box.cls[0])]  # 识别物体类别
        conf = float(box.conf[0])  # 置信度

        # 计算物体中心点的深度值
        center_x, center_y = (x1 + x2) // 2, (y1 + y2) // 2

        # 将中心点坐标转换到深度图尺寸
        center_x_resized = int(center_x * (depth_w / image.shape[1]))
        center_y_resized = int(center_y * (depth_h / image.shape[0]))

        # 防止越界
        center_x_resized = min(max(center_x_resized, 0), depth_w - 1)
        center_y_resized = min(max(center_y_resized, 0), depth_h - 1)

        # 获取深度值
        depth_value = depth_map[center_y_resized, center_x_resized]

        # 将深度值和坐标保存
        depth_values.append((depth_value, (x1, y1, x2, y2), label))

        # 在图像上标注目标
        cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 2)
        text = f"{label}: {depth_value}"
        cv2.putText(image, text, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

    # 按深度值从大到小排序并提取前五大深度值
    depth_values_sorted = sorted(depth_values, key=lambda x: x[0], reverse=True)[:5]

    # 输出前五大的深度值和它们的位置
    top_depth_values = [(label, depth_value, coords) for depth_value, coords, label in depth_values_sorted]

    # 将前五大的深度值生成表格
    df = pd.DataFrame(top_depth_values, columns=["物体类型", "深度值", "坐标"])

    # 显示深度图像
    #return depth_map, image, df.to_html()
    return depth_map, image, f"<h3>距离较近的五个物体</h3>{df.to_html()}"

# Gradio 界面
def create_interface():
    with gr.Blocks() as demo:
        gr.Markdown('<h1 style="text-align: center;">图像深度值分析与目标检测</h1>')
        
        with gr.Row():
            # 上传图像
            img_input = gr.Image(type="numpy", label="上传图像")

        with gr.Row():
            # 显示结果
            depth_map_output = gr.Image(label="深度图像")
            original_output = gr.Image(label="带框和深度值标注的原图像")
            depth_table_output = gr.HTML(label="前五大深度值物体")

        # 按钮触发分析
        analyze_btn = gr.Button("分析图像")

        # 设置按钮和函数的关联
        analyze_btn.click(
            analyze_image, 
            inputs=img_input, 
            outputs=[depth_map_output, original_output, depth_table_output]
        )
    
    return demo

# 启动 Gradio 界面
demo = create_interface()
demo.launch()


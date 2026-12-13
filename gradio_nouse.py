import gradio as gr
from ultralytics import YOLO
import pandas as pd

# 加载 YOLOv8n 模型（使用预训练权重）
model_path = "./pth/yolov8n.pt"
model = YOLO(model_path)

def detect_and_display(image):
    # 将输入图像传递给 YOLO 模型
    results = model(image, conf=0.35)  # 设置置信度阈值
    detections = results[0]  # 获取检测结果

    # 提取类别、置信度
    classes = detections.boxes.cls.cpu().numpy()
    confidences = detections.boxes.conf.cpu().numpy()

    # 分类输出 (列举功能)
    grouped_results = {}
    for cls, conf in zip(classes, confidences):
        class_name = model.names[int(cls)]
        if class_name not in grouped_results:
            grouped_results[class_name] = []
        grouped_results[class_name].append(f"{class_name}: {conf:.2f}")

    # 格式化输出结果 (每个类别单独列举)
    formatted_results = []
    for class_name, conf_list in grouped_results.items():
        formatted_results.append("\n".join(conf_list))
    
    # 将检测结果合并成一个字符串
    listed_results = "\n\n".join(formatted_results)

    # 统计部分：计算每种类别的数量
    class_counts = {class_name: len(conf_list) for class_name, conf_list in grouped_results.items()}
    stats = pd.DataFrame(list(class_counts.items()), columns=["Class", "Count"])

    # 返回列举结果和统计表格
    return listed_results, stats

# 创建 Gradio 界面
with gr.Blocks() as demo:
    gr.Markdown('<h1 style="text-align: center;">Object Detection with YOLOv8n</h1>')
    with gr.Row():
        with gr.Column():
            input_image = gr.Image(type="numpy", label="Upload Image")
            start_button = gr.Button("Start Detection")
        with gr.Column():
            output_text = gr.Textbox(label="Detection Results (Listed)")
    # 添加统计表格
    output_table = gr.DataFrame(headers=["Class", "Count"], label="Detection Statistics")

    # 定义按钮点击行为：检测后更新文本框和表格
    start_button.click(
        detect_and_display, 
        inputs=input_image, 
        outputs=[output_text, output_table]
    )

demo.launch()

import gradio as gr
from ultralytics import YOLO
import pandas as pd
import cv2

# 加载 YOLOv8n 模型（使用预训练权重）
model_path = "./pth/yolov8n.pt"
model = YOLO(model_path) 

def detect_and_display(image):
    # 将输入图像传递给 YOLO 模型
    results = model(image, conf=0.35)  # 设置置信度阈值
    detections = results[0]  # 获取检测结果
    
    # 提取类别、置信度和边界框
    classes = detections.boxes.cls.cpu().numpy()
    confidences = detections.boxes.conf.cpu().numpy()
    
    #分类输出
    #初始化字典
    grouped_results = {}
    for cls, conf in zip(classes, confidences):
        class_name = model.names[int(cls)]
        if class_name not in grouped_results:
            grouped_results[class_name] = []
        grouped_results[class_name].append(f"{class_name}: {conf:.2f}")
    
    #格式化输出结果（每个类别单独列举）
    formatted_results = []
    for class_name, conf_list in grouped_results.items():
        formatted_results.append("\n".join(conf_list))
        
    #将列表各元素间插入两个\n
    listed_results = "\n\n".join(formatted_results)
    
    #创建新字典，统计在grouped_results中每个类别所有数据的长度
    #即为新字典里每个类别的数量
    #创建数据框stats，字典转换为一个列表，分别对应列名
    class_counts = {class_name: len(conf_list) for class_name, conf_list in grouped_results.items()}
    stats = pd.DataFrame(list(class_counts.items()), columns=["Class", "Count"])
    
    return listed_results, stats

#interface不用，系统直接帮你排好
#用block作为demo要自行严谨限定按钮的输入输出事件
with gr.Blocks() as demo:
    gr.Markdown('<h1 style="text-align: center;">Object Detection For Image</h1>')
    #同一个行显示两个列
    with gr.Row():
        with gr.Column():
            input_image = gr.Image(type="numpy", label="Upload Image")
            start_button = gr.Button("Start")
        #ouput_image = gr.Image(type="numpy", label="Annotated Image")
        with gr.Column():
            output_text = gr.Textbox(label="Detected Objects")
    
    #单独开一行
    output_table = gr.Dataframe(headers=["Class","Count"],label="Detection Stats")
    
    start_button.click(
        detect_and_display,
        inputs=input_image,
        outputs=[output_text, output_table])
    
demo.launch()
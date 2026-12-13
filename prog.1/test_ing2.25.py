import os
import configparser
import torch
import pyttsx3
from ultralytics import YOLO
import whisper
from torchvision import transforms
from PIL import Image
import cv2
import pandas as pd
import gradio as gr
from concurrent.futures import ThreadPoolExecutor

# 创建一个线程池，用于管理多个线程
executor = ThreadPoolExecutor(max_workers=5)

# 监测配置文件是否正常
def load_config():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    config_path = os.path.join(script_dir, 'config.ini')

    if not os.path.exists(config_path):
        raise FileNotFoundError(f"配置文件不存在: {config_path}")

    try:
        with open(config_path, 'r', encoding='utf-8') as file:
            content = file.read()
            print("配置文件内容：")
            print(content)
    except UnicodeDecodeError as e:
        raise ValueError(f"无法以 UTF-8 编码读取文件: {e}")

    config = configparser.ConfigParser()
    config.read(config_path, encoding='utf-8')

    if not config.sections():
        raise ValueError("配置文件为空，请检查文件内容。")

    if not config.has_section('models'):
        raise ValueError("配置文件中缺少 [models] 部分，请检查 config.ini 文件。")

    if not config.has_section('gradio'):
        raise ValueError("配置文件中缺少 [gradio] 部分，请检查 config.ini 文件。")

    return config

# 加载模型函数
def load_models(config):
    whisper_model_name = config["models"]["whisper_model"]
    yolo_model_path = config["models"]["yolo_model"]
    midas_model_name = config["models"]["midas_model"]
    
    whisper_model = whisper.load_model(whisper_model_name)  # 语音识别模型
    yolo_model = YOLO(yolo_model_path)  # YOLO 目标检测模型
    midas = torch.hub.load("intel-isl/MiDaS", midas_model_name, trust_repo=True)  # 深度估计模型
    midas.eval()

    return whisper_model, yolo_model, midas

# 加载配置文件
config = load_config()
whisper_model, yolo_model, midas = load_models(config)

# 预处理函数
transform = transforms.Compose([ 
    transforms.Resize((384, 384)), 
    transforms.ToTensor(), 
    transforms.Normalize(mean=[0.5], std=[0.5]), 
])

# 单例模式管理 pyttsx3 实例
class TTSManager:
    def speak(self, text):
        try:
            # 每次都初始化新的引擎，避免重入已启动的事件循环
            engine = pyttsx3.init()
            engine.setProperty('rate', 150)   # 设置语速
            engine.setProperty('volume', 1.0)   # 设置音量
            engine.say(text)
            engine.runAndWait()
        except Exception as e:
            print(f"语音播报出错: {e}")

tts_manager = TTSManager()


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
    return results[0]

def analyze_image(image):
    """ 处理输入图像：深度值分析、目标检测 + 语音播报 """
    #从RGB到BGR格式（OPENCV)默认格式
    image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    depth_map = estimate_depth(image)
    results = detect_objects(image)
    
    #获取深度图的高度、宽度
    depth_h, depth_w = depth_map.shape[:2]
    #初始化空列表储存每个对象的 (深度值, 物体类型, 绘框坐标x1 y1 x2 y2)
    depth_values = []

    # 复制原始图像创建两个副本，分别用于绘制所有框和距离最近物体的框
    all_objects_image = image.copy()
    top5_objects_image = image.copy()

    for box in results.boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        label = results.names[int(box.cls[0])]
        
        # 计算中心点，并映射到深度图的尺寸范围内
        center_x, center_y = (x1 + x2) // 2, (y1 + y2) // 2
        center_x_resized = int(center_x * (depth_w / image.shape[1]))
        center_y_resized = int(center_y * (depth_h / image.shape[0]))
        center_x_resized = min(max(center_x_resized, 0), depth_w - 1)
        center_y_resized = min(max(center_y_resized, 0), depth_h - 1)
        
        depth_value = depth_map[center_y_resized, center_x_resized]
        depth_values.append((depth_value, label, x1, y1, x2, y2))

        # 在 `all_objects_image` 上绘制所有物体
        cv2.rectangle(all_objects_image, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(all_objects_image, f"{label}: {depth_value}", (x1, y1 - 10), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255 , 255), 2)
        #选择绘制框、文字的颜色
        
    # 选取并排列深度值前五近的物体
    depth_values_sorted = sorted(depth_values, key=lambda x: x[0], reverse=True)[:5]
    for _, label, x1, y1, x2, y2 in depth_values_sorted:
        cv2.rectangle(top5_objects_image, (x1, y1), (x2, y2), (200, 0, 200), 2)
        cv2.putText(top5_objects_image, f"{label}", (x1, y1 - 10), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 220, 100), 2)

    # 生成 HTML 表格
    df = pd.DataFrame(depth_values_sorted, columns=["深度值", "物体类型", "x1", "y1", "x2", "y2"])
    detected_objects = [label for _, label, _, _, _, _ in depth_values_sorted]
    
    if detected_objects:
        speech_text = f"分析完成！检测到您附近有以下物体：{', '.join(detected_objects)}。"
    else:
        speech_text = "分析完成！没有检测到明显的物体。"
    
    # 使用线程池提交语音播报任务
    executor.submit(lambda: tts_manager.speak(speech_text))

    return depth_map, cv2.cvtColor(all_objects_image, cv2.COLOR_BGR2RGB), cv2.cvtColor(top5_objects_image, cv2.COLOR_BGR2RGB), f"<h3>距离最近的五个物体</h3>{df.to_html()}", speech_text

def create_interface():
    with gr.Blocks() as demo:
        gr.Markdown('<h1 style="text-align: center;">多模态智能分析</h1>')

        with gr.Row():
            img_input = gr.Image(type="numpy", label="上传图像")
        with gr.Row():
            depth_map_output = gr.Image(label="深度图像")
            depth_table_output = gr.HTML(label="前五大深度值物体")
        with gr.Row():
            original_output = gr.Image(label="带框和深度值标注的原图像")
            top5_objects_output = gr.Image(label="距离最近的五个物体")

        analyze_btn = gr.Button("分析图像并播报")

        analyze_btn.click(analyze_image, inputs=img_input, 
                          outputs=[depth_map_output, original_output, top5_objects_output, depth_table_output])

        demo.queue(max_size=config["gradio"].getint("max_queue_size", fallback=3))

    return demo

demo = create_interface()
demo.launch()

""" def create_interface():
    with gr.Blocks() as demo:
        gr.Markdown('<h1 style="text-align: center;">多模态智能分析</h1>')
        
        with gr.Row():
            img_input = gr.Image(type="numpy", label="上传图像")
        with gr.Row():
            depth_map_output = gr.Image(label="深度图像")
            original_output = gr.Image(label="带框和深度值标注的原图像")
            depth_table_output = gr.HTML(label="前五大深度值物体")
        analyze_btn = gr.Button("分析图像并播报")
        
        analyze_btn.click(analyze_image, inputs=img_input, outputs=[depth_map_output, original_output, depth_table_output])

        demo.queue(max_size=config["gradio"].getint("max_queue_size", fallback=3))  # 使用配置文件中设置的队列大小
        
    return demo

demo = create_interface()
demo.launch()

with gr.Row():
    input_image = gr.Image(type="numpy", label="上传图像")
    with gr.Column():
        depth_map_output = gr.Image(label="深度图像")
        original_output = gr.Image(label="带框和深度值标注的原图像")
    with gr.Column():
        depth_table_output = gr.HTML(label="前五大深度值物体") """
    
"""  with gr.Row():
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
        outputs=[output_text, output_table]) """


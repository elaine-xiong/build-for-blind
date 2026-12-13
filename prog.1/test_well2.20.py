#解决了线程管理的问题，并解决了多线程的死锁问题。子线程的语音播报功能可以重复多次调用
#解决了照片色调问题
#但语音转文字识别存在问题，无法运行
#极大值抑制NMS可以优化
#通信可以实现图片的传出传入

#待优化地方：
#无需检测配置文件是否正常（？）
#增添极大值抑制
#语音转文字部分可以舍去
#添加对最近物体的有框图像
#gradio界面建议转为block自定义界面
#模拟通信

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

def transcribe_and_speak(audio):
    """ 语音转文字并进行语音播报 """
    if audio is None:
        return "请上传音频文件。"
    
    result = whisper_model.transcribe(audio)
    text = result["text"]
    speech_text = f"分析完成！这是我听到的内容：{text}"  
    
    # 使用线程池提交任务，避免阻塞
    executor.submit(lambda: tts_manager.speak(speech_text))
    
    return text + "\n转译已完成"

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
    
    image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    
    depth_map = estimate_depth(image)
    results = detect_objects(image)
    depth_h, depth_w = depth_map.shape[:2]
    depth_values = []
    
    for box in results.boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        label = results.names[int(box.cls[0])]
        center_x, center_y = (x1 + x2) // 2, (y1 + y2) // 2
        center_x_resized = int(center_x * (depth_w / image.shape[1]))
        center_y_resized = int(center_y * (depth_h / image.shape[0]))
        center_x_resized = min(max(center_x_resized, 0), depth_w - 1)
        center_y_resized = min(max(center_y_resized, 0), depth_h - 1)
        depth_value = depth_map[center_y_resized, center_x_resized]
        depth_values.append((depth_value, label))
        cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(image, f"{label}: {depth_value}", (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
    
    depth_values_sorted = sorted(depth_values, key=lambda x: x[0], reverse=True)[:5]
    detected_objects = [label for _, label in depth_values_sorted]
    
    if detected_objects:
        speech_text = f"分析完成！检测到您附近有以下物体：{', '.join(detected_objects)}。"
    else:
        speech_text = "分析完成！没有检测到明显的物体。"
    
    annotated_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    df = pd.DataFrame(depth_values_sorted, columns=["深度值", "物体类型"])

    # 使用线程池提交任务，避免阻塞
    executor.submit(lambda: tts_manager.speak(speech_text))

    return depth_map, annotated_image, f"<h3>距离较近的五个物体</h3>{df.to_html()}", speech_text

def create_interface():
    with gr.Blocks() as demo:
        gr.Markdown('<h1 style="text-align: center;">多模态智能分析</h1>')
        
        with gr.Row():
            audio_input = gr.Audio(type="filepath", label="上传音频进行转录")
            audio_text_output = gr.Textbox(label="转录结果")
        transcribe_btn = gr.Button("转录音频")
        transcribe_btn.click(transcribe_and_speak, inputs=audio_input, outputs=audio_text_output)
        
        with gr.Row():
            img_input = gr.Image(type="numpy", label="上传图像")
        with gr.Row():
            depth_map_output = gr.Image(label="深度图像")
            original_output = gr.Image(label="带框和深度值标注的原图像")
            depth_table_output = gr.HTML(label="前五大深度值物体")
        analyze_btn = gr.Button("分析图像并播报")
        
        analyze_btn.click(analyze_image, inputs=img_input, outputs=[depth_map_output, original_output, depth_table_output])
        analyze_btn.click(transcribe_and_speak, inputs=audio_input, outputs=audio_text_output)

        demo.queue(max_size=config["gradio"].getint("max_queue_size", fallback=3))  # 使用配置文件中设置的队列大小
        
    return demo

demo = create_interface()
demo.launch()
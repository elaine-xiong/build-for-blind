#远程主机强迫关闭现有链接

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
from concurrent.futures import ThreadPoolExecutor
import socket
from io import BytesIO
import numpy as np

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
    depth_map = cv2.resize(depth_map, (image.shape[1], image.shape[0]))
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

# 服务器端处理请求
def handle_client(client_socket):
    try:
        # 接收图像大小
        file_size_bytes = client_socket.recv(4)
        file_size = int.from_bytes(file_size_bytes, byteorder='big')
        print(f"即将接收大小为 {file_size} 字节的图片")

        # 接收图像数据
        received_data = b""
        while len(received_data) < file_size:
            data = client_socket.recv(file_size - len(received_data))
            if not data:
                break
            received_data += data

        # 将字节流转换为图像
        image = Image.open(BytesIO(received_data))
        image = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)

        # 进行分析并返回结果
        depth_map, annotated_image, depth_table, speech_text = analyze_image(image)

        # 将分析结果返回给客户端
        # 返回深度图像
        _, depth_map_encoded = cv2.imencode('.jpg', depth_map)
        depth_map_bytes = depth_map_encoded.tobytes()
        depth_map_size = len(depth_map_bytes)
        client_socket.sendall(depth_map_size.to_bytes(4, byteorder='big'))
        client_socket.sendall(depth_map_bytes)

        # 返回带框标注的图像
        _, annotated_image_encoded = cv2.imencode('.jpg', annotated_image)
        annotated_image_bytes = annotated_image_encoded.tobytes()
        annotated_image_size = len(annotated_image_bytes)
        client_socket.sendall(annotated_image_size.to_bytes(4, byteorder='big'))
        client_socket.sendall(annotated_image_bytes)

        # 返回表格数据
        depth_table_bytes = depth_table.encode()
        depth_table_size = len(depth_table_bytes)
        client_socket.sendall(depth_table_size.to_bytes(4, byteorder='big'))
        client_socket.sendall(depth_table_bytes)

        # 播报结果
        executor.submit(lambda: tts_manager.speak(speech_text))

    except Exception as e:
        print(f"处理连接时出错: {e}")
    finally:
        client_socket.close()

def start_server():
    server_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server_socket.bind(('0.0.0.0', 8888))  # 绑定地址和端口
    server_socket.listen(5)
    print("服务器正在监听...")

    while True:
        client_socket, client_address = server_socket.accept()
        print(f"已连接客户端: {client_address}")
        handle_client(client_socket)

if __name__ == "__main__":
    start_server()
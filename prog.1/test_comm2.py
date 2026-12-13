import os
import configparser
import torch
from ultralytics import YOLO
import whisper
from torchvision import transforms
from PIL import Image
import cv2
import numpy as np
import socket
import pandas as pd
from concurrent.futures import ThreadPoolExecutor

# 创建一个线程池，用于管理多个线程
executor = ThreadPoolExecutor(max_workers=5)

# 加载配置文件
def load_config():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    config_path = os.path.join(script_dir, 'config.ini')

    if not os.path.exists(config_path):
        raise FileNotFoundError(f"配置文件不存在: {config_path}")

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
    
    annotated_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    df = pd.DataFrame(depth_values_sorted, columns=["深度值", "物体类型"])

    return annotated_image, df, detected_objects

def handle_connection(client_socket):
    try:
        # 接收图片大小信息
        file_size_bytes = client_socket.recv(4)
        file_size = int.from_bytes(file_size_bytes, byteorder='big')
        print(f'即将接收大小为 {file_size} 字节的图片')

        # 接收图片数据
        received_data = b''
        while len(received_data) < file_size:
            data = client_socket.recv(file_size - len(received_data))
            if not data:
                break
            received_data += data

        # 将接收到的图片字节流转换为 OpenCV 图像
        img_array = np.frombuffer(received_data, dtype=np.uint8)
        image = cv2.imdecode(img_array, cv2.IMREAD_COLOR)

        # 图像处理（例如目标检测、深度估计等）
        annotated_image, df, detected_objects = analyze_image(image)  # 调用处理函数

        # 将处理后的图像编码为 JPEG 格式字节流
        img_encoded = cv2.imencode('.jpg', annotated_image)
        img_bytes = img_encoded.tobytes()

        # 发送处理后的图像字节流回客户端
        client_socket.send(img_bytes)
        print('已将处理后的图像发送回客户端')

        # 返回检测到的物体列表
        return detected_objects, df.to_html()

    except Exception as e:
        print(f'处理连接时出错: {e}')
    finally:
        client_socket.close()

def start_server():
    server_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server_socket.bind(('0.0.0.0', 8888))
    server_socket.listen(5)
    print("等待客户端连接...")

    while True:
        client_socket, client_address = server_socket.accept()
        print(f"已连接客户端: {client_address}")
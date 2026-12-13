from fastapi import FastAPI, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware
import cv2
import numpy as np
import torch
import whisper
from ultralytics import YOLO
from torchvision import transforms
from PIL import Image
import pandas as pd
import configparser
import os
import uvicorn

# 加载配置和模型
def load_config():
    config = configparser.ConfigParser()
    config_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'config.ini')
    
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"配置文件不存在: {config_path}")

    try:
        with open(config_path, 'r', encoding='utf-8') as file:
            content = file.read()
            print("配置文件内容：")
            print(content)
    except UnicodeDecodeError as e:
        raise ValueError(f"无法以 UTF-8 编码读取文件: {e}")

    config.read(config_path, encoding='utf-8')

    if not config.sections():
        raise ValueError("配置文件为空，请检查文件内容。")

    if not config.has_section('models'):
        raise ValueError("配置文件中缺少 [models] 部分，请检查 config.ini 文件。")

    if not config.has_section('gradio'):
        raise ValueError("配置文件中缺少 [gradio] 部分，请检查 config.ini 文件。")

    return config

config = load_config()
whisper_model = whisper.load_model(config["models"]["whisper_model"])
yolo_model = YOLO(config["models"]["yolo_model"])
midas = torch.hub.load("intel-isl/MiDaS", config["models"]["midas_model"], trust_repo=True)
midas.eval()

app = FastAPI()

# 允许跨域
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

transform = transforms.Compose([
    transforms.Resize((384, 384)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5], std=[0.5]),
])

def process_image(image):
    # 深度估计
    img = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    img = transform(img).unsqueeze(0)
    with torch.no_grad():
        prediction = midas(img)
    depth_map = prediction.squeeze().numpy()
    depth_map = cv2.normalize(depth_map, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)

    # 目标检测
    results = yolo_model(image)
    depth_h, depth_w = depth_map.shape[:2]
    depth_values = []
    
    for box in results[0].boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        label = results[0].names[int(box.cls[0])]
        center_x, center_y = (x1 + x2) // 2, (y1 + y2) // 2
        center_x_resized = int(center_x * (depth_w / image.shape[1]))
        center_y_resized = int(center_y * (depth_h / image.shape[0]))
        center_x_resized = min(max(center_x_resized, 0), depth_w - 1)
        center_y_resized = min(max(center_y_resized, 0), depth_h - 1)
        depth_value = depth_map[center_y_resized, center_x_resized]
        depth_values.append((depth_value, label))

    return depth_map, image, depth_values

@app.post("/analyze")
async def analyze_image(file: UploadFile = File(...)):
    contents = await file.read()
    image = cv2.imdecode(np.frombuffer(contents, np.uint8), cv2.IMREAD_COLOR)
    depth_map, annotated_img, depth_values = process_image(image)
    
    # 生成结果
    depth_values_sorted = sorted(depth_values, key=lambda x: x[0], reverse=True)[:5]
    df = pd.DataFrame(depth_values_sorted, columns=["深度值", "物体类型"])
    
    # 转换图像为bytes
    _, depth_encoded = cv2.imencode('.png', depth_map)
    _, annotated_encoded = cv2.imencode('.png', annotated_img)
    
    return {
        "depth_map": depth_encoded.tobytes(),
        "annotated_image": annotated_encoded.tobytes(),
        "table_html": df.to_html(),
        "speech_text": f"检测到以下物体：{', '.join([x[1] for x in depth_values_sorted])}"
    }

@app.post("/transcribe")
async def transcribe_audio(file: UploadFile = File(...)):
    contents = await file.read()
    result = whisper_model.transcribe(contents)
    return {"text": result["text"]}

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
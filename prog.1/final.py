import warnings
warnings.filterwarnings("ignore", category=FutureWarning)
from ollama import chat
import pyttsx3
import pyaudio
import wave
import os
import numpy as np
from datetime import datetime
import whisper
import gradio as gr
from gtts import gTTS
from deep_translator import GoogleTranslator
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
import jieba
import jieba.posseg as pseg
from pymongo import MongoClient
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from transformers import T5ForConditionalGeneration, T5Tokenizer
import hashlib
import requests
import pymongo
import configparser
import torch
from ultralytics import YOLO
import whisper
from torchvision import transforms
from PIL import Image
import cv2
import pandas as pd
import gradio as gr
from concurrent.futures import ThreadPoolExecutor

# =========== 配置文件加载 ==========
#配置文件的安全保护
def load_config():
    # 获取脚本所在目录路径
    script_dir = os.path.dirname(os.path.abspath(__file__))
    config_path = os.path.join(script_dir, 'config.ini')
    
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"配置文件不存在: {config_path}")
    
    config = configparser.ConfigParser()
    config.read(config_path, encoding='utf-8')
    
    # 检查所有必须的节是否存在
    required_sections = ["General", "MongoDB", "Audio", "Flan - T5", "models", "gradio"]
    for sec in required_sections:
        if sec not in config:
            raise ValueError(f"配置文件中缺少 [{sec}] 部分，请检查 config.ini 文件。")
    return config

config = load_config()

# ========== 读取配置参数 ==========
# [General]
BAIDU_APP_ID = config["General"]["BAIDU_APP_ID"]
BAIDU_SECRET_KEY = config["General"]["BAIDU_SECRET_KEY"]
BAIDU_TRANSLATE_URL = config["General"]["BAIDU_TRANSLATE_URL"]

# [MongoDB]
CONNECTION_STRING = config["MongoDB"]["CONNECTION_STRING"]
DATABASE_NAME = config["MongoDB"]["DATABASE_NAME"]
USER_COLLECTION = config["MongoDB"]["COLLECTION_NAME"]
VOICE_COLLECTION = config["MongoDB"].get("VOICE_COLLECTION_NAME", "voice_responses")

client = pymongo.MongoClient(CONNECTION_STRING)
db = client[DATABASE_NAME]
user_commands_collection = db[USER_COLLECTION]
voice_responses_collection = db[VOICE_COLLECTION]

# [Audio]
# 对于 FORMAT，使用 eval 转换字符串为表达式（请确保配置文件可信）
FORMAT = eval(config["Audio"]["FORMAT"])
CHANNELS = config["Audio"].getint("CHANNELS")
RATE = config["Audio"].getint("RATE")
CHUNK = config["Audio"].getint("CHUNK")
RECORD_SECONDS = config["Audio"].getint("RECORD_SECONDS")
OUTPUT_FOLDER = config["Audio"]["OUTPUT_FOLDER"]

# [Flan - T5]
local_model_dir = config["Flan - T5"]["LOCAL_MODEL_DIR"]
flan_t5_model = T5ForConditionalGeneration.from_pretrained(local_model_dir)
flan_t5_tokenizer = T5Tokenizer.from_pretrained(local_model_dir)

# [models]（模型配置）
whisper_model_name = config["models"].get("whisper_model", "base")
yolo_model_path = config["models"]["yolo_model"]
midas_model_name = config["models"]["midas_model"]

# [gradio]
max_queue_size = config["gradio"].getint("max_queue_size", fallback=3)

# ========== 模型加载 ==========
whisper_model = whisper.load_model(whisper_model_name)
yolo_model = YOLO(yolo_model_path)
midas = torch.hub.load("intel-isl/MiDaS", midas_model_name, trust_repo=True)
midas.eval()
# flan-t5 已在前面加载

# ========== 其他初始化 ==========
#管理音频设备和流
audio_interface = pyaudio.PyAudio()
executor = ThreadPoolExecutor(max_workers=5)

# 图像预处理（用于 MiDaS）
transform = transforms.Compose([
    transforms.Resize((384, 384)),
    transforms.ToTensor(),
    #通道的均值、标准差
    transforms.Normalize(mean=[0.5], std=[0.5]),
])


# ========== 辅助函数 ==========
def save_audio(audio_data, sample_rate, prefix="question"):
    """保存音频文件并返回路径"""
    os.makedirs(OUTPUT_FOLDER, exist_ok=True)
    filename = f"{prefix}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.wav"
    filepath = os.path.join(OUTPUT_FOLDER, filename)
    audio_data = (audio_data * 32767).astype(np.int16)
    audio_bytes = audio_data.tobytes()
    with wave.open(filepath, 'wb') as wf:
        wf.setnchannels(CHANNELS)
        wf.setsampwidth(audio_interface.get_sample_size(FORMAT))
        wf.setframerate(sample_rate)
        wf.writeframes(audio_bytes)
    return filepath

def voice_to_text(audio_path):
    """使用 Whisper 将语音转换为文字"""
    result = whisper_model.transcribe(audio_path)
    return result["text"].strip()

def extract_entities(text):
    """使用 jieba 提取文本中的实体"""
    words = pseg.cut(text)
    return [word for word, flag in words if flag in ['n', 'nr', 'ns', 'nt', 'nz']]

def save_to_db(collection, content):
    """保存内容到 MongoDB（附带实体和时间戳）"""
    data = {"content": content, "entities": extract_entities(content), "timestamp": datetime.now()}
    collection.insert_one(data)

def postprocess_summary(summary):
    """确保摘要至少10个字符"""
    summary = summary.replace('\n', ' ').strip()
    return summary if len(summary) >= 10 else summary + "..."

def summarize_text(text, max_length=50):
    """使用 flan-t5-base 生成摘要"""
    input_text = f"summarize: {text}"
    input_ids = flan_t5_tokenizer.encode(input_text, return_tensors="pt", max_length=512, truncation=True)
    summary_ids = flan_t5_model.generate(input_ids, max_length=max_length, num_beams=4, length_penalty=2.0, early_stopping=True)
    summary = flan_t5_tokenizer.decode(summary_ids[0], skip_special_tokens=True)
    return postprocess_summary(summary)

def translate_to_chinese_baidu(text):
    """使用百度翻译 API 将文本翻译成中文"""
    salt = str(datetime.now().timestamp())
    sign = BAIDU_APP_ID + text + salt + BAIDU_SECRET_KEY
    sign = hashlib.md5(sign.encode('utf-8')).hexdigest()
    params = {
        'q': text,
        'from': 'auto',
        'to': 'zh',
        'appid': BAIDU_APP_ID,
        'salt': salt,
        'sign': sign,
    }
    response = requests.get(BAIDU_TRANSLATE_URL, params=params)
    result = response.json()
    return result['trans_result'][0]['dst'] if 'trans_result' in result else "翻译失败"

def text_to_speech(text, lang="zh"):
    """使用 gTTS 将文本转换为语音文件"""
    tts = gTTS(text=text, lang=lang)
    filename = f"response_{datetime.now().strftime('%Y%m%d_%H%M%S')}.mp3"
    filepath = os.path.join(OUTPUT_FOLDER, filename)
    tts.save(filepath)
    return filepath

# ========== 第一部分：语音视觉问答 ==========
def process_input(audio_data, image_path):
    """
    1. 保存录音并转换为文字
    2. 保存用户问题到数据库
    3. 调用视觉模型（如 llava-phi3，通过 ollama.chat）获取回复
    4. 对回复进行摘要和翻译，并保存到数据库
    5. 返回生成的语音回复文件路径
    """
    sample_rate, audio_arr = audio_data
    question_audio_path = save_audio(audio_arr, sample_rate, prefix="question")
    user_question = voice_to_text(question_audio_path)
    print(f"识别到的问题：{user_question}")
    save_to_db(user_commands_collection, user_question)
    response = chat(
        model='llava-phi3',
        messages=[{"role": "user", "content": user_question, "images": [image_path]}],
    )['message']['content']
    print(f"模型回复：{response}")
    summarized_response = summarize_text(response)
    print(f"精简后的回复：{summarized_response}")
    translated_response = translate_to_chinese_baidu(summarized_response)
    print(f"翻译后的回复：{translated_response}")
    save_to_db(voice_responses_collection, translated_response)
    response_audio_path = text_to_speech(translated_response, lang="zh")
    return response_audio_path

def get_all_user_commands():
    commands = list(user_commands_collection.find({}, {"_id": 0}))
    return pd.DataFrame(commands)

def get_all_voice_responses():
    responses = list(voice_responses_collection.find({}, {"_id": 0}))
    return pd.DataFrame(responses)

def get_user_command_statistics():
    commands = get_all_user_commands()
    entities = commands['entities'].explode()
    stats = entities.value_counts().reset_index()
    stats.columns = ['实体', '频率']
    return stats

def get_voice_response_statistics():
    responses = get_all_voice_responses()
    entities = responses['entities'].explode()
    stats = entities.value_counts().reset_index()
    stats.columns = ['实体', '频率']
    return stats   

# ========== 第二部分：图像分析 ==========
def estimate_depth(image):
    """使用 MiDaS 对图像进行深度估计"""
    # MiDaS 分析单张图像中的像素信息，预测每个像素点的深度值
    img = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    # 批次维度 张量形状变为(1,C,H,W)
    img = transform(img).unsqueeze(0)
    # 禁用梯度计算（反向传播算法的核心部分，计算损失函数相对于模型参数的梯度，更新模型参数，最小化损失）
    # 节省内存加快速度 
    with torch.no_grad():
        prediction = midas(img)
    depth_map = prediction.squeeze().numpy()
    depth_map = cv2.normalize(depth_map, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)
    return depth_map

def detect_objects(image):
    """使用 YOLO 进行目标检测"""
    results = yolo_model(image)
    return results[0]

def analyze_image(image):
    """
    对输入图像进行处理：
      - 深度估计
      - 目标检测
      - 绘制所有检测框及最近五个目标标注
      - 异步语音播报检测结果
    """
    #从RGB到BGR格式（OPENCV)默认格式
    image_bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    depth_map = estimate_depth(image_bgr)
    results = detect_objects(image_bgr)
    #获取深度图的高度宽度
    depth_h, depth_w = depth_map.shape[:2]
    #初始化空列表储存每个对象的 (深度值, 物体类型, 绘框坐标x1 y1 x2 y2)
    depth_values = []
    #生成两个原始图像的副本
    all_objects_image = image_bgr.copy()
    top5_objects_image = image_bgr.copy()
    #绘制包含所有物体的图像
    for box in results.boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        label = results.names[int(box.cls[0])]
        # 计算中心点，并映射到深度图的尺寸范围内
        center_x, center_y = (x1 + x2) // 2, (y1 + y2) // 2
        center_x_resized = int(center_x * (depth_w / image_bgr.shape[1]))
        center_y_resized = int(center_y * (depth_h / image_bgr.shape[0]))
        center_x_resized = min(max(center_x_resized, 0), depth_w - 1)
        center_y_resized = min(max(center_y_resized, 0), depth_h - 1)
        
        depth_value = depth_map[center_y_resized, center_x_resized]
        depth_values.append((depth_value, label, x1, y1, x2, y2))
        #绘制所有被识别到的物体
        cv2.rectangle(all_objects_image, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(all_objects_image, f"{label}: {depth_value}", (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
        #选择绘制框、文字的颜色
        
    # 选取并排列深度值前五近的物体
    depth_values_sorted = sorted(depth_values, key=lambda x: x[0], reverse=True)[:5]
    # 绘制距离最近的五个物体
    for _, label, x1, y1, x2, y2 in depth_values_sorted:
        cv2.rectangle(top5_objects_image, (x1, y1), (x2, y2), (200, 0, 200), 2)
        cv2.putText(top5_objects_image, f"{label}", (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 220, 100), 2)
    
    
    # 将深度值、物体类型、绘框坐标添加到列表中（pandas数据框df）
    df = pd.DataFrame(depth_values_sorted, columns=["深度值", "物体类型", "x1", "y1", "x2", "y2"])
    detected_objects = [label for _, label, _, _, _, _ in depth_values_sorted]
    # 语音文本
    speech_text = f"分析完成！检测到您附近有以下物体：{', '.join(detected_objects)}。" if detected_objects else "分析完成！没有检测到明显的物体。"
    response_audio_path = text_to_speech(speech_text, lang="zh")
    # 后处理：将图像转换为RGB格式
    all_objects_image_rgb = cv2.cvtColor(all_objects_image, cv2.COLOR_BGR2RGB)
    top5_objects_image_rgb = cv2.cvtColor(top5_objects_image, cv2.COLOR_BGR2RGB)
    return depth_map, all_objects_image_rgb, top5_objects_image_rgb, f"<h3>距离最近的五个物体</h3>{df.to_html()}", response_audio_path


# ========== Gradio 界面整合 ==========
def get_all_statistics():
    """获取合并后的统计数据"""
    cmd_stats = get_user_command_statistics()
    res_stats = get_voice_response_statistics()
    cmd_history = get_all_user_commands()
    res_history = get_all_voice_responses()
    return cmd_stats, res_stats, cmd_history, res_history

def get_table_content(evt: gr.SelectData):
    """统一处理表格选择事件"""
    return evt.value.iloc[evt.index[0]]['content']

def create_enhanced_interface():
    with gr.Blocks(theme=gr.themes.Soft(), css=".gradio-container {max-width: 1200px !important}") as demo:
        gr.Markdown("""
        <div style="text-align: center; padding: 20px; background: linear-gradient(45deg, #4CAF50, #2196F3); color: white; border-radius: 10px;">
            <h1>智能多模态交互系统</h1>
            <h3>视觉分析 + 语音交互综合平台</h3>
        </div>
        """)

        with gr.Tabs() as tabs:
            with gr.Tab("🖼️ 视觉深度分析", id=1):
                #上传分析图片
                with gr.Row():
                    img_input = gr.Image(type="numpy", label="上传分析图片", elem_classes="upload-box")
                
                #深度图生成
                with gr.Row():
                    with gr.Column():
                        depth_map_output = gr.Image(label="深度图生成", show_label=True)
                    with gr.Column():
                        depth_table_output = gr.HTML(
                            label="🏷️ 深度特征排行",
                            value="<div style='padding:15px;background:#f5f5f5;border-radius:8px'>等待分析结果...</div>"
                        )
                #原图标注
                with gr.Row():
                    with gr.Column():
                        original_output = gr.Image(label="标注效果预览", show_label=True)
                    with gr.Column():
                        top5_objects_output = gr.Image(label="关键物体聚焦", show_label=True)
                
                with gr.Row():
                    analyze_btn = gr.Button("启动分析", variant="primary")

            with gr.Tab("🎤 智能语音助手", id=2):
                with gr.Row():
                    with gr.Column(scale=1):
                        image_input = gr.Image(label="场景图片上传", type="filepath", elem_classes="upload-box")
                        audio_input = gr.Audio(label="语音输入控制台", sources=["microphone"], type="numpy")
                        with gr.Row():
                            submit_btn = gr.Button("提交查询", variant="primary")
                            stats_btn = gr.Button("数据统计", variant="secondary")
                    with gr.Column(scale=2):
                        audio_output = gr.Audio(label="语音响应输出", autoplay=True, interactive=False)
                        with gr.Accordion("📊 交互数据分析", open=False):
                            with gr.Row():
                                user_command_stats_table = gr.DataFrame(
                                    label="用户指令特征分布",
                                    headers=["实体", "频率"],
                                    datatype=["str", "number"]
                                )
                                voice_response_stats_table = gr.DataFrame(
                                    label="响应内容特征分布",
                                    headers=["实体", "频率"],
                                    datatype=["str","number"]
                                )
                            with gr.Row():
                                with gr.Column():
                                    user_commands_table = gr.DataFrame(
                                        label="指令历史记录",
                                        headers=["内容", "时间"],
                                        interactive=True
                                    )
                                with gr.Column():
                                    voice_responses_table = gr.DataFrame(
                                        label="响应历史记录",
                                        headers=["内容", "时间"],
                                        interactive=True
                                    )
        analyze_btn.click(
            analyze_image,
            inputs=img_input,
            outputs=[depth_map_output, original_output, top5_objects_output, depth_table_output, audio_output]
        )

        submit_btn.click(
            process_input,
            inputs=[audio_input, image_input],
            outputs=audio_output,
        )

        stats_btn.click(
            get_all_statistics,
            outputs=[
                user_command_stats_table,
                voice_response_stats_table,
                user_commands_table,
                voice_responses_table
            ]
        )

        demo.queue(max_size=5)
    
    return demo

demo = create_enhanced_interface()
demo.launch()
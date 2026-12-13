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

# 配置百度翻译API
BAIDU_APP_ID = "20250225002284286"
BAIDU_SECRET_KEY = "bxVtc39WQ9HWCFsKUq_A"
BAIDU_TRANSLATE_URL = "https://fanyi-api.baidu.com/api/trans/vip/translate"

# 连接到MongoDB数据库
client = pymongo.MongoClient('mongodb://localhost:27017/')
db = client['blind_env_db']
# 用户指令集合
user_commands_collection = db['user_commands']
# 语音回复集合
voice_responses_collection = db['voice_responses']

# 初始化语音识别模型
whisper_model = whisper.load_model("base")

# 本地保存的 flan-t5-base 模型路径
local_model_dir = r"C:\Users\34624\Desktop\qichuang2\flan_t5_base_model"

# 加载本地保存的 flan-t5-base 模型和分词器
flan_t5_model = T5ForConditionalGeneration.from_pretrained(local_model_dir)
flan_t5_tokenizer = T5Tokenizer.from_pretrained(local_model_dir)

# 配置参数
FORMAT = pyaudio.paInt16
CHANNELS = 1
RATE = 44100
CHUNK = 1024
RECORD_SECONDS = 5
OUTPUT_FOLDER = "audioway"

# 初始化语音合成
engine = pyttsx3.init()

# 初始化音频输入
audio = pyaudio.PyAudio()

def save_audio(audio_data, sample_rate, prefix="question"):
    """保存音频文件并返回路径"""
    os.makedirs(OUTPUT_FOLDER, exist_ok=True)
    filename = f"{prefix}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.wav"
    filepath = os.path.join(OUTPUT_FOLDER, filename)

    # 将 NumPy 数组转换为字节数据
    audio_data = (audio_data * 32767).astype(np.int16)  # 将浮点数转换为 16 位整数
    audio_bytes = audio_data.tobytes()  # 转换为字节数据

    with wave.open(filepath, 'wb') as wf:
        wf.setnchannels(CHANNELS)
        wf.setsampwidth(audio.get_sample_size(FORMAT))
        wf.setframerate(sample_rate)  # 使用传入的采样率
        wf.writeframes(audio_bytes)  # 写入字节数据

    return filepath

def voice_to_text(audio_path):
    """语音转文字"""
    result = whisper_model.transcribe(audio_path)
    return result["text"].strip()

def extract_entities(text):
    """提取实体"""
    words = pseg.cut(text)
    entities = []
    for word, flag in words:
        if flag in ['n', 'nr', 'ns', 'nt', 'nz']:
            entities.append(word)
    return entities

def save_to_db(collection, content):
    """保存到数据库"""
    entities = extract_entities(content)
    data = {
        "content": content,
        "entities": entities,
        "timestamp": datetime.now()
    }
    collection.insert_one(data)

def summarize_text(text, max_length=50):
    """使用 flan-t5-base 模型精简文本"""
    input_text = f"summarize: {text}"
    input_ids = flan_t5_tokenizer.encode(input_text, return_tensors="pt", max_length=512, truncation=True)

    # 生成摘要
    summary_ids = flan_t5_model.generate(input_ids, max_length=max_length, num_beams=4, length_penalty=2.0, early_stopping=True)
    summary = flan_t5_tokenizer.decode(summary_ids[0], skip_special_tokens=True)

    return postprocess_summary(summary)

def postprocess_summary(summary):
    """对生成的摘要进行后处理，确保至少 10 个字"""
    summary = summary.replace('\n', ' ').strip()  # 去除换行符和前后空格
    if len(summary) < 10:
        summary = summary + "..."  # 如果输出不足10个字，补充省略号
    return summary

def translate_to_chinese_baidu(text):
    """将文本翻译成中文（使用百度翻译）"""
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

    if 'trans_result' in result:
        return result['trans_result'][0]['dst']
    else:
        return "翻译失败"

def text_to_speech(text, lang="zh"):
    """将文字转换为语音并保存为音频文件"""
    tts = gTTS(text=text, lang=lang)
    filename = f"response_{datetime.now().strftime('%Y%m%d_%H%M%S')}.mp3"
    filepath = os.path.join(OUTPUT_FOLDER, filename)
    tts.save(filepath)
    return filepath

def process_input(audio_data, image_path):
    """处理用户输入并生成语音回答"""
    # 提取音频数据和采样率
    sample_rate, audio_data = audio_data

    # 保存用户语音问题
    question_audio_path = save_audio(audio_data, sample_rate, prefix="question")

    # 语音转文字
    user_question = voice_to_text(question_audio_path)
    print(f"识别到的问题：{user_question}")

    # 将问题保存到数据库
    save_to_db(user_commands_collection, user_question)

    # 调用视觉模型
    response = chat(
        model='llava-phi3',
        messages=[{"role": "user", "content": user_question, "images": [image_path]}],
    )['message']['content']

    print(f"模型回复：{response}")

    # 使用 flan-t5-base 精简输出文本
    summarized_response = summarize_text(response)
    print(f"精简后的回复：{summarized_response}")

    # 将回答翻译为中文（使用百度翻译）
    translated_response = translate_to_chinese_baidu(summarized_response)
    print(f"翻译后的回复：{translated_response}")

    # 将翻译后的回答保存到数据库
    save_to_db(voice_responses_collection, translated_response)

    # 将翻译后的回答转换为语音
    response_audio_path = text_to_speech(translated_response, lang="zh")
    return response_audio_path

# 定义函数
def get_all_user_commands():
    """从数据库中获取所有用户指令"""
    commands = list(user_commands_collection.find({}, {"_id": 0}))
    return pd.DataFrame(commands)

def get_all_voice_responses():
    """从数据库中获取所有语音回复"""
    responses = list(voice_responses_collection.find({}, {"_id": 0}))
    return pd.DataFrame(responses)

def get_user_command_statistics():
    """获取用户指令实体频率统计"""
    commands = get_all_user_commands()
    entities = commands['entities'].explode()
    entity_counts = entities.value_counts().reset_index()
    entity_counts.columns = ['实体', '频率']
    return entity_counts

def get_voice_response_statistics():
    """获取语音回复实体频率统计"""
    responses = get_all_voice_responses()
    entities = responses['entities'].explode()
    entity_counts = entities.value_counts().reset_index()
    entity_counts.columns = ['实体', '频率']
    return entity_counts

# Gradio 界面
with gr.Blocks() as demo:
    gr.Markdown("## 🎤 智能视觉语音助手")

    with gr.Row():
        image_input = gr.Image(label="上传图片", type="filepath")
        audio_input = gr.Audio(label="录制语音", sources=["microphone"], type="numpy")

    with gr.Row():
        submit_btn = gr.Button("提交")
        stats_btn = gr.Button("查看统计")

    audio_output = gr.Audio(label="语音回复", autoplay=True)

    with gr.Row():
        user_command_stats_table = gr.DataFrame(label="用户指令实体频率")
        voice_response_stats_table = gr.DataFrame(label="语音回复实体频率")

    with gr.Row():
        user_commands_table = gr.DataFrame(label="用户指令记录")
        voice_responses_table = gr.DataFrame(label="语音回复记录")

    with gr.Row():
        user_command_content = gr.Textbox(label="用户指令内容")
        voice_response_content = gr.Textbox(label="语音回复内容")

    submit_btn.click(
        process_input,
        inputs=[audio_input, image_input],
        outputs=audio_output
    )

    stats_btn.click(
        lambda: (get_user_command_statistics(), get_voice_response_statistics(), get_all_user_commands(), get_all_voice_responses()),
        outputs=[user_command_stats_table, voice_response_stats_table, user_commands_table, voice_responses_table]
    )

    user_commands_table.select(
        lambda evt: evt.iloc[evt.index[0]]['content'],
        inputs=user_commands_table,
        outputs=user_command_content
    )

    voice_responses_table.select(
        lambda evt: evt.iloc[evt.index[0]]['content'],
        inputs=voice_responses_table,
        outputs=voice_response_content
    )

if __name__ == "__main__":
    # 启动 Gradio 应用
    demo.launch(share=False)
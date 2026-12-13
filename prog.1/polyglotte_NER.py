from langdetect import detect
from transformers import pipeline

# 翻译流水线：这里以英语和中文为例，实际可扩展更多语言
en_to_zh = pipeline("translation", model="Helsinki-NLP/opus-mt-en-zh")
zh_to_en = pipeline("translation", model="Helsinki-NLP/opus-mt-zh-en")

# 加载中文NER模型
ner_pipeline = pipeline("ner", model="hfl/chinese-bert-wwm-ext", tokenizer="hfl/chinese-bert-wwm-ext")

def process_voice_command_with_keywords(text_command):
    """
    利用关键词和NER解析中文指令。
    这里支持搜索类和监测类关键词。
    """
    # 使用NER提取实体
    entities = ner_pipeline(text_command)
    
    # 定义关键词集合
    search_keywords = {"寻找", "找到", "某样物体"}
    detection_keywords = {"监测", "检测", "看看", "观察", "周围环境", "环境", "这里"}
    
    command_type = "unknown"
    if any(keyword in text_command for keyword in search_keywords):
        command_type = "search"
    elif any(keyword in text_command for keyword in detection_keywords):
        command_type = "detection"
        
    # 构造返回结果（可以根据需要扩展更多信息）
    return {
        "command_type": command_type,
        "entities": entities,
        "output_message": f"解析出的指令类型为：{command_type}"
    }

def process_multilingual_command(text_command):
    """
    多语言处理流程：
      1. 检测输入语言。
      2. 如果不是中文，则翻译成中文。
      3. 使用中文的命令解析逻辑。
      4. 将结果翻译回原始语言（如果需要）。
    """
    try:
        lang = detect(text_command)
    except Exception as e:
        lang = "zh"  # 检测失败则默认中文

    # 如果输入不是中文，翻译为中文
    if lang != "zh":
        translated = en_to_zh(text_command)[0]['translation_text']
        text_command_zh = translated
    else:
        text_command_zh = text_command

    # 使用中文解析指令
    result = process_voice_command_with_keywords(text_command_zh)

    # 将输出消息翻译回原始语言（如果不是中文）
    output_message = result["output_message"]
    if lang != "zh":
        output_message = zh_to_en(output_message)[0]['translation_text']
        result["output_message"] = output_message

    result["detected_language"] = lang
    return result

# 示例调用
if __name__ == "__main__":
    # 假设用户以英语发出指令
    sample_command = "Please help me find an object in front of me"
    result = process_multilingual_command(sample_command)
    print("解析结果：", result)

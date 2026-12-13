import whisper
import pyttsx3
# 加载预训练模型
model = whisper.load_model("base")  # 可以根据需求选择不同的模型：tiny, base, small, medium, large

# 加载并转录音频
result = model.transcribe(audio = r'D:\vscode python\test\ttt.mp3')
pt = pyttsx3.init()
pt.say(result["text"])
pt.runAndWait()
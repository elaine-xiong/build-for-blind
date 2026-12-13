from ultralytics import YOLO

# 加载预训练的YOLOv8小模型
model = YOLO('./pth/yolov8m.pt')

# 导出为ONNX格式
model.export(format='onnx')
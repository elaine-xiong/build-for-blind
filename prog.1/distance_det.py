import torch
import cv2
import numpy as np
from ultralytics import YOLO
from torchvision import transforms
from PIL import Image

# 加载 YOLOv8 目标检测模型
yolo_model = YOLO("yolov8n.pt")  # 你可以换成 yolov8m.pt 或 yolov8l.pt 以提高精度

# 加载 MiDaS 深度估计模型
midas = torch.hub.load("intel-isl/MiDaS", "MiDaS_small", trust_repo=True)
midas.eval()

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
    return results[0]  # 取第一帧检测结果

def process_image(image_path):
    """ 处理输入图像：目标检测 + 深度估计 + 距离计算 """
    image = cv2.imread(image_path)

    # 计算深度图
    depth_map = estimate_depth(image)
    depth_h, depth_w = depth_map.shape[:2]  # 获取深度图尺寸

    # 获取目标检测结果
    results = detect_objects(image)

    # 计算深度图缩放比例
    scale_x = depth_w / image.shape[1]  # 宽度缩放
    scale_y = depth_h / image.shape[0]  # 高度缩放

    # 获取检测到的物体
    for box in results.boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0])  # 获取检测框坐标
        label = results.names[int(box.cls[0])]  # 识别物体类别
        conf = float(box.conf[0])  # 置信度

        # 计算物体中心点的深度值
        center_x, center_y = (x1 + x2) // 2, (y1 + y2) // 2

        # 将中心点坐标转换到深度图尺寸
        center_x_resized = int(center_x * scale_x)
        center_y_resized = int(center_y * scale_y)

        # 防止越界
        center_x_resized = min(max(center_x_resized, 0), depth_w - 1)
        center_y_resized = min(max(center_y_resized, 0), depth_h - 1)

        # 获取深度值
        distance = depth_map[center_y_resized, center_x_resized]

        # 在图像上标注目标
        cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 2)
        text = f"{label}: {distance:.1f}"
        cv2.putText(image, text, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

    # 显示结果
    cv2.imshow("Detected Objects", image)
    cv2.imshow("Depth Map", depth_map)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

# 运行
process_image(r"test\0823.jpg_wh860.jpg")
#确保图片路径正确
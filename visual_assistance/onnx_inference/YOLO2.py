import onnxruntime
import cv2
import numpy as np

# 加载onnx模型，开启推理会话
ort_session = onnxruntime.InferenceSession("./pth/yolov8n.onnx")

# 读取图片
img_path = "./pics/wxpic.jpg"
img = cv2.imread(img_path)
if img is None:
    print(f"Error: Unable to read image from {img_path}")
    exit()

img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

# 根据模型输入调整图片尺寸
img_resized = cv2.resize(img_rgb, (640, 640))
scale_x = img_resized.shape[1] / img.shape[1]
scale_y = img_resized.shape[0] / img.shape[0]

# 归一化并调整维度
img_normalized = img_resized / 255.0
img_input = np.expand_dims(img_normalized, axis=0).astype(np.float32)
img_input = np.transpose(img_input, (0, 3, 1, 2))

# 推理
ort_inputs = {'images': img_input}
ort_outputs = ort_session.run([], ort_inputs)
ort_output = ort_outputs[0]
ort_output = np.transpose(ort_output, (0, 2, 1))

# 提取预测类别和置信度
pred_class = ort_output[0][..., 4:]
pred_conf = pred_class.max(axis=-1)
pred_cls = pred_class.argmax(axis=-1)
pred_boxes = ort_output[0][..., :4]

# 置信度阈值过滤
confidence_threshold = 0.35
mask = pred_conf > confidence_threshold
print(mask)
filtered_boxes = pred_boxes[mask]
filtered_confs = pred_conf[mask]
filtered_clss = pred_cls[mask]

# 将中心点坐标转换为左上角和右下角坐标
boxes_xyxy = np.zeros_like(filtered_boxes)
boxes_xyxy[:, 0] = filtered_boxes[:, 0] - filtered_boxes[:, 2] / 2
boxes_xyxy[:, 1] = filtered_boxes[:, 1] - filtered_boxes[:, 3] / 2
boxes_xyxy[:, 2] = filtered_boxes[:, 0] + filtered_boxes[:, 2] / 2
boxes_xyxy[:, 3] = filtered_boxes[:, 1] + filtered_boxes[:, 3] / 2

# 调整到原始图像尺寸
boxes_xyxy[:, [0, 2]] /= scale_x
boxes_xyxy[:, [1, 3]] /= scale_y

# 应用NMS
iou_threshold = 0.45
indices = cv2.dnn.NMSBoxes(boxes_xyxy.tolist(), filtered_confs.tolist(), score_threshold=confidence_threshold, nms_threshold=iou_threshold)

# 可视化结果
for i in indices.flatten():
    x1, y1, x2, y2 = boxes_xyxy[i].astype(int)
    conf = filtered_confs[i]
    clss = filtered_clss[i]
    color = (0, 255, 0)  # 绿色框
    cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
    label = f"{clss}:{conf:.2f}"
    cv2.putText(img, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)

# 显示结果
cv2.imshow('Detection Result', img)
cv2.waitKey(0)
cv2.destroyAllWindows()
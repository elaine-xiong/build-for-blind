import onnxruntime
import cv2
import numpy as np
import torch
#加载onnx模型，开启推理会话
ort_session = onnxruntime.InferenceSession("./pth/yolov8s.onnx")
#print(ort_session)
#读取摄像头
#cap = cv2.VideoCapture(0)
#若摄像头带红外摄像头, 0可能代表红外摄像头
cap = cv2.VideoCapture('./video/video5.mp4')
while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break
    img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    #根据模型输入调整图片尺寸
    img_resized = cv2.resize(img, (640,640))
    #根据netron输入输出，发现输出格式中将通道数提前，则图片尚未调整完
    #同时对图片进行处理后，框的存在范围上限仍然是原图尺寸，此时需要记录缩放因子方便后续调整
    scale_x = img_resized.shape[1] / img.shape[1]
    scale_y = img_resized.shape[0] / img.shape[0]
    #print(scale_x,scale_y)

    #进行归一化
    img_normalized = img_resized / 255.0

    img_input = np.expand_dims(img_normalized, axis=0).astype(np.float32)
    #print(img1.shape)
    #调整到和netron里一致的维度
    img_input = np.transpose(img_input,(0,3,1,2))
    #print(img1.shape)
    #调整格式
    #img1 = img1.astype(np.float32)

    ort_inputs = {'images':img_input}
    ort_outputs = ort_session.run([], ort_inputs)
    ort_output = ort_outputs[0]
    print(ort_output[0][0].shape)
    #print('no_transpose:',ort_output.shape)
    #ouput尺寸为1*84*8400（基于coco数据库）
    #倘若自己训练目标检测网络，如果有十个分类，则变为1*（4+10）*8400
    #其中size为4，则代表框的尺寸坐标x1,y1,x2,y2;其余为类别置信度
    ort_output = np.transpose(ort_output,(0,2,1))
    print('transpose:',ort_output.shape)

    #提取预测类别和置信度
    pred_class = ort_output[0][...,4:]
    print(pred_class.shape)
    pred_conf =  np.max(pred_class, axis=-1)
    pred = np.insert(ort_output[0], 4, pred_conf, axis=-1)
    #预测值小的置信度被抑制
    confidence_threshold = 0.35
    box = pred[pred[...,4] > confidence_threshold]
    print("box:",box.shape)
    #trycatch处理

    #提取所有不同类别
    #取最大值的下标
    cls = [int(np.argmax(b[5:]))for b in box]
    total_cls = list(set(cls))
    print("total_cls:",total_cls)

    class_names = [
        'person', 'bicycle', 'car', 'motorcycle', 'airplane', 'bus', 'train', 'truck', 'boat', 'traffic light',
        'fire hydrant', 'stop sign', 'parking meter', 'bench', 'bird', 'cat', 'dog', 'horse', 'sheep', 'cow',
        'elephant', 'bear', 'zebra', 'giraffe', 'backpack', 'umbrella', 'handbag', 'tie', 'suitcase', 'frisbee',
        'skis', 'snowboard', 'sports ball', 'kite', 'baseball bat', 'baseball glove', 'skateboard', 'surfboard',
        'tennis racket', 'bottle', 'wine glass', 'cup', 'fork', 'knife', 'spoon', 'bowl', 'banana', 'apple',
        'sandwich', 'orange', 'broccoli', 'carrot', 'hot dog', 'pizza', 'donut', 'cake', 'chair', 'couch',
        'potted plant', 'bed', 'dining table', 'toilet', 'tv', 'laptop', 'mouse', 'remote', 'keyboard', 'cell phone',
        'microwave', 'oven', 'toaster', 'sink', 'refrigerator', 'book', 'clock', 'vase', 'scissors', 'teddy bear',
        'hair drier', 'toothbrush'
    ]

    #遍历所有不同类别
    for clss in total_cls:
        cls_box = []
        for b in box:
            if int(np.argmax(b[5:])) == clss:
                #调整监测框坐标到原始图像尺寸
                x,y,w,h,conf = b[0], b[1], b[2], b[3], b[4] #b[4]插入最大置信度
                x,y,w,h = x/scale_x, y/scale_y, w/scale_x, h/scale_y
                cls_box.append([x,y,w,h,conf,clss])
        #print(cls_box[:10])

        #转换为numpy数组方便后续处理
        cls_box = np.array(cls_box)
        #按置信度降序排列
        sorted_cls_box = cls_box[cls_box[:,4].argsort()[::-1]]
        #执行非极大值抑制(NMS)
        nms_res = cv2.dnn.NMSBoxes(sorted_cls_box[:,:4], sorted_cls_box[:,4], 0.3, 0.4)
        if len(nms_res) > 0:
            for i in nms_res.flatten():
                x,y,w,h = sorted_cls_box[i, 0],sorted_cls_box[i, 1],sorted_cls_box[i, 2],sorted_cls_box[i, 3]
                x1,y1 = int(x-w/2), int(y-h/2)
                x2,y2 = int(x+w/2), int(y+h/2)
                cv2.rectangle(img, (x1,y1), (x2,y2), (0,255,255), 2)
                #获取类别和置信度
                class_name = class_names[int(sorted_cls_box[i, 5])]
                confidence = sorted_cls_box[i, 4]
                label = f"{class_name}: {confidence:.2f}"
                # 在检测框上方显示类别和置信度
                cv2.putText(img, label, (x1, y1-5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
            
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    display_scale = 0.5  # 例如缩小到原图的50%
    display_width = int(img.shape[1] * display_scale)
    display_height = int(img.shape[0] * display_scale)
    img_display = cv2.resize(img, (display_width, display_height))

    cv2.imshow('Detection Result',img_display)

cap.release()
cv2.waitKey(0)
cv2.destroyAllWindows


# Run inference on an image
results = model(img , device = "cpu")  # results list

# View results
#把每一个框摘出来
for r in results:
    for bbox in r.boxes:
        # print(bbox.xyxy)
        x1,y1,x2,y2 = bbox.xyxy[0]
        print(int(x1),int(y1),int(x2),int(y2))
        cv2.rectangle(img,(int(x1),int(y1)),(int(x2),int(y2)),(0,255,0),2)
        #拿到坐标点，画框

cv2.imshow()
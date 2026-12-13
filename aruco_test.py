#!/usr/bin/env python3
import cv2
import cv2.aruco as aruco

def main():
    # 初始化摄像头 (设备号 0)
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("无法打开摄像头")
        return

    # 选择 ArUco 字典, 这里使用 DICT_4X4_50，可根据使用的标记类型进行调整
    aruco_dict = aruco.getPredefinedDictionary(aruco.DICT_4X4_50)
    parameters = aruco.DetectorParameters()

    while True:
        ret, frame = cap.read()
        if not ret:
            print("无法读取摄像头画面")
            break

        # 转换为灰度图像便于检测
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # 检测 ArUco 标记
        corners, ids, rejected = aruco.detectMarkers(gray, aruco_dict, parameters=parameters)

        if ids is not None:
            # 绘制检测到的标记框和标记 id
            frame = aruco.drawDetectedMarkers(frame, corners, ids)
            # 输出检测到的标记ID信息
            print("检测到的标记ID:", ids.flatten())
        else:
            print("未检测到标记")

        # 显示检测结果
        cv2.imshow("Aruco Marker Detection", frame)

        # 按 'q' 键退出
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == '__main__':
    main()

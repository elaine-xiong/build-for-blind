import socket
import os
from PIL import Image
from io import BytesIO
import tkinter as tk
from tkinter import Label
from PIL import ImageTk

def handle_connection(client_socket):
    try:
        # 接收图片大小信息
        file_size_bytes = client_socket.recv(4)
        file_size = int.from_bytes(file_size_bytes, byteorder='big')
        print(f'即将接收大小为 {file_size} 字节的图片')

        # 接收图片数据
        received_data = b''
        while len(received_data) < file_size:
            data = client_socket.recv(file_size - len(received_data))
            if not data:
                break
            received_data += data

        # 将接收到的图片字节流转换为 PIL 图像
        image = Image.open(BytesIO(received_data))

        # 弹出显示图像
        display_image(image)

        # 将字节流发送回客户端
        client_socket.send(received_data)
        print('已将图片字节流发送回客户端')

    except Exception as e:
        print(f'处理连接时出错: {e}')
    finally:
        client_socket.close()

def display_image(image):
    # 创建一个 Tkinter 窗口
    root = tk.Tk()
    root.title("接收到的图片")

    # 将 PIL 图像转换为 Tkinter 兼容的格式
    tk_image = ImageTk.PhotoImage(image)

    # 创建一个标签来显示图像
    label = Label(root, image=tk_image)
    label.image = tk_image  # 保持对图像的引用，防止被垃圾回收
    label.pack()

    # 运行 Tkinter 主循环
    root.mainloop()

def start_server():
    server_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server_address = ('0.0.0.0', 8888)
    server_socket.bind(server_address)
    server_socket.listen(5)
    print('服务器已启动，正在监听端口8888...')

    while True:
        client_socket, client_address = server_socket.accept()
        print(f'接受来自 {client_address} 的连接')
        handle_connection(client_socket)

if __name__ == '__main__':
    start_server()
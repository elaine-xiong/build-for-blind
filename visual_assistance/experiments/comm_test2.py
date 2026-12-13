import socket
import os
def send_image():
    client_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    client_socket.connect(('192.168.137.212', 8888))

    try:
        # 假设这里有一张图片，以二进制模式打开
        with open(r'test\2.jpg', 'rb') as f:
            image_data = f.read()
            file_size = len(image_data)
            # 先发送图片大小信息（4个字节）
            client_socket.send(file_size.to_bytes(4, byteorder='big'))
            # 发送图片数据
            client_socket.send(image_data)

            # 接收服务端返回的图片字节流
            received_data = client_socket.recv(file_size)
            print('已接收服务端返回的图片字节流')
    except Exception as e:
        print(f'发送图片时出错: {e}')
    finally:
        client_socket.close()
if __name__ == '__main__':
    send_image()
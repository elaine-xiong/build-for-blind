from DataRead import MyData
from LeNet_net import LeNet
import torch
import cv2

import torch.nn as nn
import torchvision.transforms as transform
from torch.utils.data import DataLoader
from tqdm import tqdm

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
my_label = {"crack":0,"empty":1,"good":2}
#权重文件加载
#加载模型结构和参数
#net = torch.load('./pth/lenet241210.pth')
#net = net.to(device)
#加载模型参数
net = LeNet()
state_dict = torch.load('./pth/lenet241210_para.pth')
net.load_state_dict(state_dict['model'])

# 根据训练模型的输入维度进行预测
test_img = cv2.imread(r'data\egg_info\eggs\train\crack\2023-04-09 21_17_54.135702.jpg')
print(test_img.shape)
test_img = cv2.resize(test_img,(224,224))
print(test_img.shape)
test_img = torch.from_numpy(test_img)
test_img = test_img.view(3,224,224)
print(test_img.shape)
test_img = torch.unsqueeze(test_img,0).type(torch.float32)
res_img = net(test_img)
print(res_img)

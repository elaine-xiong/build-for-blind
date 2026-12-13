import torch.nn as nn
import torch.nn.functional as F

class LeNet(nn.Module):
    def __init__(self):
        super(LeNet, self).__init__()
        #3通道输入（RGB），32输出，5*5卷积核（越大感受野越大，捕捉内部相关性，算力要求高）
        #增加深度弥补小卷积的感受野不足
        self.conv1 = nn.Conv2d(3, 32, 5)
        self.pool1 = nn.MaxPool2d(2, 2)
        self.conv2 = nn.Conv2d(32, 16, 5)
        self.pool2 = nn.MaxPool2d(2, 2)
        self.conv3 = nn.Conv2d(16, 8, 4)
        self.pool3 = nn.MaxPool2d(2, 2)
        # OH = (H-FH+2P)/S+1
        # OW = (W-FW+2P)/S+1
        #输出通道八张图片
        self.fc1   = nn.Linear(8*25*25, 120)
        #一个像素点一个神经元，输出八张线性排列的25*25的图片转为神经元
        self.fc2   = nn.Linear(120, 84)
        self.fc3   = nn.Linear(84, 3)
        #输入一定3个（RGB）
        
    def forward(self, x):
        x = self.pool1(F.relu(self.conv1(x)))
        #卷积+池化（减少数据维度降低计算复杂度）
        x = self.pool2(F.relu(self.conv2(x)))
        x = self.pool3(F.relu(self.conv3(x)))
        #深度堆叠模型性能可能下降
        x = x.view(-1, 8*25*25)
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = self.fc3(x)
        return x
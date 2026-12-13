#卷积层、非线性激活函数、池化层、全连接层、输出层、损失函数
#以下是VGG16的层结构：
# 卷积块1 两个 3×3 卷积层，卷积核数为64。
# 卷积块2 两个 3×3 卷积层，卷积核数为128。
# 卷积块3 三个3×3 卷积层，卷积核数为256。
# 卷积块4 三个 3×3 卷积层，卷积核数为512。
# 卷积块5 三个 3×3 卷积层，卷积核数为512。
# 全连接层 两个全连接层（4096个神经元） 一个全连接层用于分类输出。
import torch
import torch.nn as nn
import torch.nn.functional as F
def validate_input(x):
    if not isinstance(x, torch.Tensor):
        raise ValueError("Input must be a torch.Tensor")
    if len(x.shape) != 4:
        raise ValueError("Input tensor must have 4 dimensions (batch_size, channels, height, width)")

# def apply_conv_block(x, conv1, conv2, pool):
#     x = F.relu(conv1(x))
#     x = F.relu(conv2(x))
#     x = pool(x)
#     return x

# def apply_conv_block_3(x, conv1, conv2, conv3, pool):
#     x = F.relu(conv1(x))
#     x = F.relu(conv2(x))
#     x = F.relu(conv3(x))
#     x = pool(x)
#     return x

class VGG16(nn.Module):
    def __init__(self):
        super(VGG16, self).__init__()
        self.conv1_1 = nn.Conv2d(3, 64, 3)
        self.conv1_2 = nn.Conv2d(64, 64, 3)
        self.pool1 = nn.MaxPool2d(2, 2)
        
        self.conv2_1 = nn.Conv2d(64, 128, 3)
        self.conv2_2 = nn.Conv2d(128, 128, 3)
        self.pool2 = nn.MaxPool2d(2, 2)
        
        self.conv3_1 = nn.Conv2d(128, 256, 3)
        self.conv3_2 = nn.Conv2d(256, 256, 3)
        self.conv3_3 = nn.Conv2d(256, 256, 3)
        self.pool3 = nn.MaxPool2d(2, 2)
        
        self.conv4_1 = nn.Conv2d(256, 512, 3)
        self.conv4_2 = nn.Conv2d(512, 512, 3)
        self.conv4_3 = nn.Conv2d(512, 512, 3)
        self.pool4 = nn.MaxPool2d(2, 2)
        
        self.conv5_1 = nn.Conv2d(512, 512, 3)
        self.conv5_2 = nn.Conv2d(512, 512, 3)
        self.conv5_3 = nn.Conv2d(512, 512, 3)
        self.pool5 = nn.MaxPool2d(2, 2)
        #定义了三个全连接层
        self.fc1 = nn.Linear(512, 4096)##
        self.fc2 = nn.Linear(4096,4096)
        self.fc3 = nn.Linear(4096, 3)  
          
    def forward(self, x):
        x = F.relu(self.conv1_1(x))
        x = F.relu(self.conv1_2(x))
        x = self.pool1(x)
        
        x = F.relu(self.conv2_1(x))
        x = F.relu(self.conv2_2(x))
        x = self.pool2(x)
        
        x = F.relu(self.conv3_1(x))
        x = F.relu(self.conv3_2(x))
        x = F.relu(self.conv3_3(x))
        x = self.pool3(x)
        
        x = F.relu(self.conv4_1(x))
        x = F.relu(self.conv4_2(x))
        x = F.relu(self.conv4_3(x))
        x = self.pool4(x)
        
        x = F.relu(self.conv5_1(x))
        x = F.relu(self.conv5_2(x))
        x = F.relu(self.conv5_3(x))
        x = self.pool5(x)
        # validate_input(x)
        
        # x = apply_conv_block(x, self.conv1_1, self.conv1_2, self.pool1)
        # x = apply_conv_block(x, self.conv2_1, self.conv2_2, self.pool2)
        # x = apply_conv_block_3(x, self.conv3_1, self.conv3_2, self.conv3_3, self.pool3)
        # x = apply_conv_block_3(x, self.conv4_1, self.conv4_2, self.conv4_3, self.pool4)
        # x = apply_conv_block_3(x, self.conv5_1, self.conv5_2, self.conv5_3, self.pool5)
        
        x = x.view(x.size(0), -1)
        #展平为二维张量
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = self.fc3(x)
        return x

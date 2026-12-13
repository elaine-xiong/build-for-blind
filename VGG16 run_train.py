from DataRead import MyData
from VGG16_net import VGG16 
import torch
import torch.nn as nn
import torchvision.transforms as transform
from torch.utils.data import DataLoader
from datetime import datetime
from tqdm import tqdm
# from torchvision.models import VGG16

device = torch.device("cuda:0" if torch.cuda.is_available()else "cpu")
print(device)
# 定义标签映射字典
my_label = {"crack":0,"empty":1,"good":2}
# 定义数据预处理方法
transformer = transform.Compose(
    [transform.ToTensor(),#要求进入图片为tensor类型
     transform.Resize([224,224]),
     transform.RandomHorizontalFlip(),
     transform.RandomVerticalFlip(),
     transform.RandomRotation(180),
     transform.RandomResizedCrop(224),
     transform.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1)
])
valid_transformer = transform.Compose([transform.ToTensor(),
    transform.Resize([224,224]) ])

# 创建训练集和验证集数据加载器
train_data = MyData(r'./data/egg_info/eggs/train/',my_label,transform=transformer)
valid_data = MyData(r'./data/egg_info/eggs/test/',my_label,transform=transformer)

# 创建网络和优化器
net = VGG16()
# #weights = torch.load("./pth/resnet50-0676ba61.pth")
# #net.load_state_dict(weights)
# #冻结resnet50的参数
# freeze = True
# print("Now is freezing the network")
# if freeze:
#     for param in net.parameters():
#         if param.requires_grad:
#             param.requires_grad = False

#已有模型后面添加新的连接层
# num_features = net.fc.in_features
# print(num_features)
# net.fc = nn.Sequential(nn.Linear(num_features,512),
#                            nn.LeakyReLU(),
#                            nn.Linear(512,128),
#                            nn.LeakyReLU(),
#                            nn.Linear(128,3),
#                            nn.Softmax(dim=1))
# print(net)

criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(net.parameters(),lr=0.002)

#设置初始精度用来比较
best_acc = 0.0
min_loss = 100000000000000000000000000

# 主程序入口
if __name__ == '__main__':
    # 创建训练集和验证集数据加载器
    #batch_size 允许情况下，尽量大
    train_loader = DataLoader(train_data,batch_size=32,shuffle=True)
    valid_loader = DataLoader(valid_data,batch_size=8)
    for epoch in range(20):
        #若epoch>6，则解冻网络，对上层网络重新训练
        if epoch>6 and freeze:
            freeze = False
            for param in net.parameters():
                if param.requires_grad:
                    param.requires_grad = True
            print("Now is unfreezing in the network")
             
        # 将网络设置为训练模式
        net.train()
        # 打印当前epoch的信息
        print(('='*10 + "epoch_%d" + '='*10) % epoch)
        # 初始化训练过程中的累计损失
        running_loss = 0.0
        # 遍历训练数据加载器中的每一批数据，并使用tqdm显示进度条
        for i, data in tqdm(enumerate(train_loader), total=len(train_loader)):
            # 从数据中分离出输入和标签
            inputs, labels = data
            # 将输入数据通过网络得到输出
            outputs = net(inputs)
            # 计算输出和标签之间的损失
            loss = criterion(outputs, labels)
            # 清零梯度
            optimizer.zero_grad()
            # 反向传播计算梯度
            loss.backward()
            # 更新模型参数
            optimizer.step()
            # 累加损失值
            running_loss += loss.item()
        # 计算平均训练损失
        avg_train_loss = running_loss / len(train_loader)
        # 打印平均训练损失
        print(f"Average Training Loss: {avg_train_loss:.7f}")
        # 将网络设置为评估模式
        net.eval()
        # 初始化验证过程中的累计损失和正确预测的数量
        v_loss, v_correct = 0.0, 0.0
        # 获取验证数据集的大小
        v_size = len(valid_loader.dataset)
        # 在不计算梯度的情况下进行验证
        with torch.no_grad():
            # 遍历验证数据加载器中的每一批数据，并使用tqdm显示进度条
            for j, v_data in tqdm(enumerate(valid_loader), total=len(valid_loader)):
                # 从验证数据中分离出输入和标签
                v_inputs, v_labels = v_data
                # 将验证输入数据通过网络得到输出
                v_outputs = net(v_inputs)
                # 计算验证输出和标签之间的损失，并累加
                v_loss += criterion(v_outputs, v_labels).item()
                # 计算正确预测的数量，并累加
                v_correct += (v_outputs.argmax(1) == v_labels).type(torch.float).sum().item()
        # 计算平均验证损失
        avg_val_loss = v_loss / len(valid_loader)
        # 计算验证准确率
        val_accuracy = 100.0 * v_correct / v_size
        # 打印验证结果，包括验证准确率和验证损失
        print(f"Validation Results: \n Accuracy: {val_accuracy:.1f}%, Validation Loss: {avg_val_loss:.8f} \n")
        timestamp = datetime.now().strftime('%Y%m%d%H%M%S')
        if avg_val_loss<min_loss:
            torch.save(net, './pth/my_resNet_epoch%s_%s.pth'%(epoch,timestamp))
            print("Saving best model at epoch:%s"%epoch)
            min_loss = avg_val_loss
#     # torch.save(net, './pth/lenet241210.pth')
#     # torch.save({'model':net.state_dict()},'./pth/lenet241210_para.pth')
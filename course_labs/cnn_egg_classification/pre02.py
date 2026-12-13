#模型建立与训练
#需要的功能
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import numpy as np

#生成（假）数据
sample_num = 100
mean_value = 1.7
bias = 1 #偏差
n_data = torch.ones(sample_num,2)
#构建一个以1.7为均值，方差为1，偏差为1的张量，用来模拟类别0的数据
x0 = torch.normal(mean_value*n_data,1) + bias
#生成x0对应的标签y0----类别0
y0 = torch.zeros(sample_num)
x1 = torch.normal(-mean_value*n_data,1) + bias
y1 = torch.ones(sample_num)

train_x = torch.cat((x0,x1),0)
train_y = torch.cat((y0,y1),0)
print('拼接后的数据为：',train_x[0:5])#取第一个到第四个标签
print('拼接后的标签为：',train_y[0:5])

#选择模型
class LR(nn.Module):
    def __init__(self):
        super(LR,self).__init__()
        self.features = nn.Linear(2,1) #两个输入一个输出
        self.sigmoid = nn.Sigmoid()
    def forward(self,x):
        x = self.features(x)
        x = self.sigmoid(x)
        return x
Ir_net = LR()
print(Ir_net)
#损失函数
loss_fn = nn.MSELoss()
#优化器
lr = 0.01
optimizer = torch.optim.SGD(Ir_net.parameters(),lr,momentum=0.9)

#模型训练
for iteration in range(1000):
    # 前向传播
    y_pred = Ir_net(train_x)
    # 计算损失
    loss = loss_fn(y_pred.squeeze(),train_y)#squeeze()降维
    # 根据损失进行反向传播
    loss.backward()
    # 更新权重
    optimizer.step()
    # 对梯度清零，准备下一次反向传播
    optimizer.zero_grad()
    #只绘制1000次迭代后 准确率超过99%的结果
    '''mask = y_pred.ge(0.5).float().squeeze()
    correct = (mask == train_y).sum()
    acc = correct.item() / train_y.size(0)
    if acc > 0.99:
        plt.scatter(x0.data.numpy()[:, 0], x0.data.numpy()[:, 1], c='r', label='class 0')  
        plt.scatter(x1.data.numpy()[:, 0], x1.data.numpy()[:, 1], c='b', label='class 1')  

        w0, w1 = Ir_net.features.weight[0]  
        w0, w1 = float(w0.item()), float(w1.item())
        plot_b = float(Ir_net.features.bias[0].item()) 
        plot_x = np.arange(-6, 6, 0.1)
        plot_y = (-w0 * plot_x - plot_b) / w1

        plt.xlim(-5, 7)
        plt.ylim(-7, 7)
        plt.plot(plot_x, plot_y) 
        
        plt.text(-5, 5, 'Loss=%.4f' % loss.data.numpy(), fontdict={'size': 20, 'color': 'red'})
        plt.title("Iteration: {}\nw0:{:.2f} w1:{:.2f} b: {:.2f} accuracy:{:.2%}".format(iteration, w0, w1, plot_b, acc))
        
        plt.legend()
        plt.show()
        break'''
    #展示每20次迭代训练后的结果 并自行关闭
    if iteration % 20 == 0:  #每20次迭代
        mask = y_pred.ge(0.5).float().squeeze()  # 以0.5为阈值进行分类
        correct = (mask == train_y).sum()  # 计算正确预测的样本个数
        acc = correct.item() / train_y.size(0)  # 计算分类准确率

        plt.scatter(x0.data.numpy()[:, 0], x0.data.numpy()[:, 1], c='r', label='class 0') #绘制类别0的数据点
        plt.scatter(x1.data.numpy()[:, 0], x1.data.numpy()[:, 1], c='b', label='class 1') #绘制类别1的数据点

        w0, w1 = Ir_net.features.weight[0] #获取模型中的权重
        w0, w1 = float(w0.item()), float(w1.item())
        plot_b = float(Ir_net.features.bias[0].item()) #获取模型中的偏差
        plot_x = np.arange(-6, 6, 0.1)
        plot_y = (-w0 * plot_x - plot_b) / w1 #根据模型中的权重和偏差，计算出分类超平面（决策边界）

        plt.xlim(-5, 7)
        plt.ylim(-7, 7)
        plt.plot(plot_x, plot_y) #绘制分类超平面

        plt.text(-5, 5, 'Loss=%.4f' % loss.data.numpy(), fontdict={'size': 20, 'color': 'red'})
        plt.title("Iteration: {}\nw0:{:.2f} w1:{:.2f} b: {:.2f} accuracy:{:.2%}".format(iteration, w0, w1, plot_b, acc))
        #绘制图例
        plt.legend()
        # plt.savefig(str(iteration / 20)+".png")
        plt.draw()
        plt.pause(0.5)
        plt.close()
        # 如果准确率大于 99%，则停止训练
        if acc > 0.99:
            break


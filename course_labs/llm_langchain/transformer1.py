'''
import torch
vocab_size = 3
one_hot =torch.eye(vocab_size)
print(one_hot)
#假设输出词汇是：...
#计算矩阵中不同词向量之间的相似度
similarity = torch.matmul(one_hot[0],one_hot[1].T)
print(similarity)
'''

'''
import torch
import torch.nn as nn
#假设词表大小为5，嵌入维度为3
vocab_size = 5
embed_size = 3
embedding = nn.Embedding(vocab_size,embed_size)
print(embedding.weight)
#输入词索引
input_indices = torch.tensor([[0,1,2]])
embedded = embedding(input_indices)
print(embedded)
#计算矩阵中不同词向量之间的相似度
similarity = torch.matmul(embedded[0],embedded[0].T)
print(similarity)
'''

import torch
import torch.nn as nn
import torch.nn.functional as F

#定义位置编码层
# class PositionalEncoding(nn.Module):
#     def __init__(self,embed_size,max_seq_len=512):
#         #继承父类（nn.module）初始化方法
#         super(PositionalEncoding,self).__init__()
#         #定义自身的嵌入维度和最大序列长度
#         self.embed_size = embed_size
#         self.max_seq_len = max_seq_len
#         #初始化位置编码矩阵
#         #如何确认矩阵大小?
#         pe = torch.zeros(max_seq_len,embed_size)
#         position = torch.arange(0,max_seq_len).unsqueeze(1) #不能超过512个词,退去一个维度
#         div_term = torch.exp(torch.arange(0,embed_size,2)*(-torch.log(torch.tensor(10000.0))/embed_size))
        
#         pe[:,0::2] = torch.sin(position*div_term)
#         pe[:,1::2] = torch.cos(position*div_term) #偶数维度的sin,奇数维度的cos,让每个位置不一样
#         self.register_buffer('pe',pe.unsqueeze(0))
        
#     def forward(self,x):
#         #x: [batch_size,seq_len,embed_size]
#         #self.pe: [1,max_seq_len,embed_size]
#         #x + self.pe: [batch_size,seq_len,embed_size]
#         return x + self.pe[:,:x.size(1)]
    
# #参数设置
# vocab_size = 1000
# embed_size = 512
# max_seq_len = 512
# positional_encoding = PositionalEncoding(embed_size,max_seq_len)
# #定义嵌入层 稠密向量
# embedding = nn.Embedding(vocab_size,embed_size)

# tgt_input = torch.tensor([[0,1,2,3,4]])
# tgt_embed = embedding(tgt_input)
# print("嵌入层输出：", tgt_embed)
# print("嵌入层输出形状:", tgt_embed.shape)  # [1, 5, 512]
# # 添加位置编码
# tgt_embed_with_pos = positional_encoding(tgt_embed)
# print("带位置编码的输出:", tgt_embed_with_pos)
# print("添加位置编码后的形状:", tgt_embed_with_pos.shape)  # [1, 5, 512]


class SingleHeadAttention(nn.Module):
    def __init__(self, embed_size):
        super(SingleHeadAttention, self).__init__()
        self.embed_size = embed_size
        self.W_Q = nn.Linear(embed_size, embed_size)
        self.W_K = nn.Linear(embed_size, embed_size)
        self.W_V = nn.Linear(embed_size, embed_size)
        
    def forword(self,x):
        Q = self.W_Q(x)
        K = self.W_K(x)
        V = self.W_V(x)
        
        scores = torch.matmul(Q, K.transpose(-2, -1)) / (self.embed_size**0.5)
        #Q,K.T转置
        attention = F.softmax(scores,dim=-1)
        
        output = torch.matmul(attention, V)
        return output
    
#示例输入
x = torch.tensor(
    [
        [
            [1.0, 0.5, 0.2, 0.8],
            [0.3, 0.7, 0.4, 0.1],
            [0.9, 0.2, 0.6, 0.3],
        ]
    ]
)

sha = SingleHeadAttention(4)
output = sha(x)
print(output)
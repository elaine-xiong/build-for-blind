# 用python写一个输出水仙花数的代码

for num in range(100, 1000):
    hundreds = num // 100
    tens = (num // 10) % 10
    units = num % 10
    sum_of_cubes = hundreds**3 + tens**3 + units**3
    if sum_of_cubes == num:
        print(num)


# 关于torch中纬度的演示
import torch
x = torch.tensor([2.],requires_grad=True)
w = torch.tensor([1.],requires_grad=True)
a = torch.add(w,x)
b = torch.add(w,1)
y = torch.mul(a,b)
print(y)
y.backward(retain_graph=True)
print(w.grad)
import torch
import torch.nn as nn
import torchvision.transforms as transform
import torch.nn.functional as F
import os
import cv2
from torch.utils.data import Dataset
from torch.utils.data import DataLoader
from typing import List,Optional,Callable


image_info_list = []
my_label = {"crack":0,"empty":1,"good":2}
#_占位 后续不会调用到
for current_dir, subdirectories, _ in os.walk(f'./data/鸡蛋数据集/eggs/'):
    #遍历所有子目录
    for subdir_name in subdirectories:
        #拼接图片的前半部分路径
        image_subdir = os.path.join(current_dir, subdir_name)

        #根据前半部分路径遍历文件夹
        image_files = os.listdir(image_subdir)

        #列表推导式：精简for循环写法
        jpg_images = [file for file in image_files if file.endswith('.jpg')]
        
        for image_name in jpg_images:
            #将文件夹和文件名拼接起来
            image_path = os.path.join(image_subdir, image_name)
            label = my_label[subdir_name]
            image_info_list.append([image_path, label])
print(image_info_list[0])


class MyData(Dataset):
    @staticmethod #静态方法（只在class内部调用）
    def getImgInfo(dataset_root: str, label_mapping: dict) -> list[tuple[str, int]]:
        '''
        获取图片信息和对应的标签。
        
        :param dataset_root: 数据集根目录的路径。
        :param label_mapping: 子目录名到标签的映射字典。
        :return: 包含（图片路径，标签）元组的列表。
        '''
        image_info_list = []
        # os.walk——用来遍历存放图片的目录，返回三个对象，分别是根目录、子目录、及文件
        for current_dir, subdirectories, _ in os.walk(dataset_root):
            # 遍历所有子目录
            for subdir_name in subdirectories:
                # 拼接图片的前半部分路径
                image_subdir = os.path.join(current_dir, subdir_name)
                # 根据前半部分路径遍历文件夹下的每个图片
                image_files = os.listdir(image_subdir)
                
                # 使用列表推导式构建所有图片名称的列表
                jpg_images = [file for file in image_files if file.endswith(".jpg")]
                # 遍历所有图片名称
                for image_name in jpg_images:
                    # 将文件夹和文件名拼接起来
                    image_path = os.path.join(image_subdir, image_name)
                    # 构建和dict的对应关系 my_label = {"crack":0,"empty":1,"good":2}
                    label = label_mapping[subdir_name]
                    image_info_list.append((image_path, int(label)))
                    
        return image_info_list
    
    
    def __init__(self, data_dir: str, label_dict: dict, transform: Optional[Callable] = None):
        '''
        初始化MyData类实例
        :param data_dir: 数据集存放的路径
        :param label_dict: 子目录名到标签的映射字典
        :param transform: 可选的数据预处理函数
        '''
        self.data_info = self.getImgInfo(data_dir, label_dict)
        self.transform = transform
 
    def __getitem__(self, index: int) -> tuple[any, int]:
        path, label = self.data_info[index]
        img = cv2.imread(path)
        if img is None:
            raise ValueError(f"无法读取图像：{path}")
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        if self.transform is not None:
            img = self.transform(img)
        return img, label
 
    def __len__(self) -> int:
        return len(self.data_info)
    
# transform.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
transformer = transform.Compose(
    [transform.ToTensor(),
     transform.Resize([224,224]),
     transform.RandomHorizontalFlip(),
     transform.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
])
train_data = MyData('./data/train/',my_label,transform=transformer)
valid_data = MyData('./data/valid/',my_label,transform=transformer)
print(train_data.__len__())
print(valid_data.__len__())
train_loader = DataLoader(train_data,batch_size=16,shuffle=True)
valid_loader = DataLoader(valid_data,batch_size=2)
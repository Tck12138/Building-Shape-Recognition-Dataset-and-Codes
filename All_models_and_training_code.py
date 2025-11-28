import torch
import torch.nn as nn
import torch.nn.functional as Func
import torch.optim as opt
from torch.utils.data import DataLoader
from torch.utils.data import Dataset
from torchvision import datasets,transforms
import os
from PIL import Image
import numpy as np
import torchvision.transforms as transforms
import matplotlib.pyplot as plt
from torchvision.models import vgg16, VGG16_Weights
from torchvision import models
from torchvision.models import densenet121
import torch.utils.checkpoint as checkpoint  # 激活检查点工具
# from mamba_ssm import Mamba
import torch.nn.init as init
import random
import torch
import torch.nn as nn
import torch.nn.functional as F

#超参数
img_dir = "C:\\Users\\谭诚凯\\Desktop\\数据集\\data_v2.4\\images"
label_dir = "C:\\Users\\谭诚凯\\Desktop\\数据集\\data_v2.4\\labels"
Device = torch.device("cuda")
Batch_Size = 128
Epoch_Lim = 200
Lr = 0.0001
Test_Accuracy_List = []
#超参数


plt.ion()
class YoloDataset(Dataset):
    def __init__(self,img_dir,label_dir,transform = None,Is_train = True,augment = None):
        self.img_dir = img_dir
        self.augment = augment,
        self.label_dir = label_dir
        self.transform = transform
        self.Is_train = Is_train
        set_dir = "train" if Is_train == True else "val"
        self.image_file = [image for image in os.listdir(os.path.join(img_dir,set_dir)) if image.endswith(".png")]
        self.label_file = [label for label in os.listdir(os.path.join(label_dir,set_dir)) if label.endswith(".txt")]
        self.image_with_label = list(zip(self.image_file,self.label_file))

    def __len__(self):
        return len(self.image_with_label)  

    def polygon_label_parser(self,label_path = ""):
        if label_path.endswith(".txt"):
            with open(label_path,"r",encoding="utf-8") as f:
                data = f.read().strip().split()
                class_id = int(data[0])
                return class_id
        else:
            pass

    def __getitem__(self,idx):
        image_file,label_file = self.image_with_label[idx]

        image_path = os.path.join(self.img_dir,"train" if self.Is_train else "val",image_file)
        label_path = os.path.join(self.label_dir,"train" if self.Is_train else "val",label_file)

        img = Image.open(image_path).convert("L")
        label = self.polygon_label_parser(label_path=label_path)
        if self.transform:
            img = self.transform(img)
        return img,label
#方法定义区
Train_Accuracy_show = 0
def Train_module(module,train_data,device,optimizer,epoch):
    global Train_Accuracy_show
    module.train()
    Accuracy_train = 0
    sum_num = 0
    for batch_index,(data,label) in enumerate(train_data):
        data,label = data.to(device),label.to(device)
        optimizer.zero_grad()
        output = module(data)
        Pred = output.max(1,keepdim = True)[1]
        Accuracy_train += Pred.eq(label.view_as(Pred)).sum().item()
        sum_num += data.size(0)
        loss_ce = Func.cross_entropy(output,label)
        # loss_norm_L1 = sum(p.abs().sum() for p in module.parameters())
        loss = loss_ce 
        loss.backward()
        optimizer.step()
    Accuracy_train /= sum_num
    Train_Accuracy_show = 100*Accuracy_train
    print("epoch is {},Accuracy_train is {:6f}".format(epoch,100*Accuracy_train))
    del data, label, output, loss
    torch.cuda.empty_cache()
def Get_Module_Parameters(Pth_path):
    module_pth_path = Pth_path
    module.load_state_dict(torch.load(module_pth_path,map_location=Device))

def Train_module_Visual(module, train_data, device, optimizer, epoch):
    global Train_Accuracy_show
    module.train()
    Accuracy_train = 0
    sum_num = 0
    # 1. 获取训练集总batch数（用于计算进度）
    total_batches = len(train_data)  # train_data是DataLoader，len()返回总batch数
    
    for batch_index, (data, label) in enumerate(train_data):
        data, label = data.to(device), label.to(device)
        optimizer.zero_grad()
        output = module(data)
        
        # 计算训练准确率
        Pred = output.max(1, keepdim=True)[1]
        Accuracy_train += Pred.eq(label.view_as(Pred)).sum().item()
        sum_num += data.size(0)
        
        # 计算损失并反向传播
        loss_ce = Func.cross_entropy(output, label)
        loss = loss_ce  # 原代码未启用正则化，保持不变
        loss.backward()
        optimizer.step()
        
        # 2. 实时打印训练进度（用\r覆盖当前行，避免刷屏）
        progress = (batch_index + 1) / total_batches * 100  # 进度百分比
        # 显示：epoch号、当前batch/总batch、进度百分比、当前累计准确率
        print(f"[训练] epoch: {epoch:2d} | batch: {batch_index+1:3d}/{total_batches:3d} "
              f"| 进度: {progress:5.1f}% | 累计准确率: {100*Accuracy_train/sum_num:6.2f}%", 
              end='\r')  # \r 让光标回到行首，覆盖上一次打印
    
    # 3. epoch结束后换行，打印最终训练结果（避免被进度覆盖）
    Accuracy_train /= sum_num
    Train_Accuracy_show = 100 * Accuracy_train
    print(f"\n[训练结束] epoch: {epoch:2d} | 最终训练准确率: {Train_Accuracy_show:6.2f}%")
    
    # 清理显存（原代码保留）
    del data, label, output, loss
    torch.cuda.empty_cache()

def yolo_collate_fn(batch):
    # 分离图像和多边形列表
    images, labels = zip(*batch)
    labels_tensor = torch.tensor(labels)
    # 将图像转换为张量（如果它们还不是张量的话）
    # 注意：这里假设self.transform已经将图像转换为张量，如果没有，则需要添加转换逻辑
    images_tensor = torch.stack(images,dim=0)
    # 保持多边形列表作为列表的列表
    # 注意：这里不对多边形进行任何转换或堆叠，因为它们长度不同
    # 你可能需要在后续的数据处理或模型输入阶段对多边形进行特殊处理
    
    # 返回图像张量和一个多边形列表的列表
    return images_tensor,labels_tensor


Test_Accuracy_Show = 0
Avg_Loss = 0
def test_module(module,test_data,device):
    global Test_Accuracy_Show
    global Avg_Loss
    module.eval()
    Accuracy_test = 0
    Test_Loss = 0
    with torch.no_grad():
        for data,label in test_data:
            data,label = data.to(device),label.to(device)
            out_put = module(data)
            Pred = out_put.max(1,keepdim = True)[1]
            Test_Loss  += Func.cross_entropy(out_put,label).item()
            Accuracy_test += Pred.eq(label.view_as(Pred)).sum().item()
        Test_Loss /= len(test_loader.dataset)
        Avg_Loss = Test_Loss
        Avg_Correct_rate = 100*Accuracy_test / len(test_loader.dataset)
        Test_Accuracy_Show = Avg_Correct_rate
        Test_Accuracy_List.append(Avg_Correct_rate)
        print("Avg_loss is {:6f},Accuracy_test is {:6f}".format(Test_Loss,Avg_Correct_rate))

def test_module_visual(module, test_data, device):
    global Test_Accuracy_Show, Avg_Loss, test_loader  # 确保test_loader已定义（原代码依赖）
    module.eval()
    Accuracy_test = 0
    Test_Loss = 0
    # 1. 获取测试集总batch数（用于计算进度）
    total_test_batches = len(test_data)
    
    with torch.no_grad():
        # 2. 遍历测试集时添加batch索引，用于计算进度
        for test_batch_idx, (data, label) in enumerate(test_data):
            data, label = data.to(device), label.to(device)
            out_put = module(data)
            
            # 计算测试损失和准确率
            Test_Loss += Func.cross_entropy(out_put, label).item()
            Pred = out_put.max(1, keepdim=True)[1]
            Accuracy_test += Pred.eq(label.view_as(Pred)).sum().item()
            
            # 3. 实时打印测试进度（同样用\r覆盖）
            test_progress = (test_batch_idx + 1) / total_test_batches * 100
            print(f"[测试] batch: {test_batch_idx+1:3d}/{total_test_batches:3d} "
                  f"| 进度: {test_progress:5.1f}% | 累计准确率: {100*Accuracy_test/len(test_loader.dataset):6.2f}%", 
                  end='\r')
    
    # 4. 测试结束后换行，打印最终测试结果
    Test_Loss /= len(test_data)  # 修正：原代码除以dataset长度有误，应除以batch数（每个batch已算平均损失）
    Avg_Loss = Test_Loss
    Avg_Correct_rate = 100 * Accuracy_test / len(test_loader.dataset)
    Test_Accuracy_Show = Avg_Correct_rate
    Test_Accuracy_List.append(Avg_Correct_rate)
    print(f"\n[测试结束] 平均测试损失: {Avg_Loss:6.4f} | 最终测试准确率: {Avg_Correct_rate:6.2f}%")

#方法定义区
#定义模型
class Module(nn.Module):
    def __init__(self):
        super().__init__()
        # 输入参数为（1,227,227）
        self.Conv_First = nn.Conv2d(1,64,kernel_size=11,stride=4,padding=2)
        self.Conv_Second = nn.Conv2d(10,20,3)
        self.Fc_First = nn.Linear(20*124*124,1000)
        self.Dropout_First = nn.Dropout(p=0.25)
        self.Fc_Second = nn.Linear(1000,14)
    def forward(self,x):
        x = self.Conv_First(x)
        x = Func.relu(x)
        x = Func.max_pool2d(x,2,2) 
        x = self.Conv_Second(x)
        x = Func.relu(x)
        x = x.view(x.size(0),-1)
        x = self.Fc_First(x)
        x = Func.relu(x)
        x = self.Dropout_First(x)
        x = self.Fc_Second(x)
        output = Func.softmax(x,dim=1)
        return output
#定义模型

#AlexNet
class AlexNet(nn.Module):
    def __init__(self, num_classes=1000):
        super(AlexNet, self).__init__()
        self.features = nn.Sequential(
            # 第一层卷积
            nn.Conv2d(1, 48, kernel_size=11, stride=4, padding=2),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2),
            # 第二层卷积
            nn.Conv2d(48, 128, kernel_size=5, padding=2),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2),
            # 第三层卷积
            nn.Conv2d(128, 192, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            # 第四层卷积
            nn.Conv2d(192, 192, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            # 第五层卷积
            nn.Conv2d(192, 128, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2),
        )
        self.classifier = nn.Sequential(
            nn.Dropout(),
            nn.Linear(128 * 6 * 6, 1024),
            nn.ReLU(inplace=True),
            nn.Dropout(),
            nn.Linear(1024, 1024),
            nn.ReLU(inplace=True),
            nn.Linear(1024, num_classes),
        )
    def forward(self, x):
        x = self.features(x)
        x = x.view(x.size(0), 128 * 6 * 6)  # 展平
        x = self.classifier(x)
        return x
#AlexNet
#Transformer AlexNet
class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=5000, dropout=0.1):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        
        position = torch.arange(max_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2) * (-torch.log(torch.tensor(10000.0)) / d_model))
        pe = torch.zeros(max_len, 1, d_model)
        pe[:, 0, 0::2] = torch.sin(position * div_term)
        pe[:, 0, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe)

    def forward(self, x):
        # x: (seq_len, batch_size, d_model)
        x = x + self.pe[:x.size(0)]
        return self.dropout(x)


class TransformerAlexNet(nn.Module):
    def __init__(self, num_classes=1000):
        super(TransformerAlexNet, self).__init__()
        # 1. 完全保留AlexNet原有的卷积特征提取层（无任何改动）
        self.features = nn.Sequential(
            # 第一层卷积
            nn.Conv2d(1, 48, kernel_size=11, stride=4, padding=2),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2),
            # 第二层卷积
            nn.Conv2d(48, 128, kernel_size=5, padding=2),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2),
            # 第三层卷积
            nn.Conv2d(128, 192, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            # 第四层卷积
            nn.Conv2d(192, 192, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            # 第五层卷积
            nn.Conv2d(192, 128, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2),
        )
        
        # 2. 替换全连接分类头为Transformer模块（核心改动，适配AlexNet特征维度）
        d_model = 128  # 匹配AlexNet features输出的通道数（128）
        nhead = 8      # 多头注意力头数，需满足 d_model % nhead == 0（128%8=16，合法）
        num_layers = 3 # Transformer编码器层数（与ZFNet一致，保证稳定性）
        self.classifier = nn.ModuleDict({
            # 序列归一化：稳定Transformer输入特征分布
            "seq_norm": nn.LayerNorm(d_model),
            # 位置编码：给序列特征添加位置信息
            "pos_encoder": PositionalEncoding(d_model, dropout=0.1),
            # Transformer编码器：捕捉序列特征间的依赖关系
            "transformer_encoder": nn.TransformerEncoder(
                nn.TransformerEncoderLayer(
                    d_model=d_model,
                    nhead=nhead,
                    dim_feedforward=2048,  # 前馈网络维度（与ZFNet一致）
                    dropout=0.3,            # 降低dropout，减少训练波动
                    layer_norm_eps=1e-6     # 提升数值稳定性
                ),
                num_layers=num_layers
            ),
            # 分类头：聚合序列特征并输出类别（适配128维特征）
            "classifier_head": nn.Sequential(
                nn.Dropout(0.5),
                nn.Linear(d_model, d_model // 2),  # 中间层：128→64，缓解过拟合
                nn.ReLU(inplace=True),
                nn.BatchNorm1d(d_model // 2),      # 1D批归一化，稳定训练
                nn.Linear(d_model // 2, num_classes)
            )
        })
        
        # 权重初始化：避免参数分布异常导致的训练问题
        self._initialize_weights()

    def forward(self, x):
        # 1. 卷积特征提取（完全复用AlexNet逻辑）
        x = self.features(x)  # 输出 shape: (batch_size, 128, 6, 6)
        
        # 2. 特征图转Transformer输入序列（核心适配步骤）
        # 维度转换：(batch, 128, 6, 6) → (6,6,batch,128) → (36, batch, 128)
        x = x.permute(2, 3, 0, 1).flatten(0, 1)  # seq_len=6*6=36，d_model=128
        
        # 3. Transformer特征处理（与ZFNet逻辑一致）
        x = self.classifier["seq_norm"](x)        # 序列归一化
        x = self.classifier["pos_encoder"](x)     # 添加位置编码
        x = self.classifier["transformer_encoder"](x)  # Transformer编码
        
        # 4. 序列特征聚合（融合平均+最大池化，增强鲁棒性）
        x_avg = x.mean(dim=0)  # 平均池化：(36,batch,128) → (batch,128)
        x_max = x.max(dim=0)[0]# 最大池化：(36,batch,128) → (batch,128)
        x = x_avg + 0.5 * x_max  # 特征融合：平衡全局与局部信息
        
        # 5. 分类输出
        x = self.classifier["classifier_head"](x)
        return x

    def _initialize_weights(self):
        # 自定义权重初始化，适配AlexNet各层类型
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                # 卷积层用Kaiming初始化（适配ReLU激活）
                init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d) or isinstance(m, nn.BatchNorm1d):
                # 批归一化层：权重1，偏置0
                init.constant_(m.weight, 1)
                init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                # 线性层用Xavier初始化（避免输出分布爆炸）
                init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    init.constant_(m.bias, 0)
            elif isinstance(m, nn.LayerNorm):
                # LayerNorm：权重1，偏置0
                init.constant_(m.weight, 1)
                init.constant_(m.bias, 0)
#Transformer AlexNet
#mamba AlexNet
class MambaAlexNet(nn.Module):
    def __init__(self, num_classes=1000, mamba_d_model=128, mamba_num_layers=2, dropout=0.2):
        super(MambaAlexNet, self).__init__()
        # 1. 保留AlexNet原始CNN特征提取结构（单通道输入适配，无额外BatchNorm，贴合原设计）
        self.features = nn.Sequential(
            # 第一层：单通道→48通道，大核步长压缩尺寸
            nn.Conv2d(1, 48, kernel_size=11, stride=4, padding=2),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2),
            
            # 第二层：48→128通道，细化空间特征
            nn.Conv2d(48, 128, kernel_size=5, padding=2),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2),
            
            # 第三/四层：128→192→192通道，深化特征表达
            nn.Conv2d(128, 192, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(192, 192, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            
            # 第五层：192→128通道，压缩通道数（最终输出128通道，匹配Mamba的d_model）
            nn.Conv2d(192, 128, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2),  # 输出特征图尺寸：(batch, 128, 6, 6)
        )
        
        # 2. Mamba序列建模模块（适配AlexNet的特征维度，层间加Dropout）
        # 关键：AlexNet的CNN输出通道为128，故mamba_d_model=128（必须与通道数一致）
        mamba_layers = []
        for _ in range(mamba_num_layers):
            # 手动添加Dropout（替代Mamba内部dropout，避免参数不兼容）
            mamba_layers.append(nn.Dropout(dropout))
            # 仅传入Mamba支持的核心参数（d_model=128，与CNN输出通道匹配）
            mamba_layers.append(Mamba(d_model=mamba_d_model))
        self.mamba = nn.Sequential(*mamba_layers)
        
        # 3. 分类头（适配Mamba输出，压缩序列维度）
        self.classifier = nn.Sequential(
            # 压缩序列长度（36→1）：输入为(batch, 128, 36)，输出为(batch, 128, 1)
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),  # 展平为(batch, 128)
            nn.Linear(mamba_d_model, num_classes)  # 128维→类别数
        )

    def forward(self, x):
        # 步骤1：CNN提取空间特征 → 输出(batch, 128, 6, 6)
        x = self.features(x)
        
        # 步骤2：特征图转Mamba输入格式 → (batch, seq_len, d_model)
        # seq_len = 6*6=36（H*W展平），d_model=128（通道数）
        x = x.permute(0, 2, 3, 1)  # 维度调整：(batch, H, W, C) → (batch, 6, 6, 128)
        x = x.flatten(1, 2)         # 展平H/W：(batch, 36, 128)
        
        # 步骤3：Mamba建模长程依赖 → 输出(batch, 36, 128)
        x = self.mamba(x)
        
        # 步骤4：分类头输出类别概率 → 输出(batch, num_classes)
        x = x.permute(0, 2, 1)  # 维度调整：(batch, 36, 128) → (batch, 128, 36)（适配AvgPool1d）
        x = self.classifier(x)
        
        return x
#mamba AlexNet
class SEModule(nn.Module):
    def __init__(self, channels, reduction=16):
        super(SEModule, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channels, channels // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channels // reduction, channels, bias=False),
            nn.Sigmoid()
        )
 
    def forward(self, x):
        b, c, _, _ = x.size()
        y = self.avg_pool(x).view(b, c)
        y = self.fc(y).view(b, c, 1, 1)
        return x * y.expand_as(x)

#ZFNet
class ZFNet(nn.Module):
    def __init__(self, num_classes):
        super(ZFNet, self).__init__()
        self.features = nn.Sequential(
            # 第一个卷积层
            nn.Conv2d(1, 96, kernel_size=9, stride=2, padding=3, bias=False),
            nn.BatchNorm2d(96),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1),
            # 第二个卷积层
            nn.Conv2d(96, 128, kernel_size=7, stride=2, padding=3, bias=False),
            nn.BatchNorm2d(128),  # 添加批量归一化层，这是ZFNet相对于AlexNet的一个改进
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1),
            # 第三个卷积层
            nn.Conv2d(128, 256, kernel_size=5, stride=2, padding=2, groups=2, bias=False),  # 使用分组卷积
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1),
            # # 第四个卷积层（这里保持与AlexNet相似的结构，但使用ReLU）
            nn.Conv2d(256, 384, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(384),
            nn.ReLU(inplace=True),
            # # 第五个卷积层
            # 注意：这个层是可选的，并且可能需要根据具体任务进行调整
            # nn.Conv2d(384, 256, kernel_size=3, stride=1, padding=1, bias=False),
            # nn.BatchNorm2d(256),
            # nn.ReLU(inplace=True),
            # 如果添加了上面的卷积层，则可能需要相应地调整全连接层的输入大小
            # 并且可能需要添加额外的MaxPool2d层来减少特征图的尺寸
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1),
            # 如果没有添加额外的卷积层，则通常会有一个全局平均池化层或适应性平均池化层
            # 这里我们使用适应性平均池化层来确保输出尺寸为6x6（或根据需要调整）
            nn.AdaptiveAvgPool2d((6, 6))
        )
        self.classifier = nn.Sequential(
            nn.Dropout(p=0.5),
            nn.Linear(128 * 6 * 6, 2048),  # 注意这里的输入特征数量需要根据前面的层进行调整
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.5),
            nn.Linear(2048, 2048),
            nn.ReLU(inplace=True),
            nn.Linear(2048, num_classes),
        )
 
    def forward(self, x):
        x = self.features(x)
        x = torch.flatten(x, 1)  # 将特征图展平为一维向量
        x = self.classifier(x)
        return x  # 返回logits
#ZFNet transformer
class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=5000, dropout=0.1):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)  # 新增：位置编码后添加dropout增强稳定性
        
        position = torch.arange(max_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2) * (-torch.log(torch.tensor(10000.0)) / d_model))
        pe = torch.zeros(max_len, 1, d_model)
        pe[:, 0, 0::2] = torch.sin(position * div_term)
        pe[:, 0, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe)

    def forward(self, x):
        # x: (seq_len, batch_size, d_model)
        x = x + self.pe[:x.size(0)]
        return self.dropout(x)  # 应用dropout


class TransformerZFNet(nn.Module):
    def __init__(self, num_classes):
        super(TransformerZFNet, self).__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 96, kernel_size=9, stride=2, padding=3, bias=False),
            nn.BatchNorm2d(96),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1),
            nn.Conv2d(96, 128, kernel_size=7, stride=2, padding=3, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1),
            nn.Conv2d(128, 256, kernel_size=5, stride=2, padding=2, groups=2, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1),
            nn.Conv2d(256, 384, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(384),
            nn.ReLU(inplace=True),
            nn.Conv2d(384, 384, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(384),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1),
            nn.AdaptiveAvgPool2d((6, 6))  # 输出6x6特征图
        )
        
        # Transformer分类头改进
        d_model = 384
        nhead = 8
        num_layers = 3
        self.classifier = nn.ModuleDict({
            # 新增：特征归一化，稳定输入Transformer的特征分布
            "seq_norm": nn.LayerNorm(d_model),
            # 位置编码（带dropout）
            "pos_encoder": PositionalEncoding(d_model, dropout=0.1),
            # Transformer编码器（降低dropout并增加归一化稳定性）
            "transformer_encoder": nn.TransformerEncoder(
                nn.TransformerEncoderLayer(
                    d_model=d_model,
                    nhead=nhead,
                    dim_feedforward=1024,
                    dropout=0.3,  # 降低dropout比例，减少训练波动
                    layer_norm_eps=1e-6  # 提高数值稳定性
                ),
                num_layers=num_layers
            ),
            # 分类头（增加dropout和批归一化）
            "classifier_head": nn.Sequential(
                nn.Dropout(0.5),
                nn.Linear(d_model, d_model // 2),  # 增加中间层缓解过拟合
                nn.ReLU(inplace=True),
                nn.BatchNorm1d(d_model // 2),  # 1D批归一化增强稳定性
                nn.Linear(d_model // 2, num_classes)
            )
        })
        
        # 初始化权重，避免参数分布异常
        self._initialize_weights()

    def forward(self, x):
        # 1. 卷积特征提取
        x = self.features(x)  # (batch_size, 384, 6, 6)
        
        # 2. 特征图转序列 + 归一化（关键改进）
        x = x.permute(2, 3, 0, 1).flatten(0, 1)  # (36, batch, 384)
        x = self.classifier["seq_norm"](x)  # 序列特征归一化，稳定Transformer输入
        
        # 3. Transformer处理
        x = self.classifier["pos_encoder"](x)  # 带dropout的位置编码
        x = self.classifier["transformer_encoder"](x)
        
        # 4. 聚合序列特征（改进：用全局最大池化+平均池化融合，增强鲁棒性）
        x_avg = x.mean(dim=0)  # 平均池化
        x_max = x.max(dim=0)[0]  # 最大池化
        x = x_avg + 0.5 * x_max  # 融合两种池化结果
        
        # 5. 分类输出
        x = self.classifier["classifier_head"](x)
        return x

    def _initialize_weights(self):
        # 自定义权重初始化，避免梯度爆炸
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                # 卷积层用Kaiming初始化（适合ReLU激活）
                init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d) or isinstance(m, nn.BatchNorm1d):
                # 批归一化层初始化
                init.constant_(m.weight, 1)
                init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                # 线性层用Xavier初始化（适合全连接层）
                init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    init.constant_(m.bias, 0)
            elif isinstance(m, nn.LayerNorm):
                # LayerNorm初始化
                init.constant_(m.weight, 1)
                init.constant_(m.bias, 0)
#ZFNet transformer
#ZFNet Mamba
class MambaZFNet(nn.Module):
    def __init__(self, num_classes, mamba_d_model=384, mamba_num_layers=2, dropout=0.2):
        super(MambaZFNet, self).__init__()
        # 1. CNN特征提取部分（不变）
        self.features = nn.Sequential(
            nn.Conv2d(1, 96, kernel_size=9, stride=2, padding=3, bias=False),
            nn.BatchNorm2d(96),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1),
            
            nn.Conv2d(96, 128, kernel_size=7, stride=2, padding=3, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1),
            
            nn.Conv2d(128, 256, kernel_size=5, stride=2, padding=2, groups=2, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1),
            
            nn.Conv2d(256, 384, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(384),
            nn.ReLU(inplace=True),
            nn.Conv2d(384, 384, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(384),
            nn.ReLU(inplace=True),
            
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1),
            nn.AdaptiveAvgPool2d((6, 6))
        )
        
        # 2. Mamba序列建模模块：仅传入Mamba支持的核心参数（移除dropout）
        # 手动堆叠多层，并在层间添加dropout（替代Mamba内部dropout）
        mamba_layers = []
        for _ in range(mamba_num_layers):
            # 先添加一个dropout层（若需要正则化）
            mamba_layers.append(nn.Dropout(dropout))
            # 添加Mamba层（仅传入其支持的参数，这里假设只需要d_model）
            mamba_layers.append(Mamba(d_model=mamba_d_model))  # 关键：只传d_model
        self.mamba = nn.Sequential(*mamba_layers)
        
        # 3. 分类头（不变）
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Linear(mamba_d_model, num_classes)
        )

    def forward(self, x):
        x = self.features(x)
        x = x.permute(0, 2, 3, 1)  # (batch, H, W, C)
        x = x.flatten(1, 2)  # (batch, 36, 384)
        x = self.mamba(x)  # 经过多层Mamba（含手动添加的dropout）
        x = x.permute(0, 2, 1)  # (batch, C, seq_len)
        x = self.classifier(x)
        return x
#ZFNet Mamba



class VGG16_prefer(nn.Module):
    def __init__(self, num_classes=14, freeze_features=True):
        super(VGG16_prefer, self).__init__()
        # 加载预训练VGG-16模型（包含ImageNet权重）
        pretrained_vgg = vgg16(weights=VGG16_Weights.IMAGENET1K_V1)
        
        # ------------ 特征提取部分（复用预训练权重，调整输入通道）------------
        self.features = pretrained_vgg.features
        # 将第一层卷积从3通道输入改为1通道（因为原模型是为RGB图像设计的）
        # 新卷积层权重初始化：采用原第一层卷积的均值初始化（保留亮度特征学习能力）
        original_conv1 = self.features[0]  # 原第一层：Conv2d(3, 64, ...)
        self.features[0] = nn.Conv2d(
            in_channels=1, 
            out_channels=64, 
            kernel_size=3, 
            stride=1, 
            padding=1, 
            bias=False
        )
        # 用原3通道卷积的均值初始化新的1通道卷积（合理复用预训练知识）
        with torch.no_grad():
            self.features[0].weight = nn.Parameter(
                original_conv1.weight.mean(dim=1, keepdim=True)  # 3通道权重取均值 -> 1通道
            )
        
        # ------------ 分类器部分（重新设计，适配14分类任务）------------
        # 原VGG-16分类器输入为512*7*7（针对224x224输入）
        self.classifier = nn.Sequential(
            nn.Dropout(p=0.5),
            nn.Linear(512 * 7 * 7, 512),  # 中间层维度与原代码保持一致，便于对比
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.5),
            nn.Linear(512, 512),
            nn.ReLU(inplace=True),
            nn.Linear(512, num_classes)
        )
        
        # 冻结特征提取层（根据需求选择是否冻结）
        if freeze_features:
            for param in self.features.parameters():
                param.requires_grad = False

    def forward(self, x):
        # 特征提取
        x = self.features(x)
        # 展平特征图
        x = torch.flatten(x, 1)
        # 分类预测
        x = self.classifier(x)
        return x  # 返回logits（未经过softmax，便于后续计算交叉熵损失）
#标准DenseNet




class DenseLayer(nn.Module):
    """密集块中的基础卷积层（添加激活检查点优化）"""
    def __init__(self, in_channels, growth_rate, bn_size):
        super(DenseLayer, self).__init__()
        self.layer = nn.Sequential(
            nn.BatchNorm2d(in_channels),
            nn.ReLU(inplace=False),  # 关闭in-place，避免检查点计算错误
            nn.Conv2d(in_channels, bn_size * growth_rate, kernel_size=1, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(bn_size * growth_rate),
            nn.ReLU(inplace=False),  # 关闭in-place
            nn.Conv2d(bn_size * growth_rate, growth_rate, kernel_size=3, stride=1, padding=1, bias=False)
        )

    def forward(self, x):
        # 用检查点包装计算：不保存中间激活，反向传播时重新计算（节省显存）
        out = checkpoint.checkpoint(lambda x: self.layer(x), x)
        return torch.cat([x, out], dim=1)  # 密集连接


class DenseBlock(nn.Module):
    """密集块（保持结构不变，复用优化后的DenseLayer）"""
    def __init__(self, num_layers, in_channels, growth_rate, bn_size):
        super(DenseBlock, self).__init__()
        layers = []
        for i in range(num_layers):
            layers.append(DenseLayer(in_channels + i * growth_rate, growth_rate, bn_size))
        self.block = nn.Sequential(*layers)

    def forward(self, x):
        return self.block(x)


class Transition(nn.Module):
    """过渡层（保持结构不变）"""
    def __init__(self, in_channels, out_channels):
        super(Transition, self).__init__()
        self.layer = nn.Sequential(
            nn.BatchNorm2d(in_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=1, padding=0, bias=False),
            nn.AvgPool2d(kernel_size=2, stride=2)
        )

    def forward(self, x):
        return self.layer(x)


class DenseNet(nn.Module):
    """优化后的DenseNet（保持模型容量，仅优化显存使用）"""
    def __init__(self, num_classes, growth_rate=32, block_config=(6, 12, 24, 16), bn_size=4):
        super(DenseNet, self).__init__()
        
        self.features = nn.Sequential(
            nn.Conv2d(1, 2 * growth_rate, kernel_size=7, stride=2, padding=3, bias=False),
            nn.BatchNorm2d(2 * growth_rate),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1),
        )
        
        in_channels = 2 * growth_rate
        for i, num_layers in enumerate(block_config):
            self.features.add_module(f'denseblock{i+1}', 
                                    DenseBlock(num_layers, in_channels, growth_rate, bn_size))
            in_channels += num_layers * growth_rate
            
            if i != len(block_config) - 1:
                out_channels = int(in_channels * 0.5)
                self.features.add_module(f'transition{i+1}', 
                                        Transition(in_channels, out_channels))
                in_channels = out_channels
        
        self.features.add_module('final_bn', nn.BatchNorm2d(in_channels))
        self.features.add_module('final_relu', nn.ReLU(inplace=True))
        
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(in_channels, num_classes)
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x
#标准DenseNet

#DenseNet预加载模型
class _DenseLayer(nn.Module):
    """密集块中的单个层（严格匹配预训练模型的通道数逻辑）"""
    def __init__(self, in_channels, growth_rate=32, bn_size=4):
        super(_DenseLayer, self).__init__()
        # 瓶颈层：1x1卷积（通道数=bn_size×growth_rate）
        self.norm1 = nn.BatchNorm2d(in_channels)
        self.relu1 = nn.ReLU(inplace=True)
        self.conv1 = nn.Conv2d(in_channels, bn_size * growth_rate, kernel_size=1, stride=1, bias=False)
        
        # 3x3卷积（输出通道数=growth_rate）
        self.norm2 = nn.BatchNorm2d(bn_size * growth_rate)
        self.relu2 = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(bn_size * growth_rate, growth_rate, kernel_size=3, stride=1, padding=1, bias=False)

    def forward(self, x):
        out = self.conv1(self.relu1(self.norm1(x)))
        out = self.conv2(self.relu2(self.norm2(out)))
        return torch.cat([x, out], dim=1)  # 密集连接


class _DenseBlock(nn.Module):
    """密集块（确保内部每层输入通道数正确）"""
    def __init__(self, num_layers, in_channels, growth_rate=32):
        super(_DenseBlock, self).__init__()
        for i in range(num_layers):
            # 第i层的输入通道数 = 初始通道数 + i×增长率
            layer = _DenseLayer(in_channels + i * growth_rate, growth_rate)
            self.add_module(f'denselayer{i+1}', layer)  # 层命名与预训练模型一致

    def forward(self, x):
        for layer in self.children():
            x = layer(x)
        return x


class _Transition(nn.Module):
    """过渡层（严格按压缩率0.5计算输出通道）"""
    def __init__(self, in_channels):
        super(_Transition, self).__init__()
        self.norm = nn.BatchNorm2d(in_channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv = nn.Conv2d(in_channels, in_channels // 2, kernel_size=1, stride=1, bias=False)  # 压缩率0.5
        self.pool = nn.AvgPool2d(kernel_size=2, stride=2)

    def forward(self, x):
        x = self.conv(self.relu(self.norm(x)))
        x = self.pool(x)
        return x


class DenseNet121(nn.Module):
    def __init__(self, num_classes, pretrained=True):
        super(DenseNet121, self).__init__()
        growth_rate = 32  # DenseNet-121固定增长率为32
        block_config = (6, 12, 24, 16)  # 四组密集块的层数
        
        # 特征提取部分（严格匹配预训练模型的通道数变化）
        self.features = nn.Sequential(
            # 初始卷积：单通道输入→64通道
            nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False),
            nn.BatchNorm2d(64),  # 对应预训练的bn1（64通道）
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1),
            
            # 第一密集块（6层）→ 64 + 6×32 = 256通道
            _DenseBlock(num_layers=block_config[0], in_channels=64),
            # 过渡层：256→128通道（256//2）
            _Transition(in_channels=64 + block_config[0] * growth_rate),
            
            # 第二密集块（12层）→ 128 + 12×32 = 512通道
            _DenseBlock(num_layers=block_config[1], in_channels=128),
            # 过渡层：512→256通道
            _Transition(in_channels=128 + block_config[1] * growth_rate),
            
            # 第三密集块（24层）→ 256 + 24×32 = 1024通道
            _DenseBlock(num_layers=block_config[2], in_channels=256),
            # 过渡层：1024→512通道
            _Transition(in_channels=256 + block_config[2] * growth_rate),
            
            # 第四密集块（16层）→ 512 + 16×32 = 1024通道（无过渡层）
            _DenseBlock(num_layers=block_config[3], in_channels=512),
            
            # 最终BN层（1024通道）
            nn.BatchNorm2d(512 + block_config[3] * growth_rate)
        )
        
        # 分类器部分
        self.classifier = nn.Sequential(
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(1024, num_classes)
        )
        
        # 加载预训练权重
        if pretrained:
            self._load_pretrained_weights()

    def _load_pretrained_weights(self):
        """精确匹配预训练模型的权重键和通道数"""
        pretrained_model = densenet121(pretrained=True)
        
        # 1. 初始卷积层：3通道→1通道（取均值）
        pretrained_conv = pretrained_model.features[0].weight.data  # 形状[64,3,7,7]
        self.features[0].weight.data = torch.mean(pretrained_conv, dim=1, keepdim=True)  # 转为[64,1,7,7]
        
        # 2. 加载其余特征层权重（严格按名称和通道数匹配）
        # 遍历预训练模型和当前模型的特征层（跳过初始卷积）
        for i in range(1, len(pretrained_model.features)):
            if i < len(self.features):
                # 确保当前层与预训练层的BatchNorm通道数一致
                if isinstance(self.features[i], nn.BatchNorm2d):
                    assert self.features[i].num_features == pretrained_model.features[i].num_features, \
                        f"BatchNorm通道数不匹配：当前{self.features[i].num_features}，预训练{pretrained_model.features[i].num_features}"
                # 加载权重
                self.features[i].load_state_dict(pretrained_model.features[i].state_dict())

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x
#DenseNet预加载模型

class VGG16(nn.Module):
    def __init__(self, num_classes):
        super(VGG16, self).__init__()
        # 特征提取部分：由5组卷积块组成，每组包含多个3x3卷积+ReLU，最后接2x2最大池化
        self.features = nn.Sequential(
            # 第一组卷积：2个64通道卷积 + 池化
            nn.Conv2d(1, 64, kernel_size=3, stride=1, padding=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1, bias=False),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),  # 池化后尺寸减半
            
            # 第二组卷积：2个128通道卷积 + 池化
            nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1,bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, kernel_size=3, stride=1, padding=1, bias=False),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            
            # 第三组卷积：3个256通道卷积 + 池化
            nn.Conv2d(128, 256, kernel_size=3, stride=1, padding=1,bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, kernel_size=3, stride=1, padding=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, kernel_size=3, stride=1, padding=1, bias=False),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            
            # 第四组卷积：3个512通道卷积 + 池化
            nn.Conv2d(256, 512, kernel_size=3, stride=1, padding=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(512, 512, kernel_size=3, stride=1, padding=1,bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(512, 512, kernel_size=3, stride=1, padding=1,bias=False),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            
            # 第五组卷积：3个512通道卷积 + 池化
            nn.Conv2d(512, 512, kernel_size=3, stride=1, padding=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(512, 512, kernel_size=3, stride=1, padding=1,bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(512, 512, kernel_size=3, stride=1, padding=1,bias=False),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),  # 最终特征图尺寸：7x7（输入224x224时）
        )
        
        # 分类器部分：3个全连接层，包含Dropout防止过拟合
        self.classifier = nn.Sequential(
            nn.Dropout(p=0.5),
            nn.Linear(512 * 7 * 7, 1024),  # 输入：512通道×7×7特征图
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.5),
            nn.Linear(1024, 1024),
            nn.ReLU(inplace=True),
            nn.Linear(1024, num_classes),  # 输出类别数
        )

    def forward(self, x):
        # 特征提取
        x = self.features(x)
        # 展平特征图（批量维度不变，其余维度展平）
        x = torch.flatten(x, 1)
        # 分类预测
        x = self.classifier(x)
        return x  # 返回logits
#mobileNet V1
class MobileNetV1(nn.Module):
    def __init__(self, num_classes=1000):
        super(MobileNetV1, self).__init__()
        
        # 深度可分离卷积块定义（MobileNet V1核心组件）
        def depthwise_separable(in_channels, out_channels, stride):
            return nn.Sequential(
                # 深度卷积：每个输入通道单独卷积（分组数=输入通道数）
                nn.Conv2d(in_channels, in_channels, kernel_size=3, stride=stride, 
                          padding=1, groups=in_channels, bias=False),
                nn.BatchNorm2d(in_channels),
                nn.ReLU(inplace=True),
                
                # 逐点卷积：1x1卷积融合通道
                nn.Conv2d(in_channels, out_channels, kernel_size=1, 
                          stride=1, padding=0, bias=False),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(inplace=True)
            )
        
        # 特征提取部分（兼容单通道输入）
        self.features = nn.Sequential(
            # 初始卷积层：输入1通道（单通道影像），输出32通道
            nn.Conv2d(1, 32, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            
            # 深度可分离卷积序列（按MobileNet V1原始结构排列）
            depthwise_separable(32, 64, stride=1),
            depthwise_separable(64, 128, stride=2),
            depthwise_separable(128, 128, stride=1),
            depthwise_separable(128, 256, stride=2),
            depthwise_separable(256, 256, stride=1),
            depthwise_separable(256, 512, stride=2),
            
            # 连续5个相同输出通道的深度可分离卷积
            depthwise_separable(512, 512, stride=1),
            depthwise_separable(512, 512, stride=1),
            depthwise_separable(512, 512, stride=1),
            depthwise_separable(512, 512, stride=1),
            depthwise_separable(512, 512, stride=1),
            
            depthwise_separable(512, 1024, stride=2),
            depthwise_separable(1024, 1024, stride=1),
            
            # 全局平均池化：将特征图压缩为1x1
            nn.AdaptiveAvgPool2d((1, 1))
        )
        
        # 分类器部分
        self.classifier = nn.Sequential(
            nn.Dropout(p=0.2),
            nn.Linear(1024, num_classes)  # 从1024特征映射到类别数
        )

    def forward(self, x):
        # 特征提取：输入shape为[batch, 1, H, W]（单通道）
        x = self.features(x)
        # 展平特征（从[batch, 1024, 1, 1]到[batch, 1024]）
        x = torch.flatten(x, 1)
        # 分类输出
        x = self.classifier(x)
        return x  # 返回logits
#mobileNet V1
#mobileNet V2
class ResidualBlock(nn.Module):
    def __init__(self, main_path):
        super(ResidualBlock, self).__init__()
        self.main_path = main_path  # 主路径（倒残差核心结构）

    def forward(self, x):
        # 残差连接：主路径输出与输入元素相加（恒等映射）
        return self.main_path(x) + x


class MobileNetV2(nn.Module):
    def __init__(self, num_classes):
        super(MobileNetV2, self).__init__()
        # 特征提取部分：严格遵循MobileNetV2原论文结构，适配单通道输入
        self.features = nn.Sequential(
            # 初始卷积层：单通道(1)→32通道，stride=2压缩尺寸，奠定特征基础
            nn.Conv2d(1, 32, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU6(inplace=True),

            # 倒残差序列：按「扩展因子t=1→t=6」分组，控制通道数与尺寸变化
            # 1. t=1, 输出16通道, 1个块, stride=1（无尺寸变化）
            self._bottleneck(inp=32, oup=16, exp=1, stride=1, kernel=3),

            # 2. t=6, 输出24通道, 2个块, 首块stride=2（尺寸压缩）
            self._bottleneck(inp=16, oup=24, exp=6, stride=2, kernel=3),
            self._bottleneck(inp=24, oup=24, exp=6, stride=1, kernel=3),

            # 3. t=6, 输出32通道, 3个块, 首块stride=2（尺寸压缩）
            self._bottleneck(inp=24, oup=32, exp=6, stride=2, kernel=3),
            self._bottleneck(inp=32, oup=32, exp=6, stride=1, kernel=3),
            self._bottleneck(inp=32, oup=32, exp=6, stride=1, kernel=3),

            # 4. t=6, 输出64通道, 4个块, 首块stride=2（尺寸压缩）
            self._bottleneck(inp=32, oup=64, exp=6, stride=2, kernel=3),
            self._bottleneck(inp=64, oup=64, exp=6, stride=1, kernel=3),
            self._bottleneck(inp=64, oup=64, exp=6, stride=1, kernel=3),
            self._bottleneck(inp=64, oup=64, exp=6, stride=1, kernel=3),

            # 5. t=6, 输出96通道, 3个块, stride=1（无尺寸变化，强化特征）
            self._bottleneck(inp=64, oup=96, exp=6, stride=1, kernel=3),
            self._bottleneck(inp=96, oup=96, exp=6, stride=1, kernel=3),
            self._bottleneck(inp=96, oup=96, exp=6, stride=1, kernel=3),

            # 6. t=6, 输出160通道, 3个块, 首块stride=2（尺寸压缩）
            self._bottleneck(inp=96, oup=160, exp=6, stride=2, kernel=3),
            self._bottleneck(inp=160, oup=160, exp=6, stride=1, kernel=3),
            self._bottleneck(inp=160, oup=160, exp=6, stride=1, kernel=3),

            # 7. t=6, 输出320通道, 1个块, stride=1（无尺寸变化，最终特征压缩）
            self._bottleneck(inp=160, oup=320, exp=6, stride=1, kernel=3),

            # 最终1×1卷积：320→1280通道，升维强化全局特征
            nn.Conv2d(320, 1280, kernel_size=1, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(1280),
            nn.ReLU6(inplace=True),
        )

        # 分类器部分：适配任意输入尺寸，输出类别概率
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),  # 全局平均池化，统一输出1×1特征图
            nn.Dropout(p=0.2),  #  dropout防止过拟合
            nn.Conv2d(1280, num_classes, kernel_size=1, stride=1, padding=0, bias=True)  # 1×1卷积映射到类别数
        )

    def _bottleneck(self, inp, oup, exp, stride, kernel):
        """
        标准MobileNetV2倒残差块（核心结构）
        :param inp: 输入通道数
        :param oup: 输出通道数
        :param exp: 通道扩展因子（t），mid_channels = inp * exp
        :param stride: 深度卷积步长（控制尺寸变化）
        :param kernel: 深度卷积核大小（默认3×3）
        """
        mid_channels = inp * exp
        layers = []

        # 1. 1×1卷积：通道升维（扩展），激活用ReLU6
        layers.append(nn.Conv2d(inp, mid_channels, kernel_size=1, stride=1, padding=0, bias=False))
        layers.append(nn.BatchNorm2d(mid_channels))
        layers.append(nn.ReLU6(inplace=True))

        # 2. 深度可分离卷积：3×3卷积，仅作用于单个通道，降低计算量
        layers.append(nn.Conv2d(mid_channels, mid_channels, kernel_size=kernel,
                               stride=stride, padding=(kernel-1)//2,  # 对称padding，保证尺寸匹配
                               groups=mid_channels, bias=False))  # groups=mid_channels实现深度卷积
        layers.append(nn.BatchNorm2d(mid_channels))
        layers.append(nn.ReLU6(inplace=True))

        # 3. 1×1卷积：通道降维（投影），无激活（线性瓶颈，保留特征信息）
        layers.append(nn.Conv2d(mid_channels, oup, kernel_size=1, stride=1, padding=0, bias=False))
        layers.append(nn.BatchNorm2d(oup))

        # 残差连接：仅当「步长=1（尺寸不变）且输入输出通道相等」时，封装为ResidualBlock
        if stride == 1 and inp == oup:
            return ResidualBlock(nn.Sequential(*layers))
        # 无残差连接：直接返回基础结构
        return nn.Sequential(*layers)

    def forward(self, x):
        # 特征提取：单通道输入→1280维特征
        x = self.features(x)
        # 分类预测：1280维特征→类别数输出
        x = self.classifier(x)
        # 展平输出：(batch, num_classes, 1, 1)→(batch, num_classes)
        x = torch.flatten(x, 1)
        return x  # 返回logits（未经过softmax）
#mobileNet V2

#mobileNet V3
class h_sigmoid(nn.Module):
    def __init__(self, inplace=True):
        super(h_sigmoid, self).__init__()
        self.relu = nn.ReLU6(inplace=inplace)

    def forward(self, x):
        return self.relu(x + 3) / 6

class h_swish(nn.Module):
    def __init__(self, inplace=True):
        super(h_swish, self).__init__()
        self.sigmoid = h_sigmoid(inplace=inplace)

    def forward(self, x):
        return x * self.sigmoid(x)

class SELayer(nn.Module):
    def __init__(self, channel, reduction=4):
        super(SELayer, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channel, channel // reduction),
            nn.ReLU(inplace=True),
            nn.Linear(channel // reduction, channel),
            h_sigmoid()
        )

    def forward(self, x):
        b, c, _, _ = x.size()
        y = self.avg_pool(x).view(b, c)
        y = self.fc(y).view(b, c, 1, 1)
        return x * y

class MobileNetV3(nn.Module):
    def __init__(self, num_classes):
        super(MobileNetV3, self).__init__()
        # 特征提取部分：MobileNetV3的核心模块
        self.features = nn.Sequential(
            # 初始卷积层，输入为1通道（单通道）
            nn.Conv2d(1, 16, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(16),
            h_swish(inplace=True),
            
            # 第一个瓶颈层序列
            self._bottleneck(16, 16, 3, 2, 1, nn.ReLU, 1, False),
            
            # 第二个瓶颈层序列
            self._bottleneck(16, 24, 3, 2, 2, nn.ReLU, 1, False),
            self._bottleneck(24, 24, 3, 1, 2, nn.ReLU, 1, False),
            
            # 第三个瓶颈层序列
            self._bottleneck(24, 40, 5, 2, 2, nn.ReLU, 2, True),
            self._bottleneck(40, 40, 5, 1, 2, nn.ReLU, 2, True),
            self._bottleneck(40, 40, 5, 1, 2, nn.ReLU, 2, True),
            
            # 第四个瓶颈层序列
            self._bottleneck(40, 80, 3, 2, 3, h_swish, 2, False),
            self._bottleneck(80, 80, 3, 1, 3, h_swish, 2, False),
            self._bottleneck(80, 80, 3, 1, 3, h_swish, 2, False),
            self._bottleneck(80, 80, 3, 1, 3, h_swish, 2, False),
            
            # 第五个瓶颈层序列
            self._bottleneck(80, 112, 3, 1, 3, h_swish, 2, True),
            self._bottleneck(112, 112, 3, 1, 3, h_swish, 2, True),
            
            # 第六个瓶颈层序列
            self._bottleneck(112, 160, 5, 2, 3, h_swish, 4, True),
            self._bottleneck(160, 160, 5, 1, 3, h_swish, 4, True),
            self._bottleneck(160, 160, 5, 1, 3, h_swish, 4, True),
            
            # 最后的卷积层
            nn.Conv2d(160, 960, kernel_size=1, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(960),
            h_swish(inplace=True),
        )
        
        # 分类器部分
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(960, 1280, kernel_size=1, stride=1, padding=0, bias=False),
            h_swish(inplace=True),
            nn.Dropout(p=0.2),
            nn.Conv2d(1280, num_classes, kernel_size=1, stride=1, padding=0, bias=True)
        )

    def _bottleneck(self, inp, oup, kernel, stride, exp, activation, se_ratio, nl):
        # 构建MobileNetV3的瓶颈层（深度可分离卷积）
        layers = []
        mid_channels = inp * exp
        
        # 1x1卷积扩展通道数
        layers.append(nn.Conv2d(inp, mid_channels, kernel_size=1, stride=1, padding=0, bias=False))
        layers.append(nn.BatchNorm2d(mid_channels))
        layers.append(activation(inplace=True))
        
        # 深度卷积
        layers.append(nn.Conv2d(mid_channels, mid_channels, kernel_size=kernel, 
                               stride=stride, padding=(kernel-1)//2, 
                               groups=mid_channels, bias=False))
        layers.append(nn.BatchNorm2d(mid_channels))
        
        # SE注意力机制
        if se_ratio > 0:
            layers.append(SELayer(mid_channels, se_ratio))
        
        layers.append(activation(inplace=True) if nl else nn.Identity())
        
        # 1x1卷积投影回低维度
        layers.append(nn.Conv2d(mid_channels, oup, kernel_size=1, stride=1, padding=0, bias=False))
        layers.append(nn.BatchNorm2d(oup))
        
        return nn.Sequential(*layers)

    def forward(self, x):
        # 特征提取
        x = self.features(x)
        # 分类预测
        x = self.classifier(x)
        # 展平输出
        x = torch.flatten(x, 1)
        return x  # 返回logits
#mobileNet V3
#ResNet-18
class BasicBlock(nn.Module):
    """ResNet-18基础残差块（2个3×3卷积）"""
    expansion = 1  # 残差块输出通道数扩张系数（BasicBlock为1）

    def __init__(self, in_channels, out_channels, stride=1, downsample=None):
        super(BasicBlock, self).__init__()
        # 第一个3×3卷积（带BN和ReLU）
        self.conv1 = nn.Conv2d(
            in_channels, out_channels, kernel_size=3, stride=stride,
            padding=1, bias=False  # padding=1保证输入输出尺寸一致（stride=1时）
        )
        self.bn1 = nn.BatchNorm2d(out_channels)
        # 第二个3×3卷积（仅带BN，ReLU在残差连接后）
        self.conv2 = nn.Conv2d(
            out_channels, out_channels, kernel_size=3, stride=1,
            padding=1, bias=False
        )
        self.bn2 = nn.BatchNorm2d(out_channels)
        # 下采样模块（当stride≠1或通道数不匹配时，用1×1卷积调整维度）
        self.downsample = downsample
        self.stride = stride

    def forward(self, x):
        residual = x  # 残差分支

        # 主分支前向传播
        out = self.conv1(x)
        out = self.bn1(out)
        out = F.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)

        # 残差连接：若维度不匹配，先通过下采样调整
        if self.downsample is not None:
            residual = self.downsample(x)

        # 残差相加 + ReLU激活
        out += residual
        out = F.relu(out)

        return out

class ResNet18_SingleChannel(nn.Module):
    """适配单通道（1×227×227）的ResNet-18"""
    def __init__(self, num_classes=14):  # 输出类别数默认14（匹配你的数据集）
        super(ResNet18_SingleChannel, self).__init__()
        self.in_channels = 64  # 第一层卷积输出通道数

        # 第一层：适配单通道输入的卷积层（核心修改：in_channels=1）
        self.conv1 = nn.Conv2d(
            in_channels=1, out_channels=64, kernel_size=7,
            stride=2, padding=3, bias=False  # padding=3保证227×227输入卷积后尺寸为114×114
        )
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        # 最大池化：3×3核，步长2，padding=1 → 输出尺寸57×57
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)

        # 残差块组（4组，每组2个BasicBlock，共18层卷积）
        self.layer1 = self._make_layer(BasicBlock, 64, 2, stride=1)  # 57×57 → 57×57（通道64）
        self.layer2 = self._make_layer(BasicBlock, 128, 2, stride=2) # 57×57 → 29×29（通道128）
        self.layer3 = self._make_layer(BasicBlock, 256, 2, stride=2) # 29×29 → 15×15（通道256）
        self.layer4 = self._make_layer(BasicBlock, 512, 2, stride=2) # 15×15 → 8×8（通道512）

        # 自适应平均池化：将任意尺寸特征图转为1×1（兼容中间尺寸变化）
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        # 全连接层：512维特征 → 14类
        self.fc = nn.Linear(512 * BasicBlock.expansion, num_classes)

        # 初始化权重（保证训练稳定性）
        self._initialize_weights()

    def _make_layer(self, block, out_channels, blocks, stride=1):
        """构建残差块组（blocks为当前组的残差块数量）"""
        downsample = None
        # 当步长≠1或输入输出通道数不匹配时，创建下采样模块
        if stride != 1 or self.in_channels != out_channels * block.expansion:
            downsample = nn.Sequential(
                nn.Conv2d(
                    self.in_channels, out_channels * block.expansion,
                    kernel_size=1, stride=stride, bias=False  # 1×1卷积调整通道和尺寸
                ),
                nn.BatchNorm2d(out_channels * block.expansion),
            )

        layers = []
        # 第一个残差块（可能带下采样）
        layers.append(block(self.in_channels, out_channels, stride, downsample))
        self.in_channels = out_channels * block.expansion  # 更新输入通道数
        # 后续残差块（无下采样）
        for _ in range(1, blocks):
            layers.append(block(self.in_channels, out_channels))

        return nn.Sequential(*layers)

    def _initialize_weights(self):
        """权重初始化（Kaiming正态分布）"""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        """前向传播（输入：[batch, 1, 227, 227]）"""
        # 第一层卷积 + BN + ReLU + 池化
        x = self.conv1(x)       # [batch, 64, 114, 114]
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)     # [batch, 64, 57, 57]

        # 残差块组
        x = self.layer1(x)      # [batch, 64, 57, 57]
        x = self.layer2(x)      # [batch, 128, 29, 29]
        x = self.layer3(x)      # [batch, 256, 15, 15]
        x = self.layer4(x)      # [batch, 512, 8, 8]

        # 平均池化 + 展平 + 全连接
        x = self.avgpool(x)     # [batch, 512, 1, 1]
        x = torch.flatten(x, 1) # [batch, 512]
        x = self.fc(x)          # [batch, 14]

        return x



pipeline = transforms.Compose([
    transforms.Resize((227,227)),
    # transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomVerticalFlip(p=0.5), 
    transforms.ToTensor(),
    transforms.Normalize((0.369012),(0.482585))
])

 
# train_data = datasets.MNIST(root="./data",train=True,transform=pipeline,download=True)
# test_data = datasets.MNIST(root="./data",train=False,transform=pipeline,download=True)
train_data_yolo = YoloDataset(img_dir=img_dir,label_dir=label_dir,transform=pipeline,Is_train=True)
test_data_yolo = YoloDataset(img_dir=img_dir,label_dir=label_dir,transform=pipeline,Is_train=False)
train_loader = DataLoader(dataset=train_data_yolo,batch_size=Batch_Size,shuffle=True,collate_fn=yolo_collate_fn)
test_loader = DataLoader(dataset=test_data_yolo,batch_size=Batch_Size,shuffle=True,collate_fn=yolo_collate_fn)
# Pth_PATH = r"D:\Deep_Learn\mnist_final_result\98.0773206532975.pth"
module = ZFNet(num_classes=14).to(Device)
# state_dict = torch.load(Pth_PATH)
# module.load_state_dict(state_dict=state_dict)
# module.eval()
# Predicted_Images = "C:\\Users\\谭诚凯\\Desktop\\武汉\\武汉市建筑物数据\\WH_data"
# #预测
# def Pred_Translater(Pred):
#     if Pred == 0:
#         return "矩形"
#     if Pred == 1:
#         return "直线形"
#     if Pred == 2:
#         return "三角形"
#     if Pred == 3:
#         return "梯形"
#     if Pred == 4:
#         return "圆形"
#     if Pred == 5:
#         return "三叉形"
#     if Pred == 6:
#         return "廾形"
#     if Pred == 7:
#         return "C形"
#     if Pred == 8:
#         return "T形"
#     if Pred == 9:
#         return "U形"
#     if Pred == 10:
#         return "L形"
#     if Pred == 11:
#         return "十字形"
#     if Pred == 12:
#         return "Z形"
#     if Pred == 13:
#         return "H形"
# for filename in os.listdir(Predicted_Images):
#     if filename.endswith('.png'):
#         # 加载图像
#         image_path = os.path.join(Predicted_Images, filename)
#         image = Image.open(image_path).convert('L')  # 确保图像是 RGB 格式
#         # 预处理图像
#         image_tensor = pipeline(image)
#         image_tensor = image_tensor.to(Device)
#         image_tensor = image_tensor.unsqueeze(0)  # 增加批次维度
        
#         # 进行预测
#         with torch.no_grad():
#             prediction = module(image_tensor)
        
#         # 处理预测结果（根据你的任务进行）
#         # 假设你的模型输出是 logits，你可能需要应用 softmax 或 argmax
#         # 这里只是一个示例，你需要根据你的实际情况调整
#             _,probs = torch.max(prediction.data,1)
#             predicted_class = torch.argmax(prediction, dim=1).item()
        
#         # 打印或保存结果
#             print(f'Filename: {filename}, Predicted class: {Pred_Translater(predicted_class)}, Probabilities: {probs}')
        # 如果你想保存结果到文件，可以使用以下代码（根据你的需求调整）
        # with open(f'predictions_{filename}.txt', 'w') as f:
        #     f.write(f'Predicted class: {predicted_class}\nProbabilities: {probs}\n')
 
# 注意：上面的代码假设你的模型输出是分类任务的 logits。
# 如果你的任务是回归或其他类型的任务，你需要相应地调整预测结果的处理方式。
#预测
optimizer = opt.Adam(module.parameters(),lr = 0.0001,weight_decay=0.00005)

#定义图像参数
Epoch_List = []
Train_Accuracy_List = []
Test_Accuracy_List_Use = []
Train_Accuracy_Lines = []
Test_Accuracy_Lines = []
Avg_Loss_List = []
Avg_Loss_Lines = []
#定义图像参数
fig1,axe1 = plt.subplots()
fig2,axe2 = plt.subplots()


for epoch in range(1,Epoch_Lim+1):
    Epoch_List.append(epoch)
    Train_module(module,train_loader,optimizer=optimizer,epoch=epoch,device=Device)
    Train_Accuracy_List.append(Train_Accuracy_show)
    test_module(module,test_loader,Device)
    Test_Accuracy_List_Use.append(Test_Accuracy_Show)
    Avg_Loss_List.append(Avg_Loss)
    try:
        Train_Accuracy_Lines.remove(Train_Accuracy_Lines[-1])
        Test_Accuracy_Lines.remove(Test_Accuracy_Lines[-1])
        Avg_Loss_Lines.remove(Avg_Loss_Lines[-1])
    except Exception:
        pass
    Train_Accuracy_Lines = axe1.plot(Epoch_List,Train_Accuracy_List,linestyle = "dashed",c = "r",lw = 2)
    Test_Accuracy_Lines = axe1.plot(Epoch_List,Test_Accuracy_List_Use,c = "b",lw = 2)
    Avg_Loss_Lines = axe2.plot(Epoch_List,Avg_Loss_List,c = "g",lw = 2)

    axe1.set_xlabel("Epoch")
    axe1.set_ylabel("Accuracy")
    axe1.set_title("Train and Test Accuracy")
    axe1.legend(["Train_Accuracy","Test_Accuracy"],loc = "lower right")

    axe2.set_xlabel("Epoch")
    axe2.set_ylabel("Avg_Loss")
    axe2.set_title("Avg_Loss")
    axe2.legend(["Avg_Loss"],loc = "upper right")
    if epoch == Epoch_Lim:
        fig1.savefig(r"C:\Users\谭诚凯\Desktop\论文结果图\improved ZFNet_Conv_2_acc_new.png")
        fig2.savefig(r"C:\Users\谭诚凯\Desktop\论文结果图\improved ZFNet_Conv_2_loss_new.png")
        print("Fine!")
    # plt.show()
    plt.pause(0.1)
    Save_path = os.path.join(r"D:\improved_ZFNet_new",str(Test_Accuracy_Show)+".pth")
    torch.save(module.state_dict(),Save_path)
print("最大测试准确度：{:6f}".format(max(Test_Accuracy_List)))
folder_path = r"D:\improved_ZFNet_new"
all_pths = os.listdir(folder_path)
for pth_accuracy in all_pths:
    pth_path = os.path.join(folder_path,pth_accuracy)
    Saved_path = pth_path.split("\\")[-1].split(".")[0] + "." + pth_path.split("\\")[-1].split(".")[1]
    if str(Saved_path)  != str(max(Test_Accuracy_List)):
        os.remove(pth_path)
    else:
        pass
        print("Saved!")

#修正transform.normalize()后，Accuracy = 77.38498789346247 Type:Alexnet
#修正transforms.RandomHorizontalFlip(p=0.5)后，Accuracy = 77.62711864406779  Type:Alexnet
#调整lr=0.0001后效果明显，Accuracy = 78.8861985472155 Type:Alexnet
#使用ZFnet后，Accuracy = 79.90314769975787 Type：ZFnet
#使用ZFnet后，将Relu改为Relu6，Accuracy = 80.58111380145279 Type：ZFnet

#参数调整策略：不改变，Accuracy = 82.70783847980998
#参数调整策略：添加一层全连接层，无效 Accuracy = 81.61520190023752
#参数调整策略：不改变层全连接层层数，减半全连接层神经元数量，中立 Accuracy = 82.51781472684085
#参数调整策略：修正Normalize参数，中立 Accuracy = 82.13776722090262
#参数调整策略 data_v2.3 有效,Accuracy = 93.61702127659575
#参数调整策略 nn.AdaptiveAvgPool2d((10, 10))，中立 Accuracy = 93.43971631205673
#参数调整策略 data_v2.4 有效,Accuracy = 93.8501515807709
#参数调整策略 data_v2.5 中立,Accuracy = 93.8301515807709
#参数调整策略 降低lr与提高batch，有效，Accuracy = 93.93676916414032
#参数调整策略 依据数据修正mean与std，有效，Accuracy = 94.06669553919446
#参数调整策略 增加randomvertical(p = 0.25), 有效，Accuracy = 94.1966219142486
#参数调整策略 将randomvertical(p = 0.5)与randomhorizional(p = 0.5), 有效，Accuracy = 94.2399307059333
#参数调整策略 将所有激活函数修正为Relu而不是Relu6，有效，Accuracy = 94.45647466435686，此时batchsize = 128，epoch = 200
#参数调整策略 提高batchsize = 256，无效，Accuracy =  94.2399307059333，此时batchsize = 256，epoch = 100
#参数调整策略 降低weight_decay = 0.00005,有效， Accuracy = 94.62970983109571
#参数调整策略 添加RandomRotation(),无效
#参数调整策略 使用data_v3.0,有效，Accuracy = 96.96092619392185
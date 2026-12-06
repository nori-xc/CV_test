# 实验五：CNN卷积神经网络手写数字识别

### 202410315032-人工智能241-梁旭

## 一、实验目的

1. 理解卷积神经网络（CNN）的基本结构和工作原理，掌握卷积层、池化层、激活函数与全连接层在图像分类中的作用。
2. 掌握经典 LeNet 网络结构的设计思路，理解输入图像经过卷积、池化和展平操作后的特征图尺寸变化过程。
3. 熟悉使用 PyTorch 框架完成 MNIST 数据集加载、卷积神经网络构建、交叉熵损失计算以及 Adam 优化器训练与测试的完整流程。
4. 通过可视化原始图像及不同卷积层的特征图，直观理解卷积神经网络由浅层边缘笔画到深层抽象结构的逐层特征提取过程。

## 二、实验环境与数据集

开发平台：Python 3 + Jupyter Notebook

依赖库：PyTorch（卷积神经网络构建、自动求导、反向传播及模型训练）、TorchVision（MNIST 数据集加载与图像张量转换）、Matplotlib（原始手写数字图像与卷积特征图可视化）

测试素材：MNIST 手写数字数据集，包含 60,000 张训练图像和 10,000 张测试图像，每张图像为 28×28 像素的单通道灰度图像，涵盖数字 0～9 共 10 个类别，用于 LeNet 卷积神经网络的训练、测试评估及卷积层特征图可视化实验。

数据加载与计算设备配置代码如下：

```python
batch_size = 512
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

trainloader = torch.utils.data.DataLoader(
    datasets.MNIST(
        'data',
        train=True,
        download=True,
        transform=transforms.Compose([
            transforms.ToTensor()
        ])
    ),
    batch_size=batch_size,
    shuffle=True
)

testloader = torch.utils.data.DataLoader(
    datasets.MNIST(
        'data',
        train=False,
        download=True,
        transform=transforms.Compose([
            transforms.ToTensor()
        ])
    ),
    batch_size=batch_size,
    shuffle=False
)
```

数据预处理通过 `transforms.ToTensor()` 将灰度图像转换为形状为 `1×28×28`、像素值归一化至 `[0, 1]` 区间的张量。训练与测试批大小均设为 `batch_size = 512`，训练集开启随机打乱（`shuffle=True`）以提升训练效果，测试集关闭打乱（`shuffle=False`）以保证评估与可视化样本顺序一致；程序同时自动检测并优先使用 GPU 进行计算加速。

## 三、实验步骤

### 3.1 构建 LeNet 卷积神经网络

本次实验参考经典的 LeNet 结构，搭建包含两层卷积与平均池化模块、三层全连接层的卷积神经网络 `Net`。网络在卷积层和前两层全连接层后均采用 Sigmoid 激活函数引入非线性，池化层采用 2×2 窗口、步长为 2 的平均池化（`avg_pool2d`）逐步压缩特征图的空间尺寸。

其中，第一层卷积通过设置 `padding=2`，使 28×28 的输入经 5×5 卷积核运算后输出尺寸保持为 28×28；经第一次 2×2 平均池化后缩小至 14×14；第二层卷积不使用边缘填充，输出尺寸变为 `(14 - 5) + 1 = 10`，经第二次平均池化后得到 16 个 5×5 的特征图，展平为 400 维特征向量后送入全连接层完成分类。

模型定义与优化器初始化核心代码如下：

```python
class Net(nn.Module):
    def __init__(self):
        super(Net, self).__init__()
        self.conv1 = nn.Conv2d(in_channels=1, out_channels=6, kernel_size=5, padding=2)
        self.conv2 = nn.Conv2d(in_channels=6, out_channels=16, kernel_size=5)
        self.fc1 = nn.Linear(5 * 5 * 16, 120)
        self.fc2 = nn.Linear(120, 84)
        self.clf = nn.Linear(84, 10)

    def forward(self, x):
        x = self.conv1(x)
        x = torch.sigmoid(x)
        x = F.avg_pool2d(x, kernel_size=2, stride=2)

        x = self.conv2(x)
        x = torch.sigmoid(x)
        x = F.avg_pool2d(x, kernel_size=2, stride=2)

        x = torch.flatten(x, start_dim=1)
        x = self.fc1(x)
        x = torch.sigmoid(x)
        x = self.fc2(x)
        x = torch.sigmoid(x)
        x = self.clf(x)
        return x

model = Net().to(device)
optimizer = optim.Adam(model.parameters(), lr=1e-2)
print(model)
```

程序打印的模型结构输出如下：

```text
Net(
  (conv1): Conv2d(1, 6, kernel_size=(5, 5), stride=(1, 1), padding=(2, 2))
  (conv2): Conv2d(6, 16, kernel_size=(5, 5), stride=(1, 1))
  (fc1): Linear(in_features=400, out_features=120, bias=True)
  (fc2): Linear(in_features=120, out_features=84, bias=True)
  (clf): Linear(in_features=84, out_features=10, bias=True)
)
```

### 3.2 模型训练与测试流程

实验设置训练轮数 `epochs = 30`，使用 Adam 优化器（学习率 `lr = 1e-2`）和交叉熵损失函数 `F.cross_entropy` 进行优化。每轮迭代包含两个阶段：

1. **训练阶段**：调用 `model.train()` 将模型设为训练模式，遍历 `trainloader` 中的每个小批量数据，依次执行梯度清零、前向传播、计算交叉熵损失、反向传播及参数更新。
2. **测试阶段**：调用 `model.eval()` 切换至评估模式，并在 `torch.no_grad()` 上下文中关闭梯度计算以减少显存和计算开销。对整个测试集执行前向推理，采用 `reduction='sum'` 累加样本总损失并除以测试集总样本数得到精确的平均测试损失，同时统计预测正确的样本数计算测试准确率。

训练与测试的核心代码如下：

```python
epochs = 30
accs = []
losses = []

for epoch in range(epochs):
    model.train()
    for batch_idx, (x, y) in enumerate(trainloader):
        x = x.to(device)
        y = y.to(device)
        optimizer.zero_grad()
        out = model(x)
        loss = F.cross_entropy(out, y)
        loss.backward()
        optimizer.step()

    model.eval()
    correct = 0
    testloss = 0.0
    with torch.no_grad():
        for batch_idx, (x, y) in enumerate(testloader):
            x = x.to(device)
            y = y.to(device)
            out = model(x)
            testloss += F.cross_entropy(out, y, reduction='sum').item()
            pred = out.max(dim=1, keepdim=True)[1]
            correct += pred.eq(y.view_as(pred)).sum().item()

    acc = correct / len(testloader.dataset)
    testloss = testloss / len(testloader.dataset)
    accs.append(acc)
    losses.append(testloss)
    print('epoch:{}, loss:{:.4f}, acc:{:.4f}'.format(epoch + 1, testloss, acc))
```

### 3.3 卷积特征图可视化

为了直观观察卷积神经网络在内部提取特征的过程，在模型训练完成后保持评估模式并关闭梯度计算，分别提取测试批次数据经过第一层卷积激活后的特征图 `feature1`（6 通道，28×28）以及经第一次平均池化和第二层卷积激活后的特征图 `feature2`（16 通道，10×10）。随后选取前 5 张测试图像，对各层特征图沿通道维度求和（`sum(axis=0)`），绘制 3 行 5 列的灰度对比图，自上而下依次展示原始输入图像、第一层卷积特征图和第二层卷积特征图。

可视化核心代码如下：

```python
model.eval()
with torch.no_grad():
    feature1 = torch.sigmoid(model.conv1(x))
    pooled1 = F.avg_pool2d(feature1, kernel_size=2, stride=2)
    feature2 = torch.sigmoid(model.conv2(pooled1))

n = 5
img = x.detach().cpu().numpy()[:n]
feature_map1 = feature1.detach().cpu().numpy()[:n]
feature_map2 = feature2.detach().cpu().numpy()[:n]

fig, ax = plt.subplots(3, n, figsize=(10, 10))
for i in range(n):
    ax[0, i].imshow(img[i].sum(axis=0), cmap='gray')
    ax[0, i].axis('off')
    ax[1, i].imshow(feature_map1[i].sum(axis=0), cmap='gray')
    ax[1, i].axis('off')
    ax[2, i].imshow(feature_map2[i].sum(axis=0), cmap='gray')
    ax[2, i].axis('off')

plt.tight_layout()
plt.show()
```

![图1 原始图像与第一层、第二层卷积特征图可视化](result/feature_maps.png)

从上图可以看出，第一行展示的是 5 张原始手写数字测试样本（依次为数字 `4`、`6`、`6`、`7`、`8`）；第二行经第一层卷积后，数字的整体形状依然清晰可辨，笔画边缘轮廓呈现明显的明暗对比；第三行经池化与第二层卷积后，特征图分辨率明显降低，图像趋于抽象化，高亮响应主要集中在笔画交叉、拐角和闭合环等关键局部结构处。

## 四、实验结果与分析

### 4.1 模型训练与测试结果统计

30 轮训练与评估的实际运行日志如下（总耗时约 213.8 s，平均每轮约 7.1 s）：

```text
epoch:1,  loss:0.0403, acc:0.9913
epoch:2,  loss:0.0507, acc:0.9880
epoch:3,  loss:0.0483, acc:0.9879
epoch:4,  loss:0.0454, acc:0.9901
epoch:5,  loss:0.0503, acc:0.9871
epoch:6,  loss:0.0494, acc:0.9900
epoch:7,  loss:0.0437, acc:0.9910
epoch:8,  loss:0.0467, acc:0.9909
epoch:9,  loss:0.0462, acc:0.9908
epoch:10, loss:0.0400, acc:0.9905
epoch:11, loss:0.0512, acc:0.9906
epoch:12, loss:0.0507, acc:0.9896
epoch:13, loss:0.0491, acc:0.9902
epoch:14, loss:0.0591, acc:0.9890
epoch:15, loss:0.0502, acc:0.9902
epoch:16, loss:0.0486, acc:0.9904
epoch:17, loss:0.0570, acc:0.9895
epoch:18, loss:0.0523, acc:0.9897
epoch:19, loss:0.0578, acc:0.9897
epoch:20, loss:0.0557, acc:0.9900
epoch:21, loss:0.0520, acc:0.9912
epoch:22, loss:0.0491, acc:0.9916
epoch:23, loss:0.0503, acc:0.9916
epoch:24, loss:0.0501, acc:0.9913
epoch:25, loss:0.0506, acc:0.9913
epoch:26, loss:0.0503, acc:0.9916
epoch:27, loss:0.0509, acc:0.9911
epoch:28, loss:0.0506, acc:0.9916
epoch:29, loss:0.0511, acc:0.9912
epoch:30, loss:0.0509, acc:0.9918
```

对上述 30 轮测试指标进行汇总统计：

| 评价指标 | 实验结果 | 说明 |
| :--- | ---: | :--- |
| 最高测试准确率 | **99.18%** | 出现在第 30 轮 |
| 最低测试准确率 | **98.71%** | 出现在第 5 轮 |
| 平均测试准确率 | **99.04%** | 30 轮整体维持在 98.7%～99.2% |
| 最低测试损失 | **0.0400** | 出现在第 10 轮 |
| 最高测试损失 | **0.0591** | 出现在第 14 轮 |
| 最终测试损失 | **0.0509** | 第 30 轮测试结果 |
| 本次 30 轮训练耗时 | **213.8 s** | 平均约 7.1 s / epoch |

从运行日志可以观察到两点值得关注的现象：

1. **高准确率与收敛后期状态**：本次记录的 30 轮训练中，第 1 轮测试准确率已达到 99.13%，这是因为在 Jupyter Notebook 中重复运行训练单元时未重新实例化 `model`，模型在已有训练参数的基础上继续迭代，因此整段日志呈现的是模型进入收敛后期后的稳定表现。在后续 21～30 轮中，测试准确率始终稳定在 99.11%～99.18% 之间，并在第 30 轮达到最高值 **99.18%**，说明 LeNet 模型对 MNIST 测试集具备很强的分类能力。
2. **后期损失的轻微波动**：尽管后半段准确率稳步维持在 99.1% 以上，测试损失却在 `0.0400` 至 `0.0591` 之间存在小幅波动，第 14～20 轮损失略有抬升，随后稳定在 `0.050` 左右。这说明在模型已充分拟合训练集后，继续使用较大的固定学习率（`lr = 1e-2`）迭代，容易使模型对个别难分或误判样本的输出概率过于自信，从而推高交叉熵损失值，但整体并未出现严重的准确率退化。

### 4.2 卷积层特征提取效果分析

结合图 1 中 5 张手写数字（`4`、`6`、`6`、`7`、`8`）在网络不同阶段的可视化结果，可以较清晰地看到 CNN 逐层抽象的特征提取机制：

1. **第一层卷积特征图（`conv1`，28×28）**：由于 `conv1` 设置了 `padding=2`，特征图保持了与原图相同的空间分辨率。经 6 个 5×5 卷积核提取并沿通道叠加后，图像背景呈均匀灰度，数字笔画内部呈较暗响应，而笔画边缘尤其是斜向与拐折边界处呈现高亮轮廓。这表明浅层卷积主要负责捕捉局部边缘、笔画方向和明暗过渡等低级视觉特征。
2. **第二层卷积特征图（`conv2`，10×10）**：在经过 2×2 平均池化下采样至 14×14、再通过无填充的 5×5 卷积后，特征图尺寸压缩至 10×10，空间细节大幅减少，肉眼已难以直接还原出清晰的笔画线条。但从亮斑分布可以看出，网络的高响应区域集中在极具区分度的局部组合结构上，例如数字 `4` 的中段交叉处、两个数字 `6` 底部的闭合圆环区域、数字 `7` 上方横折拐角处以及数字 `8` 的弯曲交叉部位。

### 4.3 与多层感知机（MLP）的对比分析

结合实验四在相同 MNIST 数据集上完成的 MLP 实验结果，将本次 LeNet CNN 与前序各 MLP 模型进行横向对比：

| 模型配置 | 训练轮数 | 模型参数量 | 测试损失 | 测试准确率 |
| :--- | ---: | ---: | ---: | ---: |
| 基础 MLP + SGD（实验四） | 30 | 101,770 | 0.5995 | 86.26% |
| 基础 MLP + Adam（实验四） | 10 | 101,770 | 0.1941 | 94.48% |
| Deep MLP（BN + Dropout，实验四） | 10 | 243,658 | 0.0687 | 97.97% |
| **LeNet CNN + Adam（实验五）** | **30** | **61,706** | **0.0509** | **99.18%** |

从对比结果可以看出，本次实验构建的 LeNet 卷积神经网络参数量仅为 **61,706**，不仅远少于改进后的深层 MLP（约 24.4 万参数），甚至少于最简单的双层基础 MLP（约 10.2 万参数），却将测试准确率提升到了 **99.18%**，测试损失也进一步下降至 `0.05` 左右。

产生这种差异的主要原因在于网络结构对图像先验信息的利用方式不同：MLP 在输入阶段直接将 28×28 的二维图像展平为一维向量，破坏了像素间的空间邻域关系，且每个隐藏单元都与全部输入像素全连接，参数冗余较多；而 CNN 通过局部卷积核在二维平面上滑动实现**局部感受野**与**权值共享**，既大幅减少了参数量，又能有效提取局部笔画与形状结构，同时配合平均池化增强了模型对微小平移和书写形变的鲁棒性。

### 4.4 模型配置与优化讨论

结合实验结果，以下几个方面对卷积神经网络的训练表现具有重要影响：

1. **激活函数与池化方式的选择**：本实验沿用了经典 LeNet 的 Sigmoid 激活函数与平均池化，在较浅的 5 层网络中配合 Adam 优化器取得了良好效果。但在更深的网络结构中，Sigmoid 函数容易在饱和区引发梯度消失问题。若替换为 ReLU 激活函数与最大池化（MaxPool），通常能够进一步加快早期收敛速度并突出显著特征响应。
2. **学习率策略**：实验中固定使用 `lr = 1e-2`，虽然前期收敛快，但在收敛后期容易导致测试损失出现小幅震荡。若在训练中后期引入学习率衰减策略，有助于参数更平稳地收敛至更优解。
3. **特征可视化与模型评估拓展**：本实验通过通道求和方式直观展示了两层卷积的整体响应趋势；后续可进一步按单通道分别可视化各卷积核的特征图，以观察不同卷积核对横、竖、斜边等特定方向的分工，并结合损失/准确率曲线与混淆矩阵，深入分析剩余约 0.8% 误分类样本的具体原因。

## 五、实验小结

本次实验基于 PyTorch 框架搭建了经典的 LeNet 卷积神经网络，完成了 MNIST 手写数字数据集的加载、模型训练、测试集评估以及中间卷积层特征图的可视化分析。通过亲手编写 `Conv2d`、`avg_pool2d`、特征展平与全连接分类层的代码，并逐层推算张量形状从 `1×28×28` 变化至 `16×5×5` 再映射到 10 维分类输出的过程，我对卷积神经网络的数据流转和各层功能有了比单纯学习理论公式时更加扎实的理解。在实际测试中，该模型仅使用约 6.17 万个参数便取得了最高 99.18% 的测试准确率，明显优于前序实验中参数量更大的多层感知机模型，让我直观体会到了卷积操作在二维图像任务中的结构优势。

在实验过程中，让我印象最深刻的是卷积特征图的可视化结果。以前在课本中常看到“浅层提取边缘纹理、深层提取抽象语义”的描述，但一直比较抽象。这次将数字 `4`、`6`、`6`、`7`、`8` 的原始图像与两层卷积特征图并排展示后，可以非常清楚地观察到第一层卷积基本保留了数字轮廓并突出了笔画边界，而第二层卷积在池化和再次卷积后，空间尺寸缩小为 `10×10`，图像变得高度抽象，高亮区域集中在交叉点、圆环和拐角等判别性较强的局部位置。此外，通过分析训练日志我还注意到，在模型已经充分收敛后如果继续以较大的固定学习率重复训练，虽然准确率仍维持在 99% 以上，但测试损失会出现轻微波动，这也提醒我在后续实验中要注意模型参数初始化的规范性以及学习率的合理调整。

总的来说，这次实验不仅让我熟练掌握了使用 PyTorch 构建和训练基础 CNN 的流程，也让我从参数效率、空间特征提取以及可视化可解释性等多个角度加深了对卷积神经网络的认识。在接下来的学习中，我也计划进一步尝试对比不同激活函数、池化方式以及绘制训练曲线和混淆矩阵，更全面地分析卷积神经网络在不同场景下的表现与局限。


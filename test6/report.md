# 实验六：Inception网络与迁移学习

### 202410315032-人工智能241-梁旭

## 一、实验目的

1. 理解 Inception 网络的基本结构和设计思想，掌握多分支卷积、特征拼接以及 1×1 卷积降维在卷积神经网络中的作用。
2. 熟悉使用 PyTorch 加载 Inception-v3 网络及 ImageNet 预训练权重，通过修改分类层完成 Fashion-MNIST 数据集的图像分类任务。
3. 通过预训练全量微调、随机初始化训练和冻结主干网络三种策略的对照实验，研究迁移学习对模型收敛速度、分类准确率及训练成本的影响。
4. 利用混淆矩阵、分类评价指标和错误样本可视化，分析模型对不同类别的识别能力及存在的不足。
5. 通过 Inception 模块的多分支特征图及卷积参数量对比实验，进一步理解多尺度特征提取和 1×1 卷积降维的设计思想。

## 二、实验环境与数据集

**开发平台：** Python 3 + Jupyter Notebook

**依赖库：** PyTorch（网络构建、模型训练与自动求导）、TorchVision（数据集加载、图像预处理及预训练模型加载）、NumPy（数值计算）、Pandas（实验数据统计）、Matplotlib 和 Seaborn（实验结果可视化）、Scikit-learn（分类性能评价）。

**测试素材：** Fashion-MNIST 服装图像数据集，包含 60,000 张训练图像和 10,000 张测试图像，每张图像为 28×28 像素的单通道灰度图像，共包含以下十个类别：

| 标签 | 类别名称 | 中文含义 |
| --- | --- | --- |
| 0 | T-shirt/top | T恤/上衣 |
| 1 | Trouser | 裤子 |
| 2 | Pullover | 套头衫 |
| 3 | Dress | 连衣裙 |
| 4 | Coat | 外套 |
| 5 | Sandal | 凉鞋 |
| 6 | Shirt | 衬衫 |
| 7 | Sneaker | 运动鞋 |
| 8 | Bag | 包 |
| 9 | Ankle boot | 短靴 |

## 三、实验步骤

### 3.1 数据集加载与图像预处理

Fashion-MNIST 数据集中的原始图像为 28×28 的单通道灰度图像，而本次实验采用的 Inception-v3 预训练网络以 299×299 的三通道图像作为标准输入，因此需要在数据加载阶段进行图像尺寸调整和通道转换。同时，为了使输入数据更加符合 ImageNet 预训练模型的输入要求，使用 ImageNet 数据集的均值和标准差对图像进行归一化。

核心代码如下：

```python
mean = [0.485, 0.456, 0.406]
std = [0.229, 0.224, 0.225]

transform = transforms.Compose([
    transforms.Resize((299, 299)),
    transforms.Grayscale(num_output_channels=3),
    transforms.ToTensor(),
    transforms.Normalize(mean, std)
])

train_full = datasets.FashionMNIST(
    'data', train=True, download=True, transform=transform
)

test_full = datasets.FashionMNIST(
    'data', train=False, download=True, transform=transform
)

class_names = train_full.classes
```

在参考代码的基础上，本次实验采用分层抽样代替直接随机抽样，使每个类别包含相同数量的训练样本。同时从原始训练集中划分出独立的验证集，用于观察模型在训练过程中的泛化表现。

数据集划分代码如下：

```python
rng = np.random.default_rng(SEED)

train_targets = np.asarray(train_full.targets)
test_targets = np.asarray(test_full.targets)

train_idx, val_idx, test_idx = [], [], []
train_per_class = len(train_full) // n // 10

for label in range(10):
    indices = np.where(train_targets == label)[0]
    rng.shuffle(indices)

    train_idx.extend(indices[:train_per_class])
    val_idx.extend(indices[train_per_class:train_per_class + 20])

    indices = np.where(test_targets == label)[0]
    rng.shuffle(indices)
    test_idx.extend(indices[:100])

train_dataset = Subset(train_full, train_idx)
val_dataset = Subset(train_full, val_idx)
test_dataset = Subset(test_full, test_idx)

assert not set(train_idx) & set(val_idx)
```

程序实际运行输出如下：

```text
Training samples: 600
Validation samples: 200
Test samples: 1000

Training batches: 38
Validation batches: 13
Test batches: 63
Batch image shape: torch.Size([16, 3, 299, 299])
```

经过分层抽样后，每个类别分别包含 60 张训练图像、20 张验证图像和 100 张测试图像，避免了小样本条件下因随机抽样造成的类别分布不均衡问题。

从训练集中选取十个类别的代表性图像进行可视化：

<p align="center">
    <img src="./res/01_dataset_samples.png" width="85%">
</p>
<p align="center">图1 Fashion-MNIST数据集样本展示</p>

从图1可以看出，Fashion-MNIST 数据集中的不同类别具有一定的外观相似性。例如 T-shirt/top、Shirt 和 Pullover 在整体轮廓上比较接近，Sandal、Sneaker 和 Ankle boot 则具有相似的鞋底结构。

### 3.2 Inception-v3 网络构建

传统卷积神经网络通常采用多个卷积层依次堆叠的方式提取图像特征，而 Inception 网络在同一个模块中设置多个并行分支，通过不同尺度的卷积核和池化操作提取不同类型的特征，最后沿通道维度进行拼接。这种结构能够使网络在同一层中获得不同感受野下的特征表示。同时，Inception 模块在部分计算量较大的卷积之前使用 1×1 卷积进行通道降维，从而降低网络的参数量和计算开销。

本次实验直接调用 TorchVision 中的 Inception-v3 网络，并加载在 ImageNet 数据集上训练得到的预训练权重。由于原始网络用于 1000 类图像分类，而 Fashion-MNIST 仅包含十个类别，因此需要将原有的全连接分类层替换为具有十个输出节点的线性层。

核心代码如下：

```python
def build_model(pretrained=True, freeze=False):
    set_seed()

    weights = models.Inception_V3_Weights.DEFAULT if pretrained else None

    model = models.inception_v3(
        weights=weights,
        transform_input=True,
        init_weights=False
    )

    model.aux_logits = False
    model.AuxLogits = None

    if freeze:
        for param in model.parameters():
            param.requires_grad = False

    torch.manual_seed(SEED)
    model.fc = nn.Linear(model.fc.in_features, 10)

    return model.to(device)
```

### 3.3 模型训练与测试流程

实验设置训练轮数 `epochs = 10`，使用 Adam 优化器，学习率设置为 `1e-4`，通过交叉熵损失函数计算模型预测结果与真实标签之间的差异。

每轮迭代主要包含以下两个阶段：

- **训练阶段：** 调用 `model.train()` 将模型切换至训练模式，依次完成梯度清零、前向传播、损失计算、反向传播和参数更新。
- **验证阶段：** 调用 `model.eval()` 将模型切换至评估模式，并使用 `torch.no_grad()` 关闭梯度计算，统计验证集上的平均损失与分类准确率。

单轮训练核心代码如下：

```python
def train_epoch(model, loader, optimizer, freeze=False):
    model.train()

    if freeze:
        model.eval()
        model.fc.train()
        model.dropout.train()

    total_loss, correct = 0, 0

    for x, y in loader:
        x, y = x.to(device), y.to(device)

        optimizer.zero_grad()
        out = model(x)
        loss = F.cross_entropy(out, y)

        loss.backward()
        optimizer.step()

        total_loss += loss.item() * y.size(0)
        correct += (out.argmax(1) == y).sum().item()

    return (
        total_loss / len(loader.dataset),
        correct / len(loader.dataset)
    )
```

与直接对每个 Batch 的损失取平均不同，本次实验按照每个 Batch 中的实际样本数量累加损失，最后除以整个数据集的样本总数，从而避免最后一个 Batch 样本数量不足时造成统计偏差。

模型评估函数如下：

```python
@torch.no_grad()
def evaluate(model, loader):
    model.eval()
    total_loss = 0
    true, pred, confidence = [], [], []

    for x, y in loader:
        x, y = x.to(device), y.to(device)
        out = model(x)

        total_loss += F.cross_entropy(out, y).item() * y.size(0)
        conf, prediction = out.softmax(dim=1).max(dim=1)

        true.extend(y.cpu().numpy())
        pred.extend(prediction.cpu().numpy())
        confidence.extend(conf.cpu().numpy())

    true, pred = np.array(true), np.array(pred)

    return {
        'loss': total_loss / len(loader.dataset),
        'acc': np.mean(true == pred),
        'true': true,
        'pred': pred,
        'confidence': np.array(confidence)
    }
```

在模型评估过程中，除了计算损失和准确率，还记录每张图像的真实类别、预测类别以及 Softmax 最大预测概率，为后续混淆矩阵和错误分类分析提供数据。

基础模型训练与测试调用代码如下：

```python
results = {}

history, params = fit(
    model_pretrained,
    name='Pretrained Inception-v3'
)

test_result = evaluate(model_pretrained, test_loader)

results['Pretrained'] = {
    'history': history,
    'test': test_result,
    'params': params
}
```

每轮训练结束后记录训练损失、训练准确率、验证损失、验证准确率及训练耗时。完成十轮训练后，使用独立测试集对最终模型进行评价。

### 3.4 拓展实验一：不同迁移学习策略的对比

在完成基础实验后，我进一步思考Inception-v3 在 Fashion-MNIST 数据集上的分类能力，有多少来源于预训练模型已经学习到的特征？
对于只有 600 张训练图像的小样本任务，是否有必要更新整个网络的参数？

为了研究上述问题，本次实验设计了三组不同的训练策略：

| 实验组 | 权重初始化方式 | 主干网络 | 分类层 |
| --- | --- | --- | --- |
| Pretrained | ImageNet 预训练权重 | 参与训练 | 参与训练 |
| Random Init | 随机初始化 | 参与训练 | 参与训练 |
| Frozen | ImageNet 预训练权重 | 冻结 | 参与训练 |

其中：

- **Pretrained：** 在预训练权重的基础上对整个网络进行微调，使已经学习到的图像特征进一步适应 Fashion-MNIST 分类任务。
- **Random Init：** 不加载预训练权重，所有网络参数从随机初始化状态开始训练，用于研究预训练权重对模型收敛和分类性能的影响。
- **Frozen：** 冻结预训练网络的主干部分，仅训练最后的全连接分类层，用于研究已有特征的迁移能力及冻结网络对训练成本的影响。

随机初始化模型训练代码如下：

```python
model_random = build_model(pretrained=False)

history, params = fit(
    model_random,
    name='Randomly Initialized Inception-v3'
)

test_result = evaluate(model_random, test_loader)
```

冻结主干网络模型训练代码如下：

```python
model_frozen = build_model(
    pretrained=True,
    freeze=True
)

history, params = fit(
    model_frozen,
    name='Frozen Backbone',
    freeze=True
)

test_result = evaluate(model_frozen, test_loader)
```

### 3.5 拓展实验二：分类性能评价与错误样本分析

为了更加全面地评价模型的分类效果，在整体准确率之外，进一步绘制三组模型的归一化混淆矩阵，并统计各类别的召回率。混淆矩阵的纵轴表示真实类别，横轴表示预测类别。通过对每行进行归一化，可以直观观察每个类别中被正确分类以及被误分类到其他类别的样本比例。

核心代码如下：

```python
for name, result in results.items():
    cm = confusion_matrix(
        result['test']['true'],
        result['test']['pred'],
        labels=np.arange(10),
        normalize='true'
    )
```

同时，对预训练全量微调模型计算 Precision、Recall 和 F1-score：

```python
report = classification_report(
    y_true, y_pred,
    labels=np.arange(10),
    target_names=class_names,
    output_dict=True,
    zero_division=0
)

report_df = pd.DataFrame(report).T
display(report_df.round(4))
```

进一步筛选预测错误且置信度较高的十张测试图像进行可视化。

错误样本筛选代码如下：

```python
wrong_indices = np.where(y_true != y_pred)[0]

wrong_indices = wrong_indices[
    np.argsort(confidence[wrong_indices])[::-1]
]
```

### 3.6 拓展实验三：Inception 网络结构及卷积降维思想探究

#### 3.6.1 Inception 多分支特征提取与拼接验证

在完成网络训练后，为了进一步理解 Inception 模块的内部工作过程，本次实验选取 Inception-v3 中的第一个 Inception 模块 `Mixed_5b` 进行结构分析。

该模块包含四条并行分支，分别为：

1. **1×1 卷积分支：** 通过逐位置的通道变换进行特征提取。
2. **5×5 卷积分支：** 先使用 1×1 卷积进行降维，再通过 5×5 卷积提取较大空间范围内的特征。
3. **双 3×3 卷积分支：** 通过连续卷积逐步扩大有效感受野，并进行多次特征变换。
4. **池化分支：** 通过平均池化聚合局部信息，再使用 1×1 卷积调整通道数。

使用 PyTorch 的 Forward Hook 获取各条分支最后一层的输出特征图。

核心代码如下：

```python
model_pretrained = model_pretrained.to(device).eval()
block = model_pretrained.Mixed_5b

features = {}

branches = {
    '1x1 Conv': block.branch1x1,
    '5x5 Conv': block.branch5x5_2,
    'Double 3x3': block.branch3x3dbl_3,
    'Pooling': block.branch_pool,
    'Output': block
}

hooks = []

for name, layer in branches.items():
    hooks.append(layer.register_forward_hook(
        lambda m, i, o, name=name:
        features.update({name: o.detach().cpu()})
    ))

image, label = test_dataset[0]

try:
    with torch.no_grad():
        model_pretrained(image.unsqueeze(0).to(device))
finally:
    for hook in hooks:
        hook.remove()
```

获得四条分支的输出特征图后，使用 `torch.cat()` 沿通道维度进行手动拼接，并通过 `torch.allclose()` 验证拼接后的结果是否与 Inception 模块的实际输出一致。

```python
branch_names = list(branches.keys())[:4]

concat = torch.cat(
    [features[name] for name in branch_names],
    dim=1
)

print('Concatenated shape:', concat.shape)
print('Original output shape:', features['Output'].shape)

print(
    'Concatenation verification:',
    torch.allclose(concat, features['Output'])
)
```

此外，将各个分支的特征图沿通道维度取平均，并使用统一的颜色范围进行可视化，从而观察同一张输入图像在不同卷积分支中的特征响应差异。

#### 3.6.2 普通卷积与 Inception 降维卷积对比实验

Inception 网络除了采用多分支结构之外，另一个重要特点是在较大的卷积核之前使用 1×1 卷积降低输入通道数。为了更加直观地理解这种设计的优势，本次实验参考 `Mixed_5b` 模块中的 5×5 卷积分支，分别构建普通卷积与 Inception 式降维卷积。

两种结构分别为：

- 普通卷积：192 个输入通道直接经过 5×5 卷积，输出 64 个通道。
- 降维卷积：首先使用 1×1 卷积将 192 个输入通道降低至 48 个通道，再通过 5×5 卷积输出 64 个通道。

核心代码如下：

```python
standard_conv = nn.Conv2d(
    192, 64, kernel_size=5,
    padding=2, bias=False
)

inception_conv = nn.Sequential(
    nn.Conv2d(192, 48, kernel_size=1, bias=False),
    nn.Conv2d(48, 64, kernel_size=5, padding=2, bias=False)
)

x = torch.randn(1, 192, 35, 35)

with torch.no_grad():
    out1 = standard_conv(x)
    out2 = inception_conv(x)

print('Input shape:', x.shape)
print('Standard Conv output:', out1.shape)
print('Inception Conv output:', out2.shape)
print('Same output shape:', out1.shape == out2.shape)
```

## 四、实验结果与分析

### 4.1 预训练 Inception-v3 模型训练结果

使用 ImageNet 预训练权重初始化 Inception-v3 网络，在 Fashion-MNIST 小样本训练集上进行十轮全量微调。

实际训练结果如下：

| Epoch | Train Loss | Train Accuracy | Validation Loss | Validation Accuracy |
| --- | --- | --- | --- | --- |
| 1 | 1.6029 | 52.33% | 0.9543 | 81.50% |
| 2 | 0.6158 | 83.17% | 0.5296 | 84.50% |
| 3 | 0.3202 | 92.67% | 0.3994 | 86.00% |
| 4 | 0.2350 | 95.17% | 0.4997 | 85.50% |
| 5 | 0.1396 | 97.50% | 0.4991 | 87.00% |
| 6 | 0.1283 | 96.50% | 0.4415 | 86.00% |
| 7 | 0.0916 | 97.67% | 0.3890 | 88.50% |
| 8 | 0.0850 | 98.17% | 0.4083 | 89.00% |
| 9 | 0.1008 | 97.67% | 0.4772 | 88.00% |
| 10 | 0.0723 | 97.83% | 0.5411 | 85.50% |

训练损失与准确率变化曲线如下：

<p align="center">
    <img src="./res/02_baseline_training.png" width="90%">
</p>
<p align="center">图2 预训练Inception-v3模型损失与准确率曲线</p>

从图2可以看出，模型在训练初期具有较快的收敛速度。训练损失由第 1 轮的 1.6029 下降至第 3 轮的 0.3202，训练准确率也由 52.33% 提升至 92.67%。这与预训练模型已经具备一定图像特征提取能力的预期一致。随着训练继续进行，训练损失进一步降低，并在第 10 轮达到 0.0723，训练准确率达到 97.83%。但是，验证集准确率并未始终随着训练准确率的提升而增加，而是在第 8 轮达到最高值 89.00% 后出现下降。

对基础模型的主要评价指标进行汇总：

| 评价指标 | 实验结果 |
| --- | --- |
| 最高训练准确率 | 98.17%（第8轮） |
| 最高验证准确率 | 89.00%（第8轮） |
| 最低验证损失 | 0.3890（第7轮） |
| 最终训练准确率 | 97.83% |
| 最终验证准确率 | 85.50% |
| 最终测试准确率 | 81.90% |
| 最终测试损失 | 0.5948 |
| 训练时间 | 799.09 s |
| 平均每轮训练时间 | 79.91 s |

### 4.2 不同迁移学习策略的收敛效果分析

三组模型的训练损失、验证损失、训练准确率和验证准确率对比结果如下：

<p align="center">
    <img src="./res/03_training_comparison.png" width="90%">
</p>
<p align="center">图3 不同迁移学习策略的收敛效果对比</p>

对比三组模型的主要训练指标：

| 模型 | 第1轮验证准确率 | 最高验证准确率 | 最终训练准确率 | 最终验证准确率 |
| --- | --- | --- | --- | --- |
| Pretrained | 81.50% | 89.00% | 97.83% | 85.50% |
| Random Init | 10.00% | 80.00% | 85.33% | 75.00% |
| Frozen | 40.50% | 80.50% | 79.67% | 80.50% |

从实验结果可以观察到以下现象：

**（1）预训练权重能够明显改善模型训练初期的收敛表现。**

预训练全量微调模型在第 1 轮训练结束后，验证准确率便达到 81.50%，而随机初始化模型此时的验证准确率仅为 10.00%，接近十分类任务的均匀随机猜测水平。随着训练轮数增加，随机初始化模型的分类能力逐渐提升，但在整个实验过程中，其验证准确率始终低于预训练全量微调模型。

产生这种差异的一个可能原因是 ImageNet 预训练模型已经学习到边缘、纹理、轮廓等具有一定通用性的视觉特征，这些特征能够在新任务中被继续利用。而随机初始化模型需要在有限的训练样本中重新学习这些基础特征，因此需要更多训练过程。

**（2）冻结主干网络的训练过程更加平稳。**

冻结主干模型的训练损失由 2.2713 逐渐下降至 1.0680，验证准确率由 40.50% 稳步提升至 80.50%。虽然其训练准确率低于其他两组模型，但训练过程中验证准确率整体保持上升趋势，没有出现全量微调模型在后期较明显的验证性能下降。由于冻结主干后只有分类层能够更新，模型无法进一步调整主干特征以适应新的任务，但同时也降低了大量网络参数在小样本条件下过度拟合训练数据的可能性。

**（3）训练准确率较高并不一定意味着泛化能力更强。**

随机初始化模型最终训练准确率为 85.33%，高于冻结主干模型的 79.67%，但其最终验证准确率只有 75.00%，低于冻结主干模型的 80.50%。这说明在本次小样本分类任务中，已有的预训练特征能够为模型提供较好的泛化基础，仅依靠提高训练集准确率并不能保证模型在未知样本上取得更好的表现。

### 4.3 不同迁移学习策略的分类准确率与训练成本对比

对三组模型最终测试结果进行汇总：

| 模型 | 测试损失 | 测试准确率 | 可训练参数量 | 训练时间 |
| --- | --- | --- | --- | --- |
| Pretrained | 0.5948 | 81.90% | 21,806,058 | 799.09 s |
| Random Init | 0.8497 | 72.90% | 21,806,058 | 811.39 s |
| Frozen | 1.0952 | 77.30% | 20,490 | 232.74 s |

<p align="center">
    <img src="./res/04_model_performance.png" width="95%">
</p>
<p align="center">图4 不同训练策略的分类性能与训练成本对比</p>

程序进一步输出的定量分析结果如下：

```text
========== Quantitative Analysis ==========

Pretraining accuracy gain: 9.00 pp
Fine-tuning accuracy gain over freezing: 4.60 pp
Trainable parameter reduction: 99.9060%
Training time reduction: 70.87%
```

从测试结果来看，预训练全量微调模型获得了最高的分类准确率，为 81.90%，相比随机初始化模型提升了 9.00 个百分点。在两组模型可训练参数量、学习率和训练轮数相同的情况下，预训练权重带来了较为明显的分类性能提升。冻结主干模型的测试准确率为 77.30%，虽然相比全量微调模型下降了 4.60 个百分点，但仍比随机初始化模型高出 4.40 个百分点。

冻结主干模型仅需要训练最后一层全连接网络，其可训练参数量为：

$$
P=2048\times10+10=20490
$$

相比全量微调模型，其可训练参数量减少了 99.9060%，训练时间由 799.09 s 缩短至 232.74 s，减少了 70.87%，相同训练轮数下的速度约为全量微调模型的 3.43 倍。

### 4.4 混淆矩阵与各类别分类性能分析

为了进一步分析三组模型在不同服装类别上的分类效果，分别绘制其归一化混淆矩阵。

<p align="center">
    <img src="./res/05_confusion_matrices.png" width="100%">
</p>
<p align="center">图5 三组模型的归一化混淆矩阵</p>

从图5可以看出，预训练全量微调模型的预测结果整体更加集中在主对角线上，但不同类别之间仍然存在较为明显的识别性能差异。其中，Shirt 类别在三组模型中均表现出较大的分类难度，尤其是在随机初始化模型中，其召回率仅为 7%，大量 Shirt 图像被错误分类为其他外观相似的上衣类别。

进一步统计三组模型在十个类别上的召回率：

| 类别 | Pretrained | Random Init | Frozen |
| --- | --- | --- | --- |
| T-shirt/top | 80.00% | 76.00% | 83.00% |
| Trouser | 94.00% | 94.00% | 92.00% |
| Pullover | 69.00% | 79.00% | 75.00% |
| Dress | 76.00% | 57.00% | 66.00% |
| Coat | 75.00% | 62.00% | 56.00% |
| Sandal | 85.00% | 89.00% | 79.00% |
| Shirt | 59.00% | 7.00% | 46.00% |
| Sneaker | 100.00% | 81.00% | 90.00% |
| Bag | 96.00% | 93.00% | 97.00% |
| Ankle boot | 85.00% | 91.00% | 89.00% |

<p align="center">
    <img src="./res/06_class_accuracy.png" width="95%">
</p>
<p align="center">图6 不同训练策略下各类别召回率对比</p>

结合图5和图6，可以得到以下分析：

1. **Trouser 和 Bag 类别在三组模型中均取得了较高的召回率。** 这可能是因为裤子和包具有相对独立的整体轮廓，与其他服装类别之间的形态差异较为明显。

2. **Shirt、Pullover 和 Coat 等上衣类别更容易出现相互混淆。** 这些服装在整体轮廓、袖口和衣领结构方面具有一定相似性，而 Fashion-MNIST 原始图像仅为 28×28 像素，局部细节信息较为有限。

3. **预训练权重对于部分难分类别具有明显的改善作用。** 例如 Shirt 类别的召回率由随机初始化模型的 7.00% 提升至全量微调模型的 59.00%，提升了 52 个百分点。

4. **全量微调模型虽然取得了最高的整体准确率，但并未在所有类别上获得最佳结果。** 例如 Pullover、Sandal 和 Ankle boot 类别中，随机初始化模型的召回率反而更高，说明不同训练策略对各类别特征的学习效果存在差异。

为了更加全面地评价预训练全量微调模型的分类能力，进一步计算 Precision、Recall 和 F1-score 指标。

精确率计算公式为：

$$
Precision=\frac{TP}{TP+FP}
$$

召回率计算公式为：

$$
Recall=\frac{TP}{TP+FN}
$$

F1-score 计算公式为：

$$
F1=\frac{2\times Precision\times Recall}{Precision+Recall}
$$

实验结果如下：

| 类别 | Precision | Recall | F1-score |
| --- | --- | --- | --- |
| T-shirt/top | 0.7273 | 0.8000 | 0.7619 |
| Trouser | 0.9895 | 0.9400 | 0.9641 |
| Pullover | 0.7841 | 0.6900 | 0.7340 |
| Dress | 0.8172 | 0.7600 | 0.7876 |
| Coat | 0.7009 | 0.7500 | 0.7246 |
| Sandal | 1.0000 | 0.8500 | 0.9189 |
| Shirt | 0.5463 | 0.5900 | 0.5673 |
| Sneaker | 0.7812 | 1.0000 | 0.8772 |
| Bag | 0.9897 | 0.9600 | 0.9746 |
| Ankle boot | 0.9551 | 0.8500 | 0.8995 |
| Macro avg | 0.8291 | 0.8190 | 0.8210 |

其中，Sneaker 类别的召回率达到 100%，说明测试集中的 100 张运动鞋图像均被正确识别。但是其 Precision 仅为 0.7812，这表明部分其他类别的鞋类图像也被错误预测成 Sneaker。而 Shirt 类别的 F1-score 仅为 0.5673，是十个类别中表现最差的类别，说明模型对于外观相似的上衣类别仍然缺乏足够的区分能力。这一现象说明，仅通过召回率或者整体准确率无法充分评价模型对某个类别的识别能力，还需要结合 Precision 和 F1-score 进行综合分析。

### 4.5 错误分类样本分析

为了进一步研究模型产生分类错误的可能原因，从预训练全量微调模型的测试结果中选取预测错误且置信度最高的十张图像进行展示。

程序实际运行输出如下：

```text
Misclassified samples: 181
Error rate: 18.10%
```

<p align="center">
    <img src="./res/08_misclassified_samples.png" width="90%">
</p>
<p align="center">图7 预训练模型的高置信度错误分类样本</p>

从图7可以观察到，错误分类样本主要表现出以下几种情况：

**（1）相似服装类别之间的混淆。**

部分上衣图像被错误识别为其他上衣类别。这些服装在整体轮廓、袖口和衣领等局部结构上具有一定相似性，模型可能难以根据有限的图像信息完成准确区分。

**（2）相似鞋类之间的混淆。**

部分 Sandal 和 Ankle boot 图像被错误识别为 Sneaker。这些图像均具有较为明显的鞋底及鞋身轮廓，在低分辨率条件下，鞋口、鞋帮高度等用于区分类别的局部特征可能不够明显。

**（3）高置信度误判现象。**

部分错误分类样本具有很高的预测置信度，说明模型即使对某个预测结果具有较高的置信度，也不意味着该预测一定正确。虽然本次实验将原始图像由 28×28 放大至 299×299，但是插值操作只能改变图像尺寸，并不能恢复原始图像中不存在的纹理和细节信息。因此，图像放大虽然满足了 Inception-v3 的输入要求，但并不能从根本上解决不同服装类别之间的细节区分问题。此外，高置信度误判现象也说明，模型输出的 Softmax 概率不能直接等同于预测结果的可靠程度。在实际应用中，除了关注分类准确率之外，还应该关注模型在错误样本上的预测置信度。

### 4.6 Inception 多分支结构与特征图分析

通过 Forward Hook 获取 `Mixed_5b` 模块四条分支的输出，程序实际运行结果如下：

```text
1x1 Conv : (1, 64, 35, 35)
5x5 Conv : (1, 64, 35, 35)
Double 3x3 : (1, 96, 35, 35)
Pooling : (1, 32, 35, 35)
Output : (1, 256, 35, 35)
```

各条分支的输出形状统计如下：

| 分支 | 输出通道数 | 特征图尺寸 |
| --- | --- | --- |
| 1×1 Conv | 64 | 35×35 |
| 5×5 Conv | 64 | 35×35 |
| Double 3×3 Conv | 96 | 35×35 |
| Pooling Branch | 32 | 35×35 |
| Inception Output | 256 | 35×35 |

可以看出，虽然四条分支采用不同的卷积及池化方式，但最终输出特征图的空间尺寸均为 35×35，因此可以沿通道维度进行拼接。

拼接后的特征图通道数量为：

$$
C_{out}=64+64+96+32=256
$$

通过 `torch.cat()` 和 `torch.allclose()` 进行手动拼接验证，实际输出如下：

```text
========== Inception Verification ==========

1x1 Conv: 64 channels
5x5 Conv: 64 channels
Double 3x3: 96 channels
Pooling: 32 channels

Concatenated shape: torch.Size([1, 256, 35, 35])
Original output shape: torch.Size([1, 256, 35, 35])
Concatenation verification: True
```

验证结果为 `True`，说明手动拼接得到的特征图与 Inception 模块的实际输出一致，从代码层面验证了 Inception 模块的多分支特征融合机制。

进一步对四条分支的平均特征响应进行可视化：

<p align="center">
    <img src="./res/09_inception_branch_features.png" width="100%">
</p>
<p align="center">图8 Inception模块各卷积分支的平均特征响应</p>

从图8可以观察到，原始图像中的服装轮廓与横向条纹在不同分支中形成了不同的空间响应：

- **1×1 卷积分支：** 整体响应较强，在服装轮廓及部分条纹区域表现出较为明显的高亮特征。
- **5×5 卷积分支：** 特征响应分布与 1×1 卷积分支存在一定差异，部分空间结构表现出较大范围内的连续变化。
- **双 3×3 卷积分支：** 在服装边缘和内部结构处形成了不同于其他分支的响应分布。
- **池化分支：** 整体平均响应较弱，但仍保留了一定的空间结构信息。

### 4.7 1×1 卷积降维对参数量及计算量的影响

为了进一步验证 Inception 网络使用 1×1 卷积进行通道降维的实际意义，对普通卷积与降维卷积进行参数量和理论计算量比较。

首先，验证两种卷积结构的输入和输出尺寸，程序运行结果如下：

```text
Input shape: torch.Size([1, 192, 35, 35])

Standard Conv output: torch.Size([1, 64, 35, 35])
Inception Conv output: torch.Size([1, 64, 35, 35])

Same output shape: True
```

可以看出，两种卷积结构均将 192×35×35 的输入特征图转换为 64×35×35 的输出特征图。

理论计算量比较相关统计代码如下：

```python
conv_models = {
    'Standard Conv': standard_conv,
    'Inception Conv': inception_conv
}

conv_results = []

for name, conv in conv_models.items():
    params = sum(p.numel() for p in conv.parameters())
    macs = params * 35 * 35

    conv_results.append({
        'Structure': name,
        'Parameters': params,
        'MACs': macs,
        'GFLOPs': 2 * macs / 1e9
    })

conv_df = pd.DataFrame(conv_results)
display(conv_df.round(6))
```

程序实际统计结果如下：

| 卷积结构 | 参数量 | MACs | GFLOPs |
| --- | --- | --- | --- |
| Standard Conv | 307,200 | 376,320,000 | 0.752640 |
| Inception Conv | 86,016 | 105,369,600 | 0.210739 |

<p align="center">
    <img src="./res/10_convolution_comparison.png" width="85%">
</p>
<p align="center">图9 普通卷积与Inception降维卷积的计算效率对比</p>

从实验结果可以看出，在保持输入、输出特征图尺寸相同的情况下，Inception 式降维卷积的参数量和理论计算量均减少了 72%。1×1 卷积本身虽然增加了一次卷积操作，但是它能够提前压缩输入通道数，使后续计算量较大的 5×5 卷积在较低维度的特征图上执行，从而显著降低整体计算开销。

## 五、实验小结

本次实验基于 PyTorch 框架加载了 Inception-v3 网络及其 ImageNet 预训练权重，完成了 Fashion-MNIST 数据集的加载、图像预处理、模型训练与测试。在仅使用 600 张训练图像的条件下，经过十轮训练，预训练全量微调模型最终取得了 81.90% 的测试准确率。

通过本次实验，我对迁移学习的理解比之前更加深入。以前学习卷积神经网络时，我主要关注网络结构以及模型是如何通过反向传播学习特征的，而对于已经训练好的网络为什么能够应用于其他图像分类任务，并没有十分直观的认识。这次通过对比预训练全量微调、随机初始化和冻结主干网络三种训练策略，我发现预训练权重不仅能够改善模型的初期收敛表现，还能够在训练数据较少的情况下提升模型的分类能力。在分类性能分析中，我发现整体准确率并不能充分反映模型对不同类别的识别能力。例如，预训练模型对于 Sneaker 的召回率达到 100%，但其 Precision 仅为 78.12%，说明部分其他鞋类图像被错误地识别为运动鞋。而 Shirt 类别的 F1-score 仅为 0.5673，说明模型对于外观相似的上衣类别仍然存在较大的识别困难。在错误样本可视化中，我还观察到了高置信度误判现象。这使我认识到，在评价模型时不仅需要关注最终准确率，还应该结合混淆矩阵、各类别评价指标以及实际错误样本进行综合分析。

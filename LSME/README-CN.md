# LSME: 基于局部注意力与专家门控网络的序列推荐模型

## 项目简介
LSME (Lightweight Sequential Matching with Experts) 是一个高效的序列推荐模型框架，结合了轻量级注意力机制和混合专家模型，旨在提供精准且高效的序列推荐服务。该框架特别适用于处理用户行为序列数据，能够捕捉用户兴趣的动态变化和长期偏好。
![LSME Model Architecture](images/模型架构.png)
## 主要特点
- **轻量级设计**：采用LightSANs (Lightweight Self-Attention) 机制降低计算复杂度
- **混合专家模型**：通过MoE (Mixture-of-Experts) 门控机制提高模型表达能力
- **多任务支持**：支持多种损失函数，包括BPR Loss、Hinge Loss和Binary Cross-Entropy
- **丰富的评估指标**：内置HR、Recall、MRR、NDCG、覆盖率和多样性等多种评估指标
- **灵活的数据集支持**：内置多个常用推荐数据集的处理工具

## 目录结构
├── LSME-main/           # 主程序目录
│   └── LSME_movies_run.py  # 电影数据集运行脚本
├── core/                # 核心代码目录
│   ├── evaluator/       # 评估工具
│   │   ├── assessment.py   # 评估指标实现
│   │   └── evaluator.py    # 评估器
│   ├── layers/          # 神经网络层定义
│   │   ├── core.py         # 核心层实现
│   │   └── adaptive_lightsans.py # 自适应LightSANs实现
│   └── models/          # 模型定义
│       ├── losses.py       # 损失函数实现
│       └── matching/       # 匹配模型
└── data/                # 数据处理和存储
├── datasets/        # 数据集处理模块
├── beauty/          # Beauty数据集
├── books/           # Books数据集
├── games/           # Games数据集
├── ml-1m/           # MovieLens 1M数据集
└── STEAM/           # Steam数据集



## 环境配置

1. 确保已安装Python 3.7+和pip
2. 创建并激活虚拟环境：

```bash
python -m venv .venv
# Windows
source .venv\Scripts\activate
# Linux/macOS
source .venv/bin/activate
```

3. 安装必要的依赖：

```bash
pip install tensorflow abseil-py numpy pandas scikit-learn
```

## 快速开始

### 运行MovieLens 1M示例

```bash
cd LSME-main
python LSME_movies_run.py
```

这将自动处理MovieLens 1M数据集，然后训练和评估LSME模型。

## 模型架构

LSME模型的核心架构包括以下组件：

1. **输入嵌入层**：将用户行为序列中的项目ID转换为低维嵌入向量
2. **位置编码**：为序列添加位置信息，帮助模型理解序列顺序
3. **Transformer编码器**：捕捉序列中的长距离依赖关系
4. **LightSANs层**：使用轻量级注意力机制减少计算复杂度，提高模型效率
5. **MoE门控机制**：通过专家网络和门控网络组合多个专家的输出，增强模型表达能力
6. **输出层**：生成最终的推荐结果

### 核心组件详解

#### 1. LightSANs (Lightweight Self-Attention)
LightSANs通过局部窗口注意力和低秩投影降低了传统自注意力机制的计算复杂度，同时保持了相当的表达能力。它的主要特点包括：
- 局部窗口注意力：将序列分割成多个窗口，每个位置只关注其所在窗口内的元素
- 低秩投影：使用低秩矩阵近似全秩变换，减少参数数量
- 滑动窗口机制：通过滑动窗口覆盖整个序列，确保全局信息的捕捉

#### 2. MoE (Mixture-of-Experts)
MoE通过门控网络动态选择和组合多个专家网络的输出，使模型能够专注于不同类型的用户-项目交互模式。其核心组件包括：
- 多个并行的专家网络：每个专家网络专注于数据的不同模式
- 门控网络：根据输入动态决定每个专家的权重
- 加权融合机制：结合专家网络的输出，生成最终结果

#### 3. 损失函数
LSME支持多种损失函数，可以根据不同的任务需求选择合适的损失函数：
- **BPR Loss**：贝叶斯个性化排序损失，适用于隐式反馈数据
- **Hinge Loss**：铰链损失，对离群值具有较好的鲁棒性
- **Binary Cross-Entropy Loss**：二元交叉熵损失，适用于显式反馈数据
- **组合损失**：可以通过权重组合多种损失函数

## 支持的数据集

LSME框架内置了对多个常用推荐数据集的支持：

- **MovieLens 1M**：电影评分数据集，包含约100万条评分记录，来自6000多名用户对4000多部电影的评价
- **Beauty**：亚马逊Beauty产品评分数据集，包含用户对美容产品的评分
- **Books**：亚马逊Books产品评分数据集，包含用户对书籍的评分
- **Games**：亚马逊Video Games产品评分数据集，包含用户对电子游戏的评分
- **Steam**：Steam游戏平台的用户评论和游戏数据，包含用户对游戏的评价和互动

每个数据集都已经预处理为序列推荐任务所需的格式，包括训练集、验证集和测试集。

## 参数配置

在`LSME_movies_run.py`文件中，您可以调整以下主要参数以优化模型性能：

```python
# 嵌入维度
self.embedding_dim = 64
# Transformer块数量
self.num_blocks = 3
# 注意力头数
self.num_heads = 2
# 前馈网络隐藏层维度
self.ffn_dim = 64
# 专家网络数量
self.num_experts = 4
# 丢弃率
self.dropout_rate = 0.1
# L2正则化系数
self.l2_reg = 0.0001
# 学习率
self.learning_rate = 0.001
# 训练轮数
self.epochs = 20
# 批量大小
self.batch_size = 512
```

## 评估指标

LSME框架支持以下评估指标来全面衡量模型性能：

- **命中率 (HR)**：衡量推荐列表中包含用户实际选择项目的比例
- **召回率 (Recall)**：衡量推荐列表中覆盖用户实际兴趣的比例
- **平均倒数排名 (MRR)**：衡量正确项目在推荐列表中的位置
- **归一化折损累积增益 (NDCG)**：考虑了推荐项目的相关性和位置
- **覆盖率**：衡量推荐系统覆盖的项目比例，反映系统的多样性
- **多样性**：衡量推荐列表中项目的多样性，反映系统的新颖性

## 模型工作流程

LSME模型的典型工作流程如下：

1. **数据预处理**：加载原始数据集，构建用户行为序列，并分割为训练集、验证集和测试集
2. **特征提取**：将用户和项目的ID转换为嵌入向量，并添加位置编码
3. **模型训练**：通过前向传播计算预测结果，使用选定的损失函数计算损失，并通过反向传播更新模型参数
4. **模型评估**：在测试集上评估模型性能，计算各种评估指标
5. **推荐生成**：为每个用户生成推荐列表

## 技术亮点

1. **高效性**：通过LightSANs机制大幅降低计算复杂度，使模型能够处理较长的用户行为序列
2. **表达能力**：通过MoE机制组合多个专家网络的输出，增强模型的表达能力
3. **灵活性**：支持多种损失函数和评估指标，可以根据不同的任务需求进行调整
4. **可扩展性**：模块化的设计使模型易于扩展和修改，可以方便地添加新的组件和功能

## 模型扩展

您可以通过修改以下文件来扩展或自定义模型：

- `core/models/matching/LSME.py`：修改模型的主要结构
- `core/layers/core.py`：添加或修改神经网络层
- `core/layers/adaptive_lightsans.py`：调整LightSANs的实现
- `core/models/losses.py`：实现新的损失函数
- `core/evaluator/assessment.py`：添加新的评估指标

## 输入输出示例

#### 输入输出示例
输入：用户的历史行为序列
```python
# 用户ID和其历史交互的项目ID序列
user_id = 1
item_seq = [101, 102, 103, 104, 105]  # 用户1先后交互了项目101,102,103,104,105
```

输出：为用户推荐的项目列表
```python
# 模型为用户生成的Top-N推荐列表
recommended_items = [106, 107, 108, 109, 110]  # 推荐项目106,107,108,109,110
```

## 许可证

本项目采用MIT许可证。详情请参见LICENSE文件。

## 引用

如果您在研究中使用了本项目，请考虑引用：

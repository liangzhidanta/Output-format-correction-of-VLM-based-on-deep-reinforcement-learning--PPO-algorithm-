# 使用强化学习的格式修正（原型）

基于深度强化学习(PPO算法)的VLM输出格式修正系统，专门用于解决VLM微调后JSON格式遵循能力减弱的问题。

## 项目概述

本系统使用强化学习训练一个神经网络模型，该模型能够接收VLM生成的不规范JSON输出，并将其修正为格式正确的JSON。系统采用两阶段训练策略：
1. **监督学习预训练**：让模型掌握基本的JSON格式转换规则
2. **PPO强化学习微调**：进一步优化模型的格式修正能力

## 核心组件

### 1. data_processor.py - 数据处理器
处理文本与张量之间的转换：
- `text_to_indices()`: 将文本转换为索引序列
- `indices_to_text()`: 将索引序列转换为文本
- `batch_texts_to_tensor()`: 批量处理文本数据
- 构建字符级词汇表(112个字符)

### 2. rule_scorer.py - 规则打分器
评估修正后文本的质量，提供强化学习的奖励信号：
- `is_valid_json()`: 检查JSON格式是否正确
- `score()`: 综合评分(格式正确性+语义保持度-修改惩罚)
- `_calculate_semantic_similarity()`: 计算语义相似度

### 3. supervised_pretrain.py - 监督学习预训练器
使用标注数据预训练模型：
- `train_step()`: 执行监督学习训练步骤
- `pretrain()`: 完整预训练流程
- 保存预训练模型供后续RL训练使用

### 4. final_format_fixer.py - 最终格式修正器
使用训练好的模型进行推理：
- `fix_format()`: 修正单个文本的格式
- `fix_and_evaluate()`: 修正并评估结果
- 支持演示模式和交互模式

## 模型架构

采用Actor-Critic架构：
- **Actor网络**: 生成格式修正动作
- **Critic网络**: 评估状态价值
- 基于LSTM的序列到序列模型
- 字符级处理，支持任意长度文本

## 训练流程

### 阶段一：监督学习预训练
```bash
python supervised_pretrain.py
```
- 使用配对的不规范/规范JSON数据
- 通过交叉熵损失优化模型参数
- 使模型掌握基本的格式转换能力

### 阶段二：PPO强化学习微调
(在supervised_pretrain.py中实现)
- 使用规则打分器提供奖励信号
- PPO算法更新网络参数
- 提升模型在复杂情况下的修正能力

## 使用方法

### 1. 预训练模型
```bash
python supervised_pretrain.py
```

### 2. 格式修正演示
```bash
python final_format_fixer.py --mode demo
```

### 3. 交互式格式修正
```bash
python final_format_fixer.py --mode interactive
```

## 修正能力

模型能够处理多种常见的JSON格式错误：

1. **缺失引号**:
   - 输入: `{name: Alice, age: 30}`
   - 输出: `{"name": "Alice", "age": 30}`

2. **缺失逗号**:
   - 输入: `{"a": 1 "b": 2}`
   - 输出: `{"a": 1, "b": 2}`

3. **括号不匹配**: 自动检测并修复

4. **代码块标记**: 自动移除```json```等标记

## 性能指标

在测试数据集上：
- 预训练准确率: 100%
- PPO训练最佳成功率: 100%
- 最终测试成功率: 50%

## 文件说明

- `data_processor.py`: 数据处理模块
- `rule_scorer.py`: 规则打分器
- `supervised_pretrain.py`: 监督学习预训练器
- `final_format_fixer.py`: 最终格式修正器
- `pretrained_model.pth`: 预训练模型权重
- `best_rl_model.pth`: 最佳强化学习模型
- `final_rl_model.pth`: 最终强化学习模型

## 优化方向与扩展

本文档详细说明了当前原型系统的优化方向、模型改进建议、数据集扩展方法以及格式泛化策略。

### 当前系统架构回顾

#### Actor网络（策略网络）
- **当前实现**：基于LSTM的序列到序列模型
- **输入**：字符级索引序列（不规范JSON）
- **输出**：字符级概率分布（修正后的JSON）
- **架构**：嵌入层 → LSTM层 → 线性输出层

#### Critic网络（价值网络）
- **当前实现**：独立的LSTM网络
- **输入**：字符级索引序列
- **输出**：状态价值评估
- **架构**：嵌入层 → LSTM层 → 线性输出层

#### 判别器/评估器
- **当前实现**：基于规则的打分器（RuleScorer）
- **功能**：提供奖励信号
- **评估维度**：
  - 格式正确性（+10分/-5分）
  - 语义保持度（0-5分）
  - 修改程度惩罚（-0.1×字符数）

### 优化方向

#### 1. Actor网络优化

##### a) Transformer架构替代LSTM
**优势**：
- 更强的长距离依赖建模能力
- 并行化训练，训练速度更快
- 在序列生成任务中表现更优

**实现建议**：
```python
class TransformerActor(nn.Module):
    def __init__(self, vocab_size, d_model=512, nhead=8, num_layers=6):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, d_model)
        encoder_layer = nn.TransformerEncoderLayer(d_model, nhead)
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers)
        self.output_projection = nn.Linear(d_model, vocab_size)
```

##### b) 预训练语言模型微调
**优势**：
- 利用大规模预训练知识
- 更好的语言理解能力
- 更少的训练数据需求

**实现建议**：
- 使用BERT、GPT或T5作为基础模型
- 冻结部分层，仅微调输出层
- 适配序列到序列任务

##### c) 多任务学习
**优势**：
- 同时学习多种格式修正
- 提高模型泛化能力
- 更好的特征表示

**实现建议**：
- 共享编码器，不同解码器
- 多任务损失函数组合

#### 2. Critic网络优化

##### a) 更复杂的值函数估计
**改进点**：
- 当前仅使用LSTM，可增加注意力机制
- 考虑历史奖励信息
- 多尺度价值评估

##### b) 双重Critic网络（Double Critic）
**优势**：
- 减少值函数过估计
- 提高训练稳定性
- 更准确的价值评估

#### 3. 判别器/评估器优化

##### a) 神经网络判别器替代规则打分器
**优势**：
- 更复杂的评估标准
- 可学习的评估函数
- 更好的奖励信号

**实现建议**：
```python
class NeuralScorer(nn.Module):
    def __init__(self, vocab_size, hidden_size=256):
        super().__init__()
        self.encoder = nn.LSTM(vocab_size, hidden_size, batch_first=True)
        self.classifier = nn.Sequential(
            nn.Linear(hidden_size, 128),
            nn.ReLU(),
            nn.Linear(128, 3)  # 格式正确性、语义保持、修改程度
        )
```

##### b) 多维度奖励设计
**改进点**：
- 格式语法正确性
- 语义一致性评估
- 结构完整性检查
- 用户偏好建模

### 4. 训练策略优化

#### a) 课程学习（Curriculum Learning）
**概念**：从简单例子开始训练，逐步增加难度
**优势**： 
- 更容易的初始学习
- 更快的收敛速度
- 更好地处理复杂情况

#### b) 后见之明经验回放（Hindsight Experience Replay, HER）
**概念**：从不同角度重新评估失败的尝试
**优势**：
- 更高效地利用训练数据
- 更好地泛化到新场景

#### c) 自我模仿学习（Self-imitation Learning）
**概念**：在训练过程中学习成功的修正示例
**优势**：
- 强化良好行为
- 提高收敛速度

### 5. 数据集扩展

#### a) 合成数据生成
**方法**：
- 基于模板的生成
- 基于语法规则的生成
- 对正确示例的扰动

#### b) 真实世界数据收集
**来源**：
- 包含畸形JSON的公共数据集
- 真实世界的VLM输出
- 用户生成内容

#### c) 主动学习
**概念**：选择性地标记模型不确定的数据
**优势**：
- 减少标注成本
- 更有效的数据集扩展

### 6. 格式泛化

#### a) 多格式支持
**目标格式**：
- XML
- YAML
- CSV
- 自定义领域特定格式

**实现**：
- 格式特定的编码器/解码器
- 通用格式验证器

#### b) 格式无关的修正
**概念**：学习适用于多种格式的通用格式修正规则
**方法**：
- 基于抽象语法树（AST）的处理
- 通用语法验证

### 7. 部署与应用

#### a) 实时修正
**要求**：
- 低延迟推理
- 模型优化（量化、剪枝）
- 边缘部署支持

#### b) 与VLM集成
**方法**：
- 流水线集成
- 端到端训练
- 反馈循环以持续改进

## 扩展建议

1. **增加训练数据**: 使用更大规模的数据集
2. **优化奖励函数**: 设计更精细的奖励机制
3. **改进模型架构**: 使用Transformer等更强大架构
4. **支持更多格式**: 扩展到XML、YAML等其他格式
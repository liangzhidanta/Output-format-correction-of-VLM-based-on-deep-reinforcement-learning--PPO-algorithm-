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

## 扩展建议

1. **增加训练数据**: 使用更大规模的数据集
2. **优化奖励函数**: 设计更精细的奖励机制
3. **改进模型架构**: 使用Transformer等更强大架构
4. **支持更多格式**: 扩展到XML、YAML等其他格式
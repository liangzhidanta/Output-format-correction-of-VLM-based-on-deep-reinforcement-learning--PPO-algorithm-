"""
数据处理模块
"""
import torch
import json
from typing import List, Tuple, Dict

class DataProcessor:
    """
    数据处理器，用于处理文本数据
    """
    def __init__(self, max_vocab_size: int = 10000):
        self.max_vocab_size = max_vocab_size
        self.char_to_idx = {}
        self.idx_to_char = {}
        self.vocab_size = 0
        self._build_vocab()
    
    def _build_vocab(self):
        """
        构建词汇表
        """
        # 基本字符集
        chars = ['<PAD>', '<UNK>', '<START>', '<END>']
        # 添加ASCII字符
        for i in range(32, 127):
            chars.append(chr(i))
        # 添加一些常见的UTF-8字符
        chars.extend(['{', '}', '[', ']', ':', ',', '"', "'", '\\', '/', '.', '!', '?'])
        
        # 限制词汇表大小
        chars = chars[:self.max_vocab_size]
        
        # 创建映射
        self.char_to_idx = {char: idx for idx, char in enumerate(chars)}
        self.idx_to_char = {idx: char for idx, char in enumerate(chars)}
        self.vocab_size = len(chars)
    
    def text_to_indices(self, text: str, max_length: int = 128) -> List[int]:
        """
        将文本转换为索引序列
        """
        indices = [self.char_to_idx.get('<START>', 1)]  # 开始标记
        
        for char in text:
            if len(indices) >= max_length - 1:
                break
            indices.append(self.char_to_idx.get(char, self.char_to_idx.get('<UNK>', 1)))
            
        # 添加结束标记
        indices.append(self.char_to_idx.get('<END>', 2))
        
        # 填充到最大长度
        while len(indices) < max_length:
            indices.append(self.char_to_idx.get('<PAD>', 0))
            
        return indices[:max_length]
    
    def indices_to_text(self, indices: List[int]) -> str:
        """
        将索引序列转换为文本
        """
        chars = []
        for idx in indices:
            if idx == self.char_to_idx.get('<END>', 2):
                break
            if idx != self.char_to_idx.get('<PAD>', 0) and idx != self.char_to_idx.get('<START>', 1):
                chars.append(self.idx_to_char.get(idx, '<UNK>'))
        return ''.join(chars)
    
    def batch_texts_to_tensor(self, texts: List[str], max_length: int = 128) -> torch.Tensor:
        """
        将文本批次转换为张量
        """
        batch_indices = []
        for text in texts:
            indices = self.text_to_indices(text, max_length)
            batch_indices.append(indices)
        return torch.tensor(batch_indices, dtype=torch.long)
    
    def tensor_to_texts(self, tensor: torch.Tensor) -> List[str]:
        """
        将张量转换为文本列表
        """
        texts = []
        for indices in tensor:
            text = self.indices_to_text(indices.tolist())
            texts.append(text)
        return texts

class FormatDataset:
    """
    格式修正数据集
    """
    def __init__(self, data_processor: DataProcessor):
        self.data_processor = data_processor
        self.samples = self._create_sample_data()
    
    def _create_sample_data(self) -> List[Tuple[str, str]]:
        """
        创建示例数据（可以替换为真实数据集）
        """
        # 格式错误的输入和对应的正确格式
        samples = [
            ('{name: Alice, age: 30}', '{"name": "Alice", "age": 30}'),
            ('{status: true, code: 200}', '{"status": true, "code": 200}'),
            ('{"products": ["laptop", "mouse" "keyboard": 999.99}', '{"products": ["laptop", "mouse"], "keyboard": 999.99}'),
            ('"message": "Hello World", "timestamp": 1234567890}', '{"message": "Hello World", "timestamp": 1234567890}'),
            ('{user: {id: 123, name: "Bob"}, active: true}', '{"user": {"id": 123, "name": "Bob"}, "active": true}'),
            ('{data: [1, 2, 3] count: 3}', '{"data": [1, 2, 3], "count": 3}'),
            ('{"error": "not found" code: 404}', '{"error": "not found", "code": 404}'),
            ('{response: {status: "success", value: null}}', '{"response": {"status": "success", "value": null}}'),
            ('"name": "Charlie" "age": 25 "city": "NYC"}', '{"name": "Charlie", "age": 25, "city": "NYC"}'),
            ('{items: [apple, banana, orange] total: 3}', '{"items": ["apple", "banana", "orange"], "total": 3}'),
        ]
        return samples
    
    def __len__(self) -> int:
        return len(self.samples)
    
    def __getitem__(self, idx: int) -> Tuple[str, str]:
        return self.samples[idx]
    
    def get_batch(self, batch_size: int) -> List[Tuple[str, str]]:
        """
        获取一批数据
        """
        import random
        batch_indices = random.sample(range(len(self.samples)), min(batch_size, len(self.samples)))
        return [self.samples[i] for i in batch_indices]

# 测试数据处理模块
if __name__ == "__main__":
    # 创建数据处理器
    processor = DataProcessor()
    print(f"词汇表大小: {processor.vocab_size}")
    
    # 测试文本转换
    test_text = '{name: "Alice", age: 30}'
    indices = processor.text_to_indices(test_text)
    reconstructed = processor.indices_to_text(indices)
    
    print(f"原文本: {test_text}")
    print(f"索引序列: {indices[:10]}...")  # 只显示前10个
    print(f"重构文本: {reconstructed}")
    
    # 测试批次转换
    test_texts = ['{name: "Alice"}', '{status: true}']
    tensor = processor.batch_texts_to_tensor(test_texts)
    reconstructed_texts = processor.tensor_to_texts(tensor)
    
    print(f"\n批次测试:")
    print(f"原文本: {test_texts}")
    print(f"张量形状: {tensor.shape}")
    print(f"重构文本: {reconstructed_texts}")
    
    # 测试数据集
    dataset = FormatDataset(processor)
    print(f"\n数据集大小: {len(dataset)}")
    sample = dataset[0]
    print(f"样本: {sample}")
    
    batch = dataset.get_batch(3)
    print(f"批次样本: {batch}")
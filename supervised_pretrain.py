"""
监督学习预训练脚本
用于初始化PPO模型的参数
"""
import torch
import torch.nn as nn
import torch.optim as optim
from data_processor import DataProcessor

class ActorCritic(nn.Module):
    """
    Actor-Critic网络，用于PPO算法
    """
    def __init__(self, vocab_size: int, embedding_dim: int = 128, hidden_dim: int = 256):
        super(ActorCritic, self).__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim)
        self.actor_lstm = nn.LSTM(embedding_dim, hidden_dim, batch_first=True)
        self.critic_lstm = nn.LSTM(embedding_dim, hidden_dim, batch_first=True)
        self.actor_head = nn.Linear(hidden_dim, vocab_size)
        self.critic_head = nn.Linear(hidden_dim, 1)
        self.hidden_dim = hidden_dim
        
    def forward(self, x: torch.Tensor) -> tuple:
        """
        前向传播
        """
        embedded = self.embedding(x)
        
        # Actor网络
        actor_output, _ = self.actor_lstm(embedded)
        logits = self.actor_head(actor_output)
        
        # Critic网络
        critic_output, _ = self.critic_lstm(embedded)
        values = self.critic_head(critic_output)
        
        return logits, values

class FormatDataset:
    """
    格式修正数据集
    """
    def __init__(self, data_processor: DataProcessor):
        self.data_processor = data_processor
        self.samples = self._create_sample_data()
    
    def _create_sample_data(self) -> list:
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
    
    def __getitem__(self, idx: int) -> tuple:
        return self.samples[idx]
    
    def get_batch(self, batch_size: int) -> list:
        """
        获取一批数据
        """
        import random
        batch_indices = random.sample(range(len(self.samples)), min(batch_size, len(self.samples)))
        return [self.samples[i] for i in batch_indices]

class SupervisedPretrainer:
    """
    监督学习预训练器
    """
    def __init__(self, vocab_size: int):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = ActorCritic(vocab_size=vocab_size).to(self.device)
        self.data_processor = DataProcessor()
        self.dataset = FormatDataset(self.data_processor)
        self.criterion = nn.CrossEntropyLoss()
        self.optimizer = optim.Adam(self.model.parameters(), lr=0.001)
        
    def text_to_target_tensor(self, text: str, max_length: int = 128) -> torch.Tensor:
        """
        将文本转换为目标张量（用于监督学习）
        """
        indices = self.data_processor.text_to_indices(text, max_length)
        return torch.tensor(indices, dtype=torch.long)
    
    def create_training_pairs(self) -> list:
        """
        创建训练对（输入文本，目标文本）
        """
        # 使用数据集中的样本
        samples = []
        for i in range(len(self.dataset.samples)):
            input_text, target_text = self.dataset.samples[i]
            samples.append((input_text, target_text))
        return samples
    
    def train_step(self, input_text: str, target_text: str) -> float:
        """
        执行一次监督学习训练步骤
        """
        # 转换输入和目标
        input_tensor = self.data_processor.batch_texts_to_tensor([input_text]).to(self.device)
        target_tensor = self.text_to_target_tensor(target_text).to(self.device)
        
        # 前向传播
        logits, _ = self.model(input_tensor)
        
        # 计算损失
        # 重塑logits以匹配交叉熵损失的期望输入
        logits = logits.view(-1, logits.size(-1))
        target = target_tensor.view(-1)
        loss = self.criterion(logits, target)
        
        # 反向传播
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        
        return loss.item()
    
    def pretrain(self, epochs: int = 100):
        """
        预训练模型
        """
        print(f"开始监督学习预训练...")
        print(f"设备: {self.device}")
        print(f"训练样本数: {len(self.dataset.samples)}")
        print("-" * 40)
        
        training_pairs = self.create_training_pairs()
        
        for epoch in range(epochs):
            total_loss = 0
            for input_text, target_text in training_pairs:
                loss = self.train_step(input_text, target_text)
                total_loss += loss
            
            avg_loss = total_loss / len(training_pairs)
            
            if (epoch + 1) % 20 == 0:
                print(f"Epoch {epoch+1:3d}/{epochs} | 平均损失: {avg_loss:.4f}")
                
                # 测试一个样本
                self.test_sample()
        
        print("-" * 40)
        print("预训练完成!")
        
        # 保存预训练模型
        torch.save(self.model.state_dict(), "pretrained_model.pth")
        print("预训练模型已保存到: pretrained_model.pth")
        
        return self.model
    
    def test_sample(self):
        """
        测试一个样本
        """
        # 使用数据集中的一个样本
        import random
        sample = random.choice(self.dataset.samples)
        input_text, target_text = sample
        
        # 转换输入
        input_tensor = self.data_processor.batch_texts_to_tensor([input_text]).to(self.device)
        
        # 前向传播
        with torch.no_grad():
            logits, _ = self.model(input_tensor)
        
        # 获取预测
        predicted = torch.argmax(logits, dim=-1)
        predicted_text = self.data_processor.indices_to_text(predicted[0].cpu().tolist())
        
        print(f"  测试样本:")
        print(f"    输入: {input_text}")
        print(f"    目标: {target_text}")
        print(f"    预测: {predicted_text}")

def main():
    """
    主函数
    """
    print("监督学习预训练脚本")
    print("=" * 30)
    
    # 初始化预训练器
    data_processor = DataProcessor()
    pretrainer = SupervisedPretrainer(vocab_size=data_processor.vocab_size)
    
    # 开始预训练
    pretrainer.pretrain(epochs=100)

if __name__ == "__main__":
    main()
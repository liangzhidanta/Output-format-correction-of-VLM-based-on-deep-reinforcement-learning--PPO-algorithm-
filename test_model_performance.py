"""
PPO模型效果测试脚本
"""
import torch
from data_processor import DataProcessor
from rule_scorer import RuleScorer

# 定义ActorCritic模型（与训练时相同）
import torch.nn as nn
import torch.nn.functional as F

class ActorCritic(nn.Module):
    def __init__(self, vocab_size: int, embedding_dim: int = 128, hidden_dim: int = 256):
        super(ActorCritic, self).__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim)
        self.actor_lstm = nn.LSTM(embedding_dim, hidden_dim, batch_first=True)
        self.critic_lstm = nn.LSTM(embedding_dim, hidden_dim, batch_first=True)
        self.actor_head = nn.Linear(hidden_dim, vocab_size)
        self.critic_head = nn.Linear(hidden_dim, 1)
        self.hidden_dim = hidden_dim
        
    def forward(self, x: torch.Tensor) -> tuple:
        embedded = self.embedding(x)
        actor_output, _ = self.actor_lstm(embedded)
        logits = self.actor_head(actor_output)
        critic_output, _ = self.critic_lstm(embedded)
        values = self.critic_head(critic_output)
        return logits, values
    
    def act(self, x: torch.Tensor) -> tuple:
        logits, values = self.forward(x)
        probs = F.softmax(logits, dim=-1)
        dist = torch.distributions.Categorical(probs)
        action = dist.sample()
        log_prob = dist.log_prob(action)
        return action, log_prob, values.squeeze(-1)

def test_model_performance():
    """
    测试不同模型的性能
    """
    print("PPO模型效果测试")
    print("=" * 50)
    
    # 初始化组件
    data_processor = DataProcessor()
    scorer = RuleScorer()
    
    # 测试模型列表
    models = {
        "预训练模型": "pretrained_model.pth",
        "最佳RL模型": "best_rl_model.pth",
        "最终RL模型": "final_rl_model.pth"
    }
    
    # 测试数据
    test_cases = [
        '{name: Alice, age: 30}',
        '{"products": ["laptop", "mouse" "keyboard": 999.99}',
        '{user: {id: 123, name: "Bob"}, active: true}',
        '{"message": "Hello World", "timestamp": 1234567890}',
        '{data: [1, 2, 3] count: 3}',
    ]
    
    results = {}
    
    for model_name, model_path in models.items():
        print(f"\n测试 {model_name}:")
        print("-" * 30)
        
        # 加载模型
        try:
            model = ActorCritic(vocab_size=data_processor.vocab_size)
            model.load_state_dict(torch.load(model_path, map_location='cpu'))
            model.eval()
            print(f"✓ 成功加载 {model_name}")
        except Exception as e:
            print(f"✗ 加载 {model_name} 失败: {e}")
            continue
        
        # 测试每个案例
        model_success = 0
        for i, test_case in enumerate(test_cases, 1):
            # 处理输入
            input_tensor = data_processor.batch_texts_to_tensor([test_case])
            
            # 执行动作
            with torch.no_grad():
                action, _, _ = model.act(input_tensor)
            
            # 转换输出
            output_text = data_processor.indices_to_text(action[0].tolist())
            
            # 评估结果
            is_valid = scorer.is_valid_json(output_text)
            score = scorer.score(test_case, output_text)
            
            print(f"  案例 {i}: {'✓' if is_valid else '✗'} (得分: {score:.2f})")
            print(f"    输入: {test_case}")
            print(f"    输出: {output_text}")
            
            if is_valid:
                model_success += 1
        
        success_rate = model_success / len(test_cases)
        results[model_name] = success_rate
        print(f"  {model_name} 成功率: {success_rate:.2f} ({model_success}/{len(test_cases)})")
    
    # 总结
    print("\n" + "=" * 50)
    print("模型性能对比:")
    for model_name, success_rate in results.items():
        print(f"  {model_name}: {success_rate:.2f}")
    
    return results

def analyze_model_architecture():
    """
    分析模型架构
    """
    print("\n模型架构分析")
    print("=" * 30)
    
    data_processor = DataProcessor()
    model = ActorCritic(vocab_size=data_processor.vocab_size)
    
    print(f"词汇表大小: {data_processor.vocab_size}")
    print(f"嵌入维度: 128")
    print(f"LSTM隐藏单元: 256")
    print(f"模型参数数量: {sum(p.numel() for p in model.parameters()):,}")
    
    # 各层参数数量
    print("\n各层参数数量:")
    for name, param in model.named_parameters():
        print(f"  {name}: {param.numel():,}")

if __name__ == "__main__":
    # 分析模型架构
    analyze_model_architecture()
    
    # 测试模型性能
    test_model_performance()
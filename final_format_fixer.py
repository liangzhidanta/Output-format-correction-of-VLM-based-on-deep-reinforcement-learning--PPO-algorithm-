"""
最终推理脚本 - 使用训练好的PPO模型进行格式修正
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from data_processor import DataProcessor
from rule_scorer import RuleScorer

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
    
    def act(self, x: torch.Tensor) -> tuple:
        """
        执行动作
        """
        logits, values = self.forward(x)
        probs = F.softmax(logits, dim=-1)
        dist = torch.distributions.Categorical(probs)
        action = dist.sample()
        log_prob = dist.log_prob(action)
        return action, log_prob, values.squeeze(-1)

class FinalFormatFixer:
    """
    最终格式修正器
    """
    def __init__(self, model_path: str = "best_rl_model.pth"):
        # 初始化组件
        self.data_processor = DataProcessor()
        self.model = ActorCritic(vocab_size=self.data_processor.vocab_size)
        self.scorer = RuleScorer()
        
        # 加载训练好的模型
        try:
            self.model.load_state_dict(torch.load(model_path, map_location='cpu'))
            self.model.eval()
            print(f"成功加载训练模型: {model_path}")
        except Exception as e:
            print(f"加载模型失败: {e}")
            # 尝试加载预训练模型
            try:
                self.model.load_state_dict(torch.load("pretrained_model.pth", map_location='cpu'))
                self.model.eval()
                print("使用预训练模型")
            except Exception as e2:
                print(f"加载预训练模型也失败: {e2}")
                print("使用随机初始化的模型")
    
    def fix_format(self, input_text: str) -> str:
        """
        修正文本格式
        
        Args:
            input_text: 输入文本
            
        Returns:
            修正后的文本
        """
        # 处理输入
        input_tensor = self.data_processor.batch_texts_to_tensor([input_text])
        
        # 执行动作
        with torch.no_grad():
            action, _, _ = self.model.act(input_tensor)
        
        # 转换输出
        output_text = self.data_processor.tensor_to_texts(action)[0]
        
        return output_text
    
    def fix_and_evaluate(self, input_text: str) -> dict:
        """
        修正文本格式并评估结果
        
        Args:
            input_text: 输入文本
            
        Returns:
            包含修正结果和评估信息的字典
        """
        # 修正格式
        corrected_text = self.fix_format(input_text)
        
        # 评估结果
        is_valid = self.scorer.is_valid_json(corrected_text)
        score = self.scorer.score(input_text, corrected_text)
        
        return {
            'input': input_text,
            'output': corrected_text,
            'is_valid': is_valid,
            'score': score
        }

def demo_final_results():
    """
    演示最终结果
    """
    print("最终格式修正结果演示")
    print("=" * 40)
    
    # 创建修正器
    fixer = FinalFormatFixer()
    
    # 测试案例
    test_cases = [
        '{name: Alice, age: 30}',
        '{"products": ["laptop", "mouse" "keyboard": 999.99}',
        '"status": "success", "code": 200}',
        '{user: {id: 123, name: "Bob"}, active: true}',
        '{"message": "Hello World", "timestamp": 1234567890}',
        '{data: [1, 2, 3] count: 3}',
        '{"error": "not found" code: 404}',
        '{response: {status: "success", value: null}}',
    ]
    
    print(f"测试案例数量: {len(test_cases)}")
    print()
    
    success_count = 0
    
    for i, test_case in enumerate(test_cases, 1):
        print(f"测试案例 {i}:")
        
        # 修正并评估
        result = fixer.fix_and_evaluate(test_case)
        
        print(f"  输入: {result['input']}")
        print(f"  输出: {result['output']}")
        print(f"  格式正确: {result['is_valid']}")
        print(f"  得分: {result['score']:.2f}")
        
        if result['is_valid']:
            success_count += 1
            print("  ✓ 修正成功")
        else:
            print("  ✗ 修正失败")
        
        print("-" * 30)
    
    print(f"总体成功率: {success_count}/{len(test_cases)} ({success_count/len(test_cases)*100:.1f}%)")

def interactive_fixer():
    """
    交互式格式修正器
    """
    print("交互式格式修正器")
    print("=" * 30)
    print("输入 'quit' 退出")
    print()
    
    # 创建修正器
    fixer = FinalFormatFixer()
    
    while True:
        try:
            input_text = input("请输入需要修正的文本: ")
            if input_text.lower() == 'quit':
                break
                
            result = fixer.fix_and_evaluate(input_text)
            print(f"输入: {result['input']}")
            print(f"输出: {result['output']}")
            print(f"格式正确: {result['is_valid']} (得分: {result['score']:.2f})")
            print()
        except KeyboardInterrupt:
            break
        except Exception as e:
            print(f"处理出错: {e}")
            print()

def main():
    """
    主函数
    """
    import argparse
    
    parser = argparse.ArgumentParser(description="最终格式修正器")
    parser.add_argument("--mode", choices=["demo", "interactive"], default="demo",
                       help="运行模式: demo(演示) 或 interactive(交互)")
    
    args = parser.parse_args()
    
    if args.mode == "demo":
        demo_final_results()
    elif args.mode == "interactive":
        interactive_fixer()

if __name__ == "__main__":
    main()
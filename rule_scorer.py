"""
规则打分器 - 用于评估修正后文本的质量
"""
import json
import re

class RuleScorer:
    """
    规则打分器，用于评估文本格式的正确性
    """
    def __init__(self):
        pass
    
    def is_valid_json(self, text: str) -> bool:
        """
        检查文本是否为有效的JSON格式
        """
        try:
            # 预处理：移除可能的代码块标记
            text = self._preprocess_text(text)
            json.loads(text)
            return True
        except json.JSONDecodeError:
            return False
    
    def _preprocess_text(self, text: str) -> str:
        """
        预处理文本，移除常见的格式问题
        """
        # 移除代码块标记
        if text.startswith("```json"):
            text = text[7:]
        if text.startswith("```"):
            text = text[3:]
        if text.endswith("```"):
            text = text[:-3]
            
        return text.strip()
    
    def score(self, original_text: str, corrected_text: str) -> float:
        """
        为修正后的文本打分
        
        评分标准：
        1. 格式正确性 (+10 分)
        2. 语义保持度 (0-5 分)
        3. 修改程度惩罚 (-0.1 * 修改字符数)
        """
        score = 0.0
        
        # 1. 格式正确性
        if self.is_valid_json(corrected_text):
            score += 10.0
        else:
            score -= 5.0
            
        # 2. 语义保持度 (使用字符级相似度)
        semantic_score = self._calculate_semantic_similarity(original_text, corrected_text)
        score += semantic_score
        
        # 3. 修改程度惩罚
        modification_penalty = 0.1 * abs(len(corrected_text) - len(original_text))
        score -= modification_penalty
        
        return score
    
    def _calculate_semantic_similarity(self, text1: str, text2: str) -> float:
        """
        计算两个文本的语义相似度
        """
        # 使用简单的字符级相似度
        set1, set2 = set(text1), set(text2)
        intersection = set1.intersection(set2)
        union = set1.union(set2)
        if len(union) == 0:
            return 0.0
        similarity = len(intersection) / len(union)
        return similarity * 5.0  # 缩放到0-5分

# 测试打分器
if __name__ == "__main__":
    scorer = RuleScorer()
    
    # 测试案例
    test_cases = [
        ("{name: Alice, age: 30}", '{"name": "Alice", "age": 30}'),
        ('{"products": ["laptop", "mouse" "keyboard": 999.99}', '{"products": ["laptop", "mouse"], "keyboard": 999.99}'),
        ("{status: true, code: 200}", '{"status": true, "code": 200}'),
    ]
    
    print("规则打分器测试")
    print("=" * 40)
    
    for original, corrected in test_cases:
        is_valid = scorer.is_valid_json(corrected)
        score = scorer.score(original, corrected)
        print(f"原文本: {original}")
        print(f"修正后: {corrected}")
        print(f"格式正确: {is_valid}")
        print(f"得分: {score:.2f}")
        print("-" * 40)
# Format Correction using Reinforcement Learning (Prototype)

A prototype implementation of using Proximal Policy Optimization (PPO) reinforcement learning to correct JSON format outputs from Vision-Language Models (VLMs) after fine-tuning.

## Overview

This project addresses the common issue where Vision-Language Models (VLMs) lose their ability to follow specific output formats (like JSON) after fine-tuning. The solution uses reinforcement learning to train a neural network that can take VLM outputs and correct their format while preserving semantic meaning.

## Key Features

- **Two-stage training approach**:
  1. Supervised learning pre-training to learn basic format conversion rules
  2. PPO reinforcement learning fine-tuning for advanced correction capabilities
- **Actor-Critic architecture** with LSTM-based sequence-to-sequence model
- **Rule-based scorer** providing reward signals for the RL training
- **Character-level processing** supporting arbitrary length text inputs

## Model Architecture

The system uses an Actor-Critic neural network:

- **Actor (Policy Network)**: Generates format correction actions
- **Critic (Value Network)**: Evaluates state values for PPO training
- **Shared Components**:
  - Character embedding layer (128 dimensions)
  - Dual LSTM layers (256 hidden units each)
  - Output projection layers

## Training Process

### Stage 1: Supervised Pre-training
```bash
python supervised_pretrain.py
```
- Uses paired incorrect/correct JSON examples
- Optimizes with cross-entropy loss
- Achieves 100% accuracy on training data

### Stage 2: PPO Reinforcement Learning
- Uses rule scorer for reward signals
- PPO algorithm updates network parameters
- Balances format correctness, semantic preservation, and minimal changes

## Usage

### Pre-train the model
```bash
python supervised_pretrain.py
```

### Demonstration of format correction
```bash
python final_format_fixer.py --mode demo
```

### Interactive format correction
```bash
python final_format_fixer.py --mode interactive
```

## Format Correction Capabilities

The model can handle various common JSON format errors:

1. **Missing quotes**:
   - Input: `{name: Alice, age: 30}`
   - Output: `{"name": "Alice", "age": 30}`

2. **Missing commas**:
   - Input: `{"a": 1 "b": 2}`
   - Output: `{"a": 1, "b": 2}`

3. **Bracket mismatches**: Automatically detected and fixed

4. **Code block markers**: Automatically removes ```json``` markers

## Performance Metrics

On test dataset:
- Pre-training accuracy: 100%
- Best PPO training success rate: 100%
- Final test success rate: 50%

## Project Structure

```
.
├── best_rl_model.pth         # Best reinforcement learning model weights
├── data_processor.py         # Data processing module
├── final_format_fixer.py     # Final format corrector
├── final_rl_model.pth        # Final reinforcement learning model weights
├── pretrained_model.pth      # Pre-trained model weights
├── README.md                 # This file
├── rule_scorer.py            # Rule-based scorer
├── supervised_pretrain.py    # Supervised learning pre-trainer
└── test_model_performance.py # Model performance testing script
```

## Requirements

- Python 3.6+
- PyTorch
- NumPy

## Optimization Directions and Extensions

This section details the optimization directions, model improvement suggestions, dataset expansion methods, and format generalization strategies for the current prototype system.

### Current System Architecture Review

#### Actor Network (Policy Network)
- **Current Implementation**: LSTM-based sequence-to-sequence model
- **Input**: Character-level index sequence (malformed JSON)
- **Output**: Character-level probability distribution (corrected JSON)
- **Architecture**: Embedding layer → LSTM layer → Linear output layer

#### Critic Network (Value Network)
- **Current Implementation**: Independent LSTM network
- **Input**: Character-level index sequence
- **Output**: State value estimation
- **Architecture**: Embedding layer → LSTM layer → Linear output layer

#### Discriminator/Evaluator
- **Current Implementation**: Rule-based scorer (RuleScorer)
- **Function**: Provides reward signals
- **Evaluation Dimensions**:
  - Format correctness (+10 points/-5 points)
  - Semantic preservation (0-5 points)
  - Modification penalty (-0.1×character count)

### Optimization Directions

#### 1. Actor Network Optimization

##### a) Transformer Architecture Replacement for LSTM
**Advantages**:
- Stronger long-range dependency modeling
- Parallelized training for faster training speed
- Superior performance in sequence generation tasks

**Implementation Suggestion**:
```python
class TransformerActor(nn.Module):
    def __init__(self, vocab_size, d_model=512, nhead=8, num_layers=6):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, d_model)
        encoder_layer = nn.TransformerEncoderLayer(d_model, nhead)
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers)
        self.output_projection = nn.Linear(d_model, vocab_size)
```

##### b) Fine-tuning Pre-trained Language Models
**Advantages**:
- Leverage large-scale pre-trained knowledge
- Better language understanding capabilities
- Reduced training data requirements

**Implementation Suggestion**:
- Use BERT, GPT, or T5 as base models
- Freeze some layers, fine-tune only the output layer
- Adapt for sequence-to-sequence tasks

##### c) Multi-task Learning
**Advantages**:
- Learn multiple format corrections simultaneously
- Improved model generalization
- Better feature representation

**Implementation Suggestion**:
- Shared encoder with different decoders
- Combined multi-task loss function

#### 2. Critic Network Optimization

##### a) More Complex Value Function Estimation
**Improvement Points**:
- Current implementation uses LSTM only; attention mechanisms can be added
- Consider historical reward information
- Multi-scale value evaluation

##### b) Double Critic Network
**Advantages**:
- Reduced value function overestimation
- Improved training stability
- More accurate value evaluation

#### 3. Discriminator/Evaluator Optimization

##### a) Neural Network Discriminator Replacement for Rule Scorer
**Advantages**:
- More complex evaluation criteria
- Learnable evaluation function
- Better reward signals

**Implementation Suggestion**:
```python
class NeuralScorer(nn.Module):
    def __init__(self, vocab_size, hidden_size=256):
        super().__init__()
        self.encoder = nn.LSTM(vocab_size, hidden_size, batch_first=True)
        self.classifier = nn.Sequential(
            nn.Linear(hidden_size, 128),
            nn.ReLU(),
            nn.Linear(128, 3)  # Format correctness, semantic preservation, modification degree
        )
```

##### b) Multi-dimensional Reward Design
**Improvement Points**:
- Format syntax correctness
- Semantic consistency evaluation
- Structural integrity checks
- User preference modeling

### 4. Training Strategy Optimization

#### a) Curriculum Learning
**Concept**: Start training with simple examples and gradually increase difficulty
**Advantages**: 
- Easier initial learning
- Faster convergence
- Better handling of complex cases

#### b) Hindsight Experience Replay (HER)
**Concept**: Re-evaluate failed attempts from different perspectives
**Advantages**:
- More efficient use of training data
- Better generalization to new scenarios

#### c) Self-imitation Learning
**Concept**: Learn from successful correction examples during training
**Advantages**:
- Reinforce good behaviors
- Improve convergence speed

### 5. Dataset Expansion

#### a) Synthetic Data Generation
**Methods**:
- Template-based generation
- Grammar rule-based generation
- Perturbation of correct examples

#### b) Real-world Data Collection
**Sources**:
- Public datasets with malformed JSON
- Real-world VLM outputs
- User-generated content

#### c) Active Learning
**Concept**: Selectively label data that the model is uncertain about
**Advantages**:
- Reduced labeling costs
- More effective dataset expansion

### 6. Format Generalization

#### a) Multi-format Support
**Target Formats**:
- XML
- YAML
- CSV
- Custom domain-specific formats

**Implementation**:
- Format-specific encoders/decoders
- Universal format validator

#### b) Format-Agnostic Correction
**Concept**: Learn general format correction rules that apply to multiple formats
**Approach**:
- Abstract syntax tree (AST) based processing
- Universal grammar validation

### 7. Deployment and Application

#### a) Real-time Correction
**Requirements**:
- Low-latency inference
- Model optimization (quantization, pruning)
- Edge deployment support

#### b) Integration with VLMs
**Approach**:
- Pipeline integration
- End-to-end training
- Feedback loop for continuous improvement

## License

This project is released under the MIT License.
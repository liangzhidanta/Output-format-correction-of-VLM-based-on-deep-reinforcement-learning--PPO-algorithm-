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

## Future Improvements

1. **Larger training dataset** for better generalization
2. **Enhanced reward function** with more sophisticated scoring
3. **Advanced model architectures** like Transformers
4. **Support for other formats** such as XML, YAML

## License

This project is released under the MIT License.
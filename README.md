# SkipDAG — Triangular DAG Neural Network with Channel Gating

Neural network with upper-triangular connectivity, where each layer connects to all subsequent layers (or power-of-2 skip connections). Includes input-dependent channel gating — each neuron acts as a selector, learning which connection paths to activate.

## Architecture

### Core idea

Neurons arranged as an upper triangular matrix. Information flows left to right. The rightmost layer connects directly to the output, giving it the shortest gradient path to the loss (1.84× gradient ratio vs first layer, verified empirically).

```
L₁ → L₂ → L₃ → ... → Lₙ → output
│ \    │ \    │            ↑
│  \   │  \   │ direct
│   ↘  │   ↘  │────────────
```

### Model family

| File | Models | Description |
|------|--------|-------------|
| `models/tri_dag.py` | `TriangularDAG` | Full upper-triangular connectivity, linear layers |
| `models/skip_dag.py` | `SkipTriangularDAG` | Power-of-2 skip connections (O(L log L) instead of O(L²)) |
| `models/gated_dag.py` | `GatedTriDAG`, `GatedSkipTriDAG` | Input-dependent channel gating (soft/hard) on each connection |
| `models/conv_dag.py` | `ConvTriDAG`, `ConvSkipTriDAG`, `SimpleCNN`, `TinyDenseNet` | Convolutional versions with channel gating |
| `models/mlp.py` | `MLP` | Standard MLP baseline |
| `models/densenet.py` | `DenseNet` | DenseNet baseline |
| `models/tiny_resnet.py` | `TinyResNet8/14/20` | Tiny ResNet baseline |

### Channel gating

Each source→target connection has a per-neuron gate computed from the source activation:

```python
gate = sigmoid(gate_net(source))   # [batch, hidden_dim]
output = gate * source              # element-wise
```

- **Soft**: `sigmoid(logits)` — continuous, differentiable
- **Hard**: `gumbel_sigmoid(logits, τ)` — binary {0,1}, STE gradients, temperature annealed from 5→0.5

## Experiments

All experiments run on Raspberry Pi 3B (1GB RAM, ARM Cortex-A53). Full results in `figures/`.

### MNIST (784-dim, 10K subset)

| Experiment | File | Epochs | Key Result |
|-----------|------|--------|------------|
| MLP vs TriDAG vs DenseNet | `compare.py` | 15 | TriDAG: 90.85%, MLP: 89.40% |
| SkipTriDAG comparison | `run_skip.py` | 10 | SkipTriDAG: **92.15%** with 40% params of full TriDAG |
| RAdam + Gating | `run_gated.py` | 30 | SoftGate +0.9%, all ≤94% |

### CIFAR-10 (8×8 downsampled, 10K subset)

| Model | Params | Best Acc |
|-------|--------|----------|
| SimpleCNN | 392K | 52.95% |
| TinyDenseNet | 66K | 51.25% |
| TinyResNet-8 | 78K | 48.95% |
| MLP (linear) | 50K | 48.35% |
| ConvTriDAG | 7K | 46.45% |
| ConvSkipTriDAG | 6K | 45.65% |

File: `run_cifar8.py` + `run_benchmark.py`. All models run with the same random seed (42). 8×8 resolution is very compressed — all architectures struggle to >53%, making this a weak benchmark.

### Gradient flow

TriangularDAG gradient ratio (last layer / first layer): **1.84×** vs MLP 1.12× — the rightmost layer benefits from direct connection to the output.

## Run

```bash
# MNIST baseline
python3 compare.py

# CIFAR-10 8x8 benchmark
python3 run_cifar8.py
python3 run_benchmark.py

# MNIST 30-epoch gating experiment
python3 run_30ep.py
```

Models can be imported individually:

```python
from models.tri_dag import TriangularDAG
from models.skip_dag import SkipTriangularDAG
from models.gated_dag import GatedTriDAG, GatedSkipTriDAG, temperature_schedule
from models.conv_dag import ConvTriDAG, ConvSkipTriDAG, SimpleCNN, TinyDenseNet
from models.tiny_resnet import TinyResNet8
```

## Requirements

- Python 3.10+
- PyTorch 1.13+
- torchvision
- matplotlib

## Notes

- This project was developed entirely on a Raspberry Pi 3B (1GB RAM, ARM Cortex-A53). Training larger models on CIFAR-10 at full resolution requires a GPU.
- The channel gating idea (neuron as selector) was proposed by the author and implemented as learnable input-dependent gating networks on each source→target connection in the DAG.
- The `skip_dag.py` variant uses power-of-2 skip connections, reducing connectivity from O(L²) to O(L log L) with minimal accuracy loss.

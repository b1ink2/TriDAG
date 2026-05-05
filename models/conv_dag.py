import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def gumbel_sigmoid(logits, temperature=1.0, hard=False):
    noise = torch.rand_like(logits)
    noise = -torch.log(-torch.log(noise.clamp(min=1e-20)) + 1e-20)
    y = torch.sigmoid((logits + noise) / temperature)
    if hard:
        y_hard = (y > 0.5).float()
        y = y_hard.detach() + y - y.detach()
    return y


def temperature_schedule(epoch, start=5.0, end=0.5, rate=0.15):
    return max(end, start * math.exp(-rate * epoch))


class ConvBlock(nn.Module):
    def __init__(self, in_channels, growth_rate):
        super().__init__()
        self.block = nn.Sequential(
            nn.BatchNorm2d(in_channels),
            nn.ReLU(),
            nn.Conv2d(in_channels, growth_rate, 3, padding=1, bias=False),
        )

    def forward(self, x):
        return self.block(x)


class ConvGate(nn.Module):
    def __init__(self, channels, bottleneck=4):
        super().__init__()
        b = max(channels // bottleneck, 4)
        self.net = nn.Sequential(
            nn.Conv2d(channels, b, 1, bias=False),
            nn.ReLU(),
            nn.Conv2d(b, channels, 1),
        )

    def forward(self, x):
        return self.net(x)


class ConvTriDAG(nn.Module):
    def __init__(self, in_channels=3, growth_rate=32, num_layers=6,
                 num_classes=10, gating='none', bottleneck=4):
        super().__init__()
        self.growth_rate = growth_rate
        self.num_layers = num_layers
        self.gating = gating

        self.initial = nn.Sequential(
            nn.Conv2d(in_channels, growth_rate, 3, padding=1, bias=False),
            nn.BatchNorm2d(growth_rate),
            nn.ReLU(),
        )

        self.layers = nn.ModuleList()
        self.gate_nets = nn.ModuleDict()
        self.gate_source_map = []

        for j in range(num_layers):
            in_ch = growth_rate * (j + 1)
            self.layers.append(ConvBlock(in_ch, growth_rate))

            sources_for_j = []
            for i in range(j):
                key = f"{i}_{j}"
                self.gate_nets[key] = ConvGate(growth_rate, bottleneck)
                sources_for_j.append((i, key))
            self.gate_source_map.append(sources_for_j)

        after_concat = growth_rate * (num_layers + 1)
        self.classifier = nn.Sequential(
            nn.BatchNorm2d(after_concat),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(after_concat, num_classes),
        )

    def _apply_gate(self, source, gate_logits, temperature):
        if self.gating == 'none':
            return source
        elif self.gating == 'soft':
            gate = torch.sigmoid(gate_logits)
        elif self.gating == 'hard':
            gate = gumbel_sigmoid(gate_logits, temperature, hard=True)
        return gate * source

    def forward(self, x, temperature=1.0):
        h0 = self.initial(x)
        outputs = [h0]

        for j in range(self.num_layers):
            sources = [h0]
            for src_idx, key in self.gate_source_map[j]:
                source = outputs[src_idx]
                gate_logits = self.gate_nets[key](source)
                source = self._apply_gate(source, gate_logits, temperature)
                sources.append(source)

            inp = torch.cat(sources, dim=1)
            out = self.layers[j](inp)
            outputs.append(out)

        combined = torch.cat(outputs, dim=1)
        return self.classifier(combined)


class ConvSkipTriDAG(nn.Module):
    def __init__(self, in_channels=3, growth_rate=32, num_layers=6,
                 num_classes=10, gating='none', bottleneck=4):
        super().__init__()
        self.growth_rate = growth_rate
        self.num_layers = num_layers
        self.gating = gating

        self.initial = nn.Sequential(
            nn.Conv2d(in_channels, growth_rate, 3, padding=1, bias=False),
            nn.BatchNorm2d(growth_rate),
            nn.ReLU(),
        )

        self.layers = nn.ModuleList()
        self.gate_nets = nn.ModuleDict()
        self.gate_source_map = []

        for j in range(num_layers):
            sources = self._get_source_indices(j)
            n_src = 1 + len(sources)
            in_ch = growth_rate * n_src
            self.layers.append(ConvBlock(in_ch, growth_rate))

            sources_for_j = []
            for src_idx in sources:
                key = f"{src_idx}_{j}"
                self.gate_nets[key] = ConvGate(growth_rate, bottleneck)
                sources_for_j.append((src_idx, key))
            self.gate_source_map.append(sources_for_j)

        final_ch = growth_rate * (num_layers + 1)
        self.classifier = nn.Sequential(
            nn.BatchNorm2d(final_ch),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(final_ch, num_classes),
        )

    def _get_source_indices(self, j):
        sources, dist = [], 1
        while dist <= j:
            sources.append(j - dist)
            dist *= 2
        return sources

    def _apply_gate(self, source, gate_logits, temperature):
        if self.gating == 'none':
            return source
        elif self.gating == 'soft':
            gate = torch.sigmoid(gate_logits)
        elif self.gating == 'hard':
            gate = gumbel_sigmoid(gate_logits, temperature, hard=True)
        return gate * source

    def forward(self, x, temperature=1.0):
        h0 = self.initial(x)
        outputs = [h0]

        for j in range(self.num_layers):
            sources = [h0]
            for src_idx, key in self.gate_source_map[j]:
                source = outputs[src_idx]
                gate_logits = self.gate_nets[key](source)
                source = self._apply_gate(source, gate_logits, temperature)
                sources.append(source)

            inp = torch.cat(sources, dim=1)
            out = self.layers[j](inp)
            outputs.append(out)

        combined = torch.cat(outputs, dim=1)
        return self.classifier(combined)

    def get_gate_stats(self):
        stats = {}
        for key, net in self.gate_nets.items():
            dummy = torch.zeros(1, self.growth_rate, 8, 8)
            with torch.no_grad():
                logits = net(dummy)
                gate = torch.sigmoid(logits)
                stats[key] = {
                    'mean': gate.mean().item(),
                    'sparsity': (gate < 0.1).float().mean().item(),
                }
        return stats


class SimpleCNN(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(128, 256, 3, padding=1), nn.BatchNorm2d(256), nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
        )
        self.classifier = nn.Linear(256, num_classes)

    def forward(self, x):
        return self.classifier(self.features(x))


class DenseBlock(nn.Module):
    def __init__(self, in_channels, growth_rate, num_layers):
        super().__init__()
        self.layers = nn.ModuleList()
        for i in range(num_layers):
            ch = in_channels + i * growth_rate
            self.layers.append(nn.Sequential(
                nn.BatchNorm2d(ch), nn.ReLU(),
                nn.Conv2d(ch, growth_rate, 3, padding=1, bias=False),
            ))

    def forward(self, x):
        feats = [x]
        for layer in self.layers:
            feats.append(layer(torch.cat(feats, dim=1)))
        return torch.cat(feats, dim=1)


class Transition(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.net = nn.Sequential(
            nn.BatchNorm2d(in_channels), nn.ReLU(),
            nn.Conv2d(in_channels, out_channels, 1, bias=False),
            nn.AvgPool2d(2),
        )

    def forward(self, x):
        return self.net(x)


class TinyDenseNet(nn.Module):
    def __init__(self, in_channels=3, growth_rate=12, block_layers=4,
                 num_blocks=3, num_classes=10):
        super().__init__()
        self.initial = nn.Conv2d(in_channels, growth_rate, 3, padding=1, bias=False)

        ch = growth_rate
        self.blocks = nn.ModuleList()
        self.transitions = nn.ModuleList()

        for b in range(num_blocks):
            block = DenseBlock(ch, growth_rate, block_layers)
            self.blocks.append(block)
            ch = ch + block_layers * growth_rate
            if b < num_blocks - 1:
                self.transitions.append(Transition(ch, ch // 2))
                ch = ch // 2

        self.final = nn.Sequential(
            nn.BatchNorm2d(ch), nn.ReLU(),
            nn.AdaptiveAvgPool2d(1), nn.Flatten(),
            nn.Linear(ch, num_classes),
        )

    def forward(self, x):
        h = self.initial(x)
        for i, block in enumerate(self.blocks):
            h = block(h)
            if i < len(self.transitions):
                h = self.transitions[i](h)
        return self.final(h)

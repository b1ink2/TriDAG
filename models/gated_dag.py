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


def temperature_schedule(epoch, start=5.0, end=0.5, rate=0.4):
    return max(end, start * math.exp(-rate * epoch))


class GatedTriDAG(nn.Module):
    def __init__(self, input_dim, hidden_dim, num_layers, output_dim,
                 gating='soft', bottleneck=4, activation=nn.ReLU):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.output_dim = output_dim
        self.gating = gating
        self.activation = activation

        self.layers = nn.ModuleList()
        in_features = input_dim
        for i in range(num_layers):
            self.layers.append(nn.Linear(in_features, hidden_dim))
            in_features += hidden_dim

        self.output_layer = nn.Linear(hidden_dim, output_dim)

        self.gate_nets = nn.ModuleDict()
        self.gate_source_map = []
        for j in range(num_layers):
            sources_for_j = []
            for i in range(j):
                key = f"{i}_{j}"
                self.gate_nets[key] = nn.Sequential(
                    nn.Linear(hidden_dim, max(hidden_dim // bottleneck, 2)),
                    nn.ReLU(),
                    nn.Linear(max(hidden_dim // bottleneck, 2), hidden_dim),
                )
                sources_for_j.append((i, key))
            self.gate_source_map.append(sources_for_j)

        self._gradients = {}

    def _save_grad(self, name):
        def hook(grad):
            self._gradients[name] = grad.data.norm(p=2).item()
        return hook

    def _apply_gate(self, source, gate_logits, temperature):
        if self.gating == 'none':
            return source
        elif self.gating == 'soft':
            gate = torch.sigmoid(gate_logits)
        elif self.gating == 'hard':
            gate = gumbel_sigmoid(gate_logits, temperature=temperature, hard=True)
        return gate * source

    def forward(self, x, temperature=1.0):
        outputs = [x]
        for j in range(self.num_layers):
            sources = [x]
            for src_out_idx, key in self.gate_source_map[j]:
                source = outputs[src_out_idx + 1]
                gate_logits = self.gate_nets[key](source)
                source = self._apply_gate(source, gate_logits, temperature)
                sources.append(source)

            inp = torch.cat(sources, dim=-1)
            out = self.activation()(self.layers[j](inp))
            if out.requires_grad:
                out.register_hook(self._save_grad(f"layer_{j}"))
            outputs.append(out)

        return self.output_layer(outputs[-1])

    def get_gate_stats(self):
        stats = {}
        for key, net in self.gate_nets.items():
            dummy = torch.zeros(1, self.hidden_dim)
            with torch.no_grad():
                logits = net(dummy)
                gate = torch.sigmoid(logits)
                stats[key] = {
                    'mean': gate.mean().item(),
                    'sparsity': (gate < 0.1).float().mean().item(),
                }
        return stats

    def get_grad_norms(self):
        return self._gradients.copy()

    def describe(self):
        total = sum(p.numel() for p in self.parameters())
        gate_params = sum(p.numel() for k, p in self.gate_nets.named_parameters())
        lines = [
            f"GatedTriDAG(input={self.input_dim}, hidden={self.hidden_dim}, "
            f"layers={self.num_layers}, output={self.output_dim}, gating={self.gating})"
        ]
        for j in range(self.num_layers):
            srcs = [f"L_{s[0]}" for s in self.gate_source_map[j]] if self.gate_source_map[j] else []
            lines.append(f"  Layer {j}: sources=[input, {', '.join(srcs)}]")
        lines.append(f"  Total params: {total:,} (gate: {gate_params:,})")
        return "\n".join(lines)


class GatedSkipTriDAG(nn.Module):
    def __init__(self, input_dim, hidden_dim, num_layers, output_dim,
                 gating='soft', bottleneck=4, activation=nn.ReLU):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.output_dim = output_dim
        self.gating = gating
        self.activation = activation

        self.input_proj = nn.Linear(input_dim, hidden_dim)

        self.layers = nn.ModuleList()
        self.source_indices = []

        for j in range(num_layers):
            sources = self._get_source_indices(j)
            self.source_indices.append(sources)
            n_sources = 1 + len(sources)
            self.layers.append(nn.Linear(n_sources * hidden_dim, hidden_dim))

        self.output_layer = nn.Linear(hidden_dim, output_dim)

        self.gate_nets = nn.ModuleDict()
        self.gate_source_map = []
        for j in range(num_layers):
            sources_for_j = []
            for src_idx in self.source_indices[j]:
                key = f"{src_idx}_{j}"
                self.gate_nets[key] = nn.Sequential(
                    nn.Linear(hidden_dim, max(hidden_dim // bottleneck, 2)),
                    nn.ReLU(),
                    nn.Linear(max(hidden_dim // bottleneck, 2), hidden_dim),
                )
                sources_for_j.append((src_idx, key))
            self.gate_source_map.append(sources_for_j)

        self._gradients = {}

    def _get_source_indices(self, j):
        sources = []
        dist = 1
        while dist <= j:
            sources.append(j - dist)
            dist *= 2
        return sources

    def _save_grad(self, name):
        def hook(grad):
            self._gradients[name] = grad.data.norm(p=2).item()
        return hook

    def _apply_gate(self, source, gate_logits, temperature):
        if self.gating == 'none':
            return source
        elif self.gating == 'soft':
            gate = torch.sigmoid(gate_logits)
        elif self.gating == 'hard':
            gate = gumbel_sigmoid(gate_logits, temperature=temperature, hard=True)
        return gate * source

    def forward(self, x, temperature=1.0):
        h0 = self.activation()(self.input_proj(x))
        outputs = [h0]

        for j in range(self.num_layers):
            sources = [h0]
            for src_idx, key in self.gate_source_map[j]:
                source = outputs[src_idx]
                gate_logits = self.gate_nets[key](source)
                source = self._apply_gate(source, gate_logits, temperature)
                sources.append(source)

            inp = torch.cat(sources, dim=-1)
            out = self.activation()(self.layers[j](inp))
            if out.requires_grad:
                out.register_hook(self._save_grad(f"layer_{j}"))
            outputs.append(out)

        return self.output_layer(outputs[-1])

    def get_gate_stats(self):
        stats = {}
        for key, net in self.gate_nets.items():
            dummy = torch.zeros(1, self.hidden_dim)
            with torch.no_grad():
                logits = net(dummy)
                gate = torch.sigmoid(logits)
                stats[key] = {
                    'mean': gate.mean().item(),
                    'sparsity': (gate < 0.1).float().mean().item(),
                }
        return stats

    def get_grad_norms(self):
        return self._gradients.copy()

    def describe(self):
        total = sum(p.numel() for p in self.parameters())
        gate_params = sum(p.numel() for k, p in self.gate_nets.named_parameters())
        lines = [
            f"GatedSkipTriDAG(input={self.input_dim}, hidden={self.hidden_dim}, "
            f"layers={self.num_layers}, output={self.output_dim}, gating={self.gating})"
        ]
        for j in range(self.num_layers):
            srcs = [f"L_{s[0]}" for s in self.gate_source_map[j]] if self.gate_source_map[j] else []
            lines.append(f"  Layer {j}: sources=[input, {', '.join(srcs)}]")
        lines.append(f"  Total params: {total:,} (gate: {gate_params:,})")
        return "\n".join(lines)

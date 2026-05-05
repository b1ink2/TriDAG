import torch
import torch.nn as nn


def is_power_of_two(x):
    return x > 0 and (x & (x - 1)) == 0


def get_source_indices(j):
    sources = []
    dist = 1
    while dist <= j:
        sources.append(j - dist)
        dist *= 2
    return sources


class SkipTriangularDAG(nn.Module):
    def __init__(self, input_dim, hidden_dim, num_layers, output_dim,
                 activation=nn.ReLU):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.output_dim = output_dim
        self.activation = activation

        self.input_proj = nn.Linear(input_dim, hidden_dim)

        self.layers = nn.ModuleList()
        self.source_indices = []

        for j in range(num_layers):
            sources = get_source_indices(j)
            self.source_indices.append(sources)
            n_sources = 1 + len(sources)
            self.layers.append(nn.Linear(n_sources * hidden_dim, hidden_dim))

        self.output_layer = nn.Linear(hidden_dim, output_dim)

        self._gradients = {}

    def _save_grad(self, name):
        def hook(grad):
            self._gradients[name] = grad.data.norm(p=2).item()
        return hook

    def forward(self, x):
        h0 = self.activation()(self.input_proj(x))
        outputs = [h0]

        for j in range(self.num_layers):
            sources = [h0]
            for idx in self.source_indices[j]:
                sources.append(outputs[idx])
            inp = torch.cat(sources, dim=-1)
            out = self.activation()(self.layers[j](inp))
            if out.requires_grad:
                out.register_hook(self._save_grad(f"layer_{j}"))
            outputs.append(out)

        return self.output_layer(outputs[-1])

    def get_grad_norms(self):
        return self._gradients.copy()

    def describe(self):
        total = sum(p.numel() for p in self.parameters())
        lines = [
            f"SkipTriangularDAG(input={self.input_dim}, hidden={self.hidden_dim}, "
            f"layers={self.num_layers}, output={self.output_dim})"
        ]
        for j in range(self.num_layers):
            srcs = [f"L_{s}" for s in self.source_indices[j]] if self.source_indices[j] else []
            lines.append(f"  Layer {j}: sources=[input, {', '.join(srcs)}]")
        lines.append(f"  Total params: {total:,}")
        return "\n".join(lines)

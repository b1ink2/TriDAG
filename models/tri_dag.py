import torch
import torch.nn as nn


class TriangularDAG(nn.Module):
    def __init__(self, input_dim, hidden_dim, num_layers, output_dim,
                 activation=nn.ReLU):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.output_dim = output_dim
        self.activation = activation

        self.layers = nn.ModuleList()
        in_features = input_dim
        for i in range(num_layers):
            self.layers.append(
                nn.Linear(in_features, hidden_dim)
            )
            in_features += hidden_dim

        self.output_layer = nn.Linear(hidden_dim, output_dim)

        self._gradients = {}

    def _save_grad(self, name):
        def hook(grad):
            self._gradients[name] = grad.data.norm(p=2).item()
        return hook

    def forward(self, x):
        all_outputs = [x]
        for i, layer in enumerate(self.layers):
            inp = torch.cat(all_outputs, dim=-1)
            out = self.activation()(layer(inp))
            if out.requires_grad:
                out.register_hook(self._save_grad(f"layer_{i}"))
            all_outputs.append(out)

        out = self.output_layer(all_outputs[-1])
        return out

    def get_grad_norms(self):
        return self._gradients.copy()

    def describe(self):
        total = sum(p.numel() for p in self.parameters())
        lines = [
            f"TriangularDAG(input={self.input_dim}, hidden={self.hidden_dim}, "
            f"layers={self.num_layers}, output={self.output_dim})"
        ]
        for i, l in enumerate(self.layers):
            lines.append(f"  Layer {i}: {l}")
        lines.append(f"  Total params: {total:,}")
        return "\n".join(lines)

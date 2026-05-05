import torch.nn as nn


class MLP(nn.Module):
    def __init__(self, input_dim, hidden_dim, num_layers, output_dim,
                 activation=nn.ReLU):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.output_dim = output_dim
        self.activation = activation

        self.input_layer = nn.Linear(input_dim, hidden_dim)
        self.hidden_layers = nn.ModuleList([
            nn.Linear(hidden_dim, hidden_dim) for _ in range(num_layers - 1)
        ])
        self.output_layer = nn.Linear(hidden_dim, output_dim)

        self._gradients = {}

    def _save_grad(self, name):
        def hook(grad):
            self._gradients[name] = grad.data.norm(p=2).item()
        return hook

    def forward(self, x):
        h = self.activation()(self.input_layer(x))
        if h.requires_grad:
            h.register_hook(self._save_grad("layer_0"))
        for i, layer in enumerate(self.hidden_layers):
            h = self.activation()(layer(h))
            if h.requires_grad:
                h.register_hook(self._save_grad(f"layer_{i+1}"))
        return self.output_layer(h)

    def get_grad_norms(self):
        return self._gradients.copy()

    def describe(self):
        total = sum(p.numel() for p in self.parameters())
        lines = [
            f"MLP(input={self.input_dim}, hidden={self.hidden_dim}, "
            f"layers={self.num_layers}, output={self.output_dim})"
        ]
        lines.append(f"  Input: {self.input_layer}")
        for i, l in enumerate(self.hidden_layers):
            lines.append(f"  Hidden {i}: {l}")
        lines.append(f"  Output: {self.output_layer}")
        lines.append(f"  Total params: {total:,}")
        return "\n".join(lines)

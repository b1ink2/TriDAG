import torch
import torch.nn as nn


class DenseBlock(nn.Module):
    def __init__(self, in_features, growth_rate, num_layers, activation=nn.ReLU):
        super().__init__()
        self.layers = nn.ModuleList()
        for i in range(num_layers):
            self.layers.append(
                nn.Linear(in_features + i * growth_rate, growth_rate)
            )

    def forward(self, x):
        features = [x]
        for layer in self.layers:
            out = layer(torch.cat(features, dim=-1))
            features.append(out)
        return torch.cat(features, dim=-1)


class TransitionLayer(nn.Module):
    def __init__(self, in_features, out_features, activation=nn.ReLU):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)

    def forward(self, x):
        return self.linear(x)


class DenseNet(nn.Module):
    def __init__(self, input_dim, growth_rate, block_layers, num_blocks,
                 output_dim, activation=nn.ReLU):
        super().__init__()
        self.activation = activation

        self.growth_rate = growth_rate
        self.num_blocks = num_blocks
        self.block_layers = block_layers

        self.first = nn.Linear(input_dim, growth_rate)

        self.blocks = nn.ModuleList()
        self.transitions = nn.ModuleList()
        in_features = growth_rate

        for b in range(num_blocks):
            block = DenseBlock(in_features, growth_rate, block_layers, activation)
            self.blocks.append(block)
            block_out = in_features + block_layers * growth_rate
            if b < num_blocks - 1:
                trans = TransitionLayer(block_out, block_out // 2)
                self.transitions.append(trans)
                in_features = block_out // 2
            else:
                in_features = block_out

        self.output_layer = nn.Linear(in_features, output_dim)

        self._gradients = {}

    def _save_grad(self, name):
        def hook(grad):
            self._gradients[name] = grad.data.norm(p=2).item()
        return hook

    def forward(self, x):
        h = self.activation()(self.first(x))
        if h.requires_grad:
            h.register_hook(self._save_grad("first"))
        for b_idx, block in enumerate(self.blocks):
            h = block(h)
            if h.requires_grad:
                h.register_hook(self._save_grad(f"block_{b_idx}"))
            if b_idx < len(self.transitions):
                h = self.transitions[b_idx](h)
                if h.requires_grad:
                    h.register_hook(self._save_grad(f"trans_{b_idx}"))
        return self.output_layer(h)

    def get_grad_norms(self):
        return self._gradients.copy()

    def describe(self):
        total = sum(p.numel() for p in self.parameters())
        return f"DenseNet(params={total:,})"

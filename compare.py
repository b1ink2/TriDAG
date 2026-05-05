import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from models.tri_dag import TriangularDAG
from models.mlp import MLP
from models.densenet import DenseNet
from train_utils import count_params, train_and_evaluate

import json


def get_mnist_loaders(batch_size=64):
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,)),
        lambda x: x.view(-1),
    ])
    train = datasets.MNIST('./data', train=True, download=True, transform=transform)
    test = datasets.MNIST('./data', train=False, download=True, transform=transform)
    return (
        DataLoader(train, batch_size=batch_size, shuffle=True),
        DataLoader(test, batch_size=batch_size, shuffle=False),
    )


def build_models(input_dim=784, output_dim=10, hidden_dim=64, num_layers=5):
    models = {
        "MLP": MLP(input_dim, hidden_dim, num_layers, output_dim),
        "TriangularDAG": TriangularDAG(input_dim, hidden_dim, num_layers, output_dim),
    }
    return models


def run_experiment(config, device='cpu'):
    print(f"\n{'='*60}")
    print(f"Experiment: batch_size={config['batch_size']}, "
          f"hidden={config['hidden_dim']}, layers={config['num_layers']}")
    print(f"Models: MLP vs TriangularDAG")
    print(f"{'='*60}")

    train_loader, test_loader = get_mnist_loaders(config['batch_size'])
    results = {}

    models = build_models(
        input_dim=784, output_dim=10,
        hidden_dim=config['hidden_dim'],
        num_layers=config['num_layers'],
    )

    for name, model in models.items():
        print(f"\n--- {name} ({count_params(model):,} params) ---")
        history = train_and_evaluate(
            model, train_loader, test_loader,
            epochs=config['epochs'],
            lr=config['lr'],
            device=device,
        )
        results[name] = {
            'params': count_params(model),
            'history': history,
            'config': config,
        }

    return results


def run_experiment_densenet(config, device='cpu'):
    train_loader, test_loader = get_mnist_loaders(config['batch_size'])

    print(f"\n--- DenseNet baseline ---")
    model = DenseNet(
        input_dim=784,
        growth_rate=config.get('growth_rate', 12),
        block_layers=config.get('block_layers', 4),
        num_blocks=config.get('num_blocks', 3),
        output_dim=10,
    )
    print(f"  Params: {count_params(model):,}")
    history = train_and_evaluate(
        model, train_loader, test_loader,
        epochs=config['epochs'],
        lr=config['lr'],
        device=device,
    )
    return {'DenseNet': {'params': count_params(model), 'history': history, 'config': config}}


def print_summary(all_results):
    print(f"\n{'='*60}")
    print("SUMMARY")
    print(f"{'='*60}")
    header = f"{'Model':<20} {'Params':>8} {'Best Acc':>10} {'Final Acc':>10} {'Time':>8}"
    print(header)
    print("-" * len(header))
    for name, res in all_results.items():
        hist = res['history']
        best_acc = max(hist['test_acc'])
        final_acc = hist['test_acc'][-1]
        total_time = hist['total_time']
        print(f"{name:<20} {res['params']:>8,} {best_acc:>10.4f} {final_acc:>10.4f} {total_time:>7.1f}s")

    # Gradient norm summary
    print(f"\n--- Gradient Norms (last epoch) ---")
    for name, res in all_results.items():
        gn = res['history']['grad_norms']
        if gn:
            print(f"\n{name}:")
            last_gn = gn[-1]
            for k, v in sorted(last_gn.items()):
                print(f"  {k}: {v:.4f}")


def run(config=None):
    if config is None:
        config = {
            'batch_size': 128,
            'hidden_dim': 32,
            'num_layers': 3,
            'epochs': 5,
            'lr': 1e-3,
        }

    device = 'cpu'
    print(f"Device: {device}")

    results = {}

    dag_results = run_experiment(config, device)
    results.update(dag_results)

    dn_config = {**config, 'growth_rate': 12, 'block_layers': 4, 'num_blocks': 3}
    dn_results = run_experiment_densenet(dn_config, device)
    results.update(dn_results)

    print_summary(results)

    # Save results
    serializable = {}
    for name, r in results.items():
        hist = r['history']
        serializable[name] = {
            'params': r['params'],
            'train_loss': hist['train_loss'],
            'test_loss': hist['test_loss'],
            'test_acc': hist['test_acc'],
            'total_time': hist['total_time'],
            'config': r['config'],
        }
    with open('results.json', 'w') as f:
        json.dump(serializable, f, indent=2)
    print("\nResults saved to results.json")

    return results


if __name__ == '__main__':
    run()

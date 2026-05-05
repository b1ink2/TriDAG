import sys, os, time, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.chdir(os.path.dirname(os.path.abspath(__file__)))

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

from models.tri_dag import TriangularDAG
from models.mlp import MLP
from models.densenet import DenseNet

log_file = open('/tmp/exp.log', 'w', buffering=1)

def log(msg):
    print(msg)
    log_file.write(msg + '\n')
    log_file.flush()

transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.1307,), (0.3081,)),
    lambda x: x.view(-1),
])
full_train = datasets.MNIST('./data', train=True, download=False, transform=transform)
full_test = datasets.MNIST('./data', train=False, download=False, transform=transform)

train_loader = DataLoader(Subset(full_train, range(10000)), batch_size=128, shuffle=True)
test_loader = DataLoader(Subset(full_test, range(2000)), batch_size=128, shuffle=False)

config = {'batch_size': 128, 'hidden_dim': 32, 'num_layers': 3, 'epochs': 5, 'lr': 1e-3}

def train_epoch(model, loader, optimizer, criterion):
    model.train()
    total = 0
    for x, y in loader:
        optimizer.zero_grad()
        loss = criterion(model(x), y)
        loss.backward()
        optimizer.step()
        total += loss.item()
    return total / len(loader)

def evaluate(model, loader, criterion):
    model.eval()
    loss_total = 0
    correct = 0
    total = 0
    with torch.no_grad():
        for x, y in loader:
            logits = model(x)
            loss_total += criterion(logits, y).item()
            correct += (logits.argmax(dim=-1) == y).sum().item()
            total += y.size(0)
    return loss_total / len(loader), correct / total

def run_model(model, name):
    log(f"\n--- {name} ({sum(p.numel() for p in model.parameters()):,} params) ---")
    opt = torch.optim.Adam(model.parameters(), lr=config['lr'])
    crit = nn.CrossEntropyLoss()
    history = {'train_loss': [], 'test_acc': [], 'grad_norms': []}
    t0 = time.time()

    for epoch in range(config['epochs']):
        te = time.time()
        train_loss = train_epoch(model, train_loader, opt, crit)
        test_loss, test_acc = evaluate(model, test_loader, crit)
        epoch_time = time.time() - te
        gn = model.get_grad_norms() if hasattr(model, 'get_grad_norms') else {}
        history['train_loss'].append(train_loss)
        history['test_acc'].append(test_acc)
        history['grad_norms'].append(gn)
        log(f"  Epoch {epoch+1}/{config['epochs']} | loss={train_loss:.4f} | acc={test_acc:.4f} | {epoch_time:.1f}s")

    history['total_time'] = time.time() - t0
    return history

log(f"Train samples: 10000, Test samples: 2000")
log(f"Config: {config}")

all_results = {}

models = [
    ("MLP", MLP(784, 32, 3, 10)),
    ("TriangularDAG", TriangularDAG(784, 32, 3, 10)),
    ("DenseNet", DenseNet(784, 12, 4, 3, 10)),
]

for name, model in models:
    h = run_model(model, name)
    all_results[name] = {'params': sum(p.numel() for p in model.parameters()), 'history': h}

log("\n" + "="*50)
log("SUMMARY")
log("="*50)
for name, r in all_results.items():
    h = r['history']
    log(f"{name:<20} params={r['params']:>8,}  best_acc={max(h['test_acc']):.4f}  time={h['total_time']:.1f}s")

json.dump(all_results, open('results.json', 'w'), indent=2)
log("\nSaved results.json")
log_file.close()

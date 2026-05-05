import sys, os, time, json, math
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.chdir(os.path.dirname(os.path.abspath(__file__)))

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

from models.tri_dag import TriangularDAG
from models.skip_dag import SkipTriangularDAG
from models.gated_dag import GatedTriDAG, GatedSkipTriDAG

LOG_FILE = '/tmp/epoch30.log'
log_f = open(LOG_FILE, 'w', buffering=1)
def log(msg):
    print(msg, flush=True)
    log_f.write(msg + '\n')
    log_f.flush()

transform = transforms.Compose([
    transforms.ToTensor(), transforms.Normalize((0.1307,), (0.3081,)), lambda x: x.view(-1)])
full_train = datasets.MNIST('./data', train=True, download=False, transform=transform)
full_test = datasets.MNIST('./data', train=False, download=False, transform=transform)
tl = DataLoader(Subset(full_train, range(10000)), 128, shuffle=True)
tel = DataLoader(Subset(full_test, range(2000)), 128, shuffle=False)

EPOCHS, LR = 30, 1e-3

def temperature_schedule(epoch, start=5.0, end=0.5, rate=0.15):
    return max(end, start * math.exp(-rate * epoch))

def train_epoch(model, loader, optimizer, criterion, temperature):
    model.train()
    total = 0
    for x, y in loader:
        optimizer.zero_grad()
        logits = model(x, temperature) if hasattr(model, 'gating') else model(x)
        loss = criterion(logits, y)
        loss.backward()
        optimizer.step()
        total += loss.item()
    return total / len(loader)

def evaluate(model, loader, criterion, temperature):
    model.eval()
    correct = 0; total = 0
    with torch.no_grad():
        for x, y in loader:
            logits = model(x, temperature) if hasattr(model, 'gating') else model(x)
            correct += (logits.argmax(dim=-1) == y).sum().item()
            total += y.size(0)
    return correct / total

results = {}

cfgs = [
    ('TriDAG (base)',          lambda: TriangularDAG(784, 32, 3, 10)),
    ('TriDAG + SoftGate',      lambda: GatedTriDAG(784, 32, 3, 10, gating='soft')),
    ('SkipTriDAG (base)',      lambda: SkipTriangularDAG(784, 32, 3, 10)),
    ('SkipTriDAG + SoftGate',  lambda: GatedSkipTriDAG(784, 32, 3, 10, gating='soft')),
]

log(f'=== 30 Epoch Experiment ===')
log(f'Epochs: {EPOCHS}, LR: {LR}')

for name, builder in cfgs:
    model = builder()
    p = sum(x.numel() for x in model.parameters())
    log(f'\n--- {name} ({p:,} params) ---')
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    crit = nn.CrossEntropyLoss()
    h = {'test_acc': [], 'train_loss': [], 'gate_stats': []}
    t0 = time.time()

    for epoch in range(EPOCHS):
        tau = temperature_schedule(epoch)
        train_loss = train_epoch(model, tl, opt, crit, tau)
        test_acc = evaluate(model, tel, crit, tau)

        h['train_loss'].append(train_loss)
        h['test_acc'].append(test_acc)

        gate_info = ''
        if hasattr(model, 'get_gate_stats'):
            gs = model.get_gate_stats()
            h['gate_stats'].append(gs)
            if gs:
                means = [v['mean'] for v in gs.values()]
                spars = [v['sparsity'] for v in gs.values()]
                gate_info = f'  gate_mean={sum(means)/len(means):.3f} sp={sum(spars)/len(spars):.3f}'

        log(f'  E{epoch+1:2d}/{EPOCHS} τ={tau:.2f} loss={train_loss:.4f} acc={test_acc:.4f}{gate_info}')

    h['total_time'] = time.time() - t0
    results[name] = {'params': p, 'history': h}
    json.dump(results, open('results_30ep.json', 'w'), indent=2)
    log(f'  >> Saved after {name}')

log('\n' + '=' * 65)
log(f'{"Model":<25} {"Params":>8} {"Best Acc":>10} {"Final Acc":>10} {"Time":>8}')
log('=' * 65)
for name, r in results.items():
    h = r['history']
    ba = max(h['test_acc'])
    fa = h['test_acc'][-1]
    log(f'{name:<25} {r["params"]:>8,} {ba:>10.4f} {fa:>10.4f} {h["total_time"]:>7.1f}s')

log('\nSaved results_30ep.json')
log_f.close()

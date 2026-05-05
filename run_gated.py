import sys, os, time, json, math
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.chdir(os.path.dirname(os.path.abspath(__file__)))

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

from models.tri_dag import TriangularDAG
from models.skip_dag import SkipTriangularDAG
from models.gated_dag import GatedTriDAG, GatedSkipTriDAG, temperature_schedule

log_file = open('/tmp/gated_exp.log', 'w', buffering=1)
def log(msg):
    print(msg, flush=True)
    log_file.write(msg + '\n')
    log_file.flush()

transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.1307,), (0.3081,)),
    lambda x: x.view(-1),
])
full_train = datasets.MNIST('./data', train=True, download=False, transform=transform)
full_test = datasets.MNIST('./data', train=False, download=False, transform=transform)
tl = DataLoader(Subset(full_train, range(10000)), 128, shuffle=True)
tel = DataLoader(Subset(full_test, range(2000)), 128, shuffle=False)

EPOCHS = 5
LR = 1e-3

def train_epoch(model, loader, optimizer, criterion, temperature=1.0):
    model.train()
    total = 0
    for x, y in loader:
        optimizer.zero_grad()
        if hasattr(model, 'gating'):
            logits = model(x, temperature)
        else:
            logits = model(x)
        loss = criterion(logits, y)
        loss.backward()
        optimizer.step()
        total += loss.item()
    return total / len(loader)

def evaluate(model, loader, criterion, temperature=1.0):
    model.eval()
    loss_total = 0
    correct = 0
    total = 0
    with torch.no_grad():
        for x, y in loader:
            if hasattr(model, 'gating'):
                logits = model(x, temperature)
            else:
                logits = model(x)
            loss_total += criterion(logits, y).item()
            correct += (logits.argmax(dim=-1) == y).sum().item()
            total += y.size(0)
    return loss_total / len(loader), correct / total

def run_model(model, name, gating_type=None):
    p = sum(x.numel() for x in model.parameters())
    log(f'\n--- {name} ({p:,} params) ---')
    opt = torch.optim.RAdam(model.parameters(), lr=LR)
    crit = nn.CrossEntropyLoss()
    h = {'train_loss': [], 'test_acc': [], 'gate_stats': []}
    t0 = time.time()

    for epoch in range(EPOCHS):
        tau = temperature_schedule(epoch)
        te = time.time()

        train_loss = train_epoch(model, tl, opt, crit, tau)
        test_loss, test_acc = evaluate(model, tel, crit, tau)
        epoch_time = time.time() - te

        h['train_loss'].append(train_loss)
        h['test_acc'].append(test_acc)

        if hasattr(model, 'get_gate_stats'):
            gs = model.get_gate_stats()
            h['gate_stats'].append(gs)
            gate_info = ''
            if gs:
                means = [v['mean'] for v in gs.values()]
                spars = [v['sparsity'] for v in gs.values()]
                gate_info = f' gate_mean={sum(means)/len(means):.3f} sparsity={sum(spars)/len(spars):.3f}'
        else:
            gate_info = ''

        log(f'  E{epoch+1}/{EPOCHS} τ={tau:.2f} loss={train_loss:.4f} acc={test_acc:.4f}{gate_info}')

    h['total_time'] = time.time() - t0
    return h, p

log('=== RAdam + Channel Gating Experiment ===')
log(f'Train: 10K, Test: 2K, Epochs: {EPOCHS}, LR: {LR}')
log(f'Temperature: {temperature_schedule(0):.1f} → {temperature_schedule(EPOCHS-1):.1f}')

results = {}

cfgs = [
    ('TriDAG (base)',        lambda: TriangularDAG(784, 32, 3, 10)),
    ('TriDAG + RAdam',       lambda: GatedTriDAG(784, 32, 3, 10, gating='none')),
    ('TriDAG + SoftGate',    lambda: GatedTriDAG(784, 32, 3, 10, gating='soft')),
    ('TriDAG + HardGate',    lambda: GatedTriDAG(784, 32, 3, 10, gating='hard')),
    ('SkipTriDAG (base)',    lambda: SkipTriangularDAG(784, 32, 3, 10)),
    ('SkipTriDAG + RAdam',   lambda: GatedSkipTriDAG(784, 32, 3, 10, gating='none')),
    ('SkipTriDAG + SoftGate',lambda: GatedSkipTriDAG(784, 32, 3, 10, gating='soft')),
    ('SkipTriDAG + HardGate',lambda: GatedSkipTriDAG(784, 32, 3, 10, gating='hard')),
]

for name, builder in cfgs:
    model = builder()
    h, p = run_model(model, name)
    results[name] = {'params': p, 'history': h}

log('\n' + '=' * 65)
log(f'{"Model":<25} {"Params":>8} {"Best Acc":>10} {"Final Acc":>10} {"Time":>8}')
log('=' * 65)
for name, r in results.items():
    h = r['history']
    ba = max(h['test_acc'])
    fa = h['test_acc'][-1]
    log(f'{name:<25} {r["params"]:>8,} {ba:>10.4f} {fa:>10.4f} {h["total_time"]:>7.1f}s')

json.dump(results, open('results_gated.json', 'w'), indent=2)
log('\nSaved results_gated.json')
log_file.close()

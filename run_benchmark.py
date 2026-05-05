import sys, os, time, json, math, random
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.chdir(os.path.dirname(os.path.abspath(__file__)))

import torch, torch.nn as nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
from torchvision.datasets import ImageFolder

from models.tiny_resnet import TinyResNet8, TinyResNet14
from models.conv_dag import SimpleCNN, TinyDenseNet

log_f = open('/tmp/benchmark.log', 'w', buffering=1)
def log(msg): print(msg, flush=True); log_f.write(msg+'\n'); log_f.flush()

# Fixed subset for fair comparison
random.seed(42)
train_idx = random.sample(range(50000), 10000)
test_idx = random.sample(range(10000), 2000)

transform = transforms.Compose([
    transforms.Resize(8), transforms.ToTensor(),
    transforms.Normalize((0.4914,0.4822,0.4465),(0.2470,0.2435,0.2616)),
])

train_data = ImageFolder('./data/cifar-10-batches-py/train', transform=transform)
test_data = ImageFolder('./data/cifar-10-batches-py/test', transform=transform)

EPOCHS, LR = 15, 1e-3

log(f'=== CIFAR-10 (8×8) Benchmark — Baseline Models ===')
log(f'Train: 10K, Test: 2K, Epochs: {EPOCHS}, LR: {LR}')
log(f'Subset seed: 42')

results = {}
cfgs = [
    ('TinyResNet-8',   lambda: TinyResNet8()),
    ('TinyResNet-14',  lambda: TinyResNet14()),
    ('SimpleCNN',      lambda: SimpleCNN(10)),
    ('TinyDenseNet',   lambda: TinyDenseNet(3, 12, 4, 3, 10)),
]

for name, builder in cfgs:
    m = builder()
    p = sum(x.numel() for x in m.parameters())
    tl = DataLoader(Subset(train_data, train_idx), 128, shuffle=True)
    tel = DataLoader(Subset(test_data, test_idx), 128, shuffle=False)

    log(f'\n{name} ({p:,} params)')
    opt = torch.optim.Adam(m.parameters(), lr=LR)
    crit = nn.CrossEntropyLoss()
    h = {'test_acc': [], 'train_loss': []}
    t0 = time.time()

    for ep in range(EPOCHS):
        m.train(); ls = 0
        for x, y in tl:
            opt.zero_grad()
            logits = m(x)
            crit(logits, y).backward(); opt.step(); ls += crit(logits, y).item()

        m.eval(); cr, tot = 0, 0
        with torch.no_grad():
            for x, y in tel:
                logits = m(x)
                cr += (logits.argmax(-1)==y).sum().item(); tot += y.size(0)

        tl_, ta = ls/len(tl), cr/tot
        h['train_loss'].append(tl_); h['test_acc'].append(ta)
        log(f'  E{ep+1:2d}/{EPOCHS} loss={tl_:.4f} acc={ta:.4f}')

    h['total_time'] = time.time()-t0
    results[name] = {'params': p, 'history': h}
    json.dump(results, open('results_baseline.json','w'), indent=2)
    log(f'  done ({h["total_time"]:.0f}s)')

log('\n'+'='*65)
log(f'{"Model":<16} {"Params":>8} {"Best Acc":>10} {"Time":>8}')
log('='*65)
for n, r in sorted(results.items()):
    h=r['history']; ba=max(h['test_acc'])
    log(f'{n:<16} {r["params"]:>8,} {ba:>10.4f} {h["total_time"]:>7.0f}s')
log('Done.'); log_f.close()

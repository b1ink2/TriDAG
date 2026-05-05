import sys, os, time, json, math, random
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.chdir(os.path.dirname(os.path.abspath(__file__)))

import torch, torch.nn as nn
from torch.utils.data import DataLoader, Subset
from torchvision import transforms
from torchvision.datasets import ImageFolder

from models.tri_dag import TriangularDAG
from models.conv_dag import ConvTriDAG, ConvSkipTriDAG

log_f = open('/tmp/rerun_dag.log', 'w', buffering=1)
def log(msg): print(msg, flush=True); log_f.write(msg+'\n'); log_f.flush()

random.seed(42)
train_idx = random.sample(range(50000), 10000)
test_idx = random.sample(range(10000), 2000)

base_tfm = transforms.Compose([
    transforms.Resize(8), transforms.ToTensor(),
    transforms.Normalize((0.4914,0.4822,0.4465),(0.2470,0.2435,0.2616)),
])
flat_tfm = transforms.Compose([
    transforms.Resize(8), transforms.ToTensor(),
    transforms.Normalize((0.4914,0.4822,0.4465),(0.2470,0.2435,0.2616)),
    transforms.Lambda(lambda x: x.view(-1)),
])

conv_train = ImageFolder('./data/cifar-10-batches-py/train', transform=base_tfm)
conv_test = ImageFolder('./data/cifar-10-batches-py/test', transform=base_tfm)
flat_train = ImageFolder('./data/cifar-10-batches-py/train', transform=flat_tfm)
flat_test = ImageFolder('./data/cifar-10-batches-py/test', transform=flat_tfm)

EPOCHS, LR = 15, 1e-3
def tau_sched(e, s=5.0, e_=0.5, r=0.2):
    return max(e_, s * math.exp(-r * e))

log(f'=== CIFAR-10 (8×8) — DAG Rerun (seed 42) ===')
log(f'Train: 10K, Test: 2K, Epochs: {EPOCHS}')

results = {}
cfgs = [
    ('MLP (192x64x3)',    lambda: TriangularDAG(192, 64, 3, 10), True, False),
    ('ConvTriDAG',        lambda: ConvTriDAG(3, 8, 4, 10), False, False),
    ('ConvSkipTriDAG',    lambda: ConvSkipTriDAG(3, 8, 4, 10), False, False),
    ('ConvTriDAG+SG',     lambda: ConvTriDAG(3, 8, 4, 10, gating='soft'), False, True),
]

for name, builder, use_flat, is_gated in cfgs:
    m = builder()
    p = sum(x.numel() for x in m.parameters())
    train_src = flat_train if use_flat else conv_train
    test_src = flat_test if use_flat else conv_test
    tl = DataLoader(Subset(train_src, train_idx), 128, shuffle=True)
    tel = DataLoader(Subset(test_src, test_idx), 128, shuffle=False)

    log(f'\n{name} ({p:,} params)')
    opt = torch.optim.Adam(m.parameters(), lr=LR)
    crit = nn.CrossEntropyLoss()
    h = {'test_acc': [], 'train_loss': []}
    t0 = time.time()

    for ep in range(EPOCHS):
        tau = tau_sched(ep)
        m.train(); ls = 0
        for x, y in tl:
            opt.zero_grad()
            logits = m(x, tau) if is_gated else m(x)
            crit(logits, y).backward(); opt.step(); ls += crit(logits, y).item()

        m.eval(); cr, tot = 0, 0
        with torch.no_grad():
            for x, y in tel:
                logits = m(x, tau) if is_gated else m(x)
                cr += (logits.argmax(-1)==y).sum().item(); tot += y.size(0)
        tl_, ta = ls/len(tl), cr/tot
        h['train_loss'].append(tl_); h['test_acc'].append(ta)
        log(f'  E{ep+1:2d}/{EPOCHS} loss={tl_:.4f} acc={ta:.4f}')

    h['total_time'] = time.time()-t0
    results[name] = {'params': p, 'history': h}
    json.dump(results, open('results_dag_rerun.json','w'), indent=2)
    log(f'  done ({h["total_time"]:.0f}s)')

log('\n'+'='*65)
log(f'{"Model":<20} {"Params":>8} {"Best Acc":>10} {"Time":>8}')
log('='*65)
for n, r in sorted(results.items()):
    h=r['history']; ba=max(h['test_acc'])
    log(f'{n:<20} {r["params"]:>8,} {ba:>10.4f} {h["total_time"]:>7.0f}s')
log('Done.'); log_f.close()

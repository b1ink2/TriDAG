import sys, os, time, json
import torch, torch.nn as nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
from models.tri_dag import TriangularDAG
from models.skip_dag import SkipTriangularDAG

log_file = open('/tmp/skip3.log', 'w', buffering=1)
def log(msg):
    print(msg)
    log_file.write(msg + '\n')
    log_file.flush()

transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.1307,), (0.3081,)),
    lambda x: x.view(-1),
])
train = datasets.MNIST('./data', train=True, download=False, transform=transform)
test = datasets.MNIST('./data', train=False, download=False, transform=transform)
tl = DataLoader(Subset(train, range(10000)), 128, shuffle=True)
tel = DataLoader(Subset(test, range(2000)), 128, shuffle=False)

def run(m, name, epochs):
    nparams = sum(p.numel() for p in m.parameters())
    log(name + ' (' + str(nparams) + ' params)')
    opt = torch.optim.Adam(m.parameters(), lr=1e-3)
    crit = nn.CrossEntropyLoss()
    h = {'train_loss': [], 'test_acc': []}
    t0 = time.time()
    for ep in range(epochs):
        m.train()
        ls = 0
        for x, y in tl:
            opt.zero_grad()
            loss = crit(m(x), y)
            loss.backward()
            opt.step()
            ls += loss.item()
        tl_ = ls / len(tl)

        m.eval()
        cr = 0
        tot = 0
        with torch.no_grad():
            for x, y in tel:
                l = m(x)
                cr += (l.argmax(dim=-1) == y).sum().item()
                tot += y.size(0)
        ta = cr / tot

        h['train_loss'].append(tl_)
        h['test_acc'].append(ta)
        log('  Epoch ' + str(ep+1) + ' loss=' + format(tl_, '.4f') + ' acc=' + format(ta, '.4f'))
    h['total_time'] = time.time() - t0
    return h, nparams

results = {}

r, p = run(TriangularDAG(784, 32, 6, 10), 'TriDAG 32x6', 5)
results['TriDAG (32x6)'] = {'params': p, 'history': r}

r, p = run(SkipTriangularDAG(784, 32, 6, 10), 'SkipTriDAG 32x6', 5)
results['SkipTriDAG (32x6)'] = {'params': p, 'history': r}

r, p = run(TriangularDAG(784, 32, 9, 10), 'TriDAG 32x9', 5)
results['TriDAG (32x9)'] = {'params': p, 'history': r}

r, p = run(SkipTriangularDAG(784, 32, 9, 10), 'SkipTriDAG 32x9', 5)
results['SkipTriDAG (32x9)'] = {'params': p, 'history': r}

log('')
log('=' * 60)
log('SUMMARY')
for n, rd in results.items():
    ba = max(rd['history']['test_acc'])
    pp = rd['params']
    log(n + '  params=' + format(pp, ',') + '  best_acc=' + format(ba, '.4f'))

old = json.load(open('results_skip.json')) if os.path.exists('results_skip.json') else {}
old.update(results)
json.dump(old, open('results_skip.json', 'w'), indent=2)
log('Saved results_skip.json')
log_file.close()

import time
import torch
import torch.nn as nn
from torch.utils.data import DataLoader


def count_params(model):
    return sum(p.numel() for p in model.parameters())


def train_epoch(model, loader, optimizer, criterion, device='cpu'):
    model.train()
    total_loss = 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()
        logits = model(x)
        loss = criterion(logits, y)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    return total_loss / len(loader)


def evaluate(model, loader, criterion, device='cpu'):
    model.eval()
    total_loss = 0
    correct = 0
    total = 0
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            loss = criterion(logits, y)
            total_loss += loss.item()
            preds = logits.argmax(dim=-1)
            correct += (preds == y).sum().item()
            total += y.size(0)
    return total_loss / len(loader), correct / total


def train_and_evaluate(model, train_loader, test_loader, epochs=20,
                       lr=1e-3, device='cpu', verbose=True):
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    history = {
        'train_loss': [],
        'test_loss': [],
        'test_acc': [],
        'grad_norms': [],
        'time': [],
    }

    start = time.time()
    for epoch in range(epochs):
        t0 = time.time()
        train_loss = train_epoch(model, train_loader, optimizer, criterion, device)
        test_loss, test_acc = evaluate(model, test_loader, criterion, device)
        epoch_time = time.time() - t0

        grad_norms = model.get_grad_norms() if hasattr(model, 'get_grad_norms') else {}

        history['train_loss'].append(train_loss)
        history['test_loss'].append(test_loss)
        history['test_acc'].append(test_acc)
        history['grad_norms'].append(grad_norms)
        history['time'].append(epoch_time)

        if verbose:
            print(f"  Epoch {epoch+1:2d}/{epochs} | "
                  f"train_loss={train_loss:.4f} | "
                  f"test_acc={test_acc:.4f} | "
                  f"{epoch_time:.1f}s")

    history['total_time'] = time.time() - start
    return history

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import json
import os


def load_results(path='results.json'):
    with open(path) as f:
        return json.load(f)


def plot_metrics(results, save_dir='.'):
    os.makedirs(save_dir, exist_ok=True)

    colors = {
        'MLP': '#2196F3',
        'TriangularDAG': '#FF5722',
        'DenseNet': '#4CAF50',
    }

    # Loss curves
    plt.figure(figsize=(10, 5))
    for name, data in results.items():
        color = colors.get(name, '#333')
        plt.plot(data['train_loss'], label=f"{name} (train)", color=color,
                 linestyle='--', alpha=0.7)
        plt.plot(data['test_loss'], label=f"{name} (test)", color=color)
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Training & Test Loss')
    plt.legend()
    plt.grid(alpha=0.3)
    plt.savefig(os.path.join(save_dir, 'loss_curves.png'), dpi=150)
    plt.close()
    print(f"Saved: loss_curves.png")

    # Accuracy curves
    plt.figure(figsize=(10, 5))
    for name, data in results.items():
        color = colors.get(name, '#333')
        plt.plot(data['test_acc'], label=f"{name} (best: {max(data['test_acc']):.4f})",
                 color=color, linewidth=2)
    plt.xlabel('Epoch')
    plt.ylabel('Test Accuracy')
    plt.title('Test Accuracy')
    plt.legend()
    plt.grid(alpha=0.3)
    plt.savefig(os.path.join(save_dir, 'acc_curves.png'), dpi=150)
    plt.close()
    print(f"Saved: acc_curves.png")

    # Params comparison
    plt.figure(figsize=(8, 4))
    names = list(results.keys())
    params = [results[n]['params'] for n in names]
    accs = [max(results[n]['test_acc']) * 100 for n in names]
    colors_list = [colors.get(n, '#333') for n in names]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    ax1.bar(names, params, color=colors_list)
    ax1.set_ylabel('Parameters')
    ax1.set_title('Model Size')
    ax1.tick_params(axis='x', rotation=15)

    ax2.bar(names, accs, color=colors_list)
    ax2.set_ylabel('Best Test Accuracy (%)')
    ax2.set_title('Best Accuracy')
    ax2.tick_params(axis='x', rotation=15)

    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'comparison.png'), dpi=150)
    plt.close()
    print(f"Saved: comparison.png")

    # Print summary table
    print(f"\n{'='*60}")
    print(f"{'Model':<20} {'Params':>10} {'Best Acc':>10} {'Final Acc':>10} {'Time':>8}")
    print(f"{'-'*60}")
    for name in names:
        d = results[name]
        ba = max(d['test_acc'])
        fa = d['test_acc'][-1]
        t = d['total_time']
        print(f"{name:<20} {d['params']:>10,} {ba:>10.4f} {fa:>10.4f} {t:>7.1f}s")


def main():
    if os.path.exists('results.json'):
        results = load_results('results.json')
        plot_metrics(results)
    else:
        print("No results.json found. Run compare.py first.")


if __name__ == '__main__':
    main()

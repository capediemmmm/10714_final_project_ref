"""Paired Cora training runs. Execute from the project root with PYTHONPATH=python:."""
import argparse
import hashlib
import json
import os
import platform
import resource
import statistics
import subprocess
import sys
import time
from pathlib import Path
import scipy

import numpy as np

import needle as ndl
from apps.gcn import GCN, evaluate, load_cora, make_adjacency, prepare_inputs, train_epoch


def check_data(path):
    for line in (path / 'SHA256SUMS').read_text().splitlines():
        expected, name = line.split()
        if hashlib.sha256((path / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f'Cora checksum mismatch: {name}')


def save_json(path, result):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    tmp.replace(path)

def run_training(args, layout, seed):
    check_data(args.data)
    graph = load_cora(args.data)
    device = ndl.cpu()

    features = graph.features.shape[1]
    labels = graph.labels
    classes = int(labels.max()) + 1
    val_mask = graph.val_mask
    test_mask = graph.test_mask

    graph_info = {
        'nodes': len(labels),
        'features': features,
        'classes': classes,
        'nonzeros': len(graph.values),
        'train': int(graph.train_mask.sum()),
        'validation': int(val_mask.sum()),
        'test': int(test_mask.sum()),
    }

    adj = make_adjacency(graph, layout, device=device)
    if layout == 'sparse':
        adjacency_bytes = adj.nbytes
    else:
        rows, cols = adj.shape
        adjacency_bytes = rows * cols * 4  # float32 uses 4 bytes per entry

    inputs = prepare_inputs(graph, device=device)
    del graph

    np.random.seed(seed)
    model = GCN(features, args.hidden, classes, dropout=args.dropout, device=device)
    params = model.parameters()
    optimizer = ndl.optim.Adam(params, lr=args.lr, weight_decay=args.decay)

    history = []
    best_accuracy = -1.0

    for epoch in range(1, args.epochs + 1):
        start = time.perf_counter()
        loss = train_epoch(model, adj, inputs, optimizer)
        elapsed = time.perf_counter() - start

        record = {
            'epoch': epoch,
            'loss': float(loss),
            'seconds': elapsed,
        }
        history.append(record)

        if epoch % args.validate_every != 0 and epoch != args.epochs:
            continue

        accuracy = float(evaluate(model, adj, inputs, labels, val_mask))
        record['val_accuracy'] = accuracy
        if accuracy > best_accuracy:
            best_accuracy = accuracy
            best_epoch = epoch
            best_weights = [param.numpy().copy() for param in params]

    for param, weight in zip(params, best_weights):
        param.data = ndl.Tensor(weight, device=device, requires_grad=False)

    test_accuracy = float(evaluate(model, adj, inputs, labels, test_mask))

    peak_rss_bytes = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform != 'darwin':
        peak_rss_bytes *= 1024

    epoch_times = [record['seconds'] for record in history[args.warmup:]]

    return {
        'layout': layout,
        'seed': seed,
        'config': {
            'hidden': args.hidden,
            'epochs': args.epochs,
            'lr': args.lr,
            'weight_decay': args.decay,
            'dropout': args.dropout,
            'warmup': args.warmup,
            'validation_interval': args.validate_every,
        },
        'graph': graph_info,
        'adjacency_bytes': adjacency_bytes,
        'peak_rss_bytes': int(peak_rss_bytes),
        'median_epoch_s': statistics.median(epoch_times),
        'selected_epoch': best_epoch,
        'validation_accuracy': best_accuracy,
        'test_accuracy': test_accuracy,
        'history': history,
        'environment': {
            'platform': platform.platform(),
            'architecture': platform.machine(),
            'python': platform.python_version(),
            'numpy': np.__version__,
            'scipy': scipy.__version__,
            'backend': str(device),
            'thread_settings': {
                'OPENBLAS_NUM_THREADS': os.environ.get('OPENBLAS_NUM_THREADS'),
                'OMP_NUM_THREADS': os.environ.get('OMP_NUM_THREADS'),
                'VECLIB_MAXIMUM_THREADS': os.environ.get('VECLIB_MAXIMUM_THREADS'),
            },
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=Path('data/cora'))
    parser.add_argument('--output', type=Path, default=Path('results/benchmark.json'))
    parser.add_argument('--seeds', type=int, nargs='+', default=[7, 19, 41])
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--warmup', type=int, default=5)
    parser.add_argument('--validate-every', type=int, default=5)
    parser.add_argument('--hidden', type=int, default=16)
    parser.add_argument('--dropout', type=float, default=0.5)
    parser.add_argument('--lr', type=float, default=0.01)
    parser.add_argument('--decay', type=float, default=0.0005)
    parser.add_argument('--layout', choices=('sparse', 'dense'), help=argparse.SUPPRESS)
    parser.add_argument('--seed', type=int, help=argparse.SUPPRESS)
    args = parser.parse_args()

    if not 0 <= args.warmup < args.epochs or args.validate_every < 1:
        parser.error('need 0 <= warmup < epochs and validate-every >= 1')

    if args.layout is not None:
        if args.seed is None:
            parser.error('--layout requires --seed')
        result = run_training(args, args.layout, args.seed)
        print(json.dumps(result, allow_nan=False))
        return

    base_cmd = [
        sys.executable, '-m', 'apps.experiment',
        '--data', str(args.data),
        '--epochs', str(args.epochs),
        '--warmup', str(args.warmup),
        '--validate-every', str(args.validate_every),
        '--hidden', str(args.hidden),
        '--dropout', str(args.dropout),
        '--lr', str(args.lr),
        '--decay', str(args.decay),
    ]

    env = os.environ.copy()
    env['OPENBLAS_NUM_THREADS'] = '1'
    env['OMP_NUM_THREADS'] = '1'
    env['VECLIB_MAXIMUM_THREADS'] = '1'

    runs = []
    layouts = ('sparse', 'dense')
    for seed in args.seeds:
        for layout in layouts:
            cmd = base_cmd + ['--layout', layout, '--seed', str(seed)]
            finished = subprocess.run(
                cmd, env=env, check=True, stdout=subprocess.PIPE, text=True
            )

            # Needle may print a backend message before the JSON result.
            row = json.loads(finished.stdout.splitlines()[-1])
            runs.append(row)
            print(
                f"{layout:6s} seed {seed} | {row['median_epoch_s']:.4f} s/epoch | "
                f"val {row['validation_accuracy']:.3f} | test {row['test_accuracy']:.3f}",
                flush=True,
            )

        # Alternate which layout runs first for each seed.
        layouts = layouts[::-1]

    save_json(args.output, {'runs': runs})


if __name__ == '__main__':
    main()

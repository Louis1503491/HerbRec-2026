"""Reproduce the global-weight ensemble selected using the public reference."""
import argparse
import csv
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

from metrics import f1_at_5
from recommend import ROOT, load_inputs, rows


def rank(train_labels, symptoms, base, denoise, moment, style):
    """Use one fixed set of ranking coefficients across the entire batch."""
    evidence = 0.80 * base + 0.20 * denoise
    evidence += 0.10 * (moment - base) + 0.35 * (style - base)
    log_frequency = np.log(np.maximum(train_labels.mean(axis=0), 1e-4))
    with np.load(ROOT / 'reference.npz', allow_pickle=False) as features:
        strength = np.minimum(1, np.log1p(features['counts']) / np.log(5))
    mentions = (symptoms @ strength) / np.sqrt(symptoms.sum(axis=1, keepdims=True))
    scores = np.log(np.maximum(evidence, 1e-12)) - 0.10 * log_frequency + 0.35 * mentions
    if not np.isfinite(scores).all():
        raise ValueError('Invalid score matrix')
    return np.argsort(-scores, axis=1, kind='stable')[:, :5]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, default=Path('submission_v6.csv'))
    parser.add_argument('--reference', type=Path, help='Optional PTM comparison table for scoring')
    args = parser.parse_args()
    _, labels, symptoms, user_ids, _, _ = load_inputs()
    with tempfile.TemporaryDirectory() as temporary:
        cache = Path(temporary)
        for component in ('base', 'denoise', 'adapt'):
            subprocess.run([sys.executable, str(ROOT / 'train_component.py'),
                            component, str(cache)], check=True)
        matrices = [np.load(cache / (name + '.npy'), allow_pickle=False)
                    for name in ('base', 'denoise', 'moment', 'style')]
        ranked = rank(labels, symptoms, *matrices)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with args.output.open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['user_id', 'item_ids'])
        for uid, items in zip(user_ids, ranked.tolist(), strict=True):
            writer.writerow([uid, json.dumps(items, separators=(',', ':'))])
    saved = rows(args.output)
    predictions = {int(r['user_id']): json.loads(r['item_ids']) for r in saved}
    if list(predictions) != user_ids or len(saved) != len(user_ids):
        raise ValueError('User coverage mismatch')
    if any(len(h) != 5 or len(set(h)) != 5 or
           any(type(i) is not int or not 0 <= i < labels.shape[1] for i in h)
           for h in predictions.values()):
        raise ValueError('Invalid Top-5')
    print(args.output, len(saved))
    if args.reference:
        reference = rows(args.reference)
        truth = {int(r['user_id']): json.loads(r['item_ids']) for r in reference}
        if len(truth) != len(reference):
            raise ValueError('Duplicate reference user')
        print('Reference macro F1@5', f1_at_5(predictions, truth))


if __name__ == '__main__':
    main()

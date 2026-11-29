"""Export only allowlisted aggregate scores from local saved experiments."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNS = [
    ('pilot6-run1', 'BCE baseline', 'Initial unweighted binary cross-entropy experiment.'),
    ('pilot6-foreground-run1', 'Foreground-aware training', 'Positive-weighted BCE mixed with Dice loss.'),
    ('pilot6-hardneg-run1', 'Hard-negative training', 'Training-only error mining with varied foreground crops.'),
]


def export():
    runs = []
    for folder, name, description in RUNS:
        history = json.loads((ROOT / 'outputs/experiments' / folder / 'history.json').read_text(encoding='utf-8'))
        best = max(history, key=lambda row: row['validation']['aggregation']['macro_case']['dice'])
        scores = best['validation']['aggregation']['micro']
        runs.append({'name': name, 'description': description, 'selected_epoch': best['epoch'],
                     'metrics': {key: scores[key] for key in ('dice', 'precision', 'recall', 'iou', 'tp', 'fp', 'fn')},
                     'history': [{'epoch': row['epoch'], 'loss': row.get('train_patch_loss', row['train_patch_bce']),
                                  'dice': row['validation']['aggregation']['macro_case']['dice']}
                                 for row in history]})
    # Never copy source reports: they can contain patient IDs and local paths.
    output = ROOT / 'web/results.json'
    output.write_text(json.dumps({'runs': runs}, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    print('Exported aggregate results for three saved runs; no scans or identifiers.')


if __name__ == '__main__':
    export()

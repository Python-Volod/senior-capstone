"""Prepare an explicit private-asset Vercel upload outside tracked source."""
import csv
import json
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parents[1]


def package():
    destination = ROOT / 'outputs/vercel-live'
    destination.mkdir(parents=True, exist_ok=True)
    for folder in ['model', 'preprocessing', 'evaluation']:
        shutil.copytree(ROOT / folder, destination / folder, dirs_exist_ok=True,
                        ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    shutil.copytree(ROOT / 'web', destination / 'web', dirs_exist_ok=True)
    (destination / 'api').mkdir(exist_ok=True)
    shutil.copy2(ROOT / 'hosting/research.py', destination / 'api/research.py')
    for name in ['viewer.html', 'viewer.js', 'viewer.css']:
        shutil.copy2(ROOT / 'hosting' / name, destination / 'web' / name)
    index = destination / 'web/index.html'
    html = index.read_text(encoding='utf-8')
    html = html.replace('</body>', '<p class="hint"><a href="/viewer.html">Open the interactive team viewer →</a></p></body>')
    html = html.replace('CT images, patient identifiers, and model weights are not hosted here.',
                        'The public results page contains no CT images or model weights. A separate, access-controlled team viewer runs live inference on a fixed validation scan.')
    html = html.replace('This site presents recorded experiments. It does not run inference, accept scans, or provide medical advice.',
                        'This page presents recorded experiments. The separate team viewer runs live inference on a fixed scan. No patient uploads or medical advice are provided.')
    index.write_text(html, encoding='utf-8')
    manifest = ROOT / 'data/nlstseg/pilot6/manifest.csv'
    with manifest.open(newline='') as stream:
        rows = [row for row in csv.DictReader(stream) if row['split'] == 'val']
    assert len(rows) == 1
    assets = destination / 'private_assets'
    assets.mkdir(exist_ok=True)
    for name in ['ct', 'mask']:
        path = Path(rows[0][name])
        if not path.is_absolute():
            path = manifest.parent / path
        shutil.copy2(path, assets / f'{name}.nii.gz')
    shutil.copy2(ROOT / 'outputs/experiments/pilot6-hardneg-run1/best.pt', assets / 'best.pt')
    config = json.loads((ROOT / 'vercel.json').read_text())
    config.pop('installCommand', None)
    config['functions'] = {'api/research.py': {'maxDuration': 300,
        'includeFiles': '{private_assets/**,model/**,preprocessing/**,evaluation/**}'}}
    # The frontend draws authenticated slice pixels using canvas, not external URLs.
    (destination / 'vercel.json').write_text(json.dumps(config, indent=2), encoding='utf-8')
    (destination / 'requirements.txt').write_text(
        '--extra-index-url https://download.pytorch.org/whl/cpu\n'
        'torch==2.6.0+cpu\nnumpy>=1.26,<3\nnibabel>=5.2,<6\n', encoding='utf-8')
    (destination / '.python-version').write_text('3.12\n', encoding='utf-8')
    (destination / '.vercelignore').write_text('.env*\n.vercel\n**/__pycache__/**\n', encoding='utf-8')
    print(f'Prepared {destination}; private assets are outside web/.')


if __name__ == '__main__':
    package()

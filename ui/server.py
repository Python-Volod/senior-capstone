"""Serve the local research demo: python -m ui.server."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
import json
from pathlib import Path
import subprocess
import sys
import threading
from urllib.parse import parse_qs, urlparse
import uuid

import numpy as np
from matplotlib.image import imsave
from matplotlib.figure import Figure
from matplotlib.backends.backend_agg import FigureCanvasAgg
import torch

from model.experiment import read_manifest
from preprocessing.load_ct import load_volume, load_mask, validate_pair
from evaluation.metrics import confusion, scores

ROOT = Path(__file__).resolve().parents[1]


def inventory(manifest, checkpoint_root):
    # Do not expose patient identifiers or offer the reserved test scans.
    scans = [(Path(row['ct']), row['split'], Path(row['mask'])) for row in read_manifest(manifest)
             if row['split'] in {'train', 'val'}]
    checkpoints = sorted(Path(checkpoint_root).glob('*/best.pt'))
    return scans, checkpoints


def render_slice(ct, mask, index, overlay, target=None, mode='prediction'):
    """Show canonical axial XY as rows Y/columns X, anterior at the top."""
    if index < 0 or index >= ct.shape[2]:
        raise ValueError('Slice is outside this scan.')
    gray = np.clip((ct[:, :, index].T[::-1] + 1000.) / 1400., 0, 1)
    rgb = np.repeat(gray[..., None], 3, axis=2)
    if mode not in {'ct', 'prediction', 'expert', 'errors'}:
        raise ValueError('Unknown overlay mode.')
    p = mask[:, :, index].T[::-1] > 0 if mask is not None else None
    t = target[:, :, index].T[::-1] > 0 if target is not None else None
    layers = []
    if overlay and mode == 'prediction' and p is not None:
        layers = [(p, [1., .28, .12])]
    elif overlay and mode == 'expert' and t is not None:
        layers = [(t, [.2, .65, 1.])]
    elif overlay and mode == 'errors' and p is not None and t is not None:
        layers = [(p & t, [.2, 1., .45]), (p & ~t, [1., .28, .12]), (~p & t, [.2, .65, 1.])]
    for selected, color in layers:
        rgb[selected] = .45 * rgb[selected] + .55 * np.array(color)
    output = BytesIO()
    imsave(output, rgb, format='png')
    return output.getvalue()


def training_chart(checkpoint):
    path = checkpoint.parent / 'history.json'
    if not path.is_file():
        raise ValueError('No saved training history for this checkpoint.')
    history = json.loads(path.read_text(encoding='utf-8'))
    figure = Figure(figsize=(9, 3), layout='constrained', facecolor='#111c28')
    for axis, title, values in zip(figure.subplots(1, 2), ['Training patch loss', 'Validation Dice (%)'],
                                  [[h['train_patch_loss'] for h in history],
                                   [100 * h['validation']['aggregation']['macro_case']['dice'] for h in history]]):
        axis.set_facecolor('#111c28')
        axis.plot([h['epoch'] for h in history], values, color='#83dfcd', marker='o')
        axis.set_title(title, color='white')
        axis.set_xlabel('Epoch', color='white')
        axis.tick_params(colors='white')
        axis.grid(alpha=.15)
    output = BytesIO()
    FigureCanvasAgg(figure).print_png(output)
    return output.getvalue()


class Demo:
    def __init__(self, scans, checkpoints, output_root):
        self.scans, self.checkpoints = scans, checkpoints
        self.output_root = Path(output_root)
        self.lock = threading.RLock()
        self.executor = ThreadPoolExecutor(max_workers=1)
        self.ct = self.mask = self.scan = self.output = None
        self.target = self.metadata = None
        self.state = {'status': 'empty', 'message': 'Choose a scan to begin.'}

    def start(self, action, choice):
        with self.lock:
            if self.state['status'] == 'busy':
                raise ValueError('An operation is already running.')
            options = self.scans if action == 'open' else self.checkpoints
            if type(choice) is not int or not 0 <= choice < len(options):
                raise ValueError('Choose an available scan or checkpoint.')
            if action == 'predict' and self.ct is None:
                raise ValueError('Load a scan first.')
            self.state = {'status': 'busy', 'message': 'Loading scan…' if action == 'open'
                          else 'Running 3D U-Net on CPU. This can take several minutes…'}
            self.executor.submit(self.work, action, choice)

    def work(self, action, choice):
        try:
            if action == 'open':
                ct, metadata = load_volume(self.scans[choice][0], return_metadata=True)
                target, target_metadata = load_mask(self.scans[choice][2], return_metadata=True)
                validate_pair(ct, target, metadata, target_metadata)
                with self.lock:
                    self.ct, self.scan = ct, choice
                    self.target, self.metadata = target, metadata
                    self.mask = self.output = None
                    self.state = {'status': 'ready', 'message': 'Scan loaded. Ready for prediction.',
                                  'slices': ct.shape[2], 'shape': list(ct.shape), 'scan_index': choice,
                                  'split': self.scans[choice][1], 'expert': True,
                                  'label_scope': 'All nonzero expert labels (before prediction)'}
            else:
                config = torch.load(self.checkpoints[choice], map_location='cpu', weights_only=True)['config']
                if not set(np.unique(self.target)) <= {0, *config['labels']}:
                    raise ValueError('Checkpoint labels do not cover the expert annotations.')
                target = np.isin(self.target, config['labels'])
                # Reuse the CLI in a separate process: no alternate model/preprocessing.
                output = self.output_root / uuid.uuid4().hex / 'prediction.nii.gz'
                result = subprocess.run([sys.executable, '-m', 'model.predict', '--ct',
                                         str(self.scans[self.scan][0]), '--checkpoint',
                                         str(self.checkpoints[choice]), '--output', str(output)],
                                        cwd=ROOT, capture_output=True, text=True)
                if result.returncode:
                    raise ValueError('Prediction failed. Check the local terminal for details.')
                mask, metadata = load_volume(output, return_metadata=True)
                validate_pair(self.ct, mask, self.metadata, metadata)
                summary = json.loads(Path(str(output) + '.json').read_text())
                with self.lock:
                    self.mask, self.output = mask, output
                    self.state = {'status': 'ready', 'message': 'Prediction complete.',
                                  'slices': self.ct.shape[2], 'shape': list(self.ct.shape),
                                  'scan_index': self.scan, 'checkpoint': self.checkpoints[choice].parent.name,
                                  'checkpoint_index': choice, 'expert': True, 'split': self.scans[self.scan][1],
                                  'label_scope': 'Expert label IDs: ' + ', '.join(map(str, config['labels'])),
                                  'metrics': scores(confusion(mask, target)),
                                  'prediction': True, 'voxels': summary['foreground_voxels'],
                                  'seconds': round(summary['network_inference_seconds'], 1),
                                  'epoch': summary['checkpoint_epoch'], 'threshold': summary['threshold']}
        except Exception as error:
            print(f'Demo operation failed: {error}', file=sys.stderr)
            if action == 'predict' and 'result' in locals() and result.returncode:
                print(result.stderr, file=sys.stderr)
            with self.lock:
                if action == 'open':
                    self.ct = self.mask = self.scan = self.output = None
                    self.target = self.metadata = None
                self.state = {'status': 'error', 'message': 'Could not load this scan.' if action == 'open'
                              else 'Prediction failed; see the local terminal. Reload a scan to retry.'}


def handler_for(demo, port):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def send(self, body, content_type='application/json', status=200, download=False):
            self.send_response(status)
            self.send_header('Content-Type', content_type)
            self.send_header('Content-Length', str(len(body)))
            self.send_header('Cache-Control', 'no-store')
            self.send_header('X-Content-Type-Options', 'nosniff')
            self.send_header('Content-Security-Policy', "default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self'; frame-ancestors 'none'")
            if download:
                self.send_header('Content-Disposition', 'attachment; filename="prediction.nii.gz"')
            self.end_headers()
            self.wfile.write(body)

        def trusted(self):
            allowed = {f'127.0.0.1:{port}', f'localhost:{port}'}
            origin = self.headers.get('Origin')
            return (self.headers.get('Host') in allowed and
                    (origin is None or origin in {f'http://{host}' for host in allowed}))

        def do_GET(self):
            if not self.trusted():
                return self.send(b'{}', status=403)
            url = urlparse(self.path)
            try:
                if url.path in {'/', '/app.js', '/style.css'}:
                    name = 'index.html' if url.path == '/' else url.path[1:]
                    kind = {'index.html': 'text/html; charset=utf-8', 'app.js': 'text/javascript',
                            'style.css': 'text/css'}[name]
                    return self.send((Path(__file__).parent / name).read_bytes(), kind)
                with demo.lock:
                    if url.path == '/api/catalog':
                        value = {'scans': [f'Scan {i+1:02} · {row[1]}' for i, row in enumerate(demo.scans)],
                                 'checkpoints': [p.parent.name for p in demo.checkpoints]}
                        return self.send(json.dumps(value).encode())
                    if url.path == '/api/status':
                        return self.send(json.dumps(demo.state).encode())
                    if url.path == '/api/history':
                        index = int(parse_qs(url.query).get('checkpoint', ['-1'])[0])
                        if not 0 <= index < len(demo.checkpoints):
                            raise ValueError('Unknown checkpoint.')
                        return self.send(training_chart(demo.checkpoints[index]), 'image/png')
                    if url.path == '/api/slice' and demo.ct is not None and demo.state['status'] != 'busy':
                        query = parse_qs(url.query)
                        return self.send(render_slice(demo.ct, demo.mask, int(query.get('z', ['0'])[0]),
                                                      True, demo.target, query.get('mode', ['prediction'])[0]), 'image/png')
                    if url.path == '/api/download' and demo.output and demo.state['status'] != 'busy':
                        return self.send(demo.output.read_bytes(), 'application/gzip', download=True)
                self.send(b'{}', status=404)
            except (ValueError, OSError, KeyError, TypeError):
                self.send(b'{"message":"Request could not be completed."}', status=400)

        def do_POST(self):
            if not self.trusted() or self.headers.get('Content-Type') != 'application/json':
                return self.send(b'{}', status=403)
            try:
                length = int(self.headers.get('Content-Length', '0'))
                if not 0 < length < 1024:
                    raise ValueError('Invalid request size.')
                if self.path not in {'/api/open', '/api/predict'}:
                    return self.send(b'{}', status=404)
                body = json.loads(self.rfile.read(length))
                if not isinstance(body, dict):
                    raise ValueError('Invalid request.')
                demo.start(self.path.rsplit('/', 1)[1], body.get('choice'))
                self.send(b'{}', status=202)
            except (ValueError, TypeError) as error:
                self.send(json.dumps({'message': str(error)}).encode(), status=400)
    return Handler


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', type=int, default=8765)
    parser.add_argument('--manifest', type=Path, default=ROOT / 'data/nlstseg/pilot6/manifest.csv')
    parser.add_argument('--checkpoint-root', type=Path, default=ROOT / 'outputs/experiments')
    args = parser.parse_args()
    scans, checkpoints = inventory(args.manifest, args.checkpoint_root)
    demo = Demo(scans, checkpoints, ROOT / 'outputs/ui')
    server = ThreadingHTTPServer(('127.0.0.1', args.port), handler_for(demo, args.port))
    print(f'Local research demo: http://127.0.0.1:{args.port} (Ctrl+C to stop)', flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        demo.executor.shutdown(wait=True)


if __name__ == '__main__':
    main()

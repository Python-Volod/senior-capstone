"""Stateless, authenticated Vercel function for the single validation demo.

The deployment packager installs this as api/research.py. Private assets are
function inputs, never files in the public web directory. No patient uploads.
"""
import base64
from functools import lru_cache
import gzip
import hmac
from http.server import BaseHTTPRequestHandler
import json
import os
from pathlib import Path
import threading
import time
from urllib.parse import parse_qs, urlparse

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / 'private_assets'
INFERENCE_LOCK = threading.Lock()


def authorized(headers):
    secret = os.environ.get('DEMO_ACCESS_KEY', '')
    supplied = headers.get('X-Demo-Key', '')
    return len(secret) >= 24 and hmac.compare_digest(secret.encode(), supplied.encode())


def packed(array):
    import numpy as np
    return base64.b64encode(gzip.compress(np.packbits(array).tobytes(), mtime=0)).decode()


@lru_cache(maxsize=1)
def inputs():
    import numpy as np
    import torch
    from preprocessing.load_ct import load_volume, load_mask, validate_pair
    torch.set_num_threads(2)
    ct, metadata = load_volume(ASSETS / 'ct.nii.gz', return_metadata=True)
    target, target_metadata = load_mask(ASSETS / 'mask.nii.gz', return_metadata=True)
    validate_pair(ct, target, metadata, target_metadata)
    state = torch.load(ASSETS / 'best.pt', map_location='cpu', weights_only=True)
    if not set(np.unique(target)) <= {0, *state['config']['labels']}:
        raise ValueError('Checkpoint does not cover reference labels.')
    return ct, np.isin(target, state['config']['labels']), state


def predict():
    from model.experiment import infer_volume
    from model.unet3d import UNet3D
    from preprocessing.preprocess import normalize_ct
    from evaluation.metrics import confusion, scores
    ct, target, state = inputs()
    config = state['config']
    network = UNet3D(config['base_channels'])
    network.load_state_dict(state['model_state'])
    image = normalize_ct(ct, config['min_hu'], config['max_hu']).transpose(2, 1, 0).copy()
    start = time.perf_counter()
    prediction = infer_volume(network, image, config['patch_size'], config['threshold'],
                              config.get('inference_batch_size', 1)).transpose(2, 1, 0)
    return {'prediction': packed(prediction), 'shape': list(ct.shape),
            'metrics': scores(confusion(prediction, target)), 'epoch': state['epoch'],
            'threshold': config['threshold'], 'seconds': round(time.perf_counter() - start, 2)}


class handler(BaseHTTPRequestHandler):
    def log_message(self, *_):
        pass

    def send_json(self, value, status=200):
        body = json.dumps(value, allow_nan=False).encode()
        self.send_response(status)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(body)))
        self.send_header('Cache-Control', 'private, no-store')
        self.send_header('X-Content-Type-Options', 'nosniff')
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if not authorized(self.headers):
            return self.send_json({'message': 'Enter the team access key.'}, 401)
        try:
            query = parse_qs(urlparse(self.path).query)
            action = query.get('action', ['metadata'])[0]
            if action == 'metadata':
                ct, _, state = inputs()
                return self.send_json({'shape': list(ct.shape), 'epoch': state['epoch'],
                                       'split': 'validation', 'checkpoint': 'hard-negative epoch 3'})
            if action == 'slice':
                import numpy as np
                ct, target, _ = inputs()
                z = int(query.get('z', ['0'])[0])
                if not 0 <= z < ct.shape[2]:
                    return self.send_json({'message': 'Slice outside scan.'}, 400)
                # Raster order matches the local viewer: rows are reversed Y.
                gray = (255 * np.clip((ct[:, :, z].T[::-1] + 1000.) / 1400., 0, 1)).astype('uint8')
                return self.send_json({'gray': base64.b64encode(gray.tobytes()).decode(),
                                       'expert': packed(target[:, :, z].T[::-1])})
            return self.send_json({'message': 'Unknown action.'}, 404)
        except Exception:
            return self.send_json({'message': 'Demo assets could not be loaded.'}, 500)

    def do_POST(self):
        if not authorized(self.headers):
            return self.send_json({'message': 'Enter the team access key.'}, 401)
        query = parse_qs(urlparse(self.path).query)
        if query.get('action') != ['predict']:
            return self.send_json({'message': 'Unknown action.'}, 404)
        if self.headers.get('Content-Length', '0') != '0':
            return self.send_json({'message': 'This demo does not accept uploads.'}, 400)
        if not INFERENCE_LOCK.acquire(blocking=False):
            return self.send_json({'message': 'Prediction is busy. Try again shortly.'}, 429)
        try:
            return self.send_json(predict())
        except Exception:
            return self.send_json({'message': 'Prediction failed. Please retry.'}, 500)
        finally:
            INFERENCE_LOCK.release()

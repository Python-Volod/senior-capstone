"""Hosted adapter must fail closed and reproduce inference without worker state."""
import base64
import gzip
import importlib.util
from pathlib import Path

import nibabel as nib
import numpy as np
import torch
import json
import threading
from http.server import ThreadingHTTPServer
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest

from model.unet3d import UNet3D

spec = importlib.util.spec_from_file_location('hosted_research', Path(__file__).parents[1] / 'hosting/research.py')
hosted = importlib.util.module_from_spec(spec)
spec.loader.exec_module(hosted)


def test_auth_fails_closed(monkeypatch):
    monkeypatch.delenv('DEMO_ACCESS_KEY', raising=False)
    assert not hosted.authorized({'X-Demo-Key': ''})
    monkeypatch.setenv('DEMO_ACCESS_KEY', 'a' * 32)
    assert not hosted.authorized({'X-Demo-Key': 'wrong'})
    assert hosted.authorized({'X-Demo-Key': 'a' * 32})


def test_http_protects_assets_and_checks_method(monkeypatch):
    monkeypatch.setenv('DEMO_ACCESS_KEY', 'k' * 32)
    monkeypatch.setattr(hosted, 'inputs', lambda: (np.zeros((4, 5, 3)), None, {'epoch': 3}))
    server = ThreadingHTTPServer(('127.0.0.1', 0), hosted.handler)
    worker = threading.Thread(target=server.serve_forever, daemon=True)
    worker.start()
    base = f'http://127.0.0.1:{server.server_port}/api/research'
    try:
        for method in ('GET', 'POST'):
            with pytest.raises(HTTPError) as error:
                urlopen(Request(base + '?action=predict', method=method))
            assert error.value.code == 401
        headers = {'X-Demo-Key': 'k' * 32}
        with urlopen(Request(base + '?action=metadata', headers=headers)) as response:
            assert response.headers['Cache-Control'] == 'private, no-store'
            assert json.load(response)['shape'] == [4, 5, 3]
        with pytest.raises(HTTPError) as error:
            urlopen(Request(base + '?action=predict', headers=headers, data=b'upload', method='POST'))
        assert error.value.code == 400
    finally:
        server.shutdown()
        server.server_close()


def test_packed_volume_and_inference(tmp_path, monkeypatch):
    image = np.zeros((8, 8, 8), dtype=np.float32)
    target = np.zeros(image.shape, dtype=np.uint8)
    target[2:4, 2:4, 2:4] = 1
    nib.save(nib.Nifti1Image(image, np.eye(4)), tmp_path / 'ct.nii.gz')
    nib.save(nib.Nifti1Image(target, np.eye(4)), tmp_path / 'mask.nii.gz')
    torch.save({'model_state': UNet3D(2).state_dict(), 'epoch': 3,
                'config': {'base_channels': 2, 'min_hu': -1000., 'max_hu': 400.,
                           'patch_size': 8, 'threshold': .5, 'labels': [1]}}, tmp_path / 'best.pt')
    monkeypatch.setattr(hosted, 'ASSETS', tmp_path)
    hosted.inputs.cache_clear()
    try:
        result = hosted.predict()
        packed = np.frombuffer(gzip.decompress(base64.b64decode(result['prediction'])), dtype=np.uint8)
        prediction = np.unpackbits(packed)[:image.size].reshape(image.shape)
        assert prediction.shape == image.shape and result['epoch'] == 3
        assert result['metrics']['tp'] + result['metrics']['fn'] == 8
        # A cold function must work with no state left by metadata or slice calls.
        hosted.inputs.cache_clear()
        assert hosted.predict()['prediction'] == result['prediction']
    finally:
        hosted.inputs.cache_clear()

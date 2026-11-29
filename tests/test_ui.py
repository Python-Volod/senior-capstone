"""Local UI boundaries and full prediction through the existing CLI."""
from io import BytesIO
import json
import threading
from urllib.error import HTTPError
from urllib.request import Request, urlopen
from http.server import ThreadingHTTPServer

import nibabel as nib
import numpy as np
from PIL import Image
import pytest
import torch

from model.unet3d import UNet3D
from ui.server import Demo, handler_for, inventory, render_slice, training_chart
from evaluation.metrics import confusion, scores


def test_axial_overlay_and_bounds():
    ct = np.full((4, 5, 3), -1000., dtype=np.float32)
    mask = np.zeros_like(ct)
    mask[1, 2, 1] = 1
    image = np.asarray(Image.open(BytesIO(render_slice(ct, mask, 1, True))))
    assert image.shape[:2] == (5, 4)
    assert image[2, 1, 0] > image[2, 1, 1] > 0
    assert np.asarray(Image.open(BytesIO(render_slice(ct, mask, 1, False))))[2, 1, 0] == 0
    with pytest.raises(ValueError):
        render_slice(ct, mask, -1, True)


def test_prediction_and_http_boundaries(tmp_path):
    ct = tmp_path / 'ct.nii.gz'
    nib.save(nib.Nifti1Image(np.zeros((8, 8, 8), dtype=np.float32), np.eye(4)), ct)
    annotation = tmp_path / 'mask.nii.gz'
    target = np.zeros((8, 8, 8), dtype=np.uint8)
    target[2:4, 2:4, 2:4] = 1
    nib.save(nib.Nifti1Image(target, np.eye(4)), annotation)
    checkpoint = tmp_path / 'best.pt'
    torch.save({'model_state': UNet3D(2).state_dict(), 'epoch': 1,
                'config': {'base_channels': 2, 'min_hu': -1000., 'max_hu': 400.,
                           'patch_size': 8, 'threshold': .5, 'labels': [1]}}, checkpoint)
    demo = Demo([(ct, 'val', annotation)], [checkpoint], tmp_path / 'output')
    demo.work('open', 0)
    assert demo.state['slices'] == 8
    demo.work('predict', 0)
    assert demo.state['prediction'] and demo.output.is_file()
    assert demo.state['metrics'] == scores(confusion(nib.load(demo.output).get_fdata(), target))
    assert demo.state['split'] == 'val' and demo.state['checkpoint_index'] == 0
    assert np.array_equal(nib.load(annotation).get_fdata(), target)
    assert ct.is_file() and checkpoint.is_file()
    assert np.array_equal(nib.load(demo.output).affine, np.eye(4))
    server = ThreadingHTTPServer(('127.0.0.1', 0), handler_for(demo, 0))
    port = server.server_port
    server.RequestHandlerClass = handler_for(demo, port)
    worker = threading.Thread(target=server.serve_forever, daemon=True)
    worker.start()
    base = f'http://127.0.0.1:{port}'
    try:
        with urlopen(base + '/api/status') as response:
            assert json.load(response)['prediction']
        with urlopen(base + '/api/download') as response:
            assert response.read() == demo.output.read_bytes()
        with urlopen(base + '/api/slice?z=2&mode=errors') as response:
            assert response.headers['Content-Type'] == 'image/png'
        # Opening another scan clears the previous prediction and its scores.
        demo.work('open', 0)
        assert 'metrics' not in demo.state and demo.output is None and demo.mask is None
        for request in [Request(base + '/api/status', headers={'Host': 'evil.example'}),
                        Request(base + '/api/open', data=b'{"choice":0}',
                                headers={'Content-Type': 'application/json', 'Origin': 'http://evil.example'})]:
            with pytest.raises(HTTPError) as error:
                urlopen(request)
            assert error.value.code == 403
    finally:
        server.shutdown()
        server.server_close()
        demo.executor.shutdown()


def test_inventory_excludes_test_and_diagnostic(tmp_path):
    rows = ['case_id,patient_id,ct,mask,split']
    for i, split in enumerate(['train', 'val', 'test']):
        for name in ('ct', 'mask'):
            (tmp_path / f'{name}{i}.nii').touch()
        rows.append(f'case{i},patient{i},ct{i}.nii,mask{i}.nii,{split}')
    manifest = tmp_path / 'manifest.csv'
    manifest.write_text('\n'.join(rows))
    (tmp_path / 'run').mkdir()
    (tmp_path / 'run/best.pt').touch()
    (tmp_path / 'run/diagnostic.pt').touch()
    scans, checkpoints = inventory(manifest, tmp_path)
    assert [row[1] for row in scans] == ['train', 'val']
    assert [p.name for p in checkpoints] == ['best.pt']


def test_error_overlay_distinguishes_tp_fp_fn():
    ct = np.full((3, 3, 1), -1000., dtype=np.float32)
    predicted, target = np.zeros_like(ct), np.zeros_like(ct)
    predicted[0, 0, 0] = target[0, 0, 0] = 1  # TP: green
    predicted[1, 0, 0] = 1  # FP: orange
    target[2, 0, 0] = 1  # FN: blue
    image = np.asarray(Image.open(BytesIO(render_slice(ct, predicted, 0, True, target, 'errors'))))
    assert image[2, 0, 1] > image[2, 0, 0]
    assert image[2, 1, 0] > image[2, 1, 1]
    assert image[2, 2, 2] > image[2, 2, 0]
    assert not image[1, :, :3].any()
    with pytest.raises(ValueError):
        render_slice(ct, predicted, 0, True, target, 'invalid')


def test_expert_grid_mismatch_prevents_loading(tmp_path):
    ct, mask = tmp_path / 'ct.nii', tmp_path / 'mask.nii'
    data = np.zeros((4, 4, 4), dtype=np.float32)
    nib.save(nib.Nifti1Image(data, np.eye(4)), ct)
    affine = np.eye(4)
    affine[0, 3] = 10
    nib.save(nib.Nifti1Image(data, affine), mask)
    demo = Demo([(ct, 'train', mask)], [], tmp_path / 'outputs')
    try:
        demo.work('open', 0)
        assert demo.state['status'] == 'error' and demo.ct is None
    finally:
        demo.executor.shutdown()


def test_training_chart_and_missing_history(tmp_path):
    checkpoint = tmp_path / 'best.pt'
    with pytest.raises(ValueError):
        training_chart(checkpoint)
    (tmp_path / 'history.json').write_text(json.dumps([
        {'epoch': 1, 'train_patch_loss': .7, 'validation': {'aggregation': {'macro_case': {'dice': .01}}}},
        {'epoch': 2, 'train_patch_loss': .4, 'validation': {'aggregation': {'macro_case': {'dice': .02}}}},
    ]))
    image = Image.open(BytesIO(training_chart(checkpoint)))
    assert image.width > 500 and image.height > 100

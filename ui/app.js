const $ = id => document.getElementById(id);
let state = {status: 'empty'}, pending = false, timer, restoreSelection = true;
function controls() {
  const busy = pending || state.status === 'busy';
  $('load').disabled = busy || !$('scan').options.length;
  $('scan').disabled = busy;
  $('checkpoint').disabled = busy;
  $('run').disabled = busy || !state.slices || !$('checkpoint').options.length || state.scan_index !== Number($('scan').value);
  $('slice').disabled = busy || !state.slices;
  $('mode').disabled = busy || !state.slices;
  for (const option of $('mode').options) {
    option.disabled = ['prediction', 'errors'].includes(option.value) && !state.prediction;
  }
  if ($('mode').selectedOptions[0].disabled) $('mode').value = state.expert ? 'expert' : 'ct';
  $('download').hidden = busy || !state.prediction;
}
function slice() {
  if (!state.slices) return;
  $('slice-label').textContent = `${Number($('slice').value) + 1} / ${state.slices}`;
  const mode = $('mode').value;
  $('image').src = `/api/slice?z=${$('slice').value}&mode=${mode}&v=${Date.now()}`;
  $('legend').textContent = ({ct:'CT only', prediction:'Orange: predicted foreground',
    expert:'Blue: expert annotation', errors:'Green: overlap (TP) · Orange: false positive (FP) · Blue: missed annotation (FN)'})[mode] + ` · ${state.label_scope || ''}`;
  $('image').hidden = false;
  $('placeholder').hidden = true;
}
async function poll() {
  try {
    const response = await fetch('/api/status');
    if (!response.ok) throw Error('Connection failed.');
    state = await response.json();
    if (restoreSelection && state.status !== 'busy') {
      if (Number.isInteger(state.scan_index)) $('scan').value = state.scan_index;
      if (Number.isInteger(state.checkpoint_index)) { $('checkpoint').value = state.checkpoint_index; history(); }
      restoreSelection = false;
    }
    $('status').textContent = state.message;
    controls();
    if (state.status === 'busy') { timer = setTimeout(poll, 1000); return; }
    if (state.slices) {
      $('slice').max = state.slices - 1;
      if (Number($('slice').value) >= state.slices) $('slice').value = Math.floor(state.slices / 2);
      slice();
    }
    $('summary').textContent = state.prediction
      ? `${state.checkpoint} · Epoch ${state.epoch} · Threshold ${state.threshold} · ${state.voxels.toLocaleString()} predicted foreground voxels · ${state.seconds}s inference.` : '';
    $('metrics').hidden = !state.metrics;
    if (state.metrics) {
      const m = state.metrics, percent = x => x === null ? 'undefined' : `${(100*x).toFixed(2)}%`;
      $('metrics').textContent = `Whole-scan ${state.split === 'train' ? 'TRAINING (seen patient)' : 'VALIDATION'} scores · Dice ${percent(m.dice)} · Precision ${percent(m.precision)} · Recall ${percent(m.recall)} · IoU ${percent(m.iou)}. TP ${m.tp.toLocaleString()} · FP ${m.fp.toLocaleString()} · FN ${m.fn.toLocaleString()}. This is one annotated scan, not an independent estimate of general accuracy.`;
    }
  } catch (error) {
    pending = false; controls();
    $('status').textContent = 'Cannot reach the local server. Check the terminal and reload this page.';
  }
}
async function action(name, choice) {
  clearTimeout(timer); pending = true; controls();
  try {
    const response = await fetch(`/api/${name}`, {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify({choice:Number(choice)})});
    const value = await response.json();
    if (!response.ok) throw Error(value.message || 'Request failed.');
    if (name === 'open') { $('image').hidden = true; $('placeholder').hidden = false; $('slice').value = 0; }
    if (name === 'predict') $('mode').value = 'errors';
    $('metrics').hidden = true; $('summary').textContent = '';
    pending = false; await poll();
  } catch (error) { pending = false; controls(); $('status').textContent = error.message; }
}
$('load').onclick = () => action('open', $('scan').value);
$('scan').onchange = () => { controls(); $('status').textContent = 'Click Load scan to view your selection.'; };
$('run').onclick = () => action('predict', $('checkpoint').value);
$('slice').oninput = slice;
$('mode').onchange = slice;
function history() {
  $('history').hidden = true;
  $('history-status').textContent = 'Loading saved history…';
  $('history').onload = () => { $('history').hidden = false; $('history-status').textContent = ''; };
  $('history').onerror = () => { $('history').hidden = true; $('history-status').textContent = 'No readable training history for this checkpoint.'; };
  $('history').src = `/api/history?checkpoint=${$('checkpoint').value}`;
}
$('checkpoint').onchange = history;
async function init() {
  try {
    const response = await fetch('/api/catalog');
    if (!response.ok) throw Error();
    const catalog = await response.json();
    for (const [key, id] of [['scans', 'scan'], ['checkpoints', 'checkpoint']]) {
      catalog[key].forEach((label, index) => $(id).add(new Option(label, index)));
    }
    const best = catalog.checkpoints.indexOf('pilot6-hardneg-run1');
    if (best >= 0) $('checkpoint').value = best;
    if (catalog.checkpoints.length) history();
    await poll();
  } catch { $('status').textContent = 'Cannot load scans. Check the terminal and reload.'; }
}
init();

const $ = id => document.getElementById(id);
let key = '', shape, prediction, gray, expert, generation = 0, busy = false, debounce;
const bytes = value => Uint8Array.from(atob(value), c => c.charCodeAt(0));
async function unpack(value) {
  const stream = new Blob([bytes(value)]).stream().pipeThrough(new DecompressionStream('gzip'));
  return new Uint8Array(await new Response(stream).arrayBuffer());
}
const bit = (data, index) => data ? (data[index >> 3] >> (7 - (index & 7))) & 1 : 0;
async function api(action, method = 'GET') {
  const response = await fetch(`/api/research?action=${action}`, {method, headers: {'X-Demo-Key': key}, cache: 'no-store'});
  let result;
  try { result = await response.json(); } catch { throw Error('The server did not finish. Retry in a moment.'); }
  if (!response.ok) throw Error(result.message || 'The request failed.');
  return result;
}
function paint() {
  if (!gray) return;
  const [width, height, depth] = shape, z = Number($('slice').value), mode = $('mode').value;
  const context = $('scan').getContext('2d'), image = context.createImageData(width, height);
  for (let row = 0; row < height; row++) for (let x = 0; x < width; x++) {
    const i = row * width + x, p = bit(prediction, (x * height + height - 1 - row) * depth + z), t = bit(expert, i);
    let color;
    if (mode === 'prediction' && p) color = [255,71,31];
    if (mode === 'expert' && t) color = [51,166,255];
    if (mode === 'errors') color = p && t ? [51,255,115] : p ? [255,71,31] : t ? [51,166,255] : null;
    for (let c = 0; c < 3; c++) image.data[i*4+c] = color ? .45*gray[i]+.55*color[c] : gray[i];
    image.data[i*4+3] = 255;
  }
  context.putImageData(image,0,0);
}
async function loadSlice() {
  const request = ++generation, z = Number($('slice').value);
  $('number').textContent = `${z+1} / ${shape[2]}`;
  try {
    const result = await api(`slice&z=${z}`), reference = await unpack(result.expert);
    if (request !== generation) return;
    gray = bytes(result.gray); expert = reference; paint();
  } catch(error) { $('status').textContent = error.message; }
}
$('login').onsubmit = async event => {
  event.preventDefault(); key = $('key').value;
  $('status').textContent = 'Loading validation scan. The first request may take a moment…';
  try {
    const result = await api('metadata'); shape = result.shape;
    $('key').value = ''; $('login').hidden = true; $('workspace').hidden = false;
    $('scan').width = shape[0]; $('scan').height = shape[1];
    $('slice').max = shape[2]-1; $('slice').value = Math.floor(shape[2]/2);
    await loadSlice(); $('status').textContent = 'Validation scan ready. Run the model to inspect its predictions.';
  } catch(error) { key = ''; $('status').textContent = error.message; }
};
$('slice').oninput = () => { clearTimeout(debounce); ++generation; gray = null; debounce = setTimeout(loadSlice,120); };
$('mode').onchange = paint;
$('run').onclick = async () => {
  if (busy) return; busy = true; $('run').disabled = true;
  $('status').textContent = 'Running the trained 3D U-Net on Vercel. This may take a few minutes…';
  try {
    const result = await api('predict','POST'); prediction = await unpack(result.prediction);
    for (const option of $('mode').options) option.disabled = false;
    $('mode').value = 'errors'; paint();
    const m = result.metrics, pct = value => value === null ? 'undefined' : (100*value).toFixed(2)+'%';
    $('metrics').textContent = `Validation · Dice ${pct(m.dice)} · Precision ${pct(m.precision)} · Recall ${pct(m.recall)} · IoU ${pct(m.iou)} · TP ${m.tp.toLocaleString()} · FP ${m.fp.toLocaleString()} · FN ${m.fn.toLocaleString()}`;
    $('status').textContent = `Live prediction complete · epoch ${result.epoch} · threshold ${result.threshold} · ${result.seconds}s.`;
  } catch(error) { $('status').textContent = error.message; }
  finally { busy = false; $('run').disabled = false; }
};

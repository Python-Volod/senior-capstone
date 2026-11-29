const $ = id => document.getElementById(id);
const ns = 'http://www.w3.org/2000/svg';
function node(name, attrs, text) {
  const element = document.createElementNS(ns, name);
  for (const [key, value] of Object.entries(attrs)) element.setAttribute(key, value);
  if (text !== undefined) element.textContent = text;
  return element;
}
function chart(id, history, metric, percent) {
  const svg = $(id); svg.replaceChildren();
  const maximum = Math.max(...history.map(h => h[metric]), .001), last = Math.max(...history.map(h => h.epoch), 2);
  const x = epoch => 58 + (epoch - 1) * 472 / (last - 1), y = value => 205 - 175 * value / maximum;
  for (let i=0; i<=4; i++) {
    const value = maximum*i/4;
    svg.append(node('line',{x1:58,y1:y(value),x2:530,y2:y(value),stroke:'#293746'}));
    svg.append(node('text',{x:50,y:y(value)+4,fill:'#adbdcb','text-anchor':'end','font-size':11},`${(value*(percent?100:1)).toFixed(percent?2:3)}${percent?'%':''}`));
  }
  svg.append(node('polyline',{points:history.map(h=>`${x(h.epoch)},${y(h[metric])}`).join(' '),fill:'none',stroke:'#83dfcd','stroke-width':2}));
  for (const h of history) {
    const point = node('circle',{cx:x(h.epoch),cy:y(h[metric]),r:4,fill:'#83dfcd'});
    point.append(node('title',{},`Epoch ${h.epoch}: ${h[metric]}`)); svg.append(point);
    svg.append(node('text',{x:x(h.epoch),y:225,fill:'#adbdcb','text-anchor':'middle','font-size':11},h.epoch));
  }
  svg.append(node('text',{x:290,y:247,fill:'#adbdcb','text-anchor':'middle','font-size':11},'Epoch'));
}
async function init() {
  try {
    const response = await fetch('results.json');
    if (!response.ok) throw Error();
    const data = await response.json();
    for (const [index, run] of data.runs.entries()) $('run').add(new Option(run.name, index));
    $('run').value = data.runs.length-1; $('run').disabled = false;
    function render() {
      const run = data.runs[Number($('run').value)];
      $('metrics').replaceChildren();
      for (const [name, key] of [['Dice overlap','dice'],['Precision','precision'],['Recall / sensitivity','recall'],['IoU','iou']]) {
        const card=document.createElement('article'), label=document.createElement('span'), value=document.createElement('strong');
        card.className='card'; label.textContent=name; value.textContent=run.metrics[key]===null?'Undefined':`${(100*run.metrics[key]).toFixed(2)}%`;
        card.append(label,value); $('metrics').append(card);
      }
      $('status').textContent = 'Recorded whole-scan validation results · One repeatedly used validation patient';
      $('details').textContent = `Selected epoch ${run.selected_epoch} of ${run.history.length} · TP ${run.metrics.tp.toLocaleString()} · FP ${run.metrics.fp.toLocaleString()} · FN ${run.metrics.fn.toLocaleString()} · Threshold 0.5. ${run.description}`;
      chart('loss',run.history,'loss',false); chart('dice',run.history,'dice',true);
    }
    $('run').onchange=render; render();
  } catch { $('status').textContent='Saved results could not be loaded. Please reload the page.'; }
}
init();

'use strict';
const $ = selector => document.querySelector(selector);
const film = $('#film');
const cases = {
  'cube-triple-8': {
    metric: 5, name: 'Cube Triple', task: 2, seed: 0, k: 40, n: 8, t: 0.25,
    caption: $('#takeaway').textContent, note: $('#sampling').textContent
  },
  'antmaze-large-3': {
    metric: 2, name: 'AntMaze Large', task: 3, seed: 0, k: 25, n: 16, t: 0.5, offset: -20 / 24,
    caption: 'The ant moves right along the upper corridor before turning down toward the lower half of the maze.',
    note: 'The pink marker shows the goal. The plot follows the torso and adjusts its scale to keep the candidates in view.'
  },
  'puzzle-4x4': {
    metric: 7, name: 'Puzzle 4×4', task: 3, seed: 0, k: 25, n: 32, t: 1, offset: 40 / 24,
    caption: 'Watch the gripper dip below the dashed line to press a button. Eight presses turn the board into a checkerboard.',
    note: 'Each press flips the button and its horizontal and vertical neighbors. White rings mark the buttons that just changed.'
  }
};
let task = 'cube-triple-8';
const start = $('#start');
let localVideo;
let requestId = 0;
function showPoster() {
  film.controls = false;
  start.hidden = false;
}
showPoster();
async function playAt(time) {
  const id = ++requestId;
  start.hidden = true;
  film.controls = true;
  try {
    if (time > 0) {
      if (!film.readyState) {
        film.preload = 'auto';
        await new Promise((resolve, reject) => {
          const clean = new AbortController();
          const options = {signal: clean.signal};
          film.addEventListener('loadedmetadata', () => {clean.abort(); resolve();}, options);
          film.addEventListener('error', () => {clean.abort(); reject();}, options);
          film.addEventListener('emptied', () => {clean.abort(); reject();}, options);
        });
      }
      if (id !== requestId) return;
      // A basic local HTTP server may serve the whole MP4 without byte ranges.
      if (/^https?:/.test(film.src) && (!film.seekable.length || !film.seekable.end(0))) {
        const response = await fetch(film.src);
        if (!response.ok) throw new Error('Video unavailable');
        const data = await response.blob();
        if (id !== requestId) return;
        localVideo = URL.createObjectURL(data);
        film.src = localVideo;
      }
      film.currentTime = time;
    }
    await film.play();
  } catch {
    if (id === requestId) film.focus();
  }
}
start.addEventListener('click', () => playAt(0));
function switchFilm() {
  const item = cases[task];
  const path = 'assets/rollouts/' + task;
  const resume = !film.paused;
  document.querySelectorAll('[data-task]').forEach(b => b.setAttribute('aria-pressed', b.dataset.task === task));
  requestId++;
  film.pause();
  if (localVideo) URL.revokeObjectURL(localVideo);
  localVideo = null;
  film.preload = 'none';
  film.poster = path + '.png';
  film.src = path + '.mp4';
  film.setAttribute('aria-label', item.name + ', task ' + item.task + ', N = ' + item.n);
  $('#direct').href = film.src;
  $('#takeaway').textContent = item.caption;
  $('#setup').textContent = item.name + ' · Task ' + item.task + ' · PathBridger-Flow (PBF) · Seed ' + item.seed +
    ' · 1M updates · K = ' + item.k + ' · N = ' + item.n + ' · T = ' + item.t;
  $('#sampling').textContent = item.note;
  showPlan();
  if (resume) playAt(0);
  else showPoster();
}
$('.switches').hidden = false;
$('.chapters').hidden = false;
$('.switches').addEventListener('click', event => {
  const button = event.target.closest('button');
  if (!button || button.getAttribute('aria-pressed') === 'true') return;
  task = button.dataset.task;
  history.replaceState(null, '', '#' + task);
  switchFilm();
});
function loadLinkedRollout() {
  const key = location.hash.slice(1);
  if (!Object.hasOwn(cases, key)) return;
  task = key;
  switchFilm();
  $('#demo').scrollIntoView({behavior: 'instant'});
}
window.addEventListener('hashchange', loadLinkedRollout);
$('.chapters').addEventListener('click', event => {
  const { time } = event.target.dataset;
  if (!time) return;
  playAt(Number(time) + (cases[task].offset || 0));
});

// Table 1. Each task entry contains [mean, standard deviation] in percentage points.
const results = {
  "GCIVL": [[30.5], [73.2, 5.4], [22.2, 4.2], [48.7, 1.8], [38.1, 4.4], [1.2, 0.8], [6.7, 1.7], [10.5, 1.1], [43.1, 5.1]],
  "CRL": [[28.1], [95.6, 2.4], [86.8, 5.0], [10.3, 11.2], [4.8, 5.6], [1.4, 2.1], [7.1, 4.7], [0.3, 0.4], [18.2, 0.9]],
  "HIQL": [[33.8], [96.2, 0.6], [89.8, 3.8], [14.4, 2.1], [7.2, 0.6], [2.9, 1.2], [10.2, 1.4], [6.7, 3.2], [43.3, 2.4]],
  "OTA": [[38.2], [96.4, 0.6], [90.9, 3.0], [17.5, 0.8], [1.3, 0.5], [0.5, 0.5], [56.0, 4.4], [11.9, 3.2], [31.1, 3.2]],
  "TRL": [[59.1], [90.1, 1.8], [46.2, 6.7], [93.2, 3.5], [21.6, 8.4], [14.3, 0.5], [99.8, 0.2], [34.2, 2.2], [73.5, 5.1]],
  "DQC": [[72.3], [86.9, 1.6], [72.9, 5.4], [77.0, 4.5], [19.0, 4.0], [31.8, 1.1], [100.0, 0.0], [100.0, 0.0], [91.1, 4.8]],
  "HTVL-G": [[46.2], [93.1, 0.9], [86.2, 0.6], [86.2, 2.8], [40.5, 13.0], [22.5, 7.6], [24.5, 4.9], [3.3, 1.8], [12.9, 2.0]],
  "PBG": [[60.7], [95.3, 0.6], [85.3, 3.0], [93.0, 1.7], [75.7, 1.9], [45.1, 5.8], [28.9, 3.6], [2.7, 1.6], [59.5, 3.8]],
  "HTVL-F": [[51.8], [94.7, 1.0], [84.7, 1.3], [70.3, 4.6], [42.4, 2.3], [36.3, 4.7], [9.9, 0.8], [28.0, 1.7], [47.9, 4.6]],
  "PBF": [[82.9], [96.4, 0.6], [84.6, 6.4], [99.4, 0.5], [86.8, 7.6], [79.8, 4.5], [69.3, 3.3], [78.1, 6.0], [69.1, 3.0]]
};
const metric = $('#metric');
function showResults() {
  const index = metric.selectedIndex;
  const rows = Object.entries(results).map(([name, scores]) => {
    const [mean, sd] = scores[index];
    return { name, mean, sd };
  }).sort((a,b) => b.mean - a.mean);
  const bars = rows.map(({name, mean, sd}) => {
    const row = document.createElement('div');
    row.className = 'row' + (name === 'PBF' ? ' ours' : name === 'PBG' ? ' ours gaussian' : '');
    const uncertainty = sd === undefined ? '' : ' <em>± ' + sd.toFixed(1) + '</em>';
    row.innerHTML = '<span>' + name + '</span><span class="bar" aria-hidden="true"><i style="width:' +
      mean + '%"></i></span><span>' + mean.toFixed(1) + uncertainty + '</span>';
    return row;
  });
  $('#bars').replaceChildren(...bars);
  $('#units').textContent = index ? 'Mean ± standard deviation across four seeds.' : 'Mean success across all eight tasks, weighted equally.';
}
showResults();
$('#chart').hidden = false;
metric.addEventListener('change', showResults);

$('#copy').hidden = false;
$('#copy').addEventListener('click', async () => {
  const code = $('#bib');
  try {
    await navigator.clipboard.writeText(code.textContent);
    $('#status').textContent = 'BibTeX copied.';
  } catch {
    window.getSelection().selectAllChildren(code);
    $('#status').textContent = 'Citation selected. Press Ctrl+C or ⌘C to copy.';
  }
});

// The slider compares two predictions at the same step (paper, Eq. 21).
// The dashed segment has a nonuniform time schedule, alpha = (i/K)^0.8.
const step = $('#step');
const traceTask = $('#trace-task');
for (const [key,item] of Object.entries(cases)) {
  traceTask.add(new Option(item.name,key));
}
traceTask.addEventListener('change', () => {
  task = traceTask.value;
  film.pause();
  history.replaceState(null, '', '#method');
  switchFilm();
});
function showPlan() {
  if (typeof plans === 'undefined') return;
  const {path, plan, candidate} = plans[task];
  const item = cases[task];
  const ant = task === 'antmaze-large-3';
  const k = path.length - 1;
  const xs = path.map(p => p[0]), ys = path.map(p => p[1]);
  const xmin = Math.min(...xs), xmax = Math.max(...xs);
  const ymin = Math.min(...ys), ymax = Math.max(...ys);
  const scale = Math.min(320 / (xmax - xmin), 169 / (ymax - ymin));
  const project = ([x,y]) => [212 + (x - (xmax + xmin) / 2) * scale, 120 - (y - (ymax + ymin) / 2) * scale];
  const points = path.map(project);
  // Use the rollout's wall cells in the same XY projection as the torso.
  const walls = plans[task].walls || [];
  $('#maze-walls').setAttribute('d', walls.map(([x,y,side]) => {
    const size = side * scale;
    return 'M' + project([x,y]) + 'h' + size + 'v' + size + 'h-' + size + 'Z';
  }).join(''));

  const stroke = (id, list) => $(id).setAttribute('d', 'M' + list.join('L'));
  function position(node, [x,y], label = false) {
    node.setAttribute(label ? 'x' : 'cx', x);
    node.setAttribute(label ? 'y' : 'cy', label ? y + (y < 120 ? -14 : 24) : y);
    if (label) node.setAttribute('text-anchor','middle');
  }
  traceTask.value = task;
  $('#projection').textContent = ant ? 'Torso position (XY). Shaded blocks are walls.' : 'Gripper position (YZ).';
  $('#trace-plan').textContent = 'Plan ' + plan + ' · Subgoal #' + String(candidate).padStart(2,'0');
  $('#plot-desc').textContent = item.name + '. ' + (ant ? 'Torso position in the XY plane.' : 'Gripper position in the YZ plane.') +
    ' The straight path and learned bridge share both endpoints. ' + item.caption;
  stroke('#linear', [points[0],points[k]]);
  stroke('#learned', points);
  stroke('#prefix', points.slice(0,6));
  // Keep the label to the left of the descending gripper on Puzzle.
  const [x0,y0] = points[0];
  position($('#origin'), task === 'puzzle-4x4' ? [x0-44,y0] : points[0], true);
  position($('#endpoint'), points[k], true);
  $('#samples').replaceChildren(...points.map((p,i) => {
    const dot = document.createElementNS('http://www.w3.org/2000/svg','circle');
    dot.setAttribute('r', i === 0 || i === k ? 5 : i <= 5 ? 3 : 2.2);
    dot.setAttribute('fill', i === 0 || i === k ? 'white' : i <= 5 ? '#2cebc5' : '#b9a7ff');
    position(dot, p);
    return dot;
  }));
  step.max = k;
  step.value = 5;
  step.oninput = () => {
    const i = Number(step.value);
    const ref = path[0].map((v,j) => v + (path[k][j] - v) * (i / k) ** 0.8);
    const delta = Math.hypot(ref[0] - path[i][0],ref[1] - path[i][1]);
    const distance = delta.toFixed(ant ? 2 : 1) + (ant ? ' maze units' : ' cm') + ' apart';
    stroke('#separation', [points[i],project(ref)]);
    position($('#reference'),project(ref));
    position($('#prediction'),points[i]);
    $('#prediction').setAttribute('fill',i <= 5 ? '#2cebc5' : '#b9a7ff');
    $('#current').textContent = i + ' / ' + k;
    $('#distance').textContent = distance;
    step.setAttribute('aria-valuetext','Step ' + i + ' of ' + k + ', ' + distance);
  };
  step.oninput();
  $('#explorer').hidden = false;
  $('.demo-links').hidden = false;
  $('#task-results').textContent = item.name + ' results ↓';
}
$('#task-results').addEventListener('click', () => {
  metric.selectedIndex = cases[task].metric;
  showResults();
});
showPlan();
loadLinkedRollout();

// Decorative curves echo the two fixed endpoints of a bridge.
for (let i = 0; i < 27; i++) {
  const path = document.createElementNS('http://www.w3.org/2000/svg','path');
  const y = 61 + 5.2*i;
  path.setAttribute('d', 'M -10 ' + y + ' C 168 ' + (9+i*11) + ' 181 ' + (367-i*5.3) +
    ' 465 272 S 972 200 1110 232 C 1250 ' + (378-i*9) + ' 1380 ' + (15+i*5) + ' 1510 ' + (90+i*6.2));
  path.setAttribute('stroke-width',i === 10 ? '2.4' : '1.1');
  path.setAttribute('opacity',i === 10 ? '.78' : '.32');
  $('#curves').append(path);
}

'use strict';
const $ = selector => document.querySelector(selector);
const film = $('#film');
const cases = {
  'cube-triple-8': {
    name: 'Cube Triple', task: 2, seed: 0, k: 40, n: 8, t: 0.25,
    caption: $('#takeaway').textContent, note: $('#sampling').textContent
  },
  'antmaze-large-3': {
    name: 'AntMaze Large', task: 3, seed: 0, k: 25, n: 16, t: 0.5, offset: -20 / 24,
    caption: 'The ant moves right along the upper corridor before turning down toward the lower half of the maze.',
    note: 'The same checkpoint as Task 1 now faces a different start and goal. The marker in pink shows the final goal.'
  },
  'cube-double': {
    name: 'Cube Double', task: 2, seed: 1, k: 40, n: 8, t: 0.25,
    caption: 'The gripper lifts the blue cube and moves it across the table. The next plan starts from the actual gripper position.',
    note: 'This episode uses the eight candidates from the archived evaluation. The current Cube Double preset uses two.'
  },
  'antmaze-large': {
    name: 'AntMaze Large', task: 1, seed: 0, k: 25, n: 16, t: 0.5,
    caption: 'Watch the ant turn the corner. Its first steps head up the corridor before the planned path bends to the right.',
    note: 'The inset follows the torso. Its scale changes to keep the proposed subgoals in view.'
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
  $('#setup').textContent = item.name + ' · Task ' + item.task + ' · PBF · Seed ' + item.seed +
    ' · 1M updates · K = ' + item.k + ' · N = ' + item.n + ' · T = ' + item.t;
  $('#sampling').textContent = item.note;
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
loadLinkedRollout();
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

// The curves at the title are decorative, independent of the checkpoint traces.
for (let i = 0; i < 27; i++) {
  const path = document.createElementNS('http://www.w3.org/2000/svg','path');
  const y = 61 + 5.2*i;
  path.setAttribute('d', 'M -10 ' + y + ' C 168 ' + (9+i*11) + ' 181 ' + (367-i*5.3) +
    ' 465 272 S 972 200 1110 232 C 1250 ' + (378-i*9) + ' 1380 ' + (15+i*5) + ' 1510 ' + (90+i*6.2));
  path.setAttribute('stroke-width',i === 10 ? '2.4' : '1.1');
  path.setAttribute('opacity',i === 10 ? '.78' : '.32');
  $('#curves').append(path);
}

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
let localVideo, fallback;
let requestId = 0;
function showPoster() {
  film.controls = false;
  start.hidden = false;
}
showPoster();
async function playAt(time, autoplay=true, planStep=null) {
  if (!autoplay) film.pause();
  inspection = planStep;
  inspectionFrame = Math.floor(time*FPS);
  currentRun = null;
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
        fallback ??= fetch(film.src).then(response => {
          if (!response.ok) throw new Error('Video unavailable');
          return response.blob();
        });
        const data = await fallback;
        if (id !== requestId) return;
        localVideo = URL.createObjectURL(data);
        film.src = localVideo;
      }
      // Moving along the unexecuted forecast reuses a single decoded frame.
      if (autoplay || film.seeking || frameAtTime() !== inspectionFrame || film.readyState < 2) {
        film.currentTime = time;
      }
    }
    if (autoplay) await film.play();
    else if (!film.seeking && film.readyState>=2) renderFrame(frameAtTime());
  } catch {
    if (id === requestId) film.focus();
  }
}
start.addEventListener('click', () => playAt(0));
function switchFilm(resume = !film.paused) {
  const item = cases[task];
  const path = 'assets/rollouts/' + task;
  updateDetail();
  requestId++;
  film.pause();
  if (localVideo) URL.revokeObjectURL(localVideo);
  localVideo = fallback = null;
  film.preload = 'none';
  film.poster = path + '.png';
  film.src = path + '.mp4';
  film.setAttribute('aria-label', item.name + ', task ' + item.task + ', N = ' + item.n);
  $('#direct').href = film.src;
  $('#takeaway').textContent = item.caption;
  $('#setup').textContent = item.name + ' · Task ' + item.task + ' · PathBridger-Flow (PBF) · Seed ' + item.seed +
    ' · 1M updates · K = ' + item.k + ' · N = ' + item.n + ' · T = ' + item.t;
  $('#sampling').textContent = item.note;
  showPoster();
  prepareTrace();
  if (resume) playAt(0);
}
$('.chapters').hidden = false;
const detail = $('#detail');
const cards = [...document.querySelectorAll('[data-task]')];
const previews = cards.map(card => card.querySelector('video'));
const previewButton = $('#previews');
const reducedMotion = matchMedia('(prefers-reduced-motion: reduce)');
let previewsEnabled = !reducedMotion.matches;
let galleryVisible = !location.hash || ['#demo','#top'].includes(location.hash);
function updatePreviews() {
  previewButton.textContent = previewsEnabled ? 'Pause previews' : 'Play previews';
  const play = previewsEnabled && galleryVisible && !document.hidden;
  for (const video of previews) {
    if (!play) video.pause();
    else video.play().catch(error => {
      if (error.name === 'NotAllowedError' && previewsEnabled) {
        previewsEnabled = false;
        updatePreviews();
      }
    });
  }
}
previewButton.hidden = false;
previewButton.addEventListener('click', () => {
  previewsEnabled = !previewsEnabled;
  updatePreviews();
});
document.addEventListener('visibilitychange', updatePreviews);
reducedMotion.addEventListener('change', () => {
  previewsEnabled = !reducedMotion.matches;
  updatePreviews();
});
if ('IntersectionObserver' in window) {
  new IntersectionObserver(([entry]) => {
    galleryVisible = entry.isIntersecting;
    updatePreviews();
  }).observe($('.reels'));
} else {
  galleryVisible = true;
  updatePreviews();
}

function updateDetail() {
  $('#detail-name').textContent = cases[task].name + ' · Task ' + cases[task].task;
  for (const card of cards) {
    card.setAttribute('aria-expanded', !detail.hidden && card.dataset.task === task);
  }
}
function openDetail(key, play) {
  task = key;
  detail.hidden = false;
  switchFilm(false);
  detail.scrollIntoView({block:'start',behavior:'instant'});
  if (play) {
    playAt(0);
    film.focus({preventScroll:true});
  }
}
function closeDetail() {
  if (detail.hidden) return;
  requestId++;
  film.pause();
  detail.hidden = true;
  updateDetail();
}
for (const card of cards) {
  const key = card.dataset.task;
  card.href = '#' + key;
  card.addEventListener('click', event => {
    if (event.ctrlKey || event.metaKey || event.shiftKey || event.altKey) return;
    event.preventDefault();
    if (location.hash !== card.hash) history.pushState(null, '', card.hash);
    openDetail(key, true);
  });
}
$('#close-detail').addEventListener('click', () => {
  closeDetail();
  history.replaceState(null, '', '#demo');
  $('#demo').scrollIntoView({behavior:'instant'});
  cards.find(card => card.dataset.task === task).focus({preventScroll:true});
});
function loadLinkedRollout() {
  const key = location.hash.slice(1);
  if (Object.hasOwn(cases,key)) openDetail(key, false);
  else if (!key || key === 'demo' || key === 'top') closeDetail();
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

// One player supplies the pixels and the clock for both views. Each run marks
// a change of plan, action or annotation in the edited 24 fps video.
const FPS = 24;
const step = $('#step'), timeline = $('#timeline'), toggle = $('#toggle');
const traceTask = $('#trace-task'), scene = $('#scene').getContext('2d');
const phases = {intro:'Plan', sample:'Sample candidates', select:'Select subgoal',
  build:'Build bridge', act:'Execute', goal:'Goal reached'};
let frameIndex, poster, currentRun, currentFrame, inspection, inspectionFrame, view, callback;
for (const [key,item] of Object.entries(cases)) {
  traceTask.add(new Option(item.name,key));
}
traceTask.addEventListener('change', () => {
  task = traceTask.value;
  history.replaceState(null, '', '#explorer');
  switchFilm();
});
function prepareTrace() {
  if (typeof plans === 'undefined') return;
  const data = plans[task];
  inspection = view = currentRun = null;
  currentFrame = -1;
  updatePlayButton();
  frameIndex = new Array(data.frames);
  data.runs.forEach((run,i) => frameIndex.fill(run,run[0],data.runs[i+1]?.[0] ?? data.frames));
  timeline.max = data.frames-1;
  step.max = cases[task].k;
  traceTask.value = task;
  $('#projection').textContent = task === 'antmaze-large-3' ?
    'Torso position (XY). Shaded blocks are walls.' : 'Gripper position (YZ).';
  $('#explorer').hidden = false;
  $('#nav-explorer').hidden = false;
  $('.demo-links').hidden = false;
  $('#task-results').textContent = cases[task].name + ' results ↓';
  const image = poster = new Image();
  const preview = data.runs.find(([,j,h]) => j === data.focus && h === 5)[0];
  image.onload = () => {
    if (image === poster && !start.hidden) drawScene(image);
  };
  image.src = film.poster;
  scene.clearRect(0,0,824,618);
  renderFrame(preview,false);
}

function dot(node,[x,y]) {
  node.setAttribute('cx',x);
  node.setAttribute('cy',y);
}
function stroke(id,points) {
  $(id).setAttribute('d',points.length ? 'M'+points.join('L') : '');
}
function circles(id,positions,radius) {
  $(id).replaceChildren(...positions.map((p,i) => {
    const c = document.createElementNS('http://www.w3.org/2000/svg','circle');
    dot(c,p);
    c.setAttribute('r',radius);
    if (id === '#samples') c.setAttribute('fill',i <= 5 ? '#2cebc5' : '#b9a7ff');
    return c;
  }));
}
function planView(j) {
  const data = plans[task];
  const {path,candidates,candidate,pixels} = data.decisions[j];
  const ant = !!data.walls;
  // Keep gripper coordinates fixed. Pan the maze view along the corridor.
  let [cx,cy,scale] = task === 'puzzle-4x4' ? [-5,18,8] : [0,15.5,7.1];
  if (ant) {
    const nearby = data.decisions.slice(Math.max(0,j-1),j+2).flatMap(d => [...d.path,...d.candidates]);
    const xs = nearby.map(p=>p[0]), ys = nearby.map(p=>p[1]);
    const left = Math.min(...xs), right = Math.max(...xs);
    const bottom = Math.min(...ys), top = Math.max(...ys);
    cx = (left+right)/2;
    cy = (bottom+top)/2;
    scale = Math.min(376/(right-left),206/(top-bottom),64);
  }
  const project = ([x,y]) => [212+(x-cx)*scale,120-(y-cy)*scale];
  const points = path.map(project);
  const walls = (data.walls || []).map(([x,y,side]) => {
    const size = side*scale;
    return 'M'+project([x,y])+'h'+size+'v'+size+'h-'+size+'Z';
  });
  $('#maze-walls').setAttribute('d',walls.join(''));
  dot($('#origin'),points[0]);
  dot($('#endpoint'),points.at(-1));
  circles('#proposals',candidates.map(project),4);
  const observed = data.observed.slice(5*j,5*j+6).map(project);
  return {j,points,project,path,observed,ant,candidate,pixels};
}
function drawScene(source) {
  // This rectangle is the MuJoCo panel in the original 1600 × 900 frame.
  scene.drawImage(source,42,149,824,618,0,0,824,618);
  if (inspection !== null && view) {
    const [x,y] = view.pixels[inspection];
    scene.beginPath();
    scene.arc(x,y,13,0,2*Math.PI);
    scene.strokeStyle = '#0c1935';
    scene.lineWidth = 7;
    scene.stroke();
    scene.strokeStyle = inspection <= 5 ? '#2cebc5' : '#c5adff';
    scene.lineWidth = 4;
    scene.stroke();
  }
}
function drawPlot(run) {
  const [,j,h,phase,shown] = run;
  if (view?.j !== j) view = planView(j);
  const {points,project,path,observed,ant,candidate} = view;
  const k = path.length-1;
  const i = inspection ?? shown;
  const selected = phase !== 'sample';
  const visible = phase === 'build' ? shown : phase === 'select' || !selected ? 0 : k;
  const preview = inspection !== null && inspection !== h;
  $('#phase').textContent = preview ? 'Prediction · scene paused' : phases[phase] +
    (phase === 'act' ? ' · '+h+'/5' : '');
  $('#trace-plan').textContent = 'Plan '+(j+1)+' · '+(selected ?
    'Subgoal #'+String(candidate).padStart(2,'0') : cases[task].n+' candidates');
  $('#plot-desc').textContent = cases[task].name+'. '+$('#trace-plan').textContent+'. '+$('#phase').textContent;
  $('#endpoint').style.display = selected ? '' : 'none';
  stroke('#linear',selected ? [points[0],points[k]] : []);
  stroke('#learned',points.slice(0,visible+1));
  stroke('#prefix',points.slice(0,Math.min(visible,5)+1));
  if (view.visible !== visible) {
    circles('#samples',points.slice(0,visible+1),2.1);
    view.visible = visible;
  }
  stroke('#observed',observed.slice(0,h+1));
  dot($('#actual'),observed[h]);
  $('#actual').style.display = h ? '' : 'none';
  // Eq. 21 uses a nonuniform time schedule even on the straight path.
  const ref = path[0].map((v,a) => v+(path[k][a]-v)*(i/k)**0.8);
  const gap = Math.hypot(ref[0]-path[i][0],ref[1]-path[i][1]);
  const distance = gap.toFixed(ant ? 2 : 1)+(ant ? ' maze units' : ' cm')+' apart';
  stroke('#separation',[points[i],project(ref)]);
  dot($('#reference'),project(ref));
  dot($('#prediction'),points[i]);
  $('#prediction').setAttribute('fill',i<=5 ? '#2cebc5' : '#b9a7ff');
  step.value = i;
  $('#current').textContent = i+' / '+k;
  $('#distance').textContent = distance;
  step.setAttribute('aria-valuetext','Plan step '+i+' of '+k+', '+distance);
}
function renderFrame(frame, paint=true) {
  if (!frameIndex) return;
  const f = Math.max(0,Math.min(frame,frameIndex.length-1));
  const run = frameIndex[f];
  if (run !== currentRun) drawPlot(run);
  currentFrame = f;
  currentRun = run;
  if (paint && film.readyState >= 2) drawScene(film);
  timeline.value = f;
  $('#clock').textContent = (f/FPS).toFixed(1)+' / '+(frameIndex.length/FPS).toFixed(1)+' s';
  timeline.setAttribute('aria-valuetext','Frame '+(f+1)+' of '+frameIndex.length);
}
function frameAtTime() {
  return Math.floor(film.currentTime*FPS+0.0001);
}
function stopFollowing() {
  if (callback === undefined) return;
  if (film.cancelVideoFrameCallback) film.cancelVideoFrameCallback(callback);
  else cancelAnimationFrame(callback);
  callback = undefined;
}
function follow() {
  if (film.paused || !frameIndex || callback !== undefined) return;
  const tick = (_,metadata) => {
    callback = undefined;
    if (film.paused) return;
    if (!film.seeking) renderFrame(metadata ? Math.round(metadata.mediaTime*FPS) : frameAtTime());
    follow();
  };
  callback = film.requestVideoFrameCallback ? film.requestVideoFrameCallback(tick) : requestAnimationFrame(tick);
}
function updatePlayButton() {
  const label = film.paused ? 'Play' : 'Pause';
  toggle.title = label;
  toggle.setAttribute('aria-label',label);
  toggle.querySelector('path').setAttribute('d',film.paused ? 'M5 3L17 10 5 17Z' : 'M4 3H8V17H4ZM12 3H16V17H12Z');
}
film.addEventListener('play', () => {
  inspection = currentRun = null;
  updatePlayButton();
  follow();
});
film.addEventListener('pause', () => {
  stopFollowing();
  updatePlayButton();
  if (!film.seeking && start.hidden && inspection === null) renderFrame(frameAtTime());
});
film.addEventListener('seeked', () => {
  if (!start.hidden || film.seeking) return;
  // Drop a held prediction when the native video controls seek elsewhere.
  if (inspection !== null && frameAtTime() !== inspectionFrame) {
    inspection = currentRun = null;
  }
  renderFrame(frameAtTime());
});
film.addEventListener('ended', () => { if (frameIndex) renderFrame(frameIndex.length-1); });
toggle.addEventListener('click', () => {
  if (!film.paused) film.pause();
  else if (!start.hidden) playAt((currentFrame+0.25)/FPS);
  else if (film.ended) playAt(0);
  else film.play().catch(()=>film.focus());
});
$('#replay').addEventListener('click', () => {
  const focus = plans[task].runs.find(run => run[3] === 'sample');
  playAt(focus[0]/FPS);
});
timeline.addEventListener('input', () => {
  playAt((Number(timeline.value)+0.25)/FPS,false);
});
step.addEventListener('input', () => {
  const i = Number(step.value), j = view.j;
  // Only the executed prefix has matching simulator frames. Hold the last
  // available frame for the remainder (short final chunks included).
  const runs = plans[task].runs.filter(r => r[1] === j &&
    (['act','intro','goal'].includes(r[3]) || (r[3] === 'build' && r[4] === cases[task].k)));
  const run = runs.find(r => r[2] >= i) || runs.at(-1);
  playAt((run[0]+0.25)/FPS,false,i);
});
$('#plot').addEventListener('click', event => {
  const svg = $('#plot');
  const p = new DOMPoint(event.clientX,event.clientY).matrixTransform(svg.getScreenCTM().inverse());
  const distances = view.points.map(([x,y]) => Math.hypot(x-p.x,y-p.y));
  const closest = Math.min(...distances);
  if (closest > 22) return;
  step.value = distances.indexOf(closest);
  step.dispatchEvent(new Event('input'));
});
$('#task-results').addEventListener('click', () => {
  metric.selectedIndex = cases[task].metric;
  showResults();
});
prepareTrace();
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

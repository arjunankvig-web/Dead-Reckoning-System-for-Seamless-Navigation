const state = { programs: [], selected: null, scenario: 'Stationary', gnss: true, matching: true, data: null, mapView: { scale: 1, x: 0, y: 0 } };
const $ = (selector) => document.querySelector(selector);
const chartNames = ['Accel X', 'Accel Y', 'Accel Z', 'Gyro X', 'Gyro Y', 'Gyro Z'];
const chartColors = ['#ff7168', '#59d6ce', '#d7f25c', '#f4a261', '#b58cff', '#70b8ff'];
const escapeHtml = (value) => String(value).replace(/[&<>'"]/g, (character) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', "'": '&#39;', '"': '&quot;' }[character]));

function renderEngines() {
  $('#program-count').textContent = String(state.programs.length).padStart(2, '0');
  const orderedPrograms = [...state.programs].sort((left, right) => {
    const leftNumber = left.id === 'module2' ? 3 : left.id === 'module3' ? 2 : 1;
    const rightNumber = right.id === 'module2' ? 3 : right.id === 'module3' ? 2 : 1;
    return leftNumber - rightNumber;
  });
  $('#program-list').innerHTML = orderedPrograms.map((program) => {
    const displayName = program.id === 'module2' ? 'Module3' : program.id === 'module3' ? 'Module2' : program.name;
    const displayNumber = displayName.replace('Module', '').padStart(2, '0');
    return `<button class="engine" data-id="${escapeHtml(program.id)}"><span class="engine-mark">${displayNumber}</span><span><strong>${escapeHtml(displayName)}</strong><small>${escapeHtml(program.title.slice(0, 25))}</small></span></button>`;
  }).join('');
  document.querySelectorAll('.engine').forEach((button) => button.addEventListener('click', () => selectEngine(button.dataset.id)));
  selectEngine(orderedPrograms[0]?.id || 'module1');
}

function selectEngine(id) {
  const program = state.programs.find((item) => item.id === id);
  const displayName = id === 'module2' ? 'Module3' : id === 'module3' ? 'Module2' : 'Module1';
  state.selected = program ? { ...program, name: displayName } : { id, name: displayName };
  document.querySelectorAll('.engine').forEach((button) => button.classList.toggle('active', button.dataset.id === id));
  document.querySelector('.app-shell').classList.remove('module-1', 'module-3', 'module-map', 'module-output');
  document.querySelector('.app-shell').classList.add(id === 'module1' ? 'module-1' : id === 'module2' ? 'module-3' : 'module-output');
  $('#engine-label').textContent = state.selected.name;
  $('#run-message').textContent = `${state.selected.name} ready for a live simulation.`;
}

function setupCharts() {
  $('#charts').innerHTML = chartNames.map((name, index) => `<div class="chart-card"><header><span>${name}</span><b id="chart-value-${index}">--</b></header><canvas id="chart-${index}" width="260" height="92"></canvas></div>`).join('');
}

function setupCardEffects() {
  document.querySelectorAll('.charts-panel, .console-panel, .status-panel, .metric-card').forEach((card) => {
    card.classList.add('tilt-card');
    card.addEventListener('pointermove', (event) => {
      const bounds = card.getBoundingClientRect();
      const x = (event.clientX - bounds.left) / bounds.width;
      const y = (event.clientY - bounds.top) / bounds.height;
      card.style.setProperty('--tilt-x', `${(0.5 - y) * 7}deg`);
      card.style.setProperty('--tilt-y', `${(x - 0.5) * 7}deg`);
      card.style.setProperty('--glare-x', `${x * 100}%`);
      card.style.setProperty('--glare-y', `${y * 100}%`);
    });
    card.addEventListener('pointerleave', () => {
      card.style.setProperty('--tilt-x', '0deg');
      card.style.setProperty('--tilt-y', '0deg');
      card.style.setProperty('--glare-x', '50%');
      card.style.setProperty('--glare-y', '50%');
    });
  });
}

function drawLine(canvas, series, color) {
  const context = canvas.getContext('2d');
  const width = canvas.width;
  const height = canvas.height;
  context.clearRect(0, 0, width, height);
  context.strokeStyle = '#1b2a25';
  context.lineWidth = 1;
  for (let x = 0; x < width; x += 32) { context.beginPath(); context.moveTo(x, 0); context.lineTo(x, height); context.stroke(); }
  for (let y = 0; y < height; y += 23) { context.beginPath(); context.moveTo(0, y); context.lineTo(width, y); context.stroke(); }
  if (!series.length) return;
  const min = Math.min(...series);
  const max = Math.max(...series);
  context.beginPath();
  series.forEach((value, index) => {
    const x = (index / Math.max(1, series.length - 1)) * (width - 12) + 6;
    const y = height - 8 - ((value - min) / Math.max(0.0001, max - min)) * (height - 20);
    if (index === 0) context.moveTo(x, y); else context.lineTo(x, y);
  });
  context.strokeStyle = color;
  context.lineWidth = 2;
  context.stroke();
}

function drawSensorCharts(data) {
  const values = data.samples.map((sample) => [...sample.acc, ...sample.gyro]);
  values[0]?.forEach((_, index) => {
    const series = values.map((sample) => sample[index]);
    drawLine($(`#chart-${index}`), series, chartColors[index]);
    $(`#chart-value-${index}`).textContent = series.at(-1).toFixed(3);
  });
  $('#chart-state').textContent = `${data.samples.length} SAMPLES / STREAMING`;
}

function setupMapInteraction() {
  const viewport = $('#map-viewport');
  if (viewport.dataset.ready) return;
  viewport.dataset.ready = 'true';
  let dragging = false; let startX = 0; let startY = 0;
  const applyView = () => { $('#map-traces')?.setAttribute('transform', `translate(${state.mapView.x} ${state.mapView.y}) scale(${state.mapView.scale})`); };
  $('#map-zoom-in').addEventListener('click', () => { state.mapView.scale = Math.min(5, state.mapView.scale * 1.25); applyView(); });
  $('#map-zoom-out').addEventListener('click', () => { state.mapView.scale = Math.max(0.55, state.mapView.scale / 1.25); applyView(); });
  $('#map-zoom-reset').addEventListener('click', () => { state.mapView = { scale: 1, x: 0, y: 0 }; applyView(); });
  viewport.addEventListener('wheel', (event) => { event.preventDefault(); state.mapView.scale = Math.min(5, Math.max(0.55, state.mapView.scale * (event.deltaY < 0 ? 1.12 : 0.9))); applyView(); }, { passive: false });
  viewport.addEventListener('pointerdown', (event) => { dragging = true; startX = event.clientX; startY = event.clientY; viewport.setPointerCapture(event.pointerId); });
  viewport.addEventListener('pointermove', (event) => { if (!dragging) return; state.mapView.x += (event.clientX - startX) * 1.4; state.mapView.y += (event.clientY - startY) * 1.4; startX = event.clientX; startY = event.clientY; applyView(); });
  viewport.addEventListener('pointerup', () => { dragging = false; });
}

function drawMap(data) {
  const svg = $('#map-svg');
  const features = data.geojson?.features || [];
  const roads = data.geojson?.roads || [];
  const fallback = data.samples ? ['truth', 'dead', 'matched'].map((name, seriesIndex) => ({ properties: { name, color: ['#59d6ce', '#f4a261', '#d7f25c'][seriesIndex] }, geometry: { coordinates: data.samples.map((_, index) => [index, Math.sin(index / 16) * 54 + seriesIndex * 8]) } })) : [];
  const source = features.length ? features : fallback;
  const coordinates = source.flatMap((feature) => feature.geometry.coordinates);
  if (!coordinates.length) return;
  const xs = coordinates.map((point) => point[0]); const ys = coordinates.map((point) => point[1]);
  const minX = Math.min(...xs); const maxX = Math.max(...xs); const minY = Math.min(...ys); const maxY = Math.max(...ys);
  const project = (point) => `${45 + ((point[0] - minX) / Math.max(1, maxX - minX)) * 910},${435 - ((point[1] - minY) / Math.max(1, maxY - minY)) * 390}`;
  const roadMarkup = roads.map((feature) => `<polyline points="${feature.geometry.coordinates.map(project).join(' ')}" fill="none" stroke="#52655d" stroke-opacity=".62" stroke-width="2" stroke-linecap="round"/>`).join('');
  const traceMarkup = source.map((feature) => `<polyline points="${feature.geometry.coordinates.map(project).join(' ')}" fill="none" stroke="${feature.properties.color}" stroke-width="4" stroke-linecap="round" stroke-linejoin="round" ${feature.properties.name === 'Dead reckoning' ? 'stroke-dasharray="12 9"' : ''}/>`).join('');
  svg.innerHTML = `<rect width="1000" height="480" fill="#101a17"/><g id="map-traces"><g class="road-network">${roadMarkup}</g>${traceMarkup}</g><text x="30" y="456" fill="#a6b8ae" font-size="12" font-family="DM Mono, monospace">OSM ROAD NETWORK / MAP-MATCHED CORRIDOR</text>`;
  state.mapView = { scale: 1, x: 0, y: 0 }; setupMapInteraction();
}

function drawErrorChart(data) {
  const canvas = $('#error-chart'); const context = canvas.getContext('2d'); const width = canvas.width; const height = canvas.height;
  const dr = data.dr_error || []; const matched = data.matched_error || []; const all = [...dr, ...matched]; if (!all.length) return;
  const max = Math.max(...all, 1); const left = 42; const right = 18; const top = 18; const bottom = 28; const x = (index) => left + (index / Math.max(1, all.length - 1)) * (width - left - right); const y = (value) => height - bottom - (value / max) * (height - top - bottom);
  context.clearRect(0, 0, width, height); context.fillStyle = '#0f1816'; context.fillRect(0, 0, width, height);
  const outageStart = x(data.outage_start || 0); const outageEnd = x(data.outage_end || 0); context.fillStyle = '#f4a26122'; context.fillRect(outageStart, top, outageEnd - outageStart, height - top - bottom); context.fillStyle = '#f4a261'; context.font = '12px DM Mono'; context.fillText('GNSS OUTAGE', outageStart + 8, top + 16);
  context.strokeStyle = '#59d6ce'; context.lineWidth = 2; context.beginPath(); dr.forEach((value, index) => index ? context.lineTo(x(index), y(value)) : context.moveTo(x(index), y(value))); context.stroke();
  context.strokeStyle = '#d7f25c'; context.setLineDash([7, 5]); context.beginPath(); matched.forEach((value, index) => index ? context.lineTo(x(index), y(value)) : context.moveTo(x(index), y(value))); context.stroke(); context.setLineDash([]);
}

function updateModule3(data) {
  drawMap(data);
  drawErrorChart(data);
  $('#calibration-status').textContent = 'N/A';
  $('#alignment-status').textContent = data.matching_active ? 'MAP MATCHING' : 'DR ONLY';
  $('#slip-status').textContent = 'N/A';
  $('#scenario-label').textContent = data.scenario;
  $('#sample-count').textContent = String(data.dr_error.length).padStart(3, '0');
  $('#sim-time').textContent = `${((data.outage_end - data.outage_start) / 10).toFixed(1)} s`;
  $('#dr-error').textContent = `${data.outage_dr_error.toFixed(2)} m`;
  $('#matched-error').textContent = `${data.matched_error_mean.toFixed(2)} m`;
  $('#improvement').textContent = `${data.improvement.toFixed(1)}%`;
  $('#outage-window').textContent = data.outage_end - data.outage_start;
  $('#gnss-status').textContent = data.gnss_active ? 'AVAILABLE' : 'OUTAGE SIMULATED';
  $('#gnss-dot').classList.toggle('good', data.gnss_active);
  $('#console').textContent = `M3 GNSS OUTAGE + OSM MAP MATCHING\n\nGNSS outage: samples ${data.outage_start} → ${data.outage_end}\nDead-reckoning error : ${data.outage_dr_error.toFixed(2)} m\nMap-matched error    : ${data.matched_error_mean.toFixed(2)} m\nError reduction      : ${data.improvement.toFixed(1)}%\n\nGround truth → dead reckoning → OSM map matching → recovery`;
}

function updateStatus(data) {
  const set = (id, value, good) => { $(id).textContent = value; $(id.replace('status', 'dot')).classList.toggle('good', good); };
  set('#calibration-status', data.calibrated ? 'CALIBRATED' : 'CALIBRATING', data.calibrated);
  set('#alignment-status', data.aligned ? 'ALIGNED' : 'WAITING', data.aligned);
  set('#slip-status', data.slip ? 'DETECTED' : 'NORMAL', !data.slip);
  $('#gnss-status').textContent = data.gnss_active ? 'AVAILABLE' : 'OUTAGE SIMULATED';
  $('#gnss-dot').classList.toggle('good', data.gnss_active);
  $('#scenario-label').textContent = data.scenario;
  $('#sample-count').textContent = String(data.samples.length).padStart(3, '0');
  $('#sim-time').textContent = `${data.samples.at(-1)?.time.toFixed(1) || '0.0'} s`;
  $('#matrix-state').textContent = data.calibrated ? 'CALIBRATED' : 'IDENTITY';
  $('#matrix-value').textContent = data.matrix ? data.matrix.map((row) => `[ ${row.map((value) => Number(value).toFixed(4).padStart(7, ' ')).join('  ')} ]`).join('\n') : '[ 1.0000  0.0000  0.0000 ]\n[ 0.0000  1.0000  0.0000 ]\n[ 0.0000  0.0000  1.0000 ]';
}

function updateConsole(data) {
  const last = data.samples.at(-1);
  const matrix = $('#matrix-value').textContent;
  $('#console').textContent = `[${new Date().toLocaleTimeString()}] Scenario: ${data.scenario}\n  ACC VEHICLE : X=${last.acc[0].toFixed(2)}  Y=${last.acc[1].toFixed(2)}  Z=${last.acc[2].toFixed(2)} m/s²\n  GYRO VEHICLE: X=${last.gyro[0].toFixed(3)} Y=${last.gyro[1].toFixed(3)} Z=${last.gyro[2].toFixed(3)} rad/s\n  SPEED       : ${last.speed.toFixed(1)} km/h\n\nTRANSFORMATION MATRIX R_p2v:\n${matrix}\n\nGNSS ${state.gnss ? 'AVAILABLE' : 'OUTAGE'}  /  MAP MATCHING ${state.matching ? 'ACTIVE' : 'BYPASSED'}`;
}

async function runSimulation() {
  if (!state.selected) return;
  const button = $('#run'); button.disabled = true; button.textContent = 'Running...'; $('#run-message').textContent = 'Streaming telemetry from Python engine...';
  try {
    const response = await fetch('/api/run', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ program: state.selected.file || 'Module1.py', scenario: state.scenario, gnss: state.gnss, matching: state.matching }) });
    const result = await response.json();
    if (!result.ok) throw new Error('Simulation did not complete');
    if (result.data?.geojson) {
      state.data = result.data;
      updateModule3(result.data);
      $('#run-message').textContent = 'Module3 corridor loaded from the real OSM map-matching engine.';
    } else if (result.data) {
      state.data = result.data; updateStatus(result.data); drawSensorCharts(result.data); drawMap(result.data); updateConsole(result.data); $('#run-message').textContent = 'Live telemetry stream complete. Controls remain active.';
    } else if (result.artifact) {
      const image = new Image();
      image.onload = () => { const viewport = $('#map-viewport'); viewport.querySelector('.output-image')?.remove(); image.className = 'output-image'; viewport.appendChild(image); };
      image.src = `${result.artifact}?t=${Date.now()}`;
      $('#run-message').textContent = `${state.selected.name} dashboard rendered from the Python engine.`;
      $('#console').textContent = result.output || `${state.selected.name} processing complete.`;
    } else if (result.output) {
      $('#run-message').textContent = `${state.selected.name} completed without a dashboard artifact.`;
      $('#console').textContent = result.output;
    }
  } catch (error) { $('#run-message').textContent = `Runtime error: ${error.message}`; } finally { button.disabled = false; button.innerHTML = 'Run simulation <span>↗</span>'; }
}

function toggle(button, key) { state[key] = !state[key]; button.classList.toggle('on', state[key]); button.setAttribute('aria-pressed', state[key]); if (state.data) drawMap(state.data); if (key === 'gnss' && state.data) updateStatus(state.data); }

async function init() {
  setupCharts();
  setupCardEffects();
  try { state.programs = (await (await fetch('/api/programs')).json()).programs; renderEngines(); } catch (error) { $('#run-message').textContent = 'Python bridge unavailable.'; }
  document.querySelectorAll('.scenario').forEach((button) => button.addEventListener('click', () => { document.querySelectorAll('.scenario').forEach((item) => item.classList.remove('active')); button.classList.add('active'); state.scenario = button.dataset.scenario; $('#scenario-label').textContent = state.scenario; }));
  $('#run').addEventListener('click', runSimulation); $('#gnss-toggle').addEventListener('click', () => toggle($('#gnss-toggle'), 'gnss')); $('#matching-toggle').addEventListener('click', () => toggle($('#matching-toggle'), 'matching')); $('#clear-console').addEventListener('click', () => { $('#console').textContent = 'Terminal cleared. Waiting for the next live stream.'; });
}
init();

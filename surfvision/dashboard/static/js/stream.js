/**
 * SurfVision AI - Live Stream Client
 * Uses polling of /api/frame.jpg + /api/state for reliable streaming.
 * Falls back gracefully if WebSocket is unavailable.
 */

const canvas = document.getElementById('stream-canvas');
const ctx = canvas.getContext('2d');

const surferHistory = [];
const waveHistory = [];
const MAX_SPARKLINE_POINTS = 180;

let sparklineSurferChart = null;
let sparklineWaveChart = null;
let pollingInterval = null;
let wsConnected = false;

const overlays = { zones: true, trajectories: true, heatmap: false, boxes: true };

// --- Polling approach (reliable) ---
// Raw frame at high rate (smooth) + state polling at lower rate (boxes update lazily)

let _pollingActive = false;
let _latestBoxes = [];          // {x1,y1,x2,y2,track_id,conf}
let _latestFrameSize = null;    // [w,h] from inference; for scaling overlay if dimensions differ
let _lastBoxesUpdateMs = 0;     // timestamp of last boxes update
const STALE_BOXES_MS = 1500;    // hide boxes if no update in this many ms (frame avanzó, FPs evitados)
const _streamImg = document.getElementById('stream-img');

// --- Zonas (dibujo interactivo + overlay dibujado en el cliente) ---
let _zones = [];              // [{name, polygon:[[x,y]...] normalizado 0-1, color, enabled}]
let _latestZoneCounts = {};   // {zona: conteo} del último estado del pipeline
let _drawing = false;         // ¿modo dibujo activo?
let _drawPts = [];            // vértices normalizados [x,y] del polígono en curso
let _trails = {};             // rastro por track_id: {tid:{pts:[[x,y]],t}}
let _trailZones = new Set(JSON.parse(localStorage.getItem('trailZones') || '[]'));  // zonas marcadas para rastro

function startPolling() {
    if (_pollingActive) return;
    _pollingActive = true;
    // Smooth video over a single MJPEG connection (no per-frame round-trip,
    // which is what made individual-JPEG polling lag through the proxy).
    _streamImg.src = '/api/stream.mjpg';
    pollState();
    setInterval(pollState, 500);                 // 2 Hz: state + boxes overlay
    requestAnimationFrame(_drawLoop);            // overlay-only draw loop
    document.getElementById('connection-status').className = 'status-dot connected';
    document.getElementById('status-text').textContent = 'Conectado';
}

function _drawLoop() {
    // Canvas is a transparent overlay sitting on top of the MJPEG <img>;
    // it draws only the detection boxes. The video itself is the <img>.
    if (_latestFrameSize && _latestFrameSize[0] > 0 &&
        (canvas.width !== _latestFrameSize[0] || canvas.height !== _latestFrameSize[1])) {
        canvas.width = _latestFrameSize[0];
        canvas.height = _latestFrameSize[1];
    }
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    // Zonas: overlay dibujado en cliente (el MJPEG es vídeo crudo sin zonas quemadas).
    if (overlays.zones && _zones.length) _drawZones();
    // Rastro de personas en el agua.
    if (overlays.trajectories) _drawTrails();
    // Hide boxes if state is stale (frame moved on = positions invalid).
    const stale = (Date.now() - _lastBoxesUpdateMs) > STALE_BOXES_MS;
    if (overlays.boxes && _latestBoxes.length && !stale) _drawBoxes();
    // Polígono en curso mientras se dibuja una zona nueva.
    if (_drawing) _drawInProgress();
    requestAnimationFrame(_drawLoop);
}

function _drawBoxes() {
    let sx = 1, sy = 1;
    if (_latestFrameSize && _latestFrameSize[0] > 0 && _latestFrameSize[1] > 0) {
        sx = canvas.width / _latestFrameSize[0];
        sy = canvas.height / _latestFrameSize[1];
    }
    ctx.lineWidth = 2.5;
    ctx.font = '13px Archivo, sans-serif';
    for (const b of _latestBoxes) {
        const col = (b.kind === 'surfer') ? '#0a84ff' : '#e63232';  // surfista azul, persona rojo
        ctx.strokeStyle = col;
        const x = b.x1 * sx, y = b.y1 * sy;
        const w = (b.x2 - b.x1) * sx, h = (b.y2 - b.y1) * sy;
        ctx.strokeRect(x, y, w, h);
        const label = (b.kind === 'surfer' ? '🏄 ' : '') +
                      (b.track_id != null ? `#${b.track_id} ` : '') +
                      (b.conf != null ? b.conf.toFixed(2) : '');
        if (label) {
            const tw = ctx.measureText(label).width + 6;
            ctx.fillStyle = col;
            ctx.fillRect(x, Math.max(0, y - 16), tw, 16);
            ctx.fillStyle = '#fff';
            ctx.fillText(label, x + 3, Math.max(11, y - 4));
        }
    }
}

function _hexToRgba(hex, a) {
    const h = (hex || '#00ff66').replace('#', '');
    const r = parseInt(h.slice(0, 2), 16);
    const g = parseInt(h.slice(2, 4), 16);
    const b = parseInt(h.slice(4, 6), 16);
    return `rgba(${r},${g},${b},${a})`;
}

function _drawZones() {
    for (const z of _zones) {
        if (z.enabled === false || !Array.isArray(z.polygon) || z.polygon.length < 3) continue;
        const color = z.color || '#00ff66';
        ctx.beginPath();
        z.polygon.forEach((p, i) => {
            const x = p[0] * canvas.width, y = p[1] * canvas.height;
            if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
        });
        ctx.closePath();
        ctx.fillStyle = _hexToRgba(color, 0.15);
        ctx.fill();
        ctx.lineWidth = 2;
        ctx.strokeStyle = color;
        ctx.stroke();
        // Etiqueta con nombre + conteo en el centroide
        const cx = z.polygon.reduce((s, p) => s + p[0], 0) / z.polygon.length * canvas.width;
        const cy = z.polygon.reduce((s, p) => s + p[1], 0) / z.polygon.length * canvas.height;
        const count = _latestZoneCounts[z.name];
        const label = z.name + (count != null ? `: ${count}` : '');
        ctx.font = 'bold 16px monospace';
        const tw = ctx.measureText(label).width + 8;
        ctx.fillStyle = 'rgba(0,0,0,0.6)';
        ctx.fillRect(cx - tw / 2, cy - 11, tw, 20);
        ctx.fillStyle = color;
        ctx.fillText(label, cx - tw / 2 + 4, cy + 4);
    }
}

function _drawInProgress() {
    if (_drawPts.length === 0) return;
    const colorEl = document.getElementById('zone-color');
    const color = (colorEl && colorEl.value) || '#ff3b30';
    ctx.lineWidth = 2;
    ctx.strokeStyle = color;
    ctx.fillStyle = color;
    ctx.beginPath();
    _drawPts.forEach((p, i) => {
        const x = p[0] * canvas.width, y = p[1] * canvas.height;
        if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
    });
    ctx.stroke();
    _drawPts.forEach(p => {
        const x = p[0] * canvas.width, y = p[1] * canvas.height;
        ctx.beginPath();
        ctx.arc(x, y, 4, 0, Math.PI * 2);
        ctx.fill();
    });
}

// --- Rastro (trail) de personas dentro de la zona de agua ---

function _pointInPoly(x, y, poly) {
    let inside = false;
    for (let i = 0, j = poly.length - 1; i < poly.length; j = i++) {
        const xi = poly[i][0], yi = poly[i][1], xj = poly[j][0], yj = poly[j][1];
        if (((yi > y) !== (yj > y)) && (x < (xj - xi) * (y - yi) / (yj - yi) + xi)) inside = !inside;
    }
    return inside;
}

function _trailEnabledZones() {
    // Solo las zonas que la usuaria ha marcado con el botón "rastro".
    return _zones.filter(z => z.enabled !== false && Array.isArray(z.polygon) &&
        z.polygon.length >= 3 && _trailZones.has(z.name));
}

function _updateTrails() {
    if (!_latestFrameSize || !_latestFrameSize[0]) return;
    const fw = _latestFrameSize[0], fh = _latestFrameSize[1];
    const waters = _trailEnabledZones();
    const now = Date.now();
    if (waters.length) {
        for (const b of _latestBoxes) {
            if (b.track_id == null) continue;
            const nx = ((b.x1 + b.x2) / 2) / fw, ny = ((b.y1 + b.y2) / 2) / fh;
            if (!waters.some(z => _pointInPoly(nx, ny, z.polygon))) continue;
            let t = _trails[b.track_id];
            if (!t) { t = _trails[b.track_id] = { pts: [], t: now }; }
            t.pts.push([nx, ny]); t.t = now;
            if (t.pts.length > 60) t.pts.shift();
        }
    }
    for (const tid of Object.keys(_trails)) {        // se desvanece 5s tras dejar de verse
        if (now - _trails[tid].t > 5000) delete _trails[tid];
    }
}

function _drawTrails() {
    for (const tid of Object.keys(_trails)) {
        const pts = _trails[tid].pts;
        if (pts.length < 2) continue;
        const hue = (Number(tid) * 47) % 360;        // color propio por persona (track_id)
        ctx.lineWidth = 3; ctx.lineCap = 'round'; ctx.lineJoin = 'round';
        for (let i = 1; i < pts.length; i++) {
            const a = i / pts.length;                // más opaco hacia la posición actual
            ctx.strokeStyle = `hsla(${hue}, 85%, 60%, ${0.12 + 0.6 * a})`;
            ctx.beginPath();
            ctx.moveTo(pts[i - 1][0] * canvas.width, pts[i - 1][1] * canvas.height);
            ctx.lineTo(pts[i][0] * canvas.width, pts[i][1] * canvas.height);
            ctx.stroke();
        }
        const last = pts[pts.length - 1];
        ctx.fillStyle = `hsla(${hue}, 85%, 60%, 0.95)`;
        ctx.beginPath(); ctx.arc(last[0] * canvas.width, last[1] * canvas.height, 4, 0, Math.PI * 2); ctx.fill();
    }
}

async function pollState() {
    try {
        const res = await fetch('/api/state');
        const state = await res.json();
        if (state.status === 'waiting') return;
        if (Array.isArray(state.surfer_boxes)) _latestBoxes = state.surfer_boxes;
        if (Array.isArray(state.frame_size)) _latestFrameSize = state.frame_size;
        _lastBoxesUpdateMs = Date.now();
        updateState(state);
    } catch (e) {
        // ignore
    }
}

// --- WebSocket approach (optional, faster) ---

function connectWebSocket() {
    const protocol = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
    const ws = new WebSocket(`${protocol}//${window.location.host}/ws/stream`);
    window.surfvision = { ws: ws, state: {}, connected: false };

    ws.binaryType = 'arraybuffer';

    ws.onopen = () => {
        wsConnected = true;
        document.getElementById('connection-status').className = 'status-dot connected';
        document.getElementById('status-text').textContent = 'Conectado (WebSocket)';
    };

    ws.onmessage = (event) => {
        if (event.data instanceof ArrayBuffer) {
            renderFrame(event.data);
        } else {
            const state = JSON.parse(event.data);
            if (state.type === 'state') {
                // Actualiza boxes y frame_size sin esperar al polling (zero lag)
                if (Array.isArray(state.surfer_boxes)) _latestBoxes = state.surfer_boxes;
                if (Array.isArray(state.frame_size)) _latestFrameSize = state.frame_size;
                _lastBoxesUpdateMs = Date.now();
                updateState(state);
            }
        }
    };

    ws.onclose = () => {
        wsConnected = false;
        document.getElementById('status-text').textContent = 'Sin WS, usando sondeo';
    };

    ws.onerror = () => { /* polling handles it */ };
}

function renderFrame(arrayBuffer) {
    const blob = new Blob([arrayBuffer], { type: 'image/jpeg' });
    const url = URL.createObjectURL(blob);
    const img = new Image();
    img.onload = () => {
        if (canvas.width !== img.width || canvas.height !== img.height) {
            canvas.width = img.width;
            canvas.height = img.height;
        }
        ctx.drawImage(img, 0, 0);
        URL.revokeObjectURL(url);
    };
    img.src = url;
}

// --- State update (shared by both approaches) ---

function updateState(state) {
    // Spot info
    const spotNameEl = document.getElementById('spot-name');
    const spotLocEl = document.getElementById('spot-location');
    const spotCondEl = document.getElementById('spot-conditions');
    if (state.spot_name) {
        spotNameEl.textContent = state.spot_name;
        spotLocEl.textContent = state.spot_location || '';
        spotCondEl.textContent = state.wave_size_text || '';
    } else {
        spotNameEl.textContent = 'Detectando...';
    }

    // Surfer count & waves
    document.getElementById('surfer-count').textContent = state.surfer_count;
    document.getElementById('wave-height').textContent = (state.max_wave_height || 0).toFixed(1) + 'm';

    const hasWavesEl = document.getElementById('has-waves');
    hasWavesEl.textContent = state.has_waves ? 'Sí' : 'No';
    hasWavesEl.style.color = state.has_waves ? '#2dd4bf' : '#fb7185';

    // Wave rides
    document.getElementById('active-rides').textContent = state.active_rides || 0;
    document.getElementById('total-rides').textContent = state.total_rides || 0;

    // Zone counts
    _latestZoneCounts = state.zone_counts || {};
    _updateTrails();   // acumula rastro de personas dentro de la zona de agua
    const zoneCounts = document.getElementById('zone-counts');
    let zoneHtml = '<h3>Conteo por zona</h3>';
    if (state.zone_counts) {
        for (const [zone, count] of Object.entries(state.zone_counts)) {
            zoneHtml += `<div class="zone-count-item"><span>${zone}</span><strong>${count}</strong></div>`;
        }
    }
    zoneCounts.innerHTML = zoneHtml;

    // Scene description
    if (state.scene_description) {
        document.getElementById('scene-text').textContent = state.scene_description;
    }

    // Events
    if (state.events_fired && state.events_fired.length > 0) {
        const eventsList = document.getElementById('events-list');
        const time = new Date((state.timestamp || Date.now()/1000) * 1000).toLocaleTimeString();
        state.events_fired.forEach(name => {
            const li = document.createElement('li');
            li.textContent = `${time} - ${name}`;
            li.className = 'event-item new';
            eventsList.prepend(li);
            while (eventsList.children.length > 20) {
                eventsList.removeChild(eventsList.lastChild);
            }
        });
    }

    // Sparklines
    surferHistory.push(state.surfer_count);
    waveHistory.push(state.max_wave_height || 0);
    if (surferHistory.length > MAX_SPARKLINE_POINTS) surferHistory.shift();
    if (waveHistory.length > MAX_SPARKLINE_POINTS) waveHistory.shift();
    updateSparklines();
}

function updateSparklines() {
    const labels = surferHistory.map((_, i) => i);

    if (!sparklineSurferChart) {
        const ctx1 = document.getElementById('sparkline-surfers').getContext('2d');
        sparklineSurferChart = new Chart(ctx1, {
            type: 'line',
            data: { labels, datasets: [{ label: 'Personas', data: surferHistory, borderColor: '#1a1a1a', borderWidth: 1.5, fill: true, backgroundColor: 'rgba(26,26,26,0.06)', pointRadius: 0, tension: 0.3 }] },
            options: { responsive: false, plugins: { legend: { display: false } }, scales: { x: { display: false }, y: { display: false, beginAtZero: true } }, animation: false }
        });
    } else {
        sparklineSurferChart.data.labels = labels;
        sparklineSurferChart.data.datasets[0].data = surferHistory;
        sparklineSurferChart.update();
    }

    if (!sparklineWaveChart) {
        const ctx2 = document.getElementById('sparkline-waves').getContext('2d');
        sparklineWaveChart = new Chart(ctx2, {
            type: 'line',
            data: { labels, datasets: [{ label: 'Altura de ola', data: waveHistory, borderColor: '#2b4c7e', borderWidth: 1.5, fill: true, backgroundColor: 'rgba(43,76,126,0.1)', pointRadius: 0, tension: 0.3 }] },
            options: { responsive: false, plugins: { legend: { display: false } }, scales: { x: { display: false }, y: { display: false, beginAtZero: true } }, animation: false }
        });
    } else {
        sparklineWaveChart.data.labels = labels;
        sparklineWaveChart.data.datasets[0].data = waveHistory;
        sparklineWaveChart.update();
    }
}

function toggleOverlay(name) {
    overlays[name] = !overlays[name];
    document.getElementById(`btn-${name}`).classList.toggle('active', overlays[name]);
    if (name === 'heatmap') {
        // El mapa de calor se quema en el servidor sobre el MJPEG → reconecta con/ sin él.
        const hm = overlays.heatmap ? 'hm=1&' : '';
        _streamImg.src = `/api/stream.mjpg?${hm}t=` + Date.now();
        return;
    }
    // zonas/rastros/cajas son overlays de canvas en cliente.
    fetch(`/api/pipeline/toggle?overlay=${name}`, { method: 'POST' }).catch(() => {});
}

// --- Stream selector ---

async function loadStreams() {
    try {
        const res = await fetch('/api/streams');
        const data = await res.json();
        const sel = document.getElementById('stream-select');
        const cur = document.getElementById('stream-current-url');
        if (!sel) return;
        sel.innerHTML = '';
        let foundCurrent = false;
        let currentName = '';
        for (const p of (data.presets || [])) {
            const opt = document.createElement('option');
            opt.value = p.url;
            opt.textContent = p.name;
            if (p.url === data.current) { opt.selected = true; foundCurrent = true; currentName = p.name; }
            sel.appendChild(opt);
        }
        if (!foundCurrent && data.current) {
            const opt = document.createElement('option');
            opt.value = data.current;
            opt.textContent = '(custom) ' + data.current.slice(0, 60);
            opt.selected = true;
            sel.appendChild(opt);
            currentName = 'custom';
        }
        if (cur) cur.textContent = data.current ? `▶ ${currentName} — ${data.current}` : '';
    } catch (e) { console.warn('loadStreams failed', e); }
}

async function switchStream(url) {
    if (!url || !url.trim()) return;
    try {
        const btn = document.getElementById('stream-switch-btn');
        if (btn) { btn.textContent = 'Cambiando...'; btn.disabled = true; }
        const res = await fetch('/api/streams/switch', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ url: url.trim() }),
        });
        const data = await res.json();
        if (data.ok) {
            console.log('Stream switched to:', data.now_streaming);
            // Resetea boxes y reconecta el MJPEG para no mostrar el frame viejo.
            _latestBoxes = [];
            _streamImg.src = '/api/stream.mjpg?t=' + Date.now();
            ctx.clearRect(0, 0, canvas.width, canvas.height);
        } else {
            alert('Error al cambiar stream');
        }
    } catch (e) {
        alert('Error: ' + e.message);
    } finally {
        const btn = document.getElementById('stream-switch-btn');
        if (btn) { btn.textContent = 'Cambiar'; btn.disabled = false; }
        loadStreams();
    }
}

function _initStreamSelector() {
    loadStreams();
    const sel = document.getElementById('stream-select');
    const input = document.getElementById('stream-custom-url');
    const btn = document.getElementById('stream-switch-btn');
    if (btn) {
        btn.addEventListener('click', () => {
            const custom = input && input.value.trim();
            const url = custom || (sel && sel.value);
            switchStream(url);
            if (input) input.value = '';
        });
    }
    if (input) {
        input.addEventListener('keydown', e => {
            if (e.key === 'Enter' && btn) btn.click();
        });
    }
    if (sel) {
        sel.addEventListener('change', () => {
            // Mostrar URL del seleccionado en el footer sin cambiar aún
            const cur = document.getElementById('stream-current-url');
            const opt = sel.options[sel.selectedIndex];
            if (cur && opt) cur.textContent = `(seleccionado) ${opt.textContent} — ${opt.value}`;
        });
    }
}

// --- Model selector ---

async function loadModels() {
    try {
        const res = await fetch('/api/models');
        const data = await res.json();
        const sel = document.getElementById('model-select');
        const info = document.getElementById('model-current-info');
        if (!sel) return;
        sel.innerHTML = '';
        let currentName = '';
        for (const m of (data.presets || [])) {
            const opt = document.createElement('option');
            opt.value = m.name;
            const tag = m.exists ? '' : '⚠ no descargado · ';
            const sahiTag = m.sahi_enabled ? 'SAHI' : 'plain';
            opt.textContent = `${tag}${m.name}  [conf=${m.confidence}, imgsz=${m.imgsz}, ${sahiTag}]`;
            opt.disabled = !m.exists;
            if (m.path === data.current) { opt.selected = true; currentName = m.name; }
            sel.appendChild(opt);
        }
        if (info) info.textContent = currentName ? `▶ ${currentName}` : 'modelo desconocido';
    } catch (e) { console.warn('loadModels failed', e); }
}

async function switchModel(name) {
    if (!name) return;
    const btn = document.getElementById('model-switch-btn');
    if (btn) { btn.textContent = 'Cambiando...'; btn.disabled = true; }
    try {
        const res = await fetch('/api/models/switch', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ name }),
        });
        const data = await res.json();
        if (data.ok) {
            console.log('Model switched to:', data.now);
            // Reset overlay para no pintar boxes del modelo anterior
            _latestBoxes = [];
        } else {
            alert('Error al cambiar de modelo');
        }
    } catch (e) {
        alert('Error: ' + e.message);
    } finally {
        if (btn) { btn.textContent = 'Cambiar modelo'; btn.disabled = false; }
        loadModels();
    }
}

function _initModelSelector() {
    loadModels();
    const sel = document.getElementById('model-select');
    const btn = document.getElementById('model-switch-btn');
    if (btn) {
        btn.addEventListener('click', () => {
            const name = sel && sel.value;
            switchModel(name);
        });
    }
}

// --- Scenario selector (conmuta stream + modelo + zonas + reglas) ---

// Modo playa/surf: oculta las stats de surf (olas, spot, rides) cuando NO es surf.
function setMode(name) {
    const surf = (name === 'surf');
    document.body.classList.toggle('mode-surf', surf);
    document.body.classList.toggle('mode-playa', !surf);
}

async function loadScenarios() {
    try {
        const res = await fetch('/api/scenarios');
        const data = await res.json();
        const sel = document.getElementById('scenario-select');
        if (!sel) return;
        sel.innerHTML = '';
        for (const s of (data.scenarios || [])) {
            const opt = document.createElement('option');
            opt.value = s.name;
            opt.textContent = s.label;
            sel.appendChild(opt);
        }
        if (data.current) { sel.value = data.current; setMode(data.current); }
    } catch (e) { console.warn('loadScenarios failed', e); }
}

async function switchScenario(name) {
    if (!name) return;
    const btn = document.getElementById('scenario-switch-btn');
    if (btn) { btn.textContent = 'Aplicando...'; btn.disabled = true; }
    try {
        const res = await fetch('/api/scenario/switch', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ name }),
        });
        const data = await res.json();
        if (data.ok) {
            _latestBoxes = [];
            _streamImg.src = '/api/stream.mjpg?t=' + Date.now();
            setMode(name);                              // muestra/oculta stats de surf
            loadStreams(); loadModels(); loadZones();   // refleja el nuevo escenario
        } else {
            alert('Error al cambiar de escenario');
        }
    } catch (e) {
        alert('Error: ' + e.message);
    } finally {
        if (btn) { btn.textContent = 'Aplicar escenario'; btn.disabled = false; }
    }
}

function _initScenarioSelector() {
    loadScenarios();
    const btn = document.getElementById('scenario-switch-btn');
    const sel = document.getElementById('scenario-select');
    if (btn) btn.addEventListener('click', () => switchScenario(sel && sel.value));
}

// --- Zonas: carga, dibujo interactivo y borrado ---

async function loadZones() {
    try {
        const res = await fetch('/api/zones');
        const data = await res.json();
        _zones = data.zones || [];
        renderZoneList();
    } catch (e) { console.warn('loadZones failed', e); }
}

function renderZoneList() {
    const list = document.getElementById('zone-list');
    if (!list) return;
    list.innerHTML = '';
    for (const z of _zones) {
        const row = document.createElement('div');
        row.className = 'zone-list-item';
        const on = _trailZones.has(z.name);
        row.innerHTML =
            `<span class="zone-swatch" style="background:${z.color || '#00ff66'}"></span>` +
            `<span class="zone-name">${z.name}</span>` +
            `<button class="zone-trail${on ? ' active' : ''}" data-zone="${z.name}" title="Dejar rastro de las personas dentro de esta zona">🔵 rastro</button>` +
            `<button class="zone-del" data-zone="${z.name}" title="Borrar zona">×</button>`;
        list.appendChild(row);
    }
    list.querySelectorAll('.zone-trail').forEach(btn => {
        btn.addEventListener('click', () => toggleTrailZone(btn.dataset.zone));
    });
    list.querySelectorAll('.zone-del').forEach(btn => {
        btn.addEventListener('click', () => deleteZone(btn.dataset.zone));
    });
}

function toggleTrailZone(name) {
    if (_trailZones.has(name)) _trailZones.delete(name);
    else _trailZones.add(name);
    localStorage.setItem('trailZones', JSON.stringify([..._trailZones]));
    _trails = {};                 // reinicia rastros al cambiar de zona
    renderZoneList();
}

function _canvasNormFromEvent(e) {
    // Las coords normalizadas (0-1) son justo lo que espera /api/zones,
    // independientemente del tamaño interno del canvas o el escalado CSS.
    const rect = canvas.getBoundingClientRect();
    const nx = Math.min(1, Math.max(0, (e.clientX - rect.left) / rect.width));
    const ny = Math.min(1, Math.max(0, (e.clientY - rect.top) / rect.height));
    return [nx, ny];
}

function _setZoneButtons(drawing) {
    const draw = document.getElementById('zone-draw-btn');
    const save = document.getElementById('zone-save-btn');
    const cancel = document.getElementById('zone-cancel-btn');
    if (draw) draw.disabled = drawing;
    if (save) save.disabled = !drawing;
    if (cancel) cancel.disabled = !drawing;
}

function startDrawing() {
    _drawing = true;
    _drawPts = [];
    canvas.style.pointerEvents = 'auto';   // captura clics solo en modo dibujo
    canvas.style.cursor = 'crosshair';
    _setZoneButtons(true);
    const hint = document.getElementById('zone-draw-hint');
    if (hint) hint.textContent = 'Clic = añadir vértice · doble-clic o Guardar = cerrar · Esc = cancelar';
}

function cancelDrawing() {
    _drawing = false;
    _drawPts = [];
    canvas.style.pointerEvents = 'none';
    canvas.style.cursor = '';
    _setZoneButtons(false);
    const hint = document.getElementById('zone-draw-hint');
    if (hint) hint.textContent = 'Dibuja zonas sobre el vídeo para contar por región.';
}

async function _createDangerRule(zoneName) {
    // Regla: si entra >0 personas en la zona → Telegram (+ evidencia y log).
    const rule = {
        name: 'alerta_' + zoneName,
        condition_type: 'surfer_count_gt',
        threshold: 0,
        zone: zoneName,
        cooldown_seconds: 60,
        actions: ['telegram', 'screenshot', 'csv', 'db_log', 'sheets'],
        enabled: true,
    };
    try {
        await fetch('/api/rules', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(rule),
        });
        console.log('Regla de alerta Telegram creada para zona', zoneName);
    } catch (e) { console.warn('no se pudo crear la regla de alerta', e); }
}

async function finishZone() {
    if (_drawPts.length < 3) { alert('Una zona necesita al menos 3 puntos.'); return; }
    const dangerEl = document.getElementById('zone-danger');
    const danger = !!(dangerEl && dangerEl.checked);
    const defaultName = danger ? ('peligrosa_' + (_zones.length + 1)) : ('zona_' + (_zones.length + 1));
    const name = (prompt('Nombre de la zona:', defaultName) || '').trim() || defaultName;
    const colorEl = document.getElementById('zone-color');
    const color = danger ? '#ff3b30' : ((colorEl && colorEl.value) || '#ff3b30');  // peligrosa = rojo
    const polygon = _drawPts.map(p => [Number(p[0].toFixed(4)), Number(p[1].toFixed(4))]);
    try {
        const res = await fetch('/api/zones', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ name, polygon, color, enabled: true }),
        });
        const data = await res.json();
        if (data.status !== 'created') {
            alert('Error al crear la zona');
        } else {
            console.log('Zona creada:', name);
            if (danger) await _createDangerRule(name);   // alerta Telegram al entrar alguien
        }
    } catch (e) {
        alert('Error: ' + e.message);
    } finally {
        if (dangerEl) dangerEl.checked = false;  // reset para la siguiente zona
        cancelDrawing();
        loadZones();
    }
}

async function deleteZone(name) {
    if (!name || !confirm(`¿Borrar la zona "${name}"?`)) return;
    try {
        await fetch('/api/zones/' + encodeURIComponent(name), { method: 'DELETE' });
    } catch (e) { /* ignore */ }
    loadZones();
}

async function segmentWater() {
    const btn = document.getElementById('zone-sam-btn');
    if (btn) { btn.textContent = 'Segmentando…'; btn.disabled = true; }
    try {
        const res = await fetch('/api/segment', { method: 'POST' });
        if (!res.ok) { alert('SAM no disponible o sin frame todavía.'); return; }
        const data = await res.json();
        if (data.ok) { console.log('Zona de agua creada por SAM'); loadZones(); }
        else alert('SAM no encontró una región de agua clara. Prueba de nuevo o dibújala a mano.');
    } catch (e) {
        alert('Error: ' + e.message);
    } finally {
        if (btn) { btn.textContent = '🌊 Segmentar agua (SAM)'; btn.disabled = false; }
    }
}

function _initZoneDrawing() {
    loadZones();
    const draw = document.getElementById('zone-draw-btn');
    const save = document.getElementById('zone-save-btn');
    const cancel = document.getElementById('zone-cancel-btn');
    const sam = document.getElementById('zone-sam-btn');
    if (draw) draw.addEventListener('click', startDrawing);
    if (save) save.addEventListener('click', finishZone);
    if (cancel) cancel.addEventListener('click', cancelDrawing);
    if (sam) sam.addEventListener('click', segmentWater);
    canvas.addEventListener('click', (e) => {
        if (_drawing) _drawPts.push(_canvasNormFromEvent(e));
    });
    canvas.addEventListener('dblclick', (e) => {
        if (_drawing) { e.preventDefault(); finishZone(); }
    });
    document.addEventListener('keydown', (e) => {
        if (_drawing && e.key === 'Escape') cancelDrawing();
    });
}

// El script va al final del body → puede que DOMContentLoaded ya haya disparado
function _initSelectors() {
    _initScenarioSelector();
    _initStreamSelector();
    _initModelSelector();
    _initZoneDrawing();
}
if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', _initSelectors);
} else {
    _initSelectors();
}

// Start both - polling is the reliable backbone, WS is bonus
startPolling();
connectWebSocket();

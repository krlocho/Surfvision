/**
 * SurfVision AI - Statistics Charts
 */

let currentPeriod = '1h';
let surferChart = null;
let waveChart = null;
let hourlyChart = null;

async function loadSummary() {
    const res = await fetch('/api/stats/summary');
    const data = await res.json();

    document.getElementById('summary-avg-surfers').textContent = data.avg_surfers;
    document.getElementById('summary-max-surfers').textContent = data.max_surfers;
    document.getElementById('summary-avg-wave').textContent = data.avg_wave_height + 'm';
    document.getElementById('summary-max-wave').textContent = data.max_wave_height + 'm';
    document.getElementById('summary-events').textContent = data.events_count;
}

async function loadSurferChart() {
    const res = await fetch(`/api/stats/surfer-count?period=${currentPeriod}`);
    const json = await res.json();

    const labels = json.data.map(d => new Date(d.timestamp * 1000).toLocaleTimeString());
    const values = json.data.map(d => d.surfer_count);

    const ctx = document.getElementById('chart-surfers').getContext('2d');

    if (surferChart) surferChart.destroy();
    surferChart = new Chart(ctx, {
        type: 'line',
        data: {
            labels: labels,
            datasets: [{
                label: 'Personas',
                data: values,
                borderColor: '#1a1a1a',
                backgroundColor: 'rgba(26,26,26,0.06)',
                borderWidth: 2,
                fill: true,
                pointRadius: 0,
                tension: 0.3,
            }]
        },
        options: {
            responsive: true,
            plugins: { legend: { labels: { color: '#1a1a1a', font: { family: 'Archivo' } } } },
            scales: {
                x: {
                    ticks: { color: '#6b6862', maxTicksLimit: 12 },
                    grid: { color: 'rgba(26,26,26,0.08)' },
                },
                y: {
                    beginAtZero: true,
                    ticks: { color: '#6b6862' },
                    grid: { color: 'rgba(26,26,26,0.08)' },
                },
            },
        }
    });
}

async function loadWaveChart() {
    const res = await fetch(`/api/stats/wave-height?period=${currentPeriod}`);
    const json = await res.json();

    const labels = json.data.map(d => new Date(d.timestamp * 1000).toLocaleTimeString());
    const avgValues = json.data.map(d => d.avg_wave_height || 0);
    const maxValues = json.data.map(d => d.max_wave_height || 0);

    const ctx = document.getElementById('chart-waves').getContext('2d');

    if (waveChart) waveChart.destroy();
    waveChart = new Chart(ctx, {
        type: 'line',
        data: {
            labels: labels,
            datasets: [
                {
                    label: 'Altura máx (m)',
                    data: maxValues,
                    borderColor: '#e63232',
                    backgroundColor: 'rgba(230,50,50,0.08)',
                    borderWidth: 2,
                    fill: true,
                    pointRadius: 0,
                    tension: 0.3,
                },
                {
                    label: 'Altura media (m)',
                    data: avgValues,
                    borderColor: '#2b4c7e',
                    backgroundColor: 'rgba(43,76,126,0.1)',
                    borderWidth: 2,
                    fill: true,
                    pointRadius: 0,
                    tension: 0.3,
                },
            ]
        },
        options: {
            responsive: true,
            plugins: { legend: { labels: { color: '#1a1a1a', font: { family: 'Archivo' } } } },
            scales: {
                x: {
                    ticks: { color: '#6b6862', maxTicksLimit: 12 },
                    grid: { color: 'rgba(26,26,26,0.08)' },
                },
                y: {
                    beginAtZero: true,
                    ticks: { color: '#6b6862' },
                    grid: { color: 'rgba(26,26,26,0.08)' },
                },
            },
        }
    });
}

async function loadHourlyChart() {
    const res = await fetch(`/api/stats/hourly?period=${currentPeriod}`);
    const json = await res.json();

    const labels = json.data.map(d => new Date(d.hour_ts * 1000).toLocaleTimeString([], {hour: '2-digit', minute: '2-digit'}));
    const avgValues = json.data.map(d => d.avg_count);
    const maxValues = json.data.map(d => d.max_count);

    const ctx = document.getElementById('chart-hourly').getContext('2d');

    if (hourlyChart) hourlyChart.destroy();
    hourlyChart = new Chart(ctx, {
        type: 'bar',
        data: {
            labels: labels,
            datasets: [
                {
                    label: 'Media personas',
                    data: avgValues,
                    backgroundColor: 'rgba(26,26,26,0.55)',
                    borderColor: '#1a1a1a',
                    borderWidth: 1,
                },
                {
                    label: 'Máx personas',
                    data: maxValues,
                    backgroundColor: 'rgba(230,50,50,0.45)',
                    borderColor: '#e63232',
                    borderWidth: 1,
                },
            ]
        },
        options: {
            responsive: true,
            plugins: { legend: { labels: { color: '#1a1a1a', font: { family: 'Archivo' } } } },
            scales: {
                x: {
                    ticks: { color: '#6b6862' },
                    grid: { color: 'rgba(26,26,26,0.08)' },
                },
                y: {
                    beginAtZero: true,
                    ticks: { color: '#6b6862' },
                    grid: { color: 'rgba(26,26,26,0.08)' },
                },
            },
        }
    });
}

function setPeriod(period) {
    currentPeriod = period;
    document.querySelectorAll('.period-btn').forEach(b => b.classList.remove('active'));
    document.getElementById(`btn-${period}`).classList.add('active');
    loadAllCharts();
}

function loadAllCharts() {
    loadSummary();
    loadSurferChart();
    loadWaveChart();
    loadHourlyChart();
}

// Initial load
loadAllCharts();

// Auto-refresh every 30 seconds
setInterval(loadAllCharts, 30000);

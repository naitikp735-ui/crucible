// Crucible app shell: hash router, polling, run card, navigation.
import { api } from './api.js';
import { icon, toast, esc, fmtLoss, fmtNum, fmtInt, fmtClock, fmtDateTime, timeAgo, fmtDuration, copyText, renderErrorPanel } from './ui.js';
import { sparklineSvg } from './charts.js';
import * as homeView from './views/home.js';
import * as modelsView from './views/models.js';
import * as playgroundView from './views/playground.js';
import * as datasetsView from './views/datasets.js';
import * as trainView from './views/train.js';
import * as evaluateView from './views/evaluate.js';
import * as exportView from './views/export.js';
import * as runsView from './views/runs.js';
import * as testerView from './views/tester.js';

const NAV = [
  { section: 'Workbench', items: [
    { id: 'home', label: 'Lab home', href: '#/', icon: 'home' },
    { id: 'models', label: 'Models', href: '#/models', icon: 'models' },
    { id: 'playground', label: 'Playground', href: '#/playground', icon: 'chat' },
    { id: 'datasets', label: 'Datasets', href: '#/datasets', icon: 'data' },
  ]},
  { section: 'Run cycle', items: [
    { id: 'train', label: 'Train', href: '#/train', icon: 'train' },
    { id: 'evaluate', label: 'Evaluate', href: '#/evaluate', icon: 'evaluate' },
    { id: 'export', label: 'Export & serve', href: '#/export', icon: 'export' },
    { id: 'tester', label: 'API tester', href: '#/tester', icon: 'key' },
  ]},
  { section: 'Archive', items: [
    { id: 'runs', label: 'Runs', href: '#/runs', icon: 'runs' },
  ]},
];

const viewEl = document.getElementById('view');
const runCardEl = document.getElementById('run-card');
const navEl = document.getElementById('nav');
const crumbEl = document.getElementById('crumb-current');

let state = emptyState();
let current = null;
let currentRoute = null;
let pollTimer = null;
let refreshing = false;
let lastStateSig = '';
let lastRunCardSig = '';
let prevJobStatus = null;
let prevServeOn = false;
let rcLogsOpen = false;
let hadConnectionError = false;

function emptyState() {
  return {
    system: { chip: '—', total_mem_gb: 0, available_mem_gb: 0, used_mem_gb: 0 },
    job: null, serve: null, models: [], fused: [], datasets: [], runs: [], default_model: null, active_model: null, catalog: [],
  };
}

export const ctx = {
  getState: () => state,
  refresh: (force = true) => refresh(force),
  navigate: (hash) => { if (location.hash === hash) { renderRoute(); } else location.hash = hash; },
};

// ---------- nav / chrome ----------

function buildNav() {
  navEl.innerHTML = NAV.map(group => `
    <div class="nav-group">
      <div class="nav-section mono-label">${group.section}</div>
      ${group.items.map(it => `
        <a class="nav-item" href="${it.href}" data-nav="${it.id}">
          <span class="nav-ic">${icon(it.icon, 17)}</span>
          <span class="nav-label">${it.label}</span>
          <span class="nav-badge" data-badge="${it.id}"></span>
        </a>`).join('')}
    </div>`).join('');
  navEl.addEventListener('click', () => closeDrawers());
}

function closeDrawers() {
  document.body.classList.remove('nav-open', 'drawer-open');
  document.getElementById('menu-btn')?.setAttribute('aria-expanded', 'false');
  document.getElementById('run-drawer-btn')?.setAttribute('aria-expanded', 'false');
  const scrim = document.getElementById('drawer-scrim');
  if (scrim) scrim.hidden = true;
}

function openScrim() {
  const scrim = document.getElementById('drawer-scrim');
  if (scrim) scrim.hidden = false;
}

function setActiveNav(id) {
  navEl.querySelectorAll('.nav-item').forEach(a => {
    const on = a.dataset.nav === id;
    a.classList.toggle('active', on);
    if (on) a.setAttribute('aria-current', 'page'); else a.removeAttribute('aria-current');
  });
}

function updateBadges(s) {
  const doneRuns = s.runs.filter(r => r.status === 'done').length;
  const running = s.job?.status === 'running';
  const badges = {
    train: running && s.job?.kind === 'train' ? '<span class="dot dot-lime"></span>' : '',
    runs: doneRuns ? `<span class="count">${doneRuns}</span>` : '',
    export: s.serve ? '<span class="dot dot-lime"></span>' : '',
  };
  navEl.querySelectorAll('[data-badge]').forEach(el => {
    el.innerHTML = badges[el.dataset.badge] || '';
  });
}

// ---------- run card ----------

function statusChip(status) {
  const map = {
    running: ['Running', 'status-running'], done: ['Done', 'status-done'],
    failed: ['Failed', 'status-failed'], stopped: ['Stopped', 'status-stopped'],
    queued: ['Queued', 'status-queued'], stopping: ['Stopping', 'status-stopped'],
  };
  const [label, cls] = map[status] || [String(status || 'Idle'), 'status-idle'];
  return `<span class="status-chip ${cls}"><i></i>${label}</span>`;
}

function runCardHtml(s) {
  const job = s.job;
  const serve = s.serve;
  const running = job && job.status === 'running';
  const lastRun = s.runs.find(r => r.status === 'done') || s.runs[0];
  let jobHtml = '';

  if (job && (running || (job.kind !== 'serve' && job.status !== 'done'))) {
    const p = job.progress || {};
    const meta = job.meta || {};
    const isTrain = job.kind === 'train';
    const logs = (job.log_tail || []).slice(-7);
    let statsHtml = '';
    if (isTrain) {
      const run = s.runs.find(r => r.id === job.ref);
      const it = p.iteration ?? (p.pct === 100 ? job.meta?.iters : '—');
      const iters = p.iters ?? run?.iters ?? '—';
      statsHtml = `<div class="rc-stats">
        <div><span class="mono-label">Iter</span><b>${it ?? '—'}<small>/${iters}</small></b></div>
        <div><span class="mono-label">Train loss</span><b>${p.loss !== undefined ? fmtLoss(p.loss) : '—'}</b></div>
        <div><span class="mono-label">Tokens/s</span><b>${p.tok_s !== undefined ? fmtNum(p.tok_s, 0) : '—'}</b></div>
        <div><span class="mono-label">Brain snaps</span><b>${meta.brain_steps ?? 0}</b></div>
      </div>`;
    }
    jobHtml = `<section class="rc-block rc-job">
      <div class="rc-job-top">
        <span class="tag ${running ? 'tag-lime' : job.status === 'failed' ? 'tag-red' : job.status === 'done' ? '' : 'tag-amber'}">${esc(job.kind || 'job')}</span>
        ${statusChip(job.status)}
      </div>
      <h3 class="rc-title">${esc(job.label || job.kind || 'Job')}</h3>
      ${job.kind === 'serve' && serve ? `
        <div class="rc-endpoint">
          <div class="mono-label">OpenAI-compatible endpoint</div>
          <code>${esc(serve.url)}</code>
          <div class="rc-keyrow"><span class="mono-label">Key</span><code>${esc(serve.api_key.slice(0, 12))}…</code>
            <button class="icon-btn xs" data-rc-action="copy-key" aria-label="Copy API key" title="Copy API key">${icon('copy', 13)}</button></div>
        </div>` : ''}
      ${p.detail || p.pct !== undefined ? `
        <div class="progress"><span style="width:${Math.max(0, Math.min(100, Number(p.pct) || 0))}%"></span></div>
        <div class="rc-detail">${esc(p.detail || '')}${p.eta_s !== undefined && running ? ` · ETA ${fmtDuration(p.eta_s)}` : ''}</div>` : ''}
      ${statsHtml}
      ${job.error ? `<div class="inline-error">${icon('warn', 14)}<span>${esc(job.error)}</span></div>` : ''}
      ${running ? `<div class="rc-actions">
        <button class="btn ${job.kind === 'serve' ? 'btn-danger' : 'btn-ghost'} btn-sm btn-block" data-rc-action="stop">${icon('stop', 12)} ${job.kind === 'serve' ? 'Stop API server' : job.kind === 'train' ? 'Stop training' : job.kind === 'fuse' ? 'Stop fusing' : 'Cancel job'}</button>
      </div>` : ''}
      ${logs.length ? `
        <div class="rc-logs">
          <button class="rc-logs-toggle" data-rc-action="toggle-logs" aria-expanded="${rcLogsOpen}">
            <span class="mono-label">Log tail</span><span class="mono-tag">${(job.log_tail || []).length} lines ${icon('chevron', 12)}</span>
          </button>
          <div class="rc-log-lines ${rcLogsOpen ? '' : 'collapsed'}">${logs.map(l => `<div>${esc(l)}</div>`).join('')}</div>
        </div>` : ''}
      ${!running && job.kind !== 'serve' ? `<button class="btn btn-ghost btn-sm btn-block" data-rc-action="open-run" data-run="${esc(job.ref)}">${icon('arrow', 13)} Open run replay</button>` : ''}
    </section>`;
  } else if (lastRun) {
    const tr = lastRun.verdict || {};
    const vClass = tr.code === 'worse' || tr.code === 'overfitting' ? 'tag-amber' : tr.code === 'improved' ? 'tag-lime' : '';
    jobHtml = `<section class="rc-block rc-last">
      <div class="rc-job-top"><span class="tag">Last run</span>${statusChip(lastRun.status)}</div>
      <h3 class="rc-title">${esc(lastRun.id)} <span class="rc-sub">· ${esc(lastRun.model_slug)}</span></h3>
      <div class="rc-spark">${sparklineSvg(lastRun.metrics?.train || [], { width: 232, height: 50 })}</div>
      <div class="rc-lossrow">
        <div><span class="mono-label">First loss</span><b>${fmtLoss(lastRun.initial_train_loss)}</b></div>
        <span class="rc-arrow">${icon('arrow', 15)}</span>
        <div><span class="mono-label">Final loss</span><b class="lime">${fmtLoss(lastRun.final_train_loss)}</b></div>
      </div>
      ${tr.label ? `<div class="rc-verdict"><span class="tag ${vClass}">${esc(tr.label)}</span></div>` : ''}
      <div class="rc-meta"><span>${lastRun.iters} iters</span><span>${fmtDuration(lastRun.duration_s)}</span><span>${timeAgo(lastRun.finished_at || lastRun.created_at)}</span></div>
      <button class="btn btn-secondary btn-sm btn-block" data-rc-action="open-run" data-run="${esc(lastRun.id)}">${icon('arrow', 13)} Open loss + brain replay</button>
    </section>`;
  } else {
    jobHtml = `<section class="rc-block rc-idle">
      <div class="rc-idle-mark">${icon('chip', 26)}</div>
      <h3>No runs yet</h3>
      <p>Pick a downloaded model, choose a dataset, and start your first local run.</p>
      <a class="btn btn-primary btn-sm" href="#/">${icon('arrow', 13)} Open lab home</a>
    </section>`;
  }

  const serveBlock = serve && job?.kind !== 'serve' ? `
    <section class="rc-block rc-serve-on">
      <div class="rc-job-top"><span class="tag tag-lime">API online</span><span class="dot dot-lime"></span></div>
      <code class="rc-endpoint-code">${esc(serve.url)}</code>
      <button class="btn btn-ghost btn-sm btn-block" data-rc-action="goto-export">${icon('export', 13)} Open API console</button>
    </section>` : '';

  const sys = s.system || {};
  const memPct = sys.total_mem_gb ? Math.min(100, (sys.used_mem_gb / sys.total_mem_gb) * 100) : 0;
  return `
    <div class="runbar-head">
      <span class="mono-label">Run card</span>
      ${running ? '<span class="live-tag"><i></i>Live</span>' : '<span class="mono-tag">Idle</span>'}
    </div>
    <div class="runbar-body">
      ${jobHtml}
      ${serveBlock}
      <section class="rc-block rc-engine">
        <div class="rc-engine-head"><span class="mono-label">Engine</span><span class="mono-tag">MLX · Apple silicon</span></div>
        <div class="engine-row"><span>${icon('chip', 14)} Chip</span><b>${esc(sys.chip || '—')}</b></div>
        <div class="engine-row"><span>Unified memory</span><b>${fmtNum(sys.used_mem_gb, 1)} / ${fmtNum(sys.total_mem_gb, 1)} GB</b></div>
        <div class="mem-bar"><span style="width:${memPct.toFixed(1)}%"></span></div>
        <div class="engine-foot"><span class="dot dot-lime"></span>Local only · 127.0.0.1 · $0 cloud</div>
      </section>
    </div>`;
}

function updateShell(s) {
  // Sidebar
  const sys = s.system || {};
  document.getElementById('sb-chip').textContent = sys.chip || '—';
  document.getElementById('sb-mem').textContent = `${fmtNum(sys.used_mem_gb, 1)} / ${fmtNum(sys.total_mem_gb, 1)} GB`;
  const memPct = sys.total_mem_gb ? Math.min(100, (sys.used_mem_gb / sys.total_mem_gb) * 100) : 0;
  const sbFill = document.getElementById('sb-mem-fill');
  if (sbFill) sbFill.style.width = `${memPct.toFixed(1)}%`;

  // Topbar
  const top = document.getElementById('topbar-status');
  const job = s.job;
  const running = job?.status === 'running';
  let topHtml;
  if (hadConnectionError) {
    topHtml = '<span class="dot dot-red"></span> Server unreachable';
  } else if (running && job.kind === 'train') {
    topHtml = '<span class="dot dot-lime"></span> Training · ' + esc(job.ref || 'run');
  } else if (running && job.kind === 'serve' && s.serve) {
    topHtml = '<span class="dot dot-lime"></span> API online · :' + esc(s.serve.public_port);
  } else if (running && job.kind === 'serve') {
    topHtml = '<span class="dot dot-lime"></span> API starting';
  } else if (running) {
    topHtml = '<span class="dot dot-amber"></span> ' + esc((job.kind || 'job')) + ' running';
  } else if (s.serve) {
    topHtml = '<span class="dot dot-lime"></span> API online · :' + esc(s.serve.public_port);
  } else {
    topHtml = '<span class="dot dot-lime"></span> System ready';
  }
  if (top.dataset.html !== topHtml) { top.innerHTML = topHtml; top.dataset.html = topHtml; }

  // Run card
  const sig = JSON.stringify({ job: s.job, serve: s.serve, last: s.runs[0] ? { ...s.runs[0], metrics: undefined, runMetrics: s.runs[0].metrics?.train?.length, initial_train_loss: s.runs[0].initial_train_loss, final_train_loss: s.runs[0].final_train_loss } : null, sys, rcLogsOpen });
  // include sparkline data separately
  const lastDone = s.runs.find(r => r.status === 'done') || s.runs[0];
  const rcSig = sig + '|' + JSON.stringify(lastDone?.metrics?.train?.slice(-2) || []);
  if (rcSig !== lastRunCardSig) {
    runCardEl.innerHTML = runCardHtml(s);
    lastRunCardSig = rcSig;
  }
  updateBadges(s);

  // Job transition toasts
  const jStatus = job?.status || null;
  if (jStatus !== prevJobStatus) {
    if (prevJobStatus === 'running' && job) {
      if (jStatus === 'failed') toast(job.error || 'Job failed', 'error', `${job.label || job.kind} failed`);
      else if (jStatus === 'stopped') toast('Stopped. Last saved checkpoint was kept.', 'warn', `${job.label || job.kind} stopped`);
      else if (jStatus === 'done' && job.kind === 'train') toast('Training finished. Loss + brain replay saved.', 'success', `${job.ref} complete`);
      else if (jStatus === 'done' && job.kind === 'fuse') toast('Fused model is ready.', 'success', 'Fuse complete');
      else if (jStatus === 'done' && job.kind === 'download') toast('Model downloaded.', 'success', 'Download complete');
    }
    prevJobStatus = jStatus;
  }
  const serveOn = !!s.serve;
  if (serveOn && !prevServeOn) toast(`API live at ${s.serve.url}`, 'success', 'Local API online');
  if (!serveOn && prevServeOn) toast('API server stopped.', 'info');
  prevServeOn = serveOn;
}

// Run card delegated events
runCardEl.addEventListener('click', async e => {
  const btn = e.target.closest('[data-rc-action]');
  if (!btn) return;
  const action = btn.dataset.rcAction;
  if (action === 'toggle-logs') { rcLogsOpen = !rcLogsOpen; lastRunCardSig = ''; updateShell(state); return; }
  if (action === 'open-run') { ctx.navigate(`#/train/${btn.dataset.run}`); closeDrawers(); return; }
  if (action === 'goto-export') { ctx.navigate('#/export'); closeDrawers(); return; }
  if (action === 'copy-key') { if (state.serve) copyText(state.serve.api_key, 'API key copied'); return; }
  if (action === 'stop') {
    btn.disabled = true;
    try {
      await api('/api/job/stop', { method: 'POST' });
      if (state.job?.kind === 'serve') await api('/api/serve/stop', { method: 'POST' });
      toast('Stop requested — keeping the last good state.', 'info');
      await refresh(true);
    } catch (err) { toast(err.message, 'error'); btn.disabled = false; }
  }
});

// ---------- routing ----------

function parseRoute() {
  const raw = location.hash.replace(/^#\/?/, '').replace(/\/+$/, '');
  const parts = raw.split('/').filter(Boolean).map(p => { try { return decodeURIComponent(p); } catch { return p; } });
  if (!parts.length) return { key: 'home', view: homeView, params: {}, crumb: 'Lab home', nav: 'home' };
  const [head, arg] = parts;
  switch (head) {
    case 'models': return { key: 'models', view: modelsView, params: {}, crumb: 'Models', nav: 'models' };
    case 'playground': return { key: 'playground', view: playgroundView, params: { model: arg || null }, crumb: 'Playground', nav: 'playground' };
    case 'datasets': return { key: 'datasets', view: datasetsView, params: {}, crumb: 'Datasets', nav: 'datasets' };
    case 'train': return { key: 'train', view: trainView, params: { runId: arg || null }, crumb: arg ? `Train / ${arg}` : 'Train', nav: 'train' };
    case 'evaluate': return { key: 'evaluate', view: evaluateView, params: { runId: arg || null }, crumb: arg ? `Evaluate / ${arg}` : 'Evaluate', nav: 'evaluate' };
    case 'export': return { key: 'export', view: exportView, params: { runId: arg || null }, crumb: 'Export & serve', nav: 'export' };
    case 'tester': return { key: 'tester', view: testerView, params: {}, crumb: 'API tester', nav: 'tester' };
    case 'runs': return { key: 'runs', view: runsView, params: {}, crumb: 'Runs', nav: 'runs' };
    default: return { key: 'notfound', view: notFoundView, params: {}, crumb: 'Not found', nav: '' };
  }
}

const notFoundView = {
  mount(el) {
    el.innerHTML = `<div class="empty"><h3>Screen not found</h3><p>That route does not exist in Crucible.</p><a class="btn btn-primary" href="#/">Back to Lab home</a></div>`;
    return {};
  },
};

function renderRoute() {
  const route = parseRoute();
  if (current?.destroy) { try { current.destroy(); } catch (e) { console.error(e); } }
  current = null;
  currentRoute = route;
  viewEl.innerHTML = '';
  crumbEl.textContent = route.crumb;
  document.title = `${route.crumb.replace(' / ', ' · ')} — Crucible`;
  setActiveNav(route.nav);
  closeDrawers();
  document.body.classList.remove('nav-open', 'drawer-open');
  window.scrollTo({ top: 0, behavior: 'auto' });
  try {
    current = route.view.mount(viewEl, ctx, route.params) || {};
    current.update?.(state);
  } catch (err) {
    console.error(err);
    renderErrorPanel(viewEl, err.message || String(err), () => renderRoute());
  }
  lastRunCardSig = '';
  updateShell(state);
  viewEl.focus({ preventScroll: true });
}

// ---------- polling ----------

function nextPollDelay() {
  if (document.hidden) return 15000;
  if (state.job?.status === 'running' || state.serve) return 1100;
  return 3500;
}

function schedulePoll() {
  clearTimeout(pollTimer);
  pollTimer = setTimeout(() => refresh(false), nextPollDelay());
}

async function refresh(force = false) {
  if (refreshing) return state;
  refreshing = true;
  try {
    const s = await api('/api/state');
    const wasError = hadConnectionError;
    hadConnectionError = false;
    state = s;
    if (wasError) toast('Reconnected to the Crucible server.', 'success');
    updateShell(s);
    const sig = JSON.stringify(s);
    if (force || sig !== lastStateSig) {
      lastStateSig = sig;
      try { current?.update?.(s); } catch (err) { console.error(err); }
    }
  } catch (err) {
    hadConnectionError = true;
    if (state) updateShell(state);
    if (!hadConnectionError) console.warn('state poll failed', err);
  } finally {
    refreshing = false;
    schedulePoll();
  }
  return state;
}

// ---------- boot ----------

buildNav();
document.getElementById('menu-btn').innerHTML = icon('menu', 18);
document.getElementById('run-drawer-btn').innerHTML = `${icon('runs', 14)} Run card`;
document.getElementById('menu-btn').addEventListener('click', () => {
  const open = !document.body.classList.contains('nav-open');
  closeDrawers();
  if (open) {
    document.body.classList.add('nav-open');
    document.getElementById('menu-btn').setAttribute('aria-expanded', 'true');
    openScrim();
  }
});
document.getElementById('run-drawer-btn').addEventListener('click', () => {
  const open = !document.body.classList.contains('drawer-open');
  closeDrawers();
  if (open) {
    document.body.classList.add('drawer-open');
    document.getElementById('run-drawer-btn').setAttribute('aria-expanded', 'true');
    openScrim();
  }
});
document.getElementById('drawer-scrim').addEventListener('click', closeDrawers);
document.addEventListener('keydown', e => {
  if (e.key === 'Escape') closeDrawers();
});
window.addEventListener('hashchange', renderRoute);
document.addEventListener('visibilitychange', () => {
  if (!document.hidden) refresh(false);
  else schedulePoll();
});

(async function boot() {
  await refresh(true);
  renderRoute();
})();

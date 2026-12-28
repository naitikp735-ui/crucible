// Crucible app shell: hash router, polling, run card, navigation.
import { api } from './api.js';
import { icon, toast, esc, fmtLoss, fmtNum, fmtDuration, fmtBytes, copyText, renderErrorPanel, initHelpDots } from './ui.js';
import { sparklineSvg } from './charts.js';
import * as homeView from './views/home.js';
import * as modelsView from './views/models.js';
import * as playgroundView from './views/playground.js';
import * as datasetsView from './views/datasets.js';
import * as trainView from './views/train.js';
import * as testView from './views/test.js';
import * as exportView from './views/export.js';
import * as runsView from './views/runs.js';
import * as testerView from './views/tester.js';

const NAV = [
  { items: [
    { id: 'models', label: 'Models', href: '#/models', icon: 'models' },
    { id: 'datasets', label: 'Data', href: '#/datasets', icon: 'data' },
    { id: 'train', label: 'Train', href: '#/train', icon: 'train' },
    { id: 'test', label: 'Test', href: '#/test', icon: 'flask' },
    { id: 'export', label: 'Serve', href: '#/export', icon: 'server' },
  ]},
  { section: 'More', items: [
    { id: 'home', label: 'Start here', href: '#/home', icon: 'home' },
    { id: 'playground', label: 'Playground', href: '#/playground', icon: 'chat' },
    { id: 'runs', label: 'Runs', href: '#/runs', icon: 'runs' },
    { id: 'tester', label: 'API tester', href: '#/tester', icon: 'key' },
  ]},
];

const viewEl = document.getElementById('view');
const runCardEl = document.getElementById('run-card');
const navEl = document.getElementById('nav');
const crumbEl = document.getElementById('crumb-current');
const appEl = document.getElementById('app');

let state = emptyState();
let current = null;
let pollTimer = null;
let refreshing = false;
let lastStateSig = '';
let lastRunCardSig = '';
let prevJobStatus = null;
let prevServeOn = false;
let hadConnectionError = false;
let runCardHidden = false;
try { runCardHidden = localStorage.getItem('crucible.runbar.hidden') === '1'; } catch { /* ignore */ }

function emptyState() {
  return {
    system: {}, disk: null, job: null, serve: null, models: [], fused: [], datasets: [], runs: [], api_keys: [],
    test_sets: [], methods: [], help: {}, default_model: null, active_model: null, catalog: [], limits: {},
  };
}

export const ctx = {
  getState: () => state,
  refresh: (force = true) => refresh(force),
  navigate: (hash) => { if (location.hash === hash) renderRoute(); else location.hash = hash; },
};

// ---------- nav / chrome ----------

function buildNav() {
  navEl.innerHTML = NAV.map(group => `
    <div class="nav-group">
      ${group.section ? `<div class="nav-section">${group.section}</div>` : ''}
      ${group.items.map(it => `
        <a class="nav-item" href="${it.href}" data-nav="${it.id}">
          <span class="nav-ic">${icon(it.icon, 18)}</span>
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
  const running = s.job?.status === 'running';
  const badges = {
    train: running && s.job?.kind === 'train' ? '<span class="dot dot-ok"></span>' : '',
    test: s.test_sets?.length ? `<span class="count">${s.test_sets.length}</span>` : '',
    export: s.serve ? '<span class="dot dot-ok"></span>' : '',
    models: (s.models || []).filter(m => m.downloaded).length ? `<span class="count">${(s.models || []).filter(m => m.downloaded).length}</span>` : '',
    datasets: (s.datasets || []).length ? `<span class="count">${(s.datasets || []).length}</span>` : '',
  };
  navEl.querySelectorAll('[data-badge]').forEach(el => {
    el.innerHTML = badges[el.dataset.badge] || '';
  });
}

// ---------- run card ----------

function runCardHtml(s) {
  const job = s.job;
  const serve = s.serve;
  const running = job && job.status === 'running';
  const sys = s.system || {};
  const memPct = sys.total_mem_gb ? Math.min(100, (sys.used_mem_gb / sys.total_mem_gb) * 100) : 0;
  const lastRun = (s.runs || []).find(r => r.status === 'done') || (s.runs || [])[0];
  let body = '';

  if (job && running) {
    const p = job.progress || {};
    const eta = p.eta_s !== undefined ? `<span class="rc-timeleft">${icon('clock', 13)} Time left ${fmtDuration(p.eta_s)}</span>` : '';
    body = `<section class="rc-block rc-job">
      <div class="rc-job-top"><span class="tag">${esc(job.kind || 'job')}</span><span class="status-chip status-running"><i></i>Running</span></div>
      <h3 class="rc-title">${esc(job.label || job.kind || 'Job')}</h3>
      ${p.detail || p.pct !== undefined ? `
        <div class="progress"><span style="width:${Math.max(0, Math.min(100, Number(p.pct) || 0))}%"></span></div>
        <div class="rc-detail"><span>${esc(p.detail || '')}</span>${eta}</div>` : ''}
      ${job.kind === 'train' ? `<div class="rc-stats">
        <div><span class="mono-label">Iteration</span><b>${p.iteration ?? '—'}<small>/${p.iters ?? (s.runs.find(r => r.id === job.ref)?.iters) ?? '—'}</small></b></div>
        <div><span class="mono-label">Train loss</span><b>${p.loss !== undefined ? fmtLoss(p.loss) : '—'}</b></div>
      </div>` : ''}
      ${job.error ? `<div class="inline-error">${icon('warn', 14)}<span>${esc(job.error)}</span></div>` : ''}
      <div class="rc-actions"><button class="btn btn-ghost btn-sm btn-block" data-rc-action="stop">${icon('stop', 12)} ${job.kind === 'train' ? 'Stop training' : job.kind === 'serve' ? 'Stop API server' : 'Cancel job'}</button></div>
    </section>`;
  } else if (serve) {
    body = `<section class="rc-block rc-serve-on">
      <div class="rc-job-top"><span class="status-chip status-done"><i></i>API online</span></div>
      <code class="rc-endpoint-code">${esc(serve.url)}</code>
      <p class="rc-sub">Serving ${esc(serve.label || serve.ref)} on this Mac.</p>
      <div class="rc-actions">
        <button class="btn btn-ghost btn-sm btn-block" data-rc-action="goto-export">${icon('server', 13)} Open Serve</button>
        <button class="btn btn-ghost btn-sm btn-block" data-rc-action="stop">${icon('stop', 12)} Stop API server</button>
      </div>
    </section>`;
  } else if (lastRun) {
    const tr = lastRun.verdict || {};
    body = `<section class="rc-block rc-last">
      <div class="rc-job-top"><span class="tag">Last run</span><span class="mono-tag">${esc(lastRun.status)}</span></div>
      <h3 class="rc-title">${esc(lastRun.id)} <span class="rc-sub">· ${esc(lastRun.model_slug)}</span></h3>
      <div class="rc-spark">${sparklineSvg(lastRun.metrics?.train || [], { width: 236, height: 48 })}</div>
      <div class="rc-lossrow">
        <div><span class="mono-label">First loss</span><b>${fmtLoss(lastRun.initial_train_loss)}</b></div>
        <span class="rc-arrow">${icon('arrow', 14)}</span>
        <div><span class="mono-label">Final loss</span><b class="ok-text">${fmtLoss(lastRun.final_train_loss)}</b></div>
      </div>
      ${tr.label ? `<div class="rc-verdict"><span class="tag">${esc(tr.label)}</span></div>` : ''}
      <div class="rc-meta"><span>${lastRun.iters} iters</span><span>${fmtDuration(lastRun.duration_s)}</span></div>
      <button class="btn btn-ghost btn-sm btn-block" data-rc-action="open-run" data-run="${esc(lastRun.id)}">${icon('arrow', 13)} Open run</button>
    </section>`;
  } else {
    body = `<section class="rc-block rc-idle">
      <div class="rc-idle-mark">${icon('chip', 24)}</div>
      <h3>No runs yet</h3>
      <p>Pick a model, choose data, then start training. Progress and time left appear here.</p>
      <a class="btn btn-secondary btn-sm" href="#/train">${icon('arrow', 13)} Open Train</a>
    </section>`;
  }

  return `
    <div class="runbar-head">
      <span class="runbar-title">Run card</span>
      <button class="icon-btn xs" data-rc-action="hide-runbar" aria-label="Hide run card" title="Hide run card">${icon('x', 14)}</button>
    </div>
    <div class="runbar-body">
      ${body}
      <section class="rc-block rc-engine">
        <div class="rc-engine-head"><span class="mono-label">This Mac</span><span class="mono-tag">MLX</span></div>
        <div class="engine-row"><span>${icon('chip', 14)} Chip</span><b>${esc(sys.chip || '—')}</b></div>
        <div class="engine-row"><span>Memory</span><b>${fmtNum(sys.used_mem_gb, 1)} / ${fmtNum(sys.total_mem_gb, 1)} GB</b></div>
        <div class="mem-bar"><span style="width:${memPct.toFixed(1)}%"></span></div>
        <div class="engine-foot"><span class="dot dot-ok"></span>${fmtNum(sys.available_mem_gb, 1)} GB free · port 127.0.0.1</div>
      </section>
    </div>`;
}

function updateShell(s) {
  const sys = s.system || {};
  document.getElementById('sb-chip').textContent = sys.chip || '—';
  document.getElementById('sb-mem').textContent = `${fmtNum(sys.used_mem_gb, 1)} / ${fmtNum(sys.total_mem_gb, 1)} GB`;
  const memPct = sys.total_mem_gb ? Math.min(100, (sys.used_mem_gb / sys.total_mem_gb) * 100) : 0;
  const sbFill = document.getElementById('sb-mem-fill');
  if (sbFill) sbFill.style.width = `${memPct.toFixed(1)}%`;
  const disk = s.disk;
  const sbDisk = document.getElementById('sb-disk');
  if (sbDisk) sbDisk.textContent = disk ? `${fmtBytes(disk.total_bytes)} used` : '—';
  const sbMachine = document.getElementById('sidebar-machine');
  if (sbMachine && disk?.data_dir) sbMachine.title = `Data folder: ${disk.data_dir}`;

  const top = document.getElementById('topbar-status');
  const job = s.job;
  const running = job?.status === 'running';
  let topHtml;
  if (hadConnectionError) topHtml = '<span class="dot dot-error"></span> Server unreachable';
  else if (running && job.kind === 'train') topHtml = '<span class="dot dot-ok"></span> Training · ' + esc(job.ref || 'run');
  else if (running && job.kind === 'serve') topHtml = '<span class="dot dot-ok"></span> API starting';
  else if (running) topHtml = '<span class="dot dot-warn"></span> ' + esc(job.kind || 'job') + ' running';
  else if (s.serve) topHtml = '<span class="dot dot-ok"></span> API online · :' + esc(s.serve.public_port);
  else topHtml = '<span class="dot dot-ok"></span> Ready';
  if (top.dataset.html !== topHtml) { top.innerHTML = topHtml; top.dataset.html = topHtml; }

  appEl.classList.toggle('runbar-hidden', runCardHidden);
  const toggle = document.getElementById('run-drawer-btn');
  if (toggle) toggle.textContent = runCardHidden ? 'Show run card' : 'Run card';

  const lastDone = (s.runs || []).find(r => r.status === 'done') || (s.runs || [])[0];
  const rcSig = JSON.stringify({
    job: s.job, serve: s.serve, sys: [sys.used_mem_gb, sys.total_mem_gb, sys.chip, sys.available_mem_gb],
    last: lastDone ? [lastDone.id, lastDone.status, lastDone.final_train_loss, lastDone.metrics?.train?.length] : null,
    lastPts: lastDone?.metrics?.train?.slice(-2), hidden: runCardHidden,
  });
  if (rcSig !== lastRunCardSig) {
    runCardEl.innerHTML = runCardHtml(s);
    lastRunCardSig = rcSig;
  }
  updateBadges(s);

  const jStatus = job?.status || null;
  if (jStatus !== prevJobStatus) {
    if (prevJobStatus === 'running' && job) {
      if (jStatus === 'failed') toast(job.error || 'Job failed', 'error', `${job.label || job.kind} failed`);
      else if (jStatus === 'stopped') toast('Stopped. Last saved checkpoint was kept.', 'warn', `${job.label || job.kind} stopped`);
      else if (jStatus === 'done' && job.kind === 'train') toast('Training finished. Loss and replay saved.', 'success', `${job.ref} complete`);
      else if (jStatus === 'done' && job.kind === 'fuse') toast('Fused model is ready.', 'success', 'Fuse complete');
      else if (jStatus === 'done' && job.kind === 'download') toast('Model downloaded.', 'success', 'Download complete');
      else if (jStatus === 'done' && job.kind === 'serve') toast('API server stopped.', 'info');
    }
    prevJobStatus = jStatus;
  }
  const serveOn = !!s.serve;
  if (serveOn && !prevServeOn) toast(`API live at ${s.serve.url}`, 'success', 'Local API online');
  if (!serveOn && prevServeOn) toast('API server stopped.', 'info');
  prevServeOn = serveOn;
}

runCardEl.addEventListener('click', async e => {
  const btn = e.target.closest('[data-rc-action]');
  if (!btn) return;
  const action = btn.dataset.rcAction;
  if (action === 'hide-runbar') {
    runCardHidden = true;
    try { localStorage.setItem('crucible.runbar.hidden', '1'); } catch { /* ignore */ }
    lastRunCardSig = ''; updateShell(state); return;
  }
  if (action === 'open-run') { ctx.navigate(`#/train/${btn.dataset.run}`); closeDrawers(); return; }
  if (action === 'goto-export') { ctx.navigate('#/export'); closeDrawers(); return; }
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
  if (!parts.length) return { key: 'models', view: modelsView, params: {}, crumb: 'Models', nav: 'models' };
  const [head, arg] = parts;
  switch (head) {
    case 'models': return { key: 'models', view: modelsView, params: {}, crumb: 'Models', nav: 'models' };
    case 'playground': return { key: 'playground', view: playgroundView, params: { model: arg || null }, crumb: 'Playground', nav: 'playground' };
    case 'datasets': return { key: 'datasets', view: datasetsView, params: {}, crumb: 'Data', nav: 'datasets' };
    case 'train': return { key: 'train', view: trainView, params: { runId: arg || null }, crumb: arg ? `Train · ${arg}` : 'Train', nav: 'train' };
    case 'test': case 'evaluate': return { key: 'test', view: testView, params: { runId: arg || null }, crumb: arg ? `Test · ${arg}` : 'Test', nav: 'test' };
    case 'export': case 'serve': return { key: 'export', view: exportView, params: { runId: arg || null }, crumb: 'Serve', nav: 'export' };
    case 'tester': return { key: 'tester', view: testerView, params: {}, crumb: 'API tester', nav: 'tester' };
    case 'runs': return { key: 'runs', view: runsView, params: {}, crumb: 'Runs', nav: 'runs' };
    case 'home': return { key: 'home', view: homeView, params: {}, crumb: 'Start here', nav: 'home' };
    default: return { key: 'notfound', view: notFoundView, params: {}, crumb: 'Not found', nav: '' };
  }
}

const notFoundView = {
  mount(el) {
    el.innerHTML = `<div class="empty"><h3>Screen not found</h3><p>That route does not exist in Crucible.</p><a class="btn btn-primary" href="#/models">Go to Models</a></div>`;
    return {};
  },
};

function renderRoute() {
  const route = parseRoute();
  if (current?.destroy) { try { current.destroy(); } catch (e) { console.error(e); } }
  current = null;
  viewEl.innerHTML = '';
  crumbEl.textContent = route.crumb;
  document.title = `${route.crumb.replace(' · ', ' ')} — Crucible`;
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
    updateShell(state);
  } finally {
    refreshing = false;
    schedulePoll();
  }
  return state;
}

// ---------- boot ----------

buildNav();
initHelpDots();
document.getElementById('menu-btn').innerHTML = icon('menu', 18);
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
  if (runCardHidden && window.matchMedia('(min-width: 1180px)').matches) {
    runCardHidden = false;
    try { localStorage.setItem('crucible.runbar.hidden', '0'); } catch { /* ignore */ }
    lastRunCardSig = '';
    updateShell(state);
    return;
  }
  const open = !document.body.classList.contains('drawer-open');
  closeDrawers();
  if (open) {
    document.body.classList.add('drawer-open');
    document.getElementById('run-drawer-btn').setAttribute('aria-expanded', 'true');
    openScrim();
  }
});
document.getElementById('drawer-scrim').addEventListener('click', closeDrawers);
document.addEventListener('keydown', e => { if (e.key === 'Escape') closeDrawers(); });
window.addEventListener('hashchange', renderRoute);
document.addEventListener('visibilitychange', () => {
  if (!document.hidden) refresh(false);
  else schedulePoll();
});

(async function boot() {
  await refresh(true);
  renderRoute();
})();

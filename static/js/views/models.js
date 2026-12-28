// Models: Qwen 2.5 Instruct catalog (0.5B–7B) + any Hugging Face MLX repo + fit labels + delete + disk use.
import { api, getWizard, setWizard } from '../api.js';
import { icon, esc, toast, fmtNum, fmtInt, fmtBytes, spinner, confirmDialog, helpDot } from '../ui.js';

let root = null;
let ctx = null;
let modelsSig = '';
let jobSig = '';
let helpRef = {};

export function mount(el, context) {
  ctx = context;
  root = el;
  modelsSig = ''; jobSig = '';
  stateRef = null;
  root.innerHTML = `
    <div class="page-head">
      <div>
        <span class="eyebrow">Models</span>
        <h2 class="page-title">Choose a base model</h2>
        <p class="lede">Small 4-bit MLX models picked for this Mac. Fit labels use this Mac's memory. Downloads come from Hugging Face and are saved in your data folder.</p>
      </div>
      <div class="head-stats" id="model-head-stats"></div>
    </div>
    <div id="model-job"></div>
    <div class="section-bar"><span class="section-label">Catalog</span><span class="mono-tag">Qwen 2.5 Instruct · 4-bit MLX</span></div>
    <div class="model-list" id="model-list"><div class="page-loading"><span class="spinner"></span><span>Checking local models…</span></div></div>
    <section class="panel custom-panel">
      <div class="panel-head"><span class="section-label">Any Hugging Face MLX repo</span><span class="mono-tag">org/repo</span></div>
      <div class="panel-body">
        <form id="custom-form" class="custom-form" novalidate>
          <div class="field grow">
            <label for="custom-repo">Repository id</label>
            <input class="input mono-input" id="custom-repo" name="repo" type="text" placeholder="mlx-community/Qwen2.5-1.5B-Instruct-4bit" autocomplete="off" spellcheck="false" aria-describedby="custom-help">
          </div>
          <button class="btn btn-secondary" id="custom-submit" type="submit">${icon('download', 14)} Download repo</button>
        </form>
        <p class="help" id="custom-help">Must be an MLX-format repo (safetensors + tokenizer). Size and licence are read from the download when available; a 7B model needs a 16 GB+ Mac.</p>
      </div>
    </section>
    <div id="disk-panel"></div>`;

  root.querySelector('#custom-form').addEventListener('submit', async e => {
    e.preventDefault();
    const input = root.querySelector('#custom-repo');
    const repo = input.value.trim();
    if (!/^[\w.-]+\/[\w.-]+$/.test(repo)) {
      toast('Use a repo id like org/repo, e.g. mlx-community/Qwen2.5-1.5B-Instruct-4bit', 'error', 'Invalid repo id');
      input.focus(); return;
    }
    if (stateRef?.job?.status === 'running') {
      toast('One job runs at a time. Wait for the current job to finish.', 'warn'); return;
    }
    const btn = root.querySelector('#custom-submit');
    btn.disabled = true;
    try {
      await api('/api/models/download', { method: 'POST', body: { repo } });
      input.value = '';
      toast(`Fetching ${repo} in the background.`, 'info', 'Download started');
      await ctx.refresh(true);
    } catch (err) { toast(err.message, 'error', 'Could not start download'); }
    finally { btn.disabled = false; }
  });

  root.querySelector('#model-list').addEventListener('click', onListClick);
  root.querySelector('#model-job').addEventListener('click', async e => {
    const b = e.target.closest('[data-job-stop]');
    if (!b) return;
    b.disabled = true;
    try { await api('/api/job/stop', { method: 'POST' }); toast('Cancelling download…', 'info'); await ctx.refresh(true); }
    catch (err) { toast(err.message, 'error'); b.disabled = false; }
  });
  root.querySelector('#disk-panel').addEventListener('click', async e => {
    if (e.target.closest('[data-open-data-dir]')) {
      if (!stateRef?.disk?.data_dir) return;
      try { await navigator.clipboard.writeText(stateRef.disk.data_dir); toast('Data folder path copied', 'success'); } catch { /* ignore */ }
    }
  });

  return { update: s => { if (s) { stateRef = s; helpRef = s.help || {}; render(s); } }, destroy: () => { root = null; } };
}

let stateRef = null;

function fitBadge(m) {
  const fit = m.fit || 'unknown';
  const ico = fit === 'easy' ? 'check' : fit === 'tight' ? 'warn' : fit === 'too_big' ? 'x' : 'info';
  return `<span class="fit-badge fit-${esc(fit)}">${icon(ico, 12)} ${esc(m.fit_label || 'Size unknown')}</span>`;
}

async function onListClick(e) {
  const useBtn = e.target.closest('[data-use-model]');
  if (useBtn) {
    const slug = useBtn.dataset.useModel;
    useBtn.disabled = true;
    try {
      await api('/api/models/active', { method: 'POST', body: { slug } });
      setWizard({ model: slug });
      toast('This model is now the active base for Train, Test, Playground and Serve.', 'success', useBtn.dataset.label || slug);
      await ctx.refresh(true);
    } catch (err) {
      toast(err.message, 'error', 'Could not set active model');
      useBtn.disabled = false;
    }
    return;
  }
  const dlBtn = e.target.closest('[data-download]');
  if (dlBtn) {
    dlBtn.disabled = true;
    dlBtn.innerHTML = spinner('Starting…');
    try {
      await api('/api/models/download', { method: 'POST', body: { repo: dlBtn.dataset.download } });
      toast('Download started. Progress appears in the Run card.', 'info', 'Fetching weights');
      await ctx.refresh(true);
    } catch (err) {
      toast(err.message, 'error', 'Download not started');
      await ctx.refresh(true);
    }
    return;
  }
  const delBtn = e.target.closest('[data-delete-model]');
  if (delBtn) {
    const slug = delBtn.dataset.deleteModel;
    const m = (stateRef?.models || []).find(x => x.slug === slug);
    const ok = await confirmDialog({
      title: `Delete ${m?.label || slug}?`,
      body: `This removes the downloaded weights from disk (${fmtNum(m?.local_size_gb || 0, 2)} GB) and frees that space. Existing runs keep their own adapter and run files, but refining or serving this base model will need it again.`,
      confirmLabel: 'Delete model', danger: true,
    });
    if (!ok) return;
    delBtn.disabled = true;
    try {
      const res = await api(`/api/models/${encodeURIComponent(slug)}`, { method: 'DELETE' });
      toast(`Deleted ${m?.label || slug} · ${fmtBytes(res.freed_bytes || 0)} freed.`, 'success', 'Disk space freed');
      await ctx.refresh(true);
    } catch (err) {
      toast(err.message, 'error', 'Model not deleted');
      delBtn.disabled = false;
    }
  }
}

function render(s) {
  if (!root) return;
  const models = s.models || [];
  const job = s.job;
  const downJob = job && job.kind === 'download';
  const dataDir = s.system?.data_dir || '~/.crucible';

  const downloaded = models.filter(m => m.downloaded).length;
  const localGb = models.filter(m => m.downloaded).reduce((a, m) => a + (m.local_size_gb || 0), 0);
  const statsHtml = `<div class="stat-inline"><span class="mono-label">On this Mac</span><b>${downloaded}<small>/${models.length}</small></b></div>
    <div class="stat-inline"><span class="mono-label">Model weights</span><b>${fmtNum(localGb, 2)}<small>GB</small></b></div>`;
  const hs = root.querySelector('#model-head-stats');
  if (hs && hs.dataset.html !== statsHtml) { hs.innerHTML = statsHtml; hs.dataset.html = statsHtml; }

  const jSig = JSON.stringify({ job: downJob ? job : null });
  const jobEl = root.querySelector('#model-job');
  if (jSig !== jobSig) {
    jobSig = jSig;
    if (downJob && downJob.status === 'running') {
      const p = job.progress || {};
      jobEl.innerHTML = `<div class="job-banner running">
        <div class="job-banner-top">
          <div class="job-banner-title">${spinner()}<strong>${esc(job.label)}</strong></div>
          <span class="status-chip status-running"><i></i>Downloading</span>
        </div>
        <div class="progress"><span style="width:${Math.max(0, Math.min(100, Number(p.pct) || 0))}%"></span></div>
        <div class="job-banner-foot"><span>${esc(p.detail || 'working…')}</span>
          <button class="btn btn-ghost btn-sm" data-job-stop>${icon('stop', 12)} Cancel</button></div>
      </div>`;
    } else if (downJob && downJob.status === 'failed') {
      jobEl.innerHTML = `<div class="inline-error">${icon('warn', 15)}<span>Download failed: ${esc(downJob.error || 'unknown error')}</span></div>`;
    } else {
      jobEl.innerHTML = '';
    }
  }

  const disk = s.disk;
  if (disk) {
    const b = disk.breakdown || {};
    const rows = [['Models', b.models], ['Fused models', b.fused], ['Datasets', b.datasets], ['Runs', b.runs], ['Adapters', b.adapters], ['Exports', b.exports]];
    root.querySelector('#disk-panel').innerHTML = `<section class="panel disk-panel">
      <div class="panel-head"><span class="section-label">Disk use</span><span class="mono-tag">${esc(dataDir)}</span></div>
      <div class="panel-body">
        <div class="disk-top">
          <div><span class="mono-label">Crucible data</span><b>${fmtBytes(disk.total_bytes)}</b></div>
          <div><span class="mono-label">Free on disk</span><b>${fmtBytes(disk.free_bytes)}</b></div>
          <button class="btn btn-ghost btn-sm" data-open-data-dir type="button">${icon('copy', 13)} Copy folder path</button>
        </div>
        <div class="disk-grid">${rows.map(([label, val]) => `<div><span>${label}</span><b>${fmtBytes(val || 0)}</b></div>`).join('')}</div>
        <p class="help">Change the data folder with <code>CRUCIBLE_DATA=/path</code>. Runtime files are never stored in <code>data/</code> inside the app any more.</p>
      </div>
    </section>`;
  }

  const sig = JSON.stringify({
    models: models.map(m => [m.slug, m.downloaded, m.local_size_gb, m.kind, m.label, m.fit, m.fit_label, m.license, m.size_gb]),
    job: job ? [job.kind, job.ref, job.status, job.meta?.slug] : null,
    active: s.active_model,
  });
  if (sig === modelsSig) return;
  modelsSig = sig;
  const current = s.active_model;
  const busy = job && job.status === 'running';
  const listEl = root.querySelector('#model-list');
  if (!models.length) { listEl.innerHTML = '<div class="inline-empty">No models in the catalog.</div>'; return; }
  listEl.innerHTML = models.map(m => {
    const isSelected = current === m.slug && m.downloaded;
    const isDownloading = downJob && job.status === 'running' && (job.meta?.slug === m.slug || job.ref === m.slug);
    let action = '';
    if (m.downloaded) {
      action = `<button class="btn ${isSelected ? 'btn-secondary' : 'btn-primary'} btn-sm" data-use-model="${esc(m.slug)}" data-label="${esc(m.label)}" ${isSelected ? 'aria-pressed="true"' : ''}>
          ${isSelected ? `${icon('check', 13)} Active base` : 'Use this model'}</button>
        <a class="btn btn-ghost btn-sm" href="#/playground/${esc(m.slug)}">${icon('chat', 13)} Chat</a>
        <button class="btn btn-ghost btn-sm danger-text" data-delete-model="${esc(m.slug)}" ${busy ? 'disabled title="A job is running"' : ''}>${icon('trash', 13)} Delete</button>`;
    } else if (isDownloading) {
      action = `<span class="mono-tag">${spinner('Downloading…')}</span>`;
    } else {
      action = `<button class="btn btn-secondary btn-sm" data-download="${esc(m.repo)}" ${busy ? 'disabled title="One job runs at a time"' : ''}>${icon('download', 14)} Download</button>`;
    }
    const sizeText = m.downloaded
      ? `${fmtNum(m.local_size_gb ?? 0, 2)} GB on disk`
      : (m.size_gb ? `~${fmtNum(m.size_gb, 2)} GB download` : 'size read after download');
    return `<article class="model-card ${m.downloaded ? 'is-downloaded' : ''} ${isSelected ? 'is-selected' : ''}">
      <div class="model-main">
        <div class="model-title-row">
          <h3>${esc(m.label)}</h3>
          ${isSelected ? '<span class="tag tag-ok">Active base</span>' : ''}
          ${m.kind === 'custom' ? '<span class="tag">Custom repo</span>' : ''}
          ${fitBadge(m)}
        </div>
        <div class="model-repo">${esc(m.repo || m.slug)}</div>
        <div class="model-specs">
          <span><i>Params</i>${esc(m.params || '—')}</span>
          <span><i>Quant</i>${esc(m.quant || '—')}</span>
          <span><i>Size</i>${esc(sizeText)}</span>
          <span><i>Licence</i>${esc(m.license || 'Check Hugging Face repo')}</span>
        </div>
        <p class="model-note">${esc(m.note || '')}${m.fit === 'tight' ? ' Training will be tight on this Mac.' : m.fit === 'too_big' ? ' Too large for this Mac to train comfortably.' : ''}</p>
        ${isDownloading ? `<div class="progress slim"><span style="width:${Math.max(0, Math.min(100, Number(job.progress?.pct) || 0))}%"></span></div>` : ''}
      </div>
      <div class="model-actions">${action}</div>
    </article>`;
  }).join('');
}

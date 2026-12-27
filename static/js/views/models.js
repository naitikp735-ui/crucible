// Models: curated small MLX catalog + custom Hugging Face repo download.
import { api, getWizard, setWizard } from '../api.js';
import { icon, esc, toast, fmtNum, spinner } from '../ui.js';

let root = null;
let ctx = null;
let modelsSig = '';
let jobSig = '';
let selectedSlug = null;

export function mount(el, context) {
  ctx = context;
  root = el;
  modelsSig = ''; jobSig = '';
  const wiz = getWizard();
  selectedSlug = wiz.model;
  root.innerHTML = `
    <div class="page-head">
      <div>
        <div class="eyebrow"><span class="eyebrow-rule"></span>Models</div>
        <h1>Small models, locally held.</h1>
        <p class="lede">Only small 4-bit MLX models that fit a 16 GB Mac. Downloads go straight from Hugging Face into <code>data/models/</code> — no cloud account, no uploads.</p>
      </div>
      <div class="head-stats" id="model-head-stats"></div>
    </div>
    <div id="model-job"></div>
    <div class="section-bar"><span class="mono-label">Curated catalog</span><span class="mono-tag">MLX Community · 4-bit · Instruct</span></div>
    <div class="model-list" id="model-list"><div class="page-loading"><span class="spinner"></span><span>Checking local models…</span></div></div>
    <section class="panel custom-panel">
      <div class="panel-head"><span class="mono-label">Custom Hugging Face repo</span><span class="mono-tag">Must be MLX format</span></div>
      <div class="panel-body">
        <form id="custom-form" class="custom-form" novalidate>
          <div class="field grow">
            <label for="custom-repo">Repo id</label>
            <input class="input mono-input" id="custom-repo" name="repo" type="text" placeholder="mlx-community/Qwen2.5-1.5B-Instruct-4bit" autocomplete="off" spellcheck="false" aria-describedby="custom-help">
          </div>
          <button class="btn btn-secondary" id="custom-submit" type="submit">${icon('download', 14)} Download repo</button>
        </form>
        <p class="help" id="custom-help">Format: <code>org/repo</code>. Keep it small — 0.5B–3B 4-bit models are the supported range. Larger models may exceed unified memory. New repos are registered once their weights arrive.</p>
      </div>
    </section>`;

  const form = root.querySelector('#custom-form');
  form.addEventListener('submit', async e => {
    e.preventDefault();
    const input = root.querySelector('#custom-repo');
    const repo = input.value.trim();
    if (!/^[\w.-]+\/[\w.-]+$/.test(repo)) { toast('Use a repo id like org/repo, e.g. mlx-community/Qwen2.5-1.5B-Instruct-4bit', 'error', 'Invalid repo id'); input.focus(); return; }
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

  return { update: s => { if (s) { selectedSlug = getWizard().model; render(s); } }, destroy: () => { root = null; } };
}

async function onListClick(e) {
  const useBtn = e.target.closest('[data-use-model]');
  if (useBtn) {
    const slug = useBtn.dataset.useModel;
    useBtn.disabled = true;
    try {
      await api('/api/models/active', { method: 'POST', body: { slug } });
      setWizard({ model: slug, activeStep: 0 });
      selectedSlug = slug;
      toast('This model is now the active base for Home, Playground, Train and Export.', 'success', useBtn.dataset.label || slug);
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
    dlBtn.innerHTML = `${spinner('Starting…')}`;
    try {
      await api('/api/models/download', { method: 'POST', body: { repo: dlBtn.dataset.download } });
      toast('Download queued in the Run card.', 'info', 'Fetching weights');
      await ctx.refresh(true);
    } catch (err) {
      toast(err.message, 'error', 'Download not started');
      await ctx.refresh(true);
    }
  }
}

function render(s) {
  if (!root) return;
  const models = s.models || [];
  const job = s.job;
  const downJob = job && job.kind === 'download';

  // Header stats
  const downloaded = models.filter(m => m.downloaded).length;
  const localGb = models.filter(m => m.downloaded).reduce((a, m) => a + (m.local_size_gb || 0), 0);
  const statsHtml = `<div class="stat-inline"><span class="mono-label">On disk</span><b>${downloaded}<small>/${models.length}</small></b></div>
    <div class="stat-inline"><span class="mono-label">Local size</span><b>${fmtNum(localGb, 2)}<small>GB</small></b></div>`;
  const hs = root.querySelector('#model-head-stats');
  if (hs && hs.dataset.html !== statsHtml) { hs.innerHTML = statsHtml; hs.dataset.html = statsHtml; }

  // Job banner
  const jSig = JSON.stringify({ job: downJob ? job : null, err: job && job.kind === 'download' ? job.error : null });
  const jobEl = root.querySelector('#model-job');
  if (jSig !== jobSig) {
    jobSig = jSig;
    if (downJob) {
      const p = job.progress || {};
      const running = job.status === 'running';
      jobEl.innerHTML = `<div class="job-banner ${running ? 'running' : job.status === 'failed' ? 'failed' : ''}">
        <div class="job-banner-top">
          <div class="job-banner-title">${running ? spinner() : icon(job.status === 'failed' ? 'warn' : 'info', 16)}<strong>${esc(job.label)}</strong></div>
          <span class="tag ${running ? 'tag-lime' : job.status === 'failed' ? 'tag-red' : ''}">${esc(String(job.status || '').replace(/^./, ch => ch.toUpperCase()))}</span>
        </div>
        <div class="progress"><span style="width:${Math.max(0, Math.min(100, Number(p.pct) || 0))}%"></span></div>
        <div class="job-banner-foot"><span>${esc(p.detail || (job.status === 'failed' ? job.error || 'Download failed' : 'working…'))}</span>
          ${running ? `<button class="btn btn-ghost btn-sm" data-job-stop>${icon('stop', 12)} Cancel</button>` : ''}</div>
        ${!running && job.error && job.status !== 'failed' ? `<div class="inline-error">${icon('warn', 14)}<span>${esc(job.error)}</span></div>` : ''}
      </div>`;
    } else if (job && job.kind === 'download' && job.status === 'failed') {
      jobEl.innerHTML = '';
    } else {
      jobEl.innerHTML = '';
    }
  }

  // Model list
  const sig = JSON.stringify({
    models: models.map(m => [m.slug, m.downloaded, m.local_size_gb, m.kind, m.label]),
    job: job ? [job.kind, job.ref, job.status, job.ref && job.meta?.slug] : null,
    active: s.active_model || getWizard().model,
  });
  if (sig !== modelsSig) {
    modelsSig = sig;
    const current = s.active_model || getWizard().model;
    const busy = job && job.status === 'running';
    const listEl = root.querySelector('#model-list');
    if (!models.length) { listEl.innerHTML = '<div class="inline-empty">No models in the catalog.</div>'; return; }
    listEl.innerHTML = models.map((m, i) => {
      const isSelected = current === m.slug && m.downloaded;
      const isDownloading = downJob && job.status === 'running' && (job.meta?.slug === m.slug || job.ref === m.slug);
      let action = '';
      if (m.downloaded) {
        action = `<button class="btn ${isSelected ? 'btn-secondary' : 'btn-primary'} btn-sm" data-use-model="${esc(m.slug)}" data-label="${esc(m.label)}" ${isSelected ? 'aria-pressed="true"' : ''}>
          ${isSelected ? `${icon('check', 13)} Active model` : 'Use this model'}</button>
          <a class="btn btn-ghost btn-sm" href="#/playground/${esc(m.slug)}">${icon('chat', 13)} Chat</a>`;
      } else if (isDownloading) {
        action = `<span class="mono-tag"><span class="spinner sm"></span> downloading</span>`;
      } else {
        action = `<button class="btn btn-secondary btn-sm" data-download="${esc(m.repo)}" ${busy ? 'disabled title="Another job is running"' : ''}>${icon('download', 14)} Download</button>`;
      }
      return `<article class="model-card ${m.downloaded ? 'is-downloaded' : ''} ${isSelected ? 'is-selected' : ''}">
        <div class="model-index">${String(i + 1).padStart(2, '0')}</div>
        <div class="model-main">
          <div class="model-title-row">
            <h2>${esc(m.label)}</h2>
            ${isSelected ? '<span class="tag tag-lime">Active model</span>' : ''}
            ${m.kind === 'custom' ? '<span class="tag tag-amber">Custom repo</span>' : ''}
            ${m.downloaded ? (isSelected ? '' : '<span class="tag">On disk</span>') : '<span class="tag">Remote</span>'}
          </div>
          <div class="model-repo">${esc(m.repo || m.slug)}</div>
          <div class="model-specs">
            <span><i>Params</i>${esc(m.params || '—')}</span>
            <span><i>Quant</i>${esc(m.quant || '—')}</span>
            <span><i>Layers</i>${m.layers ? esc(m.layers) : '—'}</span>
            <span><i>Size</i>${m.downloaded ? esc(m.local_size_gb ?? '—') + ' GB local' : (m.size_gb ? '~' + esc(m.size_gb) + ' GB' : 'unknown')}</span>
          </div>
          <p class="model-note">${esc(m.note || '')}</p>
          ${isDownloading ? `<div class="progress slim"><span style="width:${Math.max(0, Math.min(100, Number(job.progress?.pct) || 0))}%"></span></div>` : ''}
        </div>
        <div class="model-actions">${action}</div>
      </article>`;
    }).join('');
  }
}

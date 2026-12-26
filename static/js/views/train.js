// Train: preflight plan + config, then live run with Loss and Brain tabs and replay.
import { api, getWizard, setWizard } from '../api.js';
import { icon, esc, toast, fmtLoss, fmtNum, fmtInt, fmtPct, fmtDuration, fmtClock, fmtDateTime, spinner, renderErrorPanel } from '../ui.js';
import { LossChart } from '../charts.js';
import { BrainRenderer, confidenceStripHtml } from '../brainview.js';

let root = null;
let ctxRef = null;

export function mount(el, ctx, params) {
  root = el; ctxRef = ctx;
  if (params?.runId) return mountRun(el, ctx, params.runId);
  return mountConfig(el, ctx);
}

// =====================================================================
// CONFIG MODE
// =====================================================================

function mountConfig(el, ctx) {
  let state = ctx.getState();
  let optsSig = '';
  let preflight = null;
  let planError = '';
  let planLoading = false;
  let planToken = 0;
  let debounce = null;
  let lastJobSig = '';
  let starting = false;

  el.innerHTML = `
    <div class="page-head">
      <div>
        <div class="eyebrow"><span class="eyebrow-rule"></span>TRAINING BENCH</div>
        <h1>Configure. Preflight. Burn.</h1>
        <p class="lede">LoRA fine-tuning runs through MLX on Apple silicon. Nothing starts until the preflight plan is clear: usable rows, masked prompt tokens, trainable parameters and memory.</p>
      </div>
    </div>
    <div id="train-banner"></div>
    <div class="train-config-grid">
      <section class="panel config-panel" aria-label="Training configuration">
        <div class="panel-head"><span class="mono-label">01 / RUN CONFIGURATION</span><span class="mono-tag">LORA · RANK 8 · SFT</span></div>
        <div class="panel-body">
          <form id="cfg-form" novalidate>
            <div class="form-grid">
              <div class="field span-2">
                <label for="cfg-model">Base model</label>
                <select class="select" id="cfg-model"></select>
                <p class="help">Only downloaded 4-bit MLX models. Manage them in Models.</p>
              </div>
              <div class="field span-2">
                <label for="cfg-dataset">Dataset</label>
                <select class="select" id="cfg-dataset"></select>
                <p class="help">A fresh 90/10 train/valid split is written into the run folder.</p>
              </div>
              <div class="field span-2">
                <div class="label-row"><label for="cfg-iters">Iterations</label><div class="preset-group" role="group" aria-label="Iteration presets">
                  <button type="button" class="preset" data-preset="40">40 · smoke</button>
                  <button type="button" class="preset" data-preset="60">60 · standard</button>
                  <button type="button" class="preset" data-preset="120">120 · longer</button>
                </div></div>
                <input class="input mono-input" id="cfg-iters" type="number" min="5" max="500" step="1" value="60" inputmode="numeric">
                <p class="help">Checkpoints + brain snapshots save every <span id="cfg-save-every">10</span> iterations (20 above 60).</p>
              </div>
              <div class="field">
                <label for="cfg-lr">Learning rate</label>
                <select class="select" id="cfg-lr">
                  <option value="0.00005">5e-5 · gentle</option>
                  <option value="0.0001" selected>1e-4 · default</option>
                  <option value="0.0002">2e-4 · faster</option>
                  <option value="0.0003">3e-4 · aggressive</option>
                </select>
              </div>
              <div class="field">
                <label for="cfg-layers">LoRA layers <span class="label-hint">last N layers</span></label>
                <input class="input mono-input" id="cfg-layers" type="number" min="1" max="36" step="1" value="8" inputmode="numeric">
              </div>
              <div class="field">
                <label for="cfg-batch">Batch size</label>
                <select class="select" id="cfg-batch">
                  <option value="1" selected>1 · safest on 16 GB</option>
                  <option value="2">2</option>
                  <option value="4">4 · more memory</option>
                </select>
              </div>
              <div class="field">
                <label for="cfg-maxseq">Max sequence length</label>
                <select class="select" id="cfg-maxseq">
                  <option value="256">256 tokens</option>
                  <option value="512" selected>512 tokens</option>
                  <option value="768">768 tokens</option>
                  <option value="1024">1024 tokens</option>
                </select>
              </div>
            </div>
            <div class="form-foot-note">${icon('info', 14)} <span>Prompt tokens are masked; loss is computed on assistant completions only. Adapters and checkpoints stay in <code>data/adapters/</code> and <code>data/runs/</code>.</span></div>
          </form>
        </div>
      </section>
      <div id="plan-wrap" class="plan-wrap" aria-live="polite"></div>
    </div>`;

  const $ = sel => el.querySelector(sel);
  const form = $('#cfg-form');

  function fillOptions(s) {
    const models = (s.models || []).filter(m => m.downloaded && m.kind !== 'fused');
    const datasets = s.datasets || [];
    const sig = JSON.stringify([models.map(m => [m.slug, m.label, m.layers]), datasets.map(d => [d.id, d.name, d.rows]), s.default_model]);
    if (sig === optsSig) return;
    optsSig = sig;
    const mSel = $('#cfg-model'), dSel = $('#cfg-dataset');
    const prevModel = mSel.value || getWizard().model || s.default_model;
    const prevDataset = dSel.value || getWizard().datasetId || 'sample-hardware-shop';
    mSel.innerHTML = models.length ? models.map(m => `<option value="${esc(m.slug)}">${esc(m.label)} · ${esc(m.params || '')} · ${m.layers || '?'} layers</option>`).join('') : '<option value="">No downloaded models</option>';
    dSel.innerHTML = datasets.length ? datasets.map(d => `<option value="${esc(d.id)}">${esc(d.name)} · ${fmtInt(d.rows)} rows${d.builtin ? ' · sample' : ''}</option>`).join('') : '<option value="">No datasets</option>';
    if (models.some(m => m.slug === prevModel)) mSel.value = prevModel;
    else if (models.length) mSel.value = models[0].slug;
    if (datasets.some(d => d.id === prevDataset)) dSel.value = prevDataset;
    else if (datasets.length) dSel.value = datasets[0].id;
    const selectedModel = models.find(m => m.slug === mSel.value);
    if (selectedModel?.layers) $('#cfg-layers').max = String(selectedModel.layers);
    if (selectedModel?.slug) setWizard({ model: selectedModel.slug });
    if (dSel.value) setWizard({ datasetId: dSel.value });
  }

  function collect() {
    return {
      model: $('#cfg-model').value,
      dataset_id: $('#cfg-dataset').value,
      iters: Number($('#cfg-iters').value),
      learning_rate: Number($('#cfg-lr').value),
      num_layers: Number($('#cfg-layers').value),
      batch_size: Number($('#cfg-batch').value),
      max_seq_length: Number($('#cfg-maxseq').value),
    };
  }

  function updateSaveHint() {
    const it = Number($('#cfg-iters').value) || 0;
    const se = it <= 60 ? 10 : 20;
    const hint = $('#cfg-save-every');
    if (hint) hint.textContent = String(se);
  }

  function renderBanner(s) {
    const job = s.job;
    const sig = job ? `${job.kind}:${job.ref}:${job.status}` : '';
    if (sig === lastJobSig) return;
    lastJobSig = sig;
    const b = $('#train-banner');
    if (job && job.status === 'running' && job.kind === 'train') {
      b.innerHTML = `<div class="job-banner running compact">
        <div class="job-banner-top"><div class="job-banner-title">${spinner()}<strong>${esc(job.label)} is training now</strong></div>
          <a class="btn btn-secondary btn-sm" href="#/train/${esc(job.ref)}">Open live run ${icon('arrow', 13)}</a></div>
        <div class="progress"><span style="width:${Math.max(0, Math.min(100, Number(job.progress?.pct) || 0))}%"></span></div>
        <div class="job-banner-foot"><span>${esc(job.progress?.detail || 'starting…')}</span></div>
      </div>`;
    } else if (job && job.status === 'running') {
      b.innerHTML = `<div class="job-banner compact"><div class="job-banner-top"><div class="job-banner-title">${spinner()}<strong>${esc(job.label)} is running</strong></div><span class="mono-tag">One job at a time — training unlocks when it finishes.</span></div></div>`;
    } else {
      b.innerHTML = '';
    }
  }

  async function runPreflight() {
    if (!root) return;
    const body = collect();
    if (!body.model || !body.dataset_id) {
      preflight = null; planLoading = false; planError = '';
      renderPlanError('Download a model and save a dataset first, then the preflight plan will appear here.');
      return;
    }
    const token = ++planToken;
    planLoading = true; planError = '';
    const wrap = $('#plan-wrap');
    if (!preflight) wrap.innerHTML = `<section class="panel plan-panel"><div class="panel-head"><span class="mono-label">02 / PREFLIGHT PLAN</span><span class="mono-tag">CHECKING…</span></div><div class="panel-body plan-loading">${spinner('Validating rows, tokenizer and memory budget…')}</div></section>`;
    else wrap.querySelector('.plan-panel')?.classList.add('refreshing');
    try {
      const plan = await api('/api/train/preflight', { method: 'POST', body });
      if (token !== planToken || !root) return;
      preflight = plan; planLoading = false; starting = false;
      renderPlan(plan);
    } catch (err) {
      if (token !== planToken || !root) return;
      preflight = null; planLoading = false; starting = false;
      planError = err.message;
      renderPlanError(err.message);
    }
  }

  function renderPlanError(msg) {
    const wrap = $('#plan-wrap');
    if (!wrap) return;
    wrap.innerHTML = `<section class="panel plan-panel"><div class="panel-head"><span class="mono-label">02 / PREFLIGHT PLAN</span><span class="tag tag-red">NOT READY</span></div><div class="panel-body"><div class="inline-error">${icon('warn', 15)}<span>${esc(msg)}</span></div><div class="plan-actions"><a class="btn btn-ghost btn-sm" href="#/models">Open Models</a><a class="btn btn-ghost btn-sm" href="#/datasets">Open Datasets</a></div></div></section>`;
  }

  function renderPlan(p) {
    const wrap = $('#plan-wrap');
    if (!wrap) return;
    const st = p.stats, tr = p.trainable, ram = p.ram, cfg = p.config;
    const ramPct = ram.available_gb ? Math.min(100, (ram.estimated_gb / ram.available_gb) * 100) : 0;
    const ready = p.can_start && !starting;
    wrap.innerHTML = `<section class="panel plan-panel ${p.can_start ? '' : 'blocked'}">
      <div class="panel-head">
        <div><span class="mono-label">02 / PREFLIGHT PLAN</span><h2 class="panel-title">${esc(p.model.label)} × ${esc(p.dataset.name)}</h2></div>
        <span class="tag ${p.can_start ? 'tag-lime' : 'tag-red'}">${p.can_start ? 'READY TO RUN' : 'BLOCKED'}</span>
      </div>
      <div class="panel-body">
        ${p.blocker ? `<div class="blocker">${icon('warn', 16)}<div><strong>Can't start yet</strong><p>${esc(p.blocker)}</p></div></div>` : ''}
        <div class="plan-grid">
          <div class="plan-cell"><span class="mono-label">VALID ROWS</span><b>${fmtInt(st.valid)}<small>/${fmtInt(st.rows_in)}</small></b><small>${st.oversized ? `${st.oversized} oversized dropped` : 'none oversized'}</small></div>
          <div class="plan-cell"><span class="mono-label">TRAIN / VALID</span><b>${fmtInt(st.train_rows)}<small> / ${fmtInt(st.valid_rows)}</small></b><small>90 / 10 split, seed 0</small></div>
          <div class="plan-cell"><span class="mono-label">EPOCHS</span><b>${Number(p.epochs).toFixed(2)}</b><small>${st.train_rows} rows · batch ${cfg.batch_size}</small></div>
          <div class="plan-cell"><span class="mono-label">TRAINABLE</span><b>${Number(tr.pct).toFixed(2)}<small>%</small></b><small>${fmtInt(tr.trainable)} params · rank ${tr.rank}</small></div>
          <div class="plan-cell span-2"><span class="mono-label">ESTIMATED MEMORY</span><b>${fmtNum(ram.estimated_gb, 2)}<small>GB / ${fmtNum(ram.available_gb, 1)} GB free</small></b>
            <div class="mini-meter"><span style="width:${ramPct.toFixed(1)}%"></span></div><small>weights ${ram.weights_gb} GB + activations estimate</small></div>
          <div class="plan-cell span-2"><span class="mono-label">CHECKPOINTS &amp; PROBES</span><b>${cfg.iters} iters <small>· save every ${cfg.save_every}</small></b><small>${Math.floor(cfg.iters / cfg.save_every)} checkpoints → real brain snapshots · ${cfg.steps_per_report > 0 ? `loss logged every ${cfg.steps_per_report} iters` : ''}</small></div>
        </div>
        <div class="plan-rules">
          <span>${icon('check', 12)} prompt tokens masked</span>
          <span>${icon('check', 12)} completion tokens trained</span>
          <span>${icon('check', 12)} valid loss every ${cfg.steps_per_eval} iters</span>
          <span>${icon('check', 12)} ${tr.trained_layers} LoRA layers</span>
        </div>
        ${p.warnings?.length ? `<div class="plan-warnings">${p.warnings.map(w => `<div>${icon('warn', 14)}<span>${esc(w)}</span></div>`).join('')}</div>` : ''}
        <div class="plan-samples">
          <div class="plan-subhead"><span class="mono-label">SAMPLE ROWS · WHAT IS MASKED VS TRAINED</span><span class="mono-tag">first ${p.samples.length} usable rows</span></div>
          ${p.samples.map((sm, i) => `<div class="plan-sample">
            <div class="ps-idx">${String(i + 1).padStart(2, '0')}</div>
            <div class="ps-col masked"><span class="fp-tag">MASKED · PROMPT</span><p>${esc(sm.masked)}</p></div>
            <div class="ps-col trained"><span class="fp-tag lime">TRAINED · COMPLETION</span><p>${esc(sm.trained)}</p></div>
          </div>`).join('')}
        </div>
        <div class="plan-actions">
          <button class="btn btn-primary btn-lg" id="start-train" data-start-train ${ready ? '' : 'disabled'}>${starting ? spinner('Starting…') : `${icon('play', 14)} Start training`}</button>
          ${!p.can_start && p.blocker ? `<span class="plan-block-note">${esc(p.blocker)}</span>` : `<span class="plan-block-note">${{ 40: '~8–15 seconds on M5', 60: '~12–20 seconds on M5', 120: '~25–40 seconds on M5' }[cfg.iters] || `${cfg.iters} iterations on this Mac`} · runs in the background</span>`}
        </div>
      </div>
    </section>`;
    wrap.querySelector('[data-start-train]')?.addEventListener('click', startTraining);
  }

  async function startTraining() {
    if (starting || !preflight?.can_start) return;
    starting = true;
    const wrap = $('#plan-wrap');
    const btn = wrap.querySelector('[data-start-train]');
    if (btn) { btn.disabled = true; btn.innerHTML = spinner('Starting…'); }
    try {
      const body = collect();
      const res = await api('/api/train/start', { method: 'POST', body });
      toast('Run created. Loss and brain views are live.', 'success', `${res.run.id} started`);
      await ctx.refresh(true);
      ctx.navigate(`#/train/${res.run.id}`);
    } catch (err) {
      starting = false;
      toast(err.message, 'error', 'Training not started');
      if (btn) { btn.disabled = false; btn.innerHTML = `${icon('play', 14)} Start training`; }
      runPreflight();
    }
  }

  const onFieldChange = () => {
    updateSaveHint();
    const m = $('#cfg-model').value, d = $('#cfg-dataset').value;
    if (m || d) setWizard({ ...(m ? { model: m } : {}), ...(d ? { datasetId: d } : {}) });
    preflight = preflight; // keep old plan visible while refreshing
    clearTimeout(debounce);
    debounce = setTimeout(runPreflight, 280);
  };
  form.addEventListener('change', onFieldChange);
  form.addEventListener('input', onFieldChange);
  form.addEventListener('submit', e => e.preventDefault());
  form.querySelectorAll('[data-preset]').forEach(btn => btn.addEventListener('click', () => {
    $('#cfg-iters').value = btn.dataset.preset;
    onFieldChange();
  }));

  fillOptions(state);
  updateSaveHint();
  lastJobSig = state.job && state.job.kind === 'train' && state.job.status === 'running' ? `${state.job.kind}:${state.job.ref}:${state.job.status}` : '';
  renderBanner(state);
  runPreflight();
  let depSig = JSON.stringify([state.job ? [state.job.kind, state.job.ref, state.job.status] : null, state.default_model, (state.datasets || []).map(d => d.id), (state.models || []).filter(m => m.downloaded).map(m => m.slug)]);

  return {
    update(s) {
      if (!root) return;
      state = s;
      fillOptions(s);
      renderBanner(s);
      // Preflight depends on busy state and dataset/model lists; refresh when they change.
      const nextDepSig = JSON.stringify([s.job ? [s.job.kind, s.job.ref, s.job.status] : null, s.default_model, (s.datasets || []).map(d => d.id), (s.models || []).filter(m => m.downloaded).map(m => m.slug)]);
      if (nextDepSig !== depSig) {
        depSig = nextDepSig;
        clearTimeout(debounce);
        debounce = setTimeout(runPreflight, 120);
      }
    },
    destroy() {
      clearTimeout(debounce);
      planToken++;
      root = null;
    },
  };
}

// =====================================================================
// RUN MODE (live + replay)
// =====================================================================

function runShell() {
  return `
    <div id="run-head"></div>
    <div id="run-stats"></div>
    <div id="run-verdict"></div>
    <div class="run-tabs" role="tablist" aria-label="Run views">
      <button class="run-tab active" id="tabbtn-loss" role="tab" aria-selected="true" aria-controls="run-panel-loss" data-tab="loss">
        ${icon('train', 15)} <span>Loss</span> <span class="tab-count" id="tab-loss-count">0</span>
      </button>
      <button class="run-tab" id="tabbtn-brain" role="tab" aria-selected="false" aria-controls="run-panel-brain" data-tab="brain">
        ${icon('brain', 15)} <span>Brain</span> <span class="tab-count" id="tab-brain-count">0</span>
        <span class="tab-live-dot" id="tab-brain-live" hidden></span>
      </button>
      <span class="run-tabs-note mono-tag" id="run-tabs-note"></span>
    </div>
    <div id="run-panel-loss" class="tab-panel" role="tabpanel" aria-labelledby="tabbtn-loss">
      <section class="panel chart-panel">
        <div class="panel-head">
          <div><span class="mono-label">LOSS CURVE</span><h3 class="panel-title">Training vs validation loss</h3></div>
          <div class="chart-legend">
            <span><i class="lg-line lime"></i>TRAIN</span>
            <span><i class="lg-line amber dashed"></i>VALID</span>
            <span class="mono-tag">RAW MLX LOGS</span>
          </div>
        </div>
        <div class="panel-body">
          <div class="chart-wrap"><canvas id="loss-canvas" aria-label="Training and validation loss chart"></canvas><div class="chart-tooltip" id="loss-tooltip" hidden></div></div>
          <div class="loss-summary" id="loss-summary"></div>
        </div>
      </section>
      <section class="panel log-panel">
        <div class="panel-head"><span class="mono-label">TRAINING LOG</span><span class="mono-tag" id="log-count">0 TICKS</span></div>
        <div class="log-console" id="run-log" aria-label="Training log"></div>
      </section>
    </div>
    <div id="run-panel-brain" class="tab-panel" role="tabpanel" aria-labelledby="tabbtn-brain" hidden>
      <section class="panel brain-panel">
        <div class="panel-head">
          <div><span class="mono-label">BRAIN PROJECTION</span><h3 class="panel-title">LoRA weight delta · layer × module</h3></div>
          <div class="brain-head-right"><span class="mono-tag" id="brain-step-label">STEP —</span><span class="tag" id="brain-mode-tag">REPLAY</span></div>
        </div>
        <div class="brain-canvas-wrap">
          <canvas id="brain-canvas" aria-label="Brain projection: layer by LoRA module weight change graph"></canvas>
          <div class="chart-tooltip" id="brain-tooltip" hidden></div>
        </div>
        <div class="brain-controls">
          <div class="snap-steps" id="brain-steps" role="tablist" aria-label="Real checkpoint snapshots"></div>
          <button class="btn btn-ghost btn-sm" id="brain-latest" type="button" hidden>${icon('arrow', 13)} Jump to latest</button>
        </div>
        <div class="brain-honesty" id="brain-honesty"></div>
        <div class="brain-legend" aria-label="Legend">
          <span class="lg-item"><i class="hex low"></i><i class="hex mid"></i><i class="hex high"></i> node size + brightness = normalized Δ norm</span>
          <span class="lg-item"><i class="lg-ring"></i> peak module</span>
          <span class="lg-item"><i class="lg-edge"></i> architecture wiring</span>
          <span class="lg-item"><i class="lg-pulse"></i> pulse = real log tick</span>
        </div>
      </section>
      <section class="panel conf-panel" aria-label="Confidence strip">
        <div class="panel-head"><span class="mono-label">CONFIDENCE STRIP</span><span class="mono-tag">FIXED PROMPT · REAL FORWARD PASS · TOP-5 NEXT TOKEN</span></div>
        <div class="panel-body" id="conf-body"></div>
      </section>
    </div>`;
}

function mountRun(el, ctx, runId) {
  let run = null, brain = null;
  let destroyed = false, timer = null, inFlight = false, again = false;
  let activeTab = 'loss';
  let brainIndex = 0, autoFollow = true;
  let lastBrainSig = '', lastHeadSig = '', lastMetricsSig = '', lastJobSig = '';
  let lastTrainLen = 0, lastSnapCount = 0, firstBrain = true;
  let chart = null, renderer = null;

  el.innerHTML = runShell();
  const $ = sel => el.querySelector(sel);
  chart = new LossChart($('#loss-canvas'), $('#loss-tooltip'));
  renderer = new BrainRenderer($('#brain-canvas'), $('#brain-tooltip'));
  // Panel is hidden at init; make sure it measures once shown.
  renderer.resize();

  // --- event delegation ---
  el.addEventListener('click', async e => {
    const tab = e.target.closest('[data-tab]');
    if (tab) { switchTab(tab.dataset.tab); return; }
    const snapBtn = e.target.closest('[data-snap-index]');
    if (snapBtn) {
      const snaps = brain?.snapshots || [];
      const idx = Number(snapBtn.dataset.snapIndex);
      if (idx >= 0 && idx < snaps.length) {
        brainIndex = idx;
        autoFollow = idx === snaps.length - 1;
        renderBrain(true, true);
      }
      return;
    }
    if (e.target.closest('#brain-latest')) {
      autoFollow = true;
      brainIndex = Math.max(0, (brain?.snapshots || []).length - 1);
      renderBrain(true, true);
      return;
    }
    if (e.target.closest('[data-run-stop]')) {
      const btn = e.target.closest('[data-run-stop]');
      btn.disabled = true; btn.innerHTML = spinner('Stopping…');
      try { await api('/api/job/stop', { method: 'POST' }); toast('Stop requested — last saved checkpoint will be kept.', 'info'); await ctx.refresh(true); schedule(300); }
      catch (err) { toast(err.message, 'error'); btn.disabled = false; }
      return;
    }
    if (e.target.closest('[data-run-fuse]')) {
      const btn = e.target.closest('[data-run-fuse]');
      btn.disabled = true; btn.innerHTML = spinner('Fusing…');
      try { await api(`/api/runs/${encodeURIComponent(runId)}/fuse`, { method: 'POST' }); toast('Fusing adapter into base weights…', 'info', 'Fuse started'); await ctx.refresh(true); schedule(200); }
      catch (err) { toast(err.message, 'error', 'Fuse not started'); btn.disabled = false; renderRun(true); }
    }
  });

  function switchTab(tab) {
    activeTab = tab;
    el.querySelectorAll('.run-tab').forEach(b => {
      const on = b.dataset.tab === tab;
      b.classList.toggle('active', on);
      b.setAttribute('aria-selected', String(on));
    });
    $('#run-panel-loss').hidden = tab !== 'loss';
    $('#run-panel-brain').hidden = tab !== 'brain';
    if (tab === 'brain') {
      requestAnimationFrame(() => { if (!destroyed) { renderer.resize(); renderBrain(true); } });
    } else {
      requestAnimationFrame(() => { if (!destroyed) { chart.resize(); chart.draw(); } });
    }
  }

  function schedule(delay) {
    clearTimeout(timer);
    timer = setTimeout(fetchRun, delay);
  }

  async function fetchRun() {
    if (destroyed) return;
    if (inFlight) { again = true; return; }
    inFlight = true;
    try {
      const [r, b] = await Promise.all([
        api(`/api/runs/${encodeURIComponent(runId)}`),
        api(`/api/runs/${encodeURIComponent(runId)}/brain`),
      ]);
      if (destroyed) return;
      run = r; brain = b;
      renderRun();
      const job = ctx.getState()?.job;
      const live = run.status === 'running' || run.status === 'queued' || (job && job.kind === 'train' && job.ref === runId && job.status === 'running');
      schedule(live ? 800 : 2500);
    } catch (err) {
      if (destroyed) return;
      if (!run) {
        $('#run-head').innerHTML = '';
        $('#run-stats').innerHTML = '';
        const v = $('#run-verdict');
        renderErrorPanel(v, err.message || 'Could not load run', () => fetchRun());
        schedule(2500);
      } else {
        schedule(2500);
      }
    } finally {
      inFlight = false;
      if (again && !destroyed) { again = false; schedule(60); }
    }
  }

  // ---------- renderers ----------

  function renderRun(force = false) {
    if (!run) return;
    renderHead(force);
    renderStatsAndVerdict();
    renderLoss();
    renderBrain(false);
  }

  function renderHead(force = false) {
    const job = ctx.getState()?.job;
    const trainJobLive = job && job.kind === 'train' && job.ref === runId && job.status === 'running';
    const fuseJobLive = job && job.kind === 'fuse' && job.ref === runId && job.status === 'running';
    const sig = JSON.stringify([run.status, run.error, run.adapter_exists, run.fused_exists, run.fused_path, trainJobLive, fuseJobLive, run.verdict?.label, run.iters, job?.kind === 'train' && job?.ref === runId ? job.status : null]);
    if (!force && sig === lastHeadSig) return;
    lastHeadSig = sig;
    const running = run.status === 'running' || run.status === 'queued';
    const canEval = run.adapter_exists && !running;
    let actions = '';
    if (running) {
      actions += trainJobLive || job?.kind === 'train' && job?.ref === runId && job?.status === 'running'
        ? `<button class="btn btn-danger" data-run-stop>${icon('stop', 13)} Stop training</button>`
        : `<button class="btn btn-danger" disabled>${spinner('Stopping…')}</button>`;
    } else if (run.status === 'done' || run.status === 'stopped') {
      if (canEval) actions += `<a class="btn btn-primary" href="#/evaluate/${esc(run.id)}">${icon('evaluate', 14)} Evaluate base vs adapter</a>`;
      if (run.fused_exists) actions += `<a class="btn btn-secondary" href="#/export/${esc(run.id)}">${icon('export', 14)} Open API console</a>`;
      else if (canEval) actions += `<button class="btn btn-secondary" data-run-fuse ${fuseJobLive ? 'disabled' : ''}>${fuseJobLive ? spinner('Fusing…') : `${icon('export', 14)} Fuse adapter`}</button>`;
    }
    const statusMap = { running: 'status-running', done: 'status-done', failed: 'status-failed', stopped: 'status-stopped', queued: 'status-queued' };
    const stLabel = String(run.status || '').toUpperCase();
    $('#run-head').innerHTML = `
      <div class="run-head">
        <div class="run-head-main">
          <a class="back-link" href="#/runs">${icon('arrow', 13, 'flip')} All runs</a>
          <div class="run-title-row">
            <h1>${esc(run.id)}</h1>
            <span class="status-chip ${statusMap[run.status] || ''}"><i></i>${esc(stLabel)}</span>
            ${run.resumed_from ? `<span class="tag">RESUMED FROM ${esc(run.resumed_from)}</span>` : ''}
          </div>
          <div class="run-tags">
            <span class="tag tag-lime">LORA</span>
            <span class="tag">${esc(run.model_slug)}</span>
            <span class="tag">${esc(run.dataset_name || run.dataset_id)}</span>
            <span class="mono-tag">${run.iters} iters · ${run.num_layers} layers · lr ${run.lr} · batch ${run.batch_size} · seq ${run.max_seq_length}</span>
          </div>
        </div>
        <div class="run-head-actions">${actions}</div>
      </div>`;
  }

  function renderStatsAndVerdict() {
    if (!run) return;
    const m = run.metrics || { train: [], valid: [], logs: [] };
    const train = m.train || [], valid = m.valid || [];
    const lastT = train[train.length - 1], lastV = valid[valid.length - 1];
    const initT = train[0], initV = valid[0];
    const running = run.status === 'running' || run.status === 'queued';
    const iter = lastT ? lastT[0] : 0;
    const pct = Math.min(100, (iter / Math.max(1, run.iters)) * 100);
    const statusMap = { running: 'status-running', done: 'status-done', failed: 'status-failed', stopped: 'status-stopped', queued: 'status-queued' };
    const elapsed = run.duration_s ?? (run.started_at ? (Date.now() / 1000 - run.started_at) : null);
    $('#run-stats').innerHTML = `
      <div class="run-progress-row">
        <div class="progress grow"><span style="width:${pct.toFixed(1)}%"></span></div>
        <span class="mono-tag">${iter} / ${run.iters} ITERS · SAVE EVERY ${run.save_every || run.config?.save_every || '—'} · ${esc(String(run.status).toUpperCase())}</span>
      </div>
      <div class="stat-grid">
        <div class="stat-tile"><span class="mono-label">TRAIN LOSS</span><b class="lime">${fmtLoss(lastT?.[1])}</b><small>${initT ? `first ${fmtLoss(initT[1])} → Δ ${lastT && initT && initT[1] ? (((lastT[1] - initT[1]) / initT[1]) * 100).toFixed(1) : '—'}%` : 'waiting for first log tick'}</small></div>
        <div class="stat-tile"><span class="mono-label">VALID LOSS</span><b class="amber">${fmtLoss(lastV?.[1])}</b><small>${initV ? `first ${fmtLoss(initV[1])} · ${valid.length} eval${valid.length === 1 ? '' : 's'}` : 'waiting for first eval'}</small></div>
        <div class="stat-tile"><span class="mono-label">SPEED</span><b>${lastT ? fmtNum(lastT[2], 0) : '—'}<small class="unit"> tok/s</small></b><small>${lastT ? `${fmtNum(lastT[3], 2)} GB peak` : 'MLX · Apple silicon'}</small></div>
        <div class="stat-tile"><span class="mono-label">ITERATION</span><b>${iter}<small class="unit"> / ${run.iters}</small></b><small>${run.trainable_pct ? `${Number(run.trainable_pct).toFixed(2)}% trainable` : `${run.config?.num_layers || run.num_layers} LoRA layers`}</small></div>
      </div>
      <div class="run-meta-strip">
        <span><i class="mono-label">PEAK MEM</i>${lastT ? `${fmtNum(lastT[3], 2)} GB` : '—'}</span>
        <span><i class="mono-label">TRAINABLE</i>${run.trainable_pct ? `${Number(run.trainable_pct).toFixed(2)}%` : '—'}${run.trainable_params ? ` · ${fmtInt(run.trainable_params)}` : ''}</span>
        <span><i class="mono-label">ELAPSED</i>${running ? fmtDuration(elapsed) + '…' : fmtDuration(elapsed)}</span>
        <span><i class="mono-label">CHECKPOINTS</i>${(run.checkpoints || []).length}</span>
        <span><i class="mono-label">DATASET</i>${fmtInt(run.config?.train_rows || 0)} train / ${fmtInt(run.config?.valid_rows || 0)} valid</span>
      </div>`;

    const v = run.verdict;
    let vHtml = '';
    if (run.status === 'failed') {
      vHtml = `<div class="verdict-banner failed">${icon('warn', 18)}<div><strong>Run failed</strong><p>${esc(run.error || 'Training process failed.')}</p></div></div>`;
    } else if (v) {
      const cls = v.code === 'improved' ? 'good' : v.code === 'worse' || v.code === 'overfitting' ? 'warn' : 'neutral';
      const ico = v.code === 'improved' ? 'check' : 'warn';
      vHtml = `<div class="verdict-banner ${cls}">
        <span class="verdict-ic">${icon(ico, 18)}</span>
        <div class="verdict-main"><span class="mono-label">TRAIN VERDICT</span><strong>${esc(v.label || v.code)}</strong></div>
        <div class="verdict-stats">
          <span><i>TRAIN</i>${fmtLoss(v.initial_train_loss)} → ${fmtLoss(v.final_train_loss)}</span>
          <span><i>VALID</i>${fmtLoss(v.initial_val_loss)} → ${fmtLoss(v.final_val_loss)}</span>
          <span><i>CHANGE</i>${v.improvement_pct !== null && v.improvement_pct !== undefined ? `${v.improvement_pct > 0 ? '−' : '+'}${Math.abs(v.improvement_pct).toFixed(1)}%` : '—'}</span>
        </div>
      </div>`;
    } else if (run.status === 'stopped') {
      vHtml = `<div class="verdict-banner neutral">${icon('info', 18)}<div><strong>Stopped before completion</strong><p>Last saved checkpoint and its adapter were kept. Verdict is computed only for finished runs.</p></div></div>`;
    } else if (running) {
      vHtml = `<div class="verdict-banner live">${spinner()}<div><strong>Training live</strong><p>The verdict — still improving, converged, overfitting, or worse — is computed from real train/valid loss once the run finishes.</p></div></div>`;
    }
    $('#run-verdict').innerHTML = vHtml;
  }

  function renderLoss() {
    if (!run) return;
    const m = run.metrics || { train: [], valid: [], logs: [] };
    const train = m.train || [], valid = m.valid || [], logs = m.logs || [];
    const msig = JSON.stringify([train.length, train[train.length - 1], valid.length, valid[valid.length - 1]]);
    if (msig !== lastMetricsSig) {
      lastMetricsSig = msig;
      chart.setData(train, valid);
      const t0 = train[0], t1 = train[train.length - 1], v0 = valid[0], v1 = valid[valid.length - 1];
      $('#loss-summary').innerHTML = `
        <div><span class="mono-label">TRAIN LOSS</span><b>${fmtLoss(t0?.[1])} <span class="arrow-sep">→</span> <em class="lime">${fmtLoss(t1?.[1])}</em></b></div>
        <div><span class="mono-label">VALID LOSS</span><b>${fmtLoss(v0?.[1])} <span class="arrow-sep">→</span> <em class="amber">${fmtLoss(v1?.[1])}</em></b></div>
        <div><span class="mono-label">LOGGED POINTS</span><b>${train.length} train · ${valid.length} valid</b></div>
        <div><span class="mono-label">CHECKPOINTS ON DISK</span><b>${(run.checkpoints || []).length ? run.checkpoints.map(c => c.replace('step_', '').replace('.safetensors', '')).join(' · ') : 'none yet'}</b></div>`;
    }
    const logSig = logs.length + '|' + (logs[logs.length - 1] || '');
    const logEl = $('#run-log');
    if (logEl.dataset.sig !== logSig) {
      const box = logEl;
      const near = box.scrollHeight - box.scrollTop - box.clientHeight < 80;
      box.dataset.sig = logSig;
      box.innerHTML = logs.length ? logs.map((l, i) => `<div class="log-line"><span class="log-n">${String(i + 1).padStart(3, '0')}</span><span>${highlightLog(l)}</span></div>`).join('') : `<div class="log-empty">${run.status === 'queued' || run.status === 'running' ? 'Waiting for the first real log tick from MLX…' : 'No training log was recorded for this run.'}</div>`;
      if (near) box.scrollTop = box.scrollHeight;
      $('#log-count').textContent = `${logs.length} TICKS`;
    }
    $('#tab-loss-count').textContent = String(train.length);
  }

  function highlightLog(line) {
    return esc(line)
      .replace(/(loss\s+)([\d.]+)/gi, '$1<span class="log-loss">$2</span>')
      .replace(/(iter\s+\d+\/\d+)/gi, '<span class="log-iter">$1</span>')
      .replace(/([\d.]+ tok\/s)/gi, '<span class="log-tok">$1</span>');
  }

  function renderBrain(force = false, pulseOnSelect = false) {
    if (!run) return;
    const snaps = brain?.snapshots || [];
    const lastSnap = snaps[snaps.length - 1];
    const bSig = JSON.stringify([
      (snaps || []).map(s => [s.step, s.max_norm, s.probs ? 1 : 0]),
      brain?.base_probs ? brain.base_probs.map(p => p.prob) : null,
      brain?.probe_prompt, brain?.layers, brain?.trained_layers, brain?.total_modules, brain?.trained_modules,
      run.status, autoFollow, brainIndex, run.iters,
    ]);
    if (!force && bSig === lastBrainSig) return;
    lastBrainSig = bSig;

    const running = run.status === 'running' || run.status === 'queued';
    const modeTag = $('#brain-mode-tag');
    modeTag.textContent = running ? 'LIVE' : 'SAVED REPLAY';
    modeTag.className = `tag ${running ? 'tag-lime live-tag' : ''}`;

    if (!snaps.length) {
      brainIndex = 0;
      renderer.setData(brain || { snapshots: [] }, 0);
      $('#brain-step-label').textContent = running ? 'WAITING FOR FIRST CHECKPOINT' : 'NO CHECKPOINTS';
      const saveEvery = run.save_every || run.config?.save_every || 10;
      $('#brain-steps').innerHTML = `<span class="snap-empty">${running ? `First real snapshot saves at iteration ${Math.min(saveEvery, run.iters)}. Nodes appear from actual adapter weights.` : 'No checkpoints were saved for this run.'}</span>`;
      $('#brain-latest').hidden = true;
      renderHonesty(null);
      $('#conf-body').innerHTML = confidenceStripHtml(brain || {}, null);
      $('#tab-brain-count').textContent = '0';
      const liveDot = $('#tab-brain-live'); if (liveDot) liveDot.hidden = !running;
      return;
    }

    if (autoFollow) brainIndex = snaps.length - 1;
    brainIndex = Math.max(0, Math.min(snaps.length - 1, brainIndex));
    const snap = snaps[brainIndex];
    renderer.setData(brain, brainIndex);

    $('#brain-step-label').textContent = `STEP ${snap.step} / ${run.iters} · ${fmtClock(snap.ts)}`;
    $('#brain-steps').innerHTML = snaps.map((s, i) => `
      <button class="snap-chip ${i === brainIndex ? 'active' : ''} ${s.probs ? 'has-probs' : ''}" role="tab" aria-selected="${i === brainIndex}" data-snap-index="${i}" title="Checkpoint at iteration ${s.step}${s.probs ? ' · with probed next-token distribution' : ''}">
        <span class="snap-step">STEP ${String(s.step).padStart(2, '0')}</span>
        <span class="snap-meta">${fmtClock(s.ts)}${s.probs ? ' · PROBED' : ''}</span>
      </button>`).join('');
    $('#brain-latest').hidden = autoFollow || snaps.length < 2;
    renderHonesty(snap);
    $('#conf-body').innerHTML = confidenceStripHtml(brain, snap);
    $('#tab-brain-count').textContent = String(snaps.length);
    const liveDot = $('#tab-brain-live'); if (liveDot) liveDot.hidden = !running;

    // Real-event pulses: new checkpoint or user stepping through saved checkpoints.
    if (!firstBrain) {
      if (snaps.length > lastSnapCount) renderer.pulse();
      else if (pulseOnSelect) renderer.pulse();
    }
    firstBrain = false;
    lastSnapCount = snaps.length;
  }

  function renderHonesty(snap) {
    const layersTotal = brain?.layers || run.brain_meta?.layers || 24;
    const modsTotal = brain?.total_modules || run.brain_meta?.total_modules || layersTotal * 7;
    const sampledLayers = snap ? new Set((snap.deltas || []).map(d => d.layer)).size : (brain?.trained_layers?.length || run.brain_meta?.trained_layers?.length || run.config?.num_layers || 0);
    const sampledMods = snap ? (snap.deltas || []).length : (brain?.trained_modules || run.brain_meta?.trained_modules || sampledLayers * 7);
    const snaps = brain?.snapshots || [];
    const last = snaps[snaps.length - 1];
    const ckptText = last ? `LAST CHECKPOINT · step ${last.step} · ${fmtDateTime(last.ts)}` : (run.status === 'running' || run.status === 'queued' ? 'NO CHECKPOINT SAVED YET' : 'NO CHECKPOINT SAVED');
    $('#brain-honesty').innerHTML = `
      <span class="honesty-ic">${icon('info', 15)}</span>
      <p><strong>Real signals:</strong> adapter weight change, next-token probabilities. <strong>Sampling:</strong> ${sampledLayers} of ${layersTotal} layers, ${sampledMods} of ${modsTotal} modules. <strong>Not a literal brain.</strong></p>
      <span class="honesty-ts mono-tag">${esc(ckptText)}</span>`;
  }

  // App-level state updates: refresh immediately when our run's job changes.
  function onState(s) {
    if (!run) return;
    const job = s.job;
    const jsig = JSON.stringify([job ? [job.kind, job.ref, job.status, job.progress?.iteration, job.progress?.pct] : null, s.runs.find(r => r.id === runId)?.fused_path]);
    if (jsig !== lastJobSig) {
      lastJobSig = jsig;
      if (job && job.ref === runId && job.kind === 'train' && job.status === 'running' && job.progress?.iteration > lastTrainLen) {
        lastTrainLen = job.progress.iteration;
        renderer.pulse();
      }
      if (job && job.ref === runId && (job.kind === 'fuse' || job.kind === 'train')) schedule(120);
    }
    renderHead();
  }

  fetchRun();

  return {
    update: s => { try { onState(s); } catch (e) { console.error(e); } },
    destroy() {
      destroyed = true;
      clearTimeout(timer);
      chart?.destroy();
      renderer?.destroy();
      root = null;
    },
  };
}

// Train: method picker, basics + collapsible Advanced, live preflight plan, then live run view.
import { api, getWizard, setWizard } from '../api.js';
import { icon, esc, toast, fmtLoss, fmtNum, fmtInt, fmtDuration, fmtClock, fmtDateTime, fmtBytes, spinner, renderErrorPanel, copyText, confirmDialog, helpDot } from '../ui.js';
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

const RECOMMENDED = {
  method: 'sft',
  epochs: 3,
  batch_size: 1,
  max_seq_length: 512,
  learning_rate: 0.0001,
  rank: 8,
  dropout: 0,
  lr_schedule: 'constant',
  warmup: 0,
  grad_accumulation_steps: 1,
  save_every: 0,
  seed: 0,
};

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
  let methodId = 'sft';
  let stateRefModels = [];

  el.innerHTML = `
    <div class="page-head">
      <div>
        <div class="eyebrow">Train</div>
        <h2 class="page-title">Train on this Mac</h2>
        <p class="lede">Pick a method, base model and dataset. Crucible validates the rows, estimates memory and time before anything starts, then runs LoRA training through MLX in the background.</p>
      </div>
    </div>
    <div id="train-banner"></div>
    <div class="train-config-grid">
      <section class="panel config-panel" aria-label="Training configuration">
        <div class="panel-head">
          <div><span class="section-label">Run settings</span></div>
          <button class="btn btn-ghost btn-sm" id="cfg-recommended" type="button" title="Reset to safe defaults">${icon('wand', 13)} Recommended</button>
        </div>
        <div class="panel-body">
          <form id="cfg-form" novalidate>
            <div class="field" style="margin-bottom:14px">
              <span class="setting-label"><label>Training method</label>${helpDot('method', state.help, 'Training method')}</span>
              <div class="method-grid" id="cfg-methods" role="radiogroup" aria-label="Training method"></div>
              <p class="help" id="method-note"></p>
            </div>

            <div class="form-grid">
              <div class="field span-2">
                <label class="setting-label" for="cfg-model">Base model ${helpDot('model', state.help, 'Base model')}</label>
                <select class="select" id="cfg-model"></select>
              </div>
              <div class="field span-2">
                <label class="setting-label" for="cfg-dataset">Dataset ${helpDot('dataset', state.help, 'Dataset')}</label>
                <select class="select" id="cfg-dataset"></select>
              </div>
              <div class="field">
                <label class="setting-label" for="cfg-epochs">Epochs ${helpDot('epochs', state.help, 'Epochs')}</label>
                <input class="input mono-input" id="cfg-epochs" type="number" min="0.5" max="50" step="0.5" value="3" inputmode="decimal">
                <span class="label-hint">← converted to iterations automatically</span>
              </div>
              <div class="field">
                <label class="setting-label" for="cfg-batch">Batch size ${helpDot('batch_size', state.help, 'Batch size')}</label>
                <select class="select" id="cfg-batch">
                  <option value="1" selected>1 · safest on 16 GB</option>
                  <option value="2">2</option>
                  <option value="4">4 · more memory</option>
                  <option value="8">8 · plenty of RAM only</option>
                </select>
              </div>
            </div>

            <div class="adv-section">
              <button class="adv-toggle" type="button" id="cfg-adv-toggle" aria-expanded="false" aria-controls="cfg-adv-body">Advanced settings ${icon('chevron', 14)}</button>
              <div class="adv-body" id="cfg-adv-body" hidden>
                <div class="form-grid">
                  <div class="field">
                    <label class="setting-label" for="cfg-lr">Learning rate ${helpDot('learning_rate', state.help, 'Learning rate')}</label>
                    <select class="select" id="cfg-lr">
                      <option value="0.00005">5e-5 · gentle</option>
                      <option value="0.0001" selected>1e-4 · default</option>
                      <option value="0.0002">2e-4 · faster</option>
                      <option value="0.0003">3e-4 · aggressive</option>
                    </select>
                  </div>
                  <div class="field">
                    <label class="setting-label" for="cfg-rank">LoRA rank ${helpDot('rank', state.help, 'LoRA rank')}</label>
                    <select class="select" id="cfg-rank">
                      <option value="8" selected>8 · light, fast</option>
                      <option value="16">16 · more capacity</option>
                      <option value="32">32 · largest adapter</option>
                      <option value="64">64 · experimental</option>
                    </select>
                  </div>
                  <div class="field">
                    <label class="setting-label" for="cfg-dropout">LoRA dropout ${helpDot('dropout', state.help, 'LoRA dropout')}</label>
                    <input class="input mono-input" id="cfg-dropout" type="number" min="0" max="0.5" step="0.01" value="0" inputmode="decimal">
                  </div>
                  <div class="field">
                    <label class="setting-label" for="cfg-lr-schedule">LR schedule ${helpDot('lr_schedule', state.help, 'LR schedule')}</label>
                    <select class="select" id="cfg-lr-schedule">
                      <option value="constant" selected>Constant</option>
                      <option value="cosine">Cosine decay</option>
                      <option value="linear">Linear decay</option>
                    </select>
                  </div>
                  <div class="field">
                    <label class="setting-label" for="cfg-warmup">Warmup steps ${helpDot('warmup', state.help, 'Warmup steps')}</label>
                    <input class="input mono-input" id="cfg-warmup" type="number" min="0" max="500" step="1" value="0" inputmode="numeric">
                  </div>
                  <div class="field">
                    <label class="setting-label" for="cfg-grad">Gradient accumulation ${helpDot('grad_accumulation_steps', state.help, 'Gradient accumulation')}</label>
                    <select class="select" id="cfg-grad">
                      <option value="1" selected>1 · update every batch</option>
                      <option value="2">2</option>
                      <option value="4">4</option>
                      <option value="8">8</option>
                    </select>
                  </div>
                  <div class="field">
                    <label class="setting-label" for="cfg-maxseq">Max sequence length ${helpDot('max_seq_length', state.help, 'Max sequence length')}</label>
                    <select class="select" id="cfg-maxseq">
                      <option value="256">256 tokens</option>
                      <option value="512" selected>512 tokens</option>
                      <option value="768">768 tokens</option>
                      <option value="1024">1024 tokens</option>
                      <option value="2048">2048 tokens</option>
                    </select>
                  </div>
                  <div class="field">
                    <label class="setting-label" for="cfg-layers">LoRA layers ${helpDot('num_layers', state.help, 'LoRA layers')}</label>
                    <input class="input mono-input" id="cfg-layers" type="number" min="1" max="36" step="1" value="8" inputmode="numeric">
                    <label class="check-row" for="cfg-all-layers"><input type="checkbox" id="cfg-all-layers"> <span>Apply LoRA to all layers</span></label>
                  </div>
                  <div class="field">
                    <label class="setting-label" for="cfg-save-every">Save steps ${helpDot('save_every', state.help, 'Save steps')}</label>
                    <input class="input mono-input" id="cfg-save-every" type="number" min="0" max="500" step="1" value="0" inputmode="numeric">
                    <span class="label-hint">0 = automatic spacing</span>
                  </div>
                  <div class="field">
                    <label class="setting-label" for="cfg-seed">Seed ${helpDot('seed', state.help, 'Seed')}</label>
                    <input class="input mono-input" id="cfg-seed" type="number" min="0" max="100000" step="1" value="0" inputmode="numeric">
                  </div>
                </div>
              </div>
            </div>
            <div class="form-foot-note">${icon('info', 14)} <span>Prompt tokens are masked; loss is computed on assistant completions only. Rank and layer count stay fixed once a run starts — refine later from its best checkpoint. Data lives in <code>~/.crucible</code>.</span></div>
          </form>
        </div>
      </section>
      <div id="plan-wrap" class="plan-wrap" aria-live="polite"></div>
    </div>`;

  const $ = sel => el.querySelector(sel);
  const form = $('#cfg-form');

  function renderMethods() {
    const methods = state.methods?.length ? state.methods : [{ id: 'sft', label: 'LoRA (SFT)', available: true, locked: false, recommended: true, summary: 'Learn example answers with LoRA.' }];
    if (!methods.some(m => m.id === methodId && m.available)) methodId = 'sft';
    const box = $('#cfg-methods');
    box.innerHTML = methods.map(m => {
      const selected = m.id === methodId;
      const locked = m.locked || !m.available;
      return `<button type="button" class="method-card ${selected ? 'selected' : ''} ${locked ? 'locked' : ''}" data-method="${esc(m.id)}"
        role="radio" aria-checked="${selected}" ${locked ? 'disabled' : ''}>
        <strong>${esc(m.label)} ${m.recommended ? '<span class="method-rec">Recommended</span>' : ''}${locked ? `<span class="method-lock">${icon('lock', 11)} ${esc(m.locked_reason || m.reason || 'Locked')}</span>` : ''}</strong>
        <small>${esc(m.summary || '')}</small>
      </button>`;
    }).join('');
    const cur = methods.find(m => m.id === methodId);
    const note = $('#method-note');
    if (note) note.textContent = cur?.needs_preference
      ? 'Preference methods learn from prompt / chosen / rejected rows. Your dataset must contain them (or export edited feedback as a preference file).'
      : 'LoRA (SFT) learns the completion of each row — works with chat, CSV and multi-turn datasets.';
  }

  function fillOptions(s) {
    stateRefModels = (s.models || []).filter(m => m.downloaded && m.kind !== 'fused');
    const models = stateRefModels;
    const datasets = s.datasets || [];
    const sig = JSON.stringify([models.map(m => [m.slug, m.label, m.layers]), datasets.map(d => [d.id, d.name, d.rows]), s.active_model || s.default_model]);
    if (sig === optsSig) return;
    optsSig = sig;
    const mSel = $('#cfg-model'), dSel = $('#cfg-dataset');
    const prevModel = mSel.value || s.active_model || getWizard().model || s.default_model;
    const prevDataset = dSel.value || getWizard().datasetId || '';
    mSel.innerHTML = models.length ? models.map(m => `<option value="${esc(m.slug)}">${esc(m.label)} · ${esc(m.params || '')} · ${m.layers || '?'} layers</option>`).join('') : '<option value="">No downloaded models</option>';
    dSel.innerHTML = datasets.length
      ? '<option value="">Pick a dataset…</option>' + datasets.map(d => `<option value="${esc(d.id)}">${esc(d.name)} · ${fmtInt(d.rows)} rows${d.builtin ? ' · sample' : ''}</option>`).join('')
      : '<option value="">No datasets</option>';
    if (models.some(m => m.slug === prevModel)) mSel.value = prevModel;
    else if (models.length) mSel.value = models[0].slug;
    if (datasets.some(d => d.id === prevDataset)) dSel.value = prevDataset;
    else dSel.value = '';
    syncModelLayers(true);
    if (mSel.value) setWizard({ model: mSel.value });
    setWizard({ datasetId: dSel.value || null });
  }

  function modelInfo(slug) {
    return (stateRefModels || []).find(m => m.slug === slug) || null;
  }

  function syncModelLayers(resetValue) {
    const m = modelInfo($('#cfg-model').value);
    const total = Number(m?.layers) || 24;
    const inp = $('#cfg-layers');
    inp.max = String(total);
    if (resetValue && !$('#cfg-all-layers').checked) {
      const cur = Number(inp.value) || 8;
      if (cur > total) inp.value = String(total);
    }
    if (Number(inp.value) > total) inp.value = String(total);
  }

  function layerCount() {
    const m = modelInfo($('#cfg-model').value);
    const total = Number(m?.layers) || 24;
    if ($('#cfg-all-layers')?.checked) return total;
    return Math.max(1, Math.min(total, Number($('#cfg-layers').value) || 8));
  }

  function collect() {
    return {
      model: $('#cfg-model').value,
      dataset_id: $('#cfg-dataset').value,
      method: methodId,
      epochs: Number($('#cfg-epochs').value),
      batch_size: Number($('#cfg-batch').value),
      max_seq_length: Number($('#cfg-maxseq').value),
      num_layers: layerCount(),
      learning_rate: Number($('#cfg-lr').value),
      rank: Number($('#cfg-rank').value),
      dropout: Number($('#cfg-dropout').value) || 0,
      lr_schedule: $('#cfg-lr-schedule').value,
      warmup: Number($('#cfg-warmup').value) || 0,
      grad_accumulation_steps: Number($('#cfg-grad').value),
      save_every: Number($('#cfg-save-every').value) || 0,
      seed: Number($('#cfg-seed').value) || 0,
    };
  }

  function applyRecommended() {
    methodId = RECOMMENDED.method;
    $('#cfg-epochs').value = RECOMMENDED.epochs;
    $('#cfg-batch').value = String(RECOMMENDED.batch_size);
    $('#cfg-maxseq').value = String(RECOMMENDED.max_seq_length);
    $('#cfg-lr').value = String(RECOMMENDED.learning_rate);
    $('#cfg-rank').value = String(RECOMMENDED.rank);
    $('#cfg-dropout').value = RECOMMENDED.dropout;
    $('#cfg-lr-schedule').value = RECOMMENDED.lr_schedule;
    $('#cfg-warmup').value = RECOMMENDED.warmup;
    $('#cfg-grad').value = String(RECOMMENDED.grad_accumulation_steps);
    $('#cfg-save-every').value = RECOMMENDED.save_every;
    $('#cfg-seed').value = RECOMMENDED.seed;
    $('#cfg-all-layers').checked = false;
    const m = modelInfo($('#cfg-model').value);
    $('#cfg-layers').value = String(Math.min(8, Number(m?.layers) || 8));
    renderMethods();
    updateLayersState();
    toast('Recommended settings applied.', 'info');
    onFieldChange();
  }

  function updateLayersState() {
    const all = $('#cfg-all-layers');
    const layersInput = $('#cfg-layers');
    if (all && layersInput) layersInput.disabled = all.checked;
  }

  function renderBanner(s) {
    const job = s.job;
    const sig = job ? `${job.kind}:${job.ref}:${job.status}` : '';
    if (sig === lastJobSig) return;
    lastJobSig = sig;
    const b = $('#train-banner');
    if (job && job.status === 'running' && job.kind === 'train') {
      b.innerHTML = `<div class="job-banner running" style="margin-bottom:14px">
        <div class="job-banner-top"><div class="job-banner-title">${spinner()}<strong>${esc(job.label)} is training now</strong></div>
          <a class="btn btn-secondary btn-sm" href="#/train/${esc(job.ref)}">Open live run ${icon('arrow', 13)}</a></div>
        <div class="progress"><span style="width:${Math.max(0, Math.min(100, Number(job.progress?.pct) || 0))}%"></span></div>
        <div class="job-banner-foot"><span>${esc(job.progress?.detail || 'starting…')}</span></div>
      </div>`;
    } else if (job && job.status === 'running') {
      b.innerHTML = `<div class="job-banner" style="margin-bottom:14px"><div class="job-banner-top"><div class="job-banner-title">${spinner()}<strong>${esc(job.label)} is running</strong></div><span class="mono-tag">One job at a time — training unlocks when it finishes.</span></div></div>`;
    } else {
      b.innerHTML = '';
    }
  }

  async function runPreflight() {
    if (!root) return;
    const body = collect();
    if (!body.model || !body.dataset_id) {
      preflight = null; planLoading = false; planError = '';
      const msg = !body.model && !body.dataset_id
        ? 'Download a model and save a dataset first, then the run plan will appear here.'
        : !body.model
          ? 'Download a model first, then the run plan will appear here.'
          : 'Pick a dataset to see the run plan.';
      renderPlanError(msg, true);
      return;
    }
    if (!Number.isFinite(body.epochs) || body.epochs < 0.5) {
      renderPlanError('Epochs must be at least 0.5.', true);
      return;
    }
    const token = ++planToken;
    planLoading = true; planError = '';
    const wrap = $('#plan-wrap');
    if (!preflight) wrap.innerHTML = `<section class="panel plan-panel"><div class="panel-head"><span class="section-label">Run plan</span><span class="mono-tag">Checking…</span></div><div class="panel-body plan-loading">${spinner('Validating rows, tokenizer and memory budget…')}</div></section>`;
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

  function renderPlanError(msg, missingData = false) {
    const wrap = $('#plan-wrap');
    if (!wrap) return;
    wrap.innerHTML = `<section class="panel plan-panel"><div class="panel-head"><span class="section-label">Run plan</span><span class="tag tag-red">Not ready</span></div><div class="panel-body">
      <div class="inline-error">${icon('warn', 15)}<span>${esc(msg)}</span></div>
      <div class="plan-actions">${missingData ? `<a class="btn btn-ghost btn-sm" href="#/models">Open Models</a><a class="btn btn-ghost btn-sm" href="#/datasets">Open Data</a>` : ''}</div>
    </div></section>`;
  }

  function fmtEst(t) {
    if (!t || !t.seconds_min) return '—';
    return `${fmtDuration(t.seconds_min)} – ${fmtDuration(t.seconds_max)}`;
  }

  function renderPlan(p) {
    const wrap = $('#plan-wrap');
    if (!wrap) return;
    const st = p.stats, tr = p.trainable, ram = p.ram, cfg = p.config;
    const ramPct = ram.available_gb ? Math.min(100, (ram.estimated_gb / ram.available_gb) * 100) : 0;
    const ready = p.can_start && !starting;
    const cmdOpen = wrap.querySelector('.cmd-preview')?.open;
    wrap.innerHTML = `<section class="panel plan-panel">
      <div class="panel-head">
        <div><span class="section-label">Run plan</span><div class="panel-sub" style="margin-top:2px">${esc(p.model.label)} × ${esc(p.dataset.name)}</div></div>
        <span class="tag ${p.can_start ? 'tag-lime' : 'tag-red'}">${p.can_start ? `${icon('check', 11)} Ready to run` : 'Blocked'}</span>
      </div>
      <div class="panel-body">
        ${p.blocker ? `<div class="blocker" style="margin-bottom:12px">${icon('warn', 16)}<div><strong>Can't start yet</strong><p>${esc(p.blocker)}</p></div></div>` : ''}
        <div class="plan-grid">
          <div class="plan-cell"><span class="mono-label">Usable rows</span><b>${fmtInt(st.valid)}<small>/${fmtInt(st.rows_in)}</small></b><small>${st.oversized ? `${st.oversized} oversized dropped` : 'none oversized'}</small></div>
          <div class="plan-cell"><span class="mono-label">Train / valid</span><b>${fmtInt(st.train_rows)}<small> / ${fmtInt(st.valid_rows)}</small></b><small>90 / 10 split</small></div>
          <div class="plan-cell"><span class="mono-label">Epochs → iterations</span><b>${Number(p.epochs).toFixed(2)}<small> ep · ${p.iterations} iters</small></b><small>batch ${cfg.batch_size}${cfg.grad_accumulation_steps > 1 ? ` × accum ${cfg.grad_accumulation_steps}` : ''}</small>${p.suggested_iters ? `<small>suggested ${fmtInt(p.suggested_iters.min)}–${fmtInt(p.suggested_iters.max)} iters (1–2 epochs)</small>` : ''}</div>
          <div class="plan-cell"><span class="mono-label">Trainable</span><b>${Number(tr.pct).toFixed(2)}<small>%</small></b><small>${fmtInt(tr.trainable)} params · rank ${tr.rank}</small></div>
          <div class="plan-cell span-2"><span class="mono-label">Estimated memory</span><b>${fmtNum(ram.estimated_gb, 2)}<small> GB / ${fmtNum(ram.available_gb, 1)} GB free</small></b>
            <div class="mini-meter"><span style="width:${ramPct.toFixed(1)}%"></span></div><small>weights ${ram.weights_gb} GB + activations estimate</small></div>
          <div class="plan-cell span-2"><span class="mono-label">Time estimate</span><b>${esc(fmtEst(p.time_est))}</b><small>${p.time_est?.basis === 'earlier runs on this model' ? 'refined from finished runs on this model' : 'rough estimate · refined from your first finished run'}</small></div>
          <div class="plan-cell"><span class="mono-label">Save spacing</span><b>${cfg.save_every}<small> iters</small></b><small>${Math.floor(cfg.iters / cfg.save_every)} checkpoints + replays</small></div>
          <div class="plan-cell"><span class="mono-label">Adapter</span><b>${Number(tr.adapter_mb || 0).toFixed(1)}<small> MB</small></b><small>${tr.trained_layers} of ${tr.layers} layers · ${esc((p.method || {}).label || cfg.method || 'LoRA')}</small></div>
        </div>
        <div class="plan-rules">
          <span>${icon('check', 12)} prompt tokens masked</span>
          <span>${icon('check', 12)} completion tokens trained</span>
          <span>${icon('check', 12)} valid loss every ${cfg.steps_per_eval} iters</span>
          <span>${icon('check', 12)} ${tr.trained_layers} LoRA layers</span>
        </div>
        ${p.warnings?.length ? `<div class="plan-warnings">${p.warnings.map(w => `<div>${icon('warn', 14)}<span>${esc(w)}</span></div>`).join('')}</div>` : ''}
        <div class="plan-samples">
          <div class="plan-subhead"><span class="mono-label">Dataset preview · masked vs trained</span><span class="mono-tag">first ${Math.min(2, p.samples.length)} usable rows</span></div>
          ${p.samples.slice(0, 2).map((sm, i) => `<div class="plan-sample">
            <div class="ps-idx">${String(i + 1).padStart(2, '0')}</div>
            <div class="ps-col masked"><span class="fp-tag">Masked · Prompt</span>${sm.system ? `<span class="preview-system">System: ${esc(sm.system)}</span>` : ''}<p>${esc(sm.masked)}</p>
              ${sm.multi_turn || sm.note ? `<div class="ps-meta">${sm.multi_turn ? '<span class="turn-badge">multi-turn</span>' : ''}${sm.note ? `<span class="mono-tag">${esc(sm.note)}</span>` : ''}</div>` : ''}</div>
            <div class="ps-col trained"><span class="fp-tag lime">Trained · Completion</span><p>${esc(sm.trained)}</p></div>
          </div>`).join('')}
        </div>
        <details class="cmd-preview"${cmdOpen ? ' open' : ''}><summary>Command preview (what MLX runs)</summary><pre class="code-block" tabindex="0"><code>${esc(p.command_preview || '')}</code></pre></details>
        <div class="plan-actions">
          <button class="btn btn-primary btn-lg" id="start-train" data-start-train ${ready ? '' : 'disabled'}>${starting ? spinner('Starting…') : `${icon('play', 14)} Start training`}</button>
          ${!p.can_start && p.blocker ? `<span class="plan-block-note">${esc(p.blocker)}</span>` : `<span class="plan-block-note">${p.iterations} iterations · rank ${tr.rank} · runs in the background</span>`}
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
    const m = $('#cfg-model').value, d = $('#cfg-dataset').value;
    setWizard({ ...(m ? { model: m } : {}), datasetId: d || null });
    clearTimeout(debounce);
    debounce = setTimeout(runPreflight, 280);
  };
  form.addEventListener('change', onFieldChange);
  form.addEventListener('input', onFieldChange);
  form.addEventListener('submit', e => e.preventDefault());
  $('#cfg-methods').addEventListener('click', e => {
    const btn = e.target.closest('[data-method]');
    if (!btn || btn.disabled) return;
    methodId = btn.dataset.method;
    renderMethods();
    onFieldChange();
  });
  $('#cfg-adv-toggle').addEventListener('click', () => {
    const btn = $('#cfg-adv-toggle');
    const body = $('#cfg-adv-body');
    const open = btn.getAttribute('aria-expanded') !== 'true';
    btn.setAttribute('aria-expanded', String(open));
    body.hidden = !open;
  });
  $('#cfg-recommended').addEventListener('click', applyRecommended);
  $('#cfg-all-layers').addEventListener('change', updateLayersState);
  $('#cfg-model').addEventListener('change', () => syncModelLayers(true));

  renderMethods();
  fillOptions(state);
  updateLayersState();
  lastJobSig = state.job && state.job.kind === 'train' && state.job.status === 'running' ? `${state.job.kind}:${state.job.ref}:${state.job.status}` : '';
  renderBanner(state);
  runPreflight();
  let depSig = JSON.stringify([state.job ? [state.job.kind, state.job.ref, state.job.status] : null, state.active_model || state.default_model, (state.datasets || []).map(d => d.id), (state.models || []).filter(m => m.downloaded).map(m => m.slug)]);

  return {
    update(s) {
      if (!root) return;
      state = s;
      fillOptions(s);
      renderBanner(s);
      const nextDepSig = JSON.stringify([s.job ? [s.job.kind, s.job.ref, s.job.status] : null, s.active_model || s.default_model, (s.datasets || []).map(d => d.id), (s.models || []).filter(m => m.downloaded).map(m => m.slug)]);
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
          <div><span class="mono-label">Loss curve</span><h3 class="panel-title">Training vs validation loss</h3></div>
          <div class="chart-legend">
            <span class="lg-item"><i class="lg-line raw"></i>Raw train</span>
            <span class="lg-item"><i class="lg-line smooth"></i>Smoothed</span>
            <span class="lg-item"><i class="lg-line valid"></i>Validation</span>
          </div>
        </div>
        <div class="panel-body">
          <div class="chart-wrap"><canvas id="loss-canvas" aria-label="Training and validation loss chart"></canvas><div class="chart-tooltip" id="loss-tooltip" hidden></div></div>
          <div class="loss-summary" id="loss-summary"></div>
        </div>
      </section>
      <div class="panel log-toggle-row" style="padding:10px 14px">
        <div><span class="section-label">Training log</span> <span class="mono-tag" id="log-count">0 ticks</span></div>
        <button class="btn btn-ghost btn-sm" type="button" id="log-toggle" aria-expanded="false" aria-controls="log-panel">Show log</button>
      </div>
      <section class="panel log-panel" id="log-panel" hidden>
        <div class="panel-body" style="padding:0">
          <div class="log-console" id="run-log" aria-label="Training log"></div>
        </div>
      </section>
    </div>
    <div id="run-panel-brain" class="tab-panel" role="tabpanel" aria-labelledby="tabbtn-brain" hidden>
      <section class="panel brain-panel">
        <div class="panel-head">
          <div><span class="mono-label">Brain projection</span><h3 class="panel-title">LoRA weight delta · layer × module</h3></div>
          <div class="brain-head-right"><span class="mono-tag" id="brain-step-label">Step —</span><span class="tag" id="brain-mode-tag">Replay</span></div>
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
          <span class="lg-item"><i class="lg-pulse"></i> glow = real log tick</span>
        </div>
      </section>
      <section class="panel conf-panel" aria-label="Confidence strip">
        <div class="panel-head"><span class="mono-label">Confidence strip</span><span class="mono-tag">Fixed prompt · real forward pass · top-5 next token</span></div>
        <div class="panel-body" id="conf-body"></div>
      </section>
    </div>
    <div id="run-controls"></div>
    <details class="panel proof-panel" id="run-proof-panel">
      <summary class="proof-summary">
        <div><span class="mono-label">Proof &amp; artifacts</span><h3 class="panel-title">Verify this run on disk</h3></div>
        <span class="proof-sum-chev">Show details ${icon('chevron', 14)}</span>
      </summary>
      <div class="proof-body" id="run-proof-body"><div class="inline-empty">Open to load the real command, checksums and logs.</div></div>
    </details>`;
}

function mountRun(el, ctx, runId) {
  let run = null, brain = null;
  let destroyed = false, timer = null, inFlight = false, again = false;
  let activeTab = 'loss';
  let brainIndex = 0, autoFollow = true;
  let lastBrainSig = '', lastHeadSig = '', lastMetricsSig = '', lastJobSig = '';
  let lastTrainLen = 0, lastSnapCount = 0, firstBrain = true;
  let chart = null, renderer = null;
  let proof = null, proofBusy = false, proofError = '';
  let bundleInfo = null, bundleBusy = false, refineBusy = false, ckptBusy = false;
  let lastControlsSig = '', lastProofSig = '';
  const ac = new AbortController();
  const listen = { signal: ac.signal };

  el.innerHTML = runShell();
  const $ = sel => el.querySelector(sel);
  chart = new LossChart($('#loss-canvas'), $('#loss-tooltip'));
  renderer = new BrainRenderer($('#brain-canvas'), $('#brain-tooltip'));
  renderer.resize();

  el.addEventListener('click', async e => {
    const logBtn = e.target.closest('#log-toggle');
    if (logBtn) {
      const panel = $('#log-panel');
      const open = panel.hidden;
      panel.hidden = !open;
      logBtn.setAttribute('aria-expanded', String(open));
      logBtn.textContent = open ? 'Hide log' : 'Show log';
      if (open) { const box = $('#run-log'); box.scrollTop = box.scrollHeight; }
      return;
    }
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
      catch (err) { toast(err.message, 'error', 'Fuse not started'); btn.disabled = false; renderHead(true); }
      return;
    }
    const copyBtn = e.target.closest('[data-copy-cmd]');
    if (copyBtn) {
      const key = copyBtn.dataset.copyCmd;
      if (proof && proof.commands?.[key]) { copyText(proof.commands[key], 'Command copied'); }
      else if (proof && key === 'all') { copyText(reproductionText(proof), 'Reproduction commands copied'); }
      return;
    }
    if (e.target.closest('[data-proof-verify]')) { await loadProof(true); toast('Re-checked files and hashes on disk.', 'success', 'Proof verified'); return; }
    if (e.target.closest('[data-proof-copy-all]')) { if (proof) copyText(reproductionText(proof), 'Reproduction commands copied'); return; }
    const refineBtn = e.target.closest('[data-refine]');
    if (refineBtn) {
      if (refineBusy) return;
      let extra = refineBtn.dataset.refine === 'custom' ? Number($('#refine-iters')?.value) : Number(refineBtn.dataset.refine);
      if (!Number.isFinite(extra) || extra < 5 || extra > 2000) { toast('Extra iterations must be between 5 and 2000.', 'error'); return; }
      refineBusy = true; lastControlsSig = ''; renderControls();
      const lrSel = $('#refine-lr');
      const payload = { iters: extra };
      if (lrSel && lrSel.value) payload.learning_rate = Number(lrSel.value);
      try {
        const res = await api(`/api/runs/${encodeURIComponent(runId)}/resume`, { method: 'POST', body: payload });
        toast(`Continuing ${runId} into ${res.run.id} with +${extra} iterations.`, 'success', 'Refine started');
        ctx.navigate(`#/train/${res.run.id}`);
      } catch (err) {
        refineBusy = false; lastControlsSig = ''; renderControls();
        toast(err.message, 'error', 'Refine not started');
      }
      return;
    }
    if (e.target.closest('[data-run-export]')) {
      if (bundleBusy) return;
      bundleBusy = true; lastControlsSig = ''; renderControls();
      try {
        bundleInfo = await api(`/api/runs/${encodeURIComponent(runId)}/export`, { method: 'POST' });
        toast(`Bundle built: ${bundleInfo.filename} (${fmtBytes(bundleInfo.size_bytes)}).`, 'success', 'Portable bundle ready');
        const a = document.createElement('a');
        a.href = `${bundleInfo.download_url}?t=${Date.now()}`;
        a.download = bundleInfo.filename;
        document.body.appendChild(a); a.click(); a.remove();
      } catch (err) {
        toast(err.message, 'error', 'Bundle not built');
      } finally {
        bundleBusy = false; lastControlsSig = ''; renderControls();
      }
      return;
    }
    if (e.target.closest('[data-run-remove-fused]')) {
      const ok = await confirmDialog({
        title: 'Remove fused copy?',
        body: 'This frees the standalone fused model folder but keeps the run, adapter, checkpoints, proof and any exported bundle. You can fuse again later.',
        confirmLabel: 'Remove fused copy', danger: true,
      });
      if (!ok) return;
      try {
        const res = await api(`/api/runs/${encodeURIComponent(runId)}/fused`, { method: 'DELETE' });
        toast(`Fused copy removed · ${fmtBytes(res.freed_bytes || 0)} freed.`, 'success');
        proof = null; lastControlsSig = ''; lastHeadSig = '';
        await ctx.refresh(true); await fetchRun();
      } catch (err) { toast(err.message, 'error', 'Could not remove fused copy'); }
      return;
    }
  }, listen);
  el.addEventListener('change', async e => {
    if (e.target.id === 'run-ckpt-select') {
      const val = e.target.value;
      if (ckptBusy) return;
      ckptBusy = true;
      try {
        const detail = await api(`/api/runs/${encodeURIComponent(runId)}/checkpoint`, { method: 'POST', body: { step: val === 'final' ? 'final' : Number(val) } });
        run = detail; proof = null; lastControlsSig = ''; lastHeadSig = '';
        toast(val === 'final' ? 'Active adapter set to the final checkpoint.' : `Active adapter set to step ${val}.`, 'success', 'Checkpoint switched');
        renderRun(true);
        await ctx.refresh(true);
      } catch (err) { toast(err.message, 'error', 'Checkpoint not switched'); }
      finally { ckptBusy = false; lastControlsSig = ''; renderControls(); }
    }
  }, listen);
  $('#run-proof-panel')?.addEventListener('toggle', e => {
    const sum = e.currentTarget.querySelector('.proof-sum-chev');
    if (sum) sum.innerHTML = `${e.currentTarget.open ? 'Hide details' : 'Show details'} ${icon('chevron', 14)}`;
    if (e.currentTarget.open && !proof && !proofBusy) loadProof(false);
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

  function renderRun(force = false) {
    if (!run) return;
    renderHead(force);
    renderStatsAndVerdict();
    renderControls();
    renderProof();
    renderLoss();
    renderBrain(false);
  }

  async function loadProof(force) {
    if (proofBusy) return;
    if (proof && !force) { renderProof(); return; }
    proofBusy = true; proofError = '';
    const body = $('#run-proof-body');
    if (body && !proof) body.innerHTML = `<div class="page-loading">${spinner('Hashing artifacts on disk…')}</div>`;
    try {
      proof = await api(`/api/runs/${encodeURIComponent(runId)}/proof`);
      proofError = '';
    } catch (err) {
      proofError = err.message || 'Could not read proof';
    } finally {
      proofBusy = false;
      lastProofSig = '';
      renderProof(true);
      lastControlsSig = '';
      renderControls();
    }
  }

  function reproductionText(p) {
    const c = p.commands || {};
    return [
      `# Crucible reproduction commands · ${p.run_id}`,
      `# trainer command`, c.train,
      `# fuse adapter`, c.fuse,
      `# serve fused model`, c.serve_fused || '(no fused model yet)',
      `# or serve base + adapter`, c.serve_adapter,
      `# probe the key-protected API`, c.curl,
    ].join('\n');
  }

  function renderControls() {
    if (!run) return;
    const wrap = $('#run-controls');
    if (!wrap) return;
    const job = ctx.getState()?.job;
    const jobBusy = !!(job && job.status === 'running');
    const running = run.status === 'running' || run.status === 'queued';
    const canRefine = !running && run.status !== 'failed' && (run.adapter_exists || (run.checkpoints || []).length) && !jobBusy && !refineBusy && !ckptBusy;
    const canCheckpoint = !running && !jobBusy && !ckptBusy && ((run.checkpoints || []).length > 0 || run.adapter_exists);
    const rankVal = run.config?.rank || run.rank || 8;
    const sig = JSON.stringify([run.status, run.adapter_exists, run.fused_exists, run.fused_stale, run.active_checkpoint, run.best_step, run.checkpoints?.length, run.config?.rank, jobBusy, bundleBusy, refineBusy, ckptBusy, bundleInfo?.sha256, bundleInfo?.created_at, proof?.verified_at, run.checkpoints_saved]);
    if (sig === lastControlsSig) return;
    lastControlsSig = sig;

    const saved = run.checkpoints_saved || [];
    const ckptOptions = [];
    ckptOptions.push(`<option value="final" ${String(run.active_checkpoint) === 'final' ? 'selected' : ''}>Final adapter (iteration ${run.iters})</option>`);
    for (const c of saved) {
      const isBest = run.best_checkpoint && String(run.best_checkpoint.step) === String(c.step);
      const valLoss = c.val_loss ?? (isBest ? run.best_checkpoint?.val_loss : null);
      ckptOptions.push(`<option value="${esc(c.step)}" ${String(run.active_checkpoint) === String(c.step) ? 'selected' : ''}>Step ${esc(c.step)}${isBest ? ' · best validation' : ''}${valLoss != null ? ` · val ${fmtLoss(valLoss)}` : ''}</option>`);
    }
    if (!saved.length) {
      for (const name of (run.checkpoints || [])) {
        const m = String(name).match(/step_(\d+)/);
        if (m) ckptOptions.push(`<option value="${m[1]}" ${String(run.active_checkpoint) === m[1] ? 'selected' : ''}>Step ${m[1]}</option>`);
      }
    }

    const best = run.best_checkpoint;
    let staleNote = '';
    if (run.fused_stale) {
      staleNote = `<div class="inline-error amber">${icon('info', 15)}<span>The fused model on disk was built from checkpoint <b>${esc(String(run.config?.fused_checkpoint))}</b>, but the active checkpoint is now <b>${esc(String(run.active_checkpoint))}</b>. Re-fuse to make the API serve the selected adapter.</span></div>`;
    }
    const bundleNote = bundleInfo ? `<div class="bundle-result">
      <div class="bundle-result-head">${icon('check', 15)}<strong>${esc(bundleInfo.filename)}</strong><span class="tag tag-lime">${fmtBytes(bundleInfo.size_bytes)}</span></div>
      <div class="bundle-meta">${bundleInfo.file_count} files · SHA-256 <code title="${esc(bundleInfo.sha256)}">${esc(bundleInfo.sha256_short)}…</code> · ${bundleInfo.includes_fused_model ? 'includes fused MLX model' : 'no fused model'} · ${bundleInfo.includes_peft_adapter ? 'PEFT GPU adapter included' : 'no PEFT adapter'} · <a href="${esc(bundleInfo.download_url)}" download="${esc(bundleInfo.filename)}">download again</a></div>
      ${(bundleInfo.warnings || []).length ? `<div class="bundle-warn">${bundleInfo.warnings.map(w => esc(w)).join(' · ')}</div>` : ''}
    </div>` : '';

    wrap.innerHTML = `<section class="panel run-controls-panel">
      <div class="panel-head">
        <div><span class="mono-label">Refine &amp; export</span><h3 class="panel-title">Keep improving or take it with you</h3></div>
        <span class="mono-tag">${run.resumed_from ? `Continued from ${esc(run.resumed_from)}` : `Rank ${rankVal} · ${run.num_layers || 8} layers`}</span>
      </div>
      <div class="panel-body run-controls-body">
        ${running ? `<div class="inline-note">${spinner()} <span>Controls unlock when this run finishes or is stopped. You can still watch loss and brain snapshots below.</span></div>` : `
        <div class="control-row">
          <div class="control-main">
            <span class="mono-label">Active checkpoint for test &amp; fuse</span>
            <div class="control-line">
              <select class="select" id="run-ckpt-select" ${canCheckpoint ? '' : 'disabled'} aria-label="Active checkpoint">${ckptOptions.join('')}</select>
              ${best ? `<span class="tag tag-lime">Best validation: step ${esc(best.step)} · ${fmtLoss(best.val_loss)}</span>` : ''}
            </div>
            <p class="help">Switching copies the chosen checkpoint over <code>adapters.safetensors</code>. Test and fuse use the active checkpoint.</p>
          </div>
        </div>
        ${staleNote}
        <div class="control-row">
          <div class="control-main">
            <span class="mono-label">Refine / continue training</span>
            <div class="control-line refine-line">
              <button class="btn btn-secondary btn-sm" data-refine="60" ${canRefine ? '' : 'disabled'}>+60 iters</button>
              <button class="btn btn-secondary btn-sm" data-refine="120" ${canRefine ? '' : 'disabled'}>+120 iters</button>
              <button class="btn btn-secondary btn-sm" data-refine="300" ${canRefine ? '' : 'disabled'}>+300 iters</button>
              <span class="refine-custom"><input class="input mono-input" id="refine-iters" type="number" min="5" max="2000" step="1" value="120" aria-label="Custom extra iterations" ${canRefine ? '' : 'disabled'}><button class="btn btn-primary btn-sm" data-refine="custom" ${canRefine ? '' : 'disabled'}>Refine</button></span>
              <select class="select" id="refine-lr" aria-label="Learning rate for refine" ${canRefine ? '' : 'disabled'}>
                <option value="">Keep lr ${run.config?.learning_rate ?? run.lr}</option>
                <option value="0.00005">5e-5 · gentler</option>
                <option value="0.0001">1e-4</option>
                <option value="0.0002">2e-4</option>
              </select>
            </div>
            <p class="help">Starts a new linked run from the latest saved weights. Rank (${rankVal}) and layer count (${run.num_layers || 8}) stay fixed; extra iterations and learning rate can change.</p>
          </div>
        </div>
        <div class="control-row">
          <div class="control-main">
            <span class="mono-label">Portable bundle &amp; disk</span>
            <div class="control-line export-line">
              <button class="btn btn-secondary" data-run-export ${jobBusy || bundleBusy ? 'disabled' : ''}>${bundleBusy ? spinner('Packaging…') : `${icon('download', 14)} Download portable bundle (.zip)`}</button>
              ${run.fused_exists ? `<button class="btn btn-ghost" data-run-remove-fused ${jobBusy ? 'disabled' : ''}>${icon('trash', 13)} Remove fused copy</button>` : ''}
              <a class="btn btn-ghost" href="#/export/${esc(run.id)}">${icon('server', 13)} Serve this run</a>
            </div>
            <p class="help">The zip contains the fused MLX model (if built), active adapter, train/valid data, training artifacts, proof manifest, a PEFT-converted GPU adapter with scripts, and Mac serve scripts. Every file is listed with SHA-256 in <code>MANIFEST.json</code>.</p>
          </div>
        </div>`}
        ${bundleNote}
      </div>
    </section>`;
  }

  function renderProof(force = false) {
    if (!run) return;
    const body = $('#run-proof-body');
    if (!body) return;
    if (!body.closest('details')?.open && !force) return;
    if (proofBusy && !proof) return;
    if (proofError) {
      body.innerHTML = `<div class="inline-error">${icon('warn', 15)}<span>${esc(proofError)}</span></div><div class="proof-actions"><button class="btn btn-secondary btn-sm" data-proof-verify>${icon('refresh', 13)} Verify on disk</button></div>`;
      return;
    }
    if (!proof) return;
    const sig = JSON.stringify([proof.verified_at, proof.all_ok, proof.artifacts?.length, proof.checkpoints, bundleInfo?.sha256]);
    if (!force && sig === lastProofSig) return;
    lastProofSig = sig;
    const p = proof;
    const ts = p.timestamps || {};
    const checks = Object.entries(p.checks || {});
    const failCount = checks.filter(([, v]) => !v).length;
    const artRows = (p.artifacts || []).map(a => `<tr>
      <td><span class="tag">${esc(a.group)}</span></td>
      <td class="mono-cell" title="${esc(a.path)}">${esc(a.path)}</td>
      <td class="num-cell">${fmtBytes(a.size_bytes)}</td>
      <td class="mono-cell">${a.mtime ? fmtDateTime(a.mtime) : '—'}</td>
      <td class="mono-cell" title="${esc(a.sha256 || '')}">${a.sha256_short ? esc(a.sha256_short) + '…' : '—'}</td>
    </tr>`).join('');
    const rawFirst = (p.logs?.raw_first || []).map(l => `<div>${esc(l)}</div>`).join('');
    const rawLast = (p.logs?.raw_last || []).map(l => `<div>${esc(l)}</div>`).join('');
    const cmdRows = [
      ['train', 'Trainer command (exact)'],
      ['fuse', 'Fuse command'],
      ['serve_adapter', 'Serve base + adapter'],
      ['serve_fused', 'Serve fused model'],
      ['curl', 'Probe the API'],
    ].filter(([k]) => p.commands?.[k]).map(([k, label]) => `<div class="proof-cmd">
      <div class="proof-cmd-head"><span class="mono-label">${esc(label)}</span><button class="btn btn-ghost btn-sm" data-copy-cmd="${k}">${icon('copy', 12)} Copy</button></div>
      <pre class="code-block" tabindex="0"><code>${esc(p.commands[k])}</code></pre>
    </div>`).join('');
    body.innerHTML = `
      <div class="proof-top">
        <div class="proof-status">
          <span class="tag ${p.all_ok ? 'tag-lime' : 'tag-amber'}">${p.all_ok ? `${icon('check', 12)} All checks passed` : `${failCount} check${failCount === 1 ? '' : 's'} to review`}</span>
          <span class="mono-tag">Verified ${fmtDateTime(p.verified_at)} · ${(p.artifacts || []).length} files · ${fmtBytes(p.total_bytes)} on disk</span>
        </div>
        <div class="proof-actions">
          <button class="btn btn-secondary btn-sm" data-proof-verify ${proofBusy ? 'disabled' : ''}>${proofBusy ? spinner('Verifying…') : `${icon('refresh', 13)} Verify on disk`}</button>
          <button class="btn btn-ghost btn-sm" data-proof-copy-all>${icon('copy', 13)} Copy reproduction commands</button>
        </div>
      </div>
      <div class="proof-checks">${checks.map(([k, v]) => `<span class="proof-check ${v ? 'ok' : 'bad'}">${icon(v ? 'check' : 'x', 12)} ${esc(k.replaceAll('_', ' '))}</span>`).join('')}</div>
      ${rawFirst ? `<div class="proof-log"><div class="proof-log-head"><span class="mono-label">Raw trainer log · ${esc(p.logs.raw_file || 'trainer.log')} (${p.logs.raw_total_lines} lines)</span><span class="mono-tag">first / last lines</span></div><pre class="code-block proof-raw"><code>${rawFirst}${rawLast ? `\n…\n${rawLast}` : ''}</code></pre></div>` : ''}
      <div class="proof-meta-grid">
        <div><span class="mono-label">Timeline</span><b>Created ${fmtDateTime(ts.created_at)}</b><small>Started ${fmtDateTime(ts.started_at)} · Finished ${fmtDateTime(ts.finished_at)} · ${fmtDuration(ts.duration_s)}</small></div>
        <div><span class="mono-label">Dataset</span><b>${esc(p.dataset.name || p.dataset.id)}</b><small>SHA-256 <code title="${esc(p.dataset.sha256 || '')}">${esc(p.dataset.sha256_short || '—')}…</code> · ${fmtInt(p.dataset.train_rows)} train / ${fmtInt(p.dataset.valid_rows)} valid · hash ${p.checks?.dataset_hash_matches ? 'matches run config' : 'differs from run config'}</small></div>
        <div><span class="mono-label">Checkpoints</span><b>Active ${esc(String(p.checkpoints.active))}${p.checkpoints.best ? ` · best step ${esc(String(p.checkpoints.best.step))}` : ''}</b><small>${(p.checkpoints.saved || []).length} saved checkpoints · ${p.fused?.exists ? `fused from checkpoint ${esc(String(p.fused.checkpoint ?? 'final'))}${p.fused.stale ? ' (stale — re-fuse to match active)' : ''}` : 'no fused model on disk'}</small></div>
        <div><span class="mono-label">Training summary</span><b>${p.summary.train_points} train · ${p.summary.val_points} valid loss points</b><small>${fmtInt(p.summary.trainable_params || 0)} trainable params${p.summary.trainable_pct ? ` (${Number(p.summary.trainable_pct).toFixed(2)}%)` : ''} · ${p.summary.brain_snapshots} brain snapshots</small></div>
      </div>
      <div class="proof-cmd-lead">
        <div class="proof-cmd-head"><span class="mono-label">Reproduce this run</span><span class="mono-tag">Exact command built from run config</span></div>
        <pre class="code-block" tabindex="0"><code>${esc(p.command)}</code></pre>
      </div>
      <details class="proof-commands"><summary>All reproduction commands (fuse, serve, curl)</summary>${cmdRows}</details>
      <div class="proof-artifacts">
        <div class="proof-cmd-head"><span class="mono-label">Artifact manifest</span><span class="mono-tag">Live from disk · SHA-256 recomputed on verify</span></div>
        <div class="manifest-scroll"><table class="data-table manifest-table">
          <thead><tr><th>Group</th><th>File</th><th>Size</th><th>Modified</th><th>SHA-256</th></tr></thead>
          <tbody>${artRows || '<tr><td colspan="5">No artifacts found on disk.</td></tr>'}</tbody>
        </table></div>
      </div>`;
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
      if (canEval) actions += `<a class="btn btn-primary" href="#/test/${esc(run.id)}">${icon('flask', 14)} Test vs base</a>`;
      if (run.fused_exists) actions += `<a class="btn btn-secondary" href="#/export/${esc(run.id)}">${icon('server', 14)} Serve this run</a>`;
      else if (canEval) actions += `<button class="btn btn-secondary" data-run-fuse ${fuseJobLive ? 'disabled' : ''}>${fuseJobLive ? spinner('Fusing…') : `${icon('export', 14)} Fuse adapter`}</button>`;
    }
    const statusMap = { running: 'status-running', done: 'status-done', failed: 'status-failed', stopped: 'status-stopped', queued: 'status-queued' };
    const stLabel = String(run.status || 'unknown').replace(/^./, ch => ch.toUpperCase());
    $('#run-head').innerHTML = `
      <div class="run-head">
        <div class="run-head-main">
          <a class="back-link" href="#/runs">${icon('arrow', 13, 'flip')} All runs</a>
          <div class="run-title-row">
            <h1>${esc(run.id)}</h1>
            <span class="status-chip ${statusMap[run.status] || ''}"><i></i>${esc(stLabel)}</span>
            ${run.resumed_from ? `<span class="tag">Refined from ${esc(run.resumed_from)}</span>` : ''}
          </div>
          <div class="run-tags">
            <span class="tag tag-lime">${esc((run.method || run.config?.method || 'sft').toUpperCase())}</span>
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
    const elapsed = run.duration_s ?? (run.started_at ? (Date.now() / 1000 - run.started_at) : null);
    const job = ctx.getState()?.job;
    let etaHtml = '';
    if (running && job?.kind === 'train' && job?.ref === runId && job?.progress?.eta_s !== undefined) {
      etaHtml = ` · ${icon('clock', 12)} time left ${fmtDuration(job.progress.eta_s)}`;
    }
    $('#run-stats').innerHTML = `
      <div class="run-progress-row">
        <div class="progress grow"><span style="width:${pct.toFixed(1)}%"></span></div>
        <span class="mono-tag">${iter} / ${run.iters} iters · save every ${run.save_every || run.config?.save_every || '—'} · ${esc(String(run.status || '').replace(/^./, ch => ch.toUpperCase()))}${etaHtml}</span>
      </div>
      <div class="stat-grid">
        <div class="stat-tile"><span class="mono-label">Train loss</span><b class="ok-text">${fmtLoss(lastT?.[1])}</b><small>${initT ? `first ${fmtLoss(initT[1])} → Δ ${lastT && initT && initT[1] ? (((lastT[1] - initT[1]) / initT[1]) * 100).toFixed(1) : '—'}%` : 'waiting for first log tick'}</small></div>
        <div class="stat-tile"><span class="mono-label">Valid loss</span><b class="amber">${fmtLoss(lastV?.[1])}</b><small>${initV ? `first ${fmtLoss(initV[1])} · ${valid.length} eval${valid.length === 1 ? '' : 's'}` : 'waiting for first eval'}</small></div>
        <div class="stat-tile"><span class="mono-label">Speed</span><b>${lastT ? fmtNum(lastT[2], 0) : '—'}<small class="unit"> tok/s</small></b><small>${lastT ? `${fmtNum(lastT[3], 2)} GB peak` : 'MLX · Apple silicon'}</small></div>
        <div class="stat-tile"><span class="mono-label">Iteration</span><b>${iter}<small class="unit"> / ${run.iters}</small></b><small>${run.config?.epochs ? `${run.config.epochs} epochs · ` : ''}${run.config?.rank ? `rank ${run.config.rank}` : 'LoRA'}</small></div>
      </div>
      <div class="run-meta-strip">
        <span><i class="mono-label">Peak memory</i>${lastT ? `${fmtNum(lastT[3], 2)} GB` : '—'}</span>
        <span><i class="mono-label">Trainable</i>${run.trainable_pct ? `${Number(run.trainable_pct).toFixed(2)}%` : '—'}${run.trainable_params ? ` · ${fmtInt(run.trainable_params)}` : ''}</span>
        <span><i class="mono-label">Elapsed</i>${running ? fmtDuration(elapsed) + '…' : fmtDuration(elapsed)}</span>
        <span><i class="mono-label">Checkpoints</i>${(run.checkpoints || []).length}</span>
        <span><i class="mono-label">Dataset</i>${fmtInt(run.config?.train_rows || 0)} train / ${fmtInt(run.config?.valid_rows || 0)} valid</span>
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
        <div class="verdict-main"><span class="mono-label">Train verdict</span><strong>${esc(v.label || v.code)}</strong></div>
        <div class="verdict-stats">
          <span><i>Train</i>${fmtLoss(v.initial_train_loss)} → ${fmtLoss(v.final_train_loss)}</span>
          <span><i>Valid</i>${fmtLoss(v.initial_val_loss)} → ${fmtLoss(v.final_val_loss)}</span>
          <span><i>Train change</i>${v.improvement_pct !== null && v.improvement_pct !== undefined ? `${v.improvement_pct > 0 ? '−' : '+'}${Math.abs(v.improvement_pct).toFixed(1)}%` : '—'}</span>
          <span><i>Valid change</i>${(typeof v.initial_val_loss === 'number' && typeof v.final_val_loss === 'number' && v.initial_val_loss) ? `${v.final_val_loss > v.initial_val_loss ? '+' : '−'}${Math.abs(((v.final_val_loss - v.initial_val_loss) / v.initial_val_loss) * 100).toFixed(1)}%` : '—'}</span>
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
        <div><span class="mono-label">Train loss</span><b>${fmtLoss(t0?.[1])} <span class="arrow-sep">→</span> <em class="ok-text">${fmtLoss(t1?.[1])}</em></b></div>
        <div><span class="mono-label">Valid loss</span><b>${fmtLoss(v0?.[1])} <span class="arrow-sep">→</span> <em class="amber">${fmtLoss(v1?.[1])}</em></b></div>
        <div><span class="mono-label">Logged points</span><b>${train.length} train · ${valid.length} valid</b></div>
        <div><span class="mono-label">Checkpoints on disk</span><b>${(run.checkpoints || []).length ? run.checkpoints.map(c => c.replace('step_', '').replace('.safetensors', '')).join(' · ') : 'none yet'}</b></div>`;
    }
    const logSig = logs.length + '|' + (logs[logs.length - 1] || '');
    const logEl = $('#run-log');
    if (logEl.dataset.sig !== logSig) {
      const box = logEl;
      const near = box.scrollHeight - box.scrollTop - box.clientHeight < 80;
      box.dataset.sig = logSig;
      box.innerHTML = logs.length ? logs.map((l, i) => `<div class="log-line"><span class="log-n">${String(i + 1).padStart(3, '0')}</span><span>${highlightLog(l)}</span></div>`).join('') : `<div class="log-empty">${run.status === 'queued' || run.status === 'running' ? 'Waiting for the first real log tick from MLX…' : 'No training log was recorded for this run.'}</div>`;
      if (near) box.scrollTop = box.scrollHeight;
      $('#log-count').textContent = `${logs.length} tick${logs.length === 1 ? '' : 's'}`;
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
    modeTag.textContent = running ? 'Live' : 'Saved replay';
    modeTag.className = `tag ${running ? 'tag-lime live-tag' : ''}`;

    if (!snaps.length) {
      brainIndex = 0;
      renderer.setData(brain || { snapshots: [] }, 0);
      $('#brain-step-label').textContent = running ? 'Waiting for first checkpoint' : 'No checkpoints';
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

    $('#brain-step-label').textContent = `Step ${snap.step} / ${run.iters} · ${fmtClock(snap.ts)}`;
    $('#brain-steps').innerHTML = snaps.map((s, i) => `
      <button class="snap-chip ${i === brainIndex ? 'active' : ''} ${s.probs ? 'has-probs' : ''}" role="tab" aria-selected="${i === brainIndex}" data-snap-index="${i}" title="Checkpoint at iteration ${s.step}${s.probs ? ' · with probed next-token distribution' : ''}">
        <span class="snap-step">Step ${String(s.step).padStart(2, '0')}</span>
        <span class="snap-meta">${fmtClock(s.ts)}${s.probs ? ' · probed' : ''}</span>
      </button>`).join('');
    $('#brain-latest').hidden = autoFollow || snaps.length < 2;
    renderHonesty(snap);
    $('#conf-body').innerHTML = confidenceStripHtml(brain, snap);
    $('#tab-brain-count').textContent = String(snaps.length);
    const liveDot = $('#tab-brain-live'); if (liveDot) liveDot.hidden = !running;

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
    const ckptText = last ? `Last checkpoint · step ${last.step} · ${fmtDateTime(last.ts)}` : (run.status === 'running' || run.status === 'queued' ? 'No checkpoint saved yet' : 'No checkpoint saved');
    $('#brain-honesty').innerHTML = `
      <span class="honesty-ic">${icon('info', 15)}</span>
      <p><strong>Real signals:</strong> adapter weight change, next-token probabilities. <strong>Sampling:</strong> ${sampledLayers} of ${layersTotal} layers, ${sampledMods} of ${modsTotal} modules. <strong>Not a literal brain.</strong></p>
      <span class="honesty-ts mono-tag">${esc(ckptText)}</span>`;
  }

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
      ac.abort();
      clearTimeout(timer);
      chart?.destroy();
      renderer?.destroy();
      root = null;
    },
  };
}

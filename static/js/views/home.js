// Lab home: hero + 6-stage wizard pipeline rail + active stage plate + bench notes.
import { getWizard, setWizard } from '../api.js';
import { icon, esc, fmtInt } from '../ui.js';

const STEPS = [
  { key: 'model', label: 'Model', title: 'Choose the base model', icon: 'models' },
  { key: 'chat', label: 'Chat', title: 'Sanity-check the base model', icon: 'chat' },
  { key: 'data', label: 'Data', title: 'Pick training data', icon: 'data' },
  { key: 'train', label: 'Train', title: 'Configure and train', icon: 'train' },
  { key: 'eval', label: 'Evaluate', title: 'Compare base vs adapter', icon: 'evaluate' },
  { key: 'export', label: 'Export', title: 'Fuse and serve your model', icon: 'export' },
];

let ctxRef = null;
let rootEl = null;
let lastSig = '';
let bound = false;

function modelsBySlug(s) {
  return new Map((s.models || []).map(m => [m.slug, m]));
}

export function mount(el, ctx) {
  ctxRef = ctx;
  rootEl = el;
  lastSig = '';
  el.innerHTML = '<div class="page-loading"><span class="spinner"></span><span>Reading lab state…</span></div>';
  return { update: s => { if (s) render(s, false); }, destroy: () => { rootEl = null; } };
}

function derived(s) {
  const wiz = getWizard();
  const models = modelsBySlug(s);
  const downloaded = (s.models || []).filter(m => m.downloaded && m.kind !== 'fused');
  let selectedModel = s.active_model && models.get(s.active_model)?.downloaded ? s.active_model : null;
  if (!selectedModel) selectedModel = wiz.model && models.get(wiz.model)?.downloaded ? wiz.model : null;
  if (!selectedModel) selectedModel = s.default_model || downloaded[0]?.slug || null;
  const datasets = s.datasets || [];
  let selectedDataset = datasets.find(d => d.id === wiz.datasetId) || datasets.find(d => d.id === 'sample-hardware-shop') || datasets[0] || null;
  const doneRuns = (s.runs || []).filter(r => r.status === 'done');
  const latestDone = doneRuns[0] || null;
  const chatDone = !!(selectedModel && wiz.chatChecked?.[selectedModel]);
  const evalDone = !!(latestDone && wiz.evalChecked?.[latestDone.id]);
  const exportDone = !!(latestDone && (latestDone.fused_path || (s.serve && s.serve.ref === latestDone.id)));
  const stepsDone = [!!selectedModel, chatDone, !!selectedDataset, !!latestDone, evalDone, exportDone];
  const activeStep = Math.max(0, Math.min(5, Number(wiz.activeStep) || 0));
  return { wiz, models, downloaded, selectedModel, selectedModelObj: selectedModel ? models.get(selectedModel) : null,
    datasets, selectedDataset, doneRuns, latestDone, chatDone, evalDone, exportDone, stepsDone, activeStep };
}

function render(s, force) {
  if (!rootEl) return;
  const d = derived(s);
  const sig = JSON.stringify({
    activeStep: d.activeStep, selectedModel: d.selectedModel, selectedDataset: d.selectedDataset?.id,
    downloaded: d.downloaded.map(m => [m.slug, m.label, m.params]), datasets: d.datasets.map(x => [x.id, x.name, x.rows, x.builtin]),
    chatDone: d.chatDone, evalDone: d.evalDone, exportDone: d.exportDone,
    latestDone: d.latestDone ? [d.latestDone.id, d.latestDone.iters, d.latestDone.fused_path, d.latestDone.final_train_loss, d.latestDone.verdict?.label] : null,
    runsLen: (s.runs || []).length, serve: s.serve ? [d.latestDone?.id, s.serve.ref] : null, modelsLen: (s.models || []).length,
  });
  if (!force && sig === lastSig) return;
  lastSig = sig;

  const totalRuns = (s.runs || []).length;
  rootEl.innerHTML = `
  <div class="home">
    <section class="hero">
      <div class="hero-copy">
        <div class="eyebrow"><span class="eyebrow-rule"></span>Local model lab</div>
        <h1>Train a small<br>mind<span class="lime">.</span></h1>
        <p class="hero-lede">Pick a small open model, teach it your data with real LoRA training, watch its weights reorganize, then serve it from this Mac. No cloud, no Docker, no bill.</p>
        <div class="hero-chips">
          <span class="hero-chip">${icon('chip', 13)} MLX native</span>
          <span class="hero-chip">4-bit LoRA</span>
          <span class="hero-chip">127.0.0.1 only</span>
        </div>
      </div>
      <div class="spec-plate" aria-label="Lab readout">
        <div class="spec-top"><span>Specimen</span><span class="spec-cross">+</span></div>
        <div class="spec-body">
          <div class="spec-model">${esc(d.selectedModelObj?.label || 'No model')}</div>
          <div class="spec-sub">${esc(d.selectedModel || 'select a model')}</div>
        </div>
        <div class="spec-grid">
          <div><span class="mono-label">Runs logged</span><b>${String(totalRuns).padStart(2, '0')}</b></div>
          <div><span class="mono-label">Datasets</span><b>${String(d.datasets.length).padStart(2, '0')}</b></div>
          <div><span class="mono-label">Memory</span><b>${esc(String(s.system?.total_mem_gb || '—'))}<small>GB</small></b></div>
          <div><span class="mono-label">Stage</span><b>${String(d.stepsDone.filter(Boolean).length).padStart(2, '0')}<small>/06</small></b></div>
        </div>
        <div class="spec-bars" aria-hidden="true">${Array.from({ length: 28 }, (_, i) => `<i style="height:${6 + ((i * 7) % 13)}px"></i>`).join('')}</div>
      </div>
    </section>

    <section class="panel pipeline" aria-label="Wizard pipeline">
      <div class="panel-head">
        <div><span class="mono-label">Wizard pipeline</span></div>
        <div class="pipeline-progress"><span class="mono-tag">${d.stepsDone.filter(Boolean).length} / 6 stages cleared</span><span class="mini-segs">${d.stepsDone.map((x, i) => `<i class="${x ? 'on' : i === d.activeStep ? 'cur' : ''}"></i>`).join('')}</span></div>
      </div>
      <div class="rail" role="tablist" aria-label="Pipeline stages">
        ${STEPS.map((st, i) => {
          const done = d.stepsDone[i], active = i === d.activeStep;
          return `<button class="rail-step ${active ? 'active' : ''} ${done ? 'done' : ''}" role="tab" aria-selected="${active}" data-step="${i}" id="rail-${st.key}">
            <span class="rail-num">${done ? icon('check', 12) : String(i + 1).padStart(2, '0')}</span>
            <span class="rail-text"><span class="rail-label">${st.label}</span><span class="rail-state">${done ? 'Complete' : active ? 'In progress' : 'Up next'}</span></span>
          </button>`;
        }).join('')}
      </div>
      <div class="wizard-stage" id="wizard-stage" role="tabpanel" aria-labelledby="rail-${STEPS[d.activeStep].key}">
        ${stageHtml(d, s)}
      </div>
    </section>

    <section class="bench-notes" aria-label="How Crucible works">
      <article class="note-card">
        <span class="note-num">A</span>
        <h3>Real weights, not a mock</h3>
        <p>Every loss point, adapter delta and probability comes from MLX running on this Mac. If it isn't measured, it isn't drawn.</p>
      </article>
      <article class="note-card">
        <span class="note-num">B</span>
        <h3>Watch the brain change</h3>
        <p>Each checkpoint is read from <code>adapters.safetensors</code>: nodes grow with the LoRA weight delta, edges follow the architecture.</p>
      </article>
      <article class="note-card">
        <span class="note-num">C</span>
        <h3>Your Mac is the server</h3>
        <p>Fuse the adapter into the base model, then run a key-protected OpenAI-compatible endpoint on localhost.</p>
      </article>
    </section>
  </div>`;

  rootEl.querySelectorAll('.rail-step').forEach(btn => btn.addEventListener('click', () => {
    setWizard({ activeStep: Number(btn.dataset.step) });
    render(ctxRef.getState(), true);
  }));

  bindStage(d, s);
}

function stageHtml(d, s) {
  const i = d.activeStep;
  const st = STEPS[i];
  const head = (lede) => `
    <div class="stage-head">
      <div class="stage-title-wrap"><span class="stage-index">${String(i + 1).padStart(2, '0')}</span>
        <div><h2>${st.title}</h2><p>${lede}</p></div></div>
      <span class="tag ${d.stepsDone[i] ? 'tag-lime' : ''}">${d.stepsDone[i] ? 'Stage cleared' : 'Action needed'}</span>
    </div>`;

  if (i === 0) {
    const rows = d.downloaded.length ? d.downloaded.map(m => `
      <button class="choice-row ${d.selectedModel === m.slug ? 'selected' : ''}" data-pick-model="${esc(m.slug)}" aria-pressed="${d.selectedModel === m.slug}">
        <span class="choice-radio"><i></i></span>
        <span class="choice-main"><strong>${esc(m.label)}</strong><small>${esc(m.repo || m.slug)}</small></span>
        <span class="choice-meta"><span class="tag">${esc(m.params || '?')}</span><span class="tag">${esc(m.quant || '?')}</span><span class="mono-tag">${m.size_gb ? esc(m.size_gb) + ' GB' : (m.local_size_gb ? m.local_size_gb + ' GB' : '')}</span></span>
      </button>`).join('') : `<div class="inline-empty">${icon('models', 18)}<span>No models downloaded yet. Open Models to fetch the default 0.5B model.</span></div>`;
    return `${head('Start from a small 4-bit MLX model that fits comfortably in 16 GB of unified memory. The 0.5B default is fastest for a first run.')}
      <div class="choice-list">${rows}</div>
      <div class="stage-actions">
        <a class="btn btn-primary" href="${d.selectedModel ? `#/playground/${esc(d.selectedModel)}` : '#/models'}">${d.selectedModel ? 'Continue: test it in Chat' : 'Open Models'} ${icon('arrow', 14)}</a>
        <a class="btn btn-ghost" href="#/models">${icon('models', 14)} Browse model catalog</a>
      </div>`;
  }

  if (i === 1) {
    return `${head('Before training, ask the base model something from your domain. You will compare it with the tuned adapter later.')}
      <div class="stage-grid-2">
        <div class="stage-fact"><span class="mono-label">Base model</span><b>${esc(d.selectedModelObj?.label || 'Not selected')}</b><small>${esc(d.selectedModel || 'Pick one in stage 01')}</small></div>
        <div class="stage-fact"><span class="mono-label">Suggested probe</span><b class="mono-strong">“2 inch PVC pipe ka price kya hai?”</b><small>Also used for the brain confidence strip</small></div>
      </div>
      <div class="stage-actions">
        ${d.selectedModel ? `<a class="btn btn-primary" href="#/playground/${esc(d.selectedModel)}">${d.chatDone ? 'Back to Playground' : 'Open Playground'} ${icon('arrow', 14)}</a>` : `<a class="btn btn-primary" href="#/models">Pick a model first ${icon('arrow', 14)}</a>`}
        <span class="stage-note">${d.chatDone ? `${icon('check', 14)} Base model tested in chat` : 'Send one message in the Playground to clear this stage.'}</span>
      </div>`;
  }

  if (i === 2) {
    const rows = d.datasets.length ? d.datasets.map(ds => `
      <button class="choice-row ${d.selectedDataset?.id === ds.id ? 'selected' : ''}" data-pick-dataset="${esc(ds.id)}" aria-pressed="${d.selectedDataset?.id === ds.id}">
        <span class="choice-radio"><i></i></span>
        <span class="choice-main"><strong>${esc(ds.name)}</strong><small>${esc(ds.filename || ds.id)} · ${ds.train_rows} train / ${ds.valid_rows} valid</small></span>
        <span class="choice-meta">${ds.builtin ? '<span class="tag tag-lime">Sample</span>' : '<span class="tag">Custom</span>'}<span class="mono-tag">${fmtInt(ds.rows)} rows</span></span>
      </button>`).join('') : '<div class="inline-empty">No datasets yet. Upload a JSONL or CSV file in Datasets.</div>';
    return `${head('Use chat-style JSONL or prompt/completion CSV. Crucible validates rows, drops blanks, duplicates and oversized examples, masks prompt tokens and holds out 10% for validation.')}
      <div class="choice-list">${rows}</div>
      <div class="stage-actions">
        <a class="btn btn-primary" href="#/datasets">${icon('upload', 14)} Upload or inspect data</a>
        <a class="btn btn-ghost" href="#/train">Continue to Train ${icon('arrow', 14)}</a>
      </div>`;
  }

  if (i === 3) {
    const summary = [
      ['Model', d.selectedModelObj?.label || '—'],
      ['Dataset', d.selectedDataset ? `${d.selectedDataset.name} · ${d.selectedDataset.rows} rows` : '—'],
      ['Checkpoints', d.latestDone ? `latest run ${d.latestDone.id}` : 'every 10–20 iters, with brain snapshot'],
    ];
    return `${head('Review the preflight plan before a single step runs: usable rows, masked prompt tokens, trainable parameters, estimated memory and epochs.')}
      <div class="stage-facts">${summary.map(([k, v]) => `<div class="stage-fact"><span class="mono-label">${k}</span><b>${esc(v)}</b></div>`).join('')}</div>
      <div class="stage-actions">
        <a class="btn btn-primary" href="#/train">${icon('train', 14)} Open training bench</a>
        ${d.latestDone ? `<a class="btn btn-ghost" href="#/train/${esc(d.latestDone.id)}">Replay ${esc(d.latestDone.id)} ${icon('arrow', 14)}</a>` : ''}
      </div>`;
  }

  if (i === 4) {
    if (!d.latestDone) {
      return `${head('Run held-out prompts through the base model and the adapter side by side, then vote which answer is better. Votes build an adapter win rate.')}
        <div class="stage-gate">${icon('info', 16)} No completed training run yet. Clear stage 04 first, then return here.</div>
        <div class="stage-actions"><a class="btn btn-primary" href="#/train">Go to Train ${icon('arrow', 14)}</a></div>`;
    }
    const r = d.latestDone;
    return `${head('Run held-out prompts through the base model and the adapter side by side, then vote which answer is better. Votes build an adapter win rate.')}
      <div class="stage-fact stage-fact-wide"><span class="mono-label">Latest completed run</span>
        <b>${esc(r.id)} · ${esc(r.model_slug)} · ${r.iters} iters</b>
        <small>train ${Number(r.initial_train_loss).toFixed(3)} → ${Number(r.final_train_loss).toFixed(3)} · ${esc(r.verdict?.label || 'verdict pending')}</small></div>
      <div class="stage-actions">
        <a class="btn btn-primary" href="#/evaluate/${esc(r.id)}">${icon('evaluate', 14)} ${d.evalDone ? 'Open evaluation' : 'Evaluate base vs adapter'}</a>
        <span class="stage-note">${d.evalDone ? `${icon('check', 14)} Evaluation + votes recorded` : 'Vote on at least one prompt to clear this stage.'}</span>
      </div>`;
  }

  // export stage
  if (!d.latestDone) {
    return `${head('Bake the LoRA adapter into the base weights, then start a local OpenAI-compatible API protected by a generated key.')}
      <div class="stage-gate">${icon('info', 16)} Fuse and serving unlock after a completed training run.</div>
      <div class="stage-actions"><a class="btn btn-primary" href="#/train">Go to Train ${icon('arrow', 14)}</a></div>`;
  }
  const r = d.latestDone;
  const fused = !!r.fused_path;
  return `${head('Bake the LoRA adapter into the base weights, then start a local OpenAI-compatible API protected by a generated key.')}
    <div class="stage-grid-2">
      <div class="stage-fact"><span class="mono-label">RUN ${esc(r.id)}</span><b>${fused ? 'Fused model ready' : 'Adapter ready to fuse'}</b><small>${fused ? esc(r.fused_path) : 'LoRA adapter is stored in data/adapters/' + esc(r.id)}</small></div>
      <div class="stage-fact"><span class="mono-label">Local API</span><b>${s.serve ? esc(s.serve.url) : 'Not serving yet'}</b><small>${s.serve ? 'Bearer key required on every request' : 'Starts on 127.0.0.1:8080 (or next free port)'}</small></div>
    </div>
    <div class="stage-actions">
      <a class="btn btn-primary" href="#/export/${esc(r.id)}">${icon('export', 14)} ${fused ? 'Open Export & Serve' : 'Fuse & serve this run'}</a>
      <span class="stage-note">${d.exportDone ? `${icon('check', 14)} Fused model built` : 'Fuse the adapter, then launch the API.'}</span>
    </div>`;
}

function bindStage(d, s) {
  rootEl.querySelectorAll('[data-pick-model]').forEach(btn => btn.addEventListener('click', () => {
    setWizard({ model: btn.dataset.pickModel, activeStep: 0 });
    render(ctxRef.getState(), true);
  }));
  rootEl.querySelectorAll('[data-pick-dataset]').forEach(btn => btn.addEventListener('click', () => {
    setWizard({ datasetId: btn.dataset.pickDataset, activeStep: 2 });
    render(ctxRef.getState(), true);
  }));
}

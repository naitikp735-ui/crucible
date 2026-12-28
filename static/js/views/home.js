// Start here: five-step path from Models to Serve, driven by real state.
import { icon, esc, fmtInt } from '../ui.js';

let root = null;
let lastSig = '';

export function mount(el, ctx) {
  root = el; lastSig = '';
  root.innerHTML = '<div class="page-loading"><span class="spinner"></span><span>Reading state…</span></div>';
  return { update(s) { if (root && s) render(s); }, destroy() { root = null; } };
}

function render(s) {
  const downloaded = (s.models || []).filter(m => m.downloaded && m.kind !== 'fused');
  const datasets = s.datasets || [];
  const doneRuns = (s.runs || []).filter(r => r.status === 'done');
  const latest = doneRuns[0] || null;
  const tests = s.test_sets || [];
  const steps = [
    {
      n: 1, label: 'Models', title: 'Download a base model',
      body: downloaded.length ? `${downloaded.length} model${downloaded.length === 1 ? '' : 's'} on disk${s.active_model ? ` · active ${s.active_model}` : ''}` : 'Pick a small 4-bit MLX model that fits your Mac. Qwen 2.5 0.5B is the fastest first run.',
      done: downloaded.length > 0, href: '#/models', cta: downloaded.length ? 'Open Models' : 'Choose a model', icon: 'models',
    },
    {
      n: 2, label: 'Data', title: 'Add training data',
      body: datasets.length ? `${datasets.length} dataset${datasets.length === 1 ? '' : 's'} saved · ${fmtInt(datasets.reduce((a, d) => a + (d.rows || 0), 0))} rows total` : 'Upload JSONL or CSV, import from Hugging Face, or generate varied conversations with Data Maker.',
      done: datasets.length > 0, href: '#/datasets', cta: datasets.length ? 'Open Data' : 'Add data', icon: 'data',
    },
    {
      n: 3, label: 'Train', title: 'Train a LoRA adapter',
      body: latest ? `Latest run ${latest.id} · ${latest.model_slug} · ${latest.iters} iters${latest.final_train_loss != null ? ` · final loss ${Number(latest.final_train_loss).toFixed(3)}` : ''}` : 'Review the run plan, then start LoRA training through MLX. One job runs at a time with a live loss curve.',
      done: doneRuns.length > 0, href: latest ? `#/train/${latest.id}` : '#/train', cta: latest ? `Open ${latest.id}` : 'Open Train', icon: 'train',
    },
    {
      n: 4, label: 'Test', title: 'Compare answers side by side',
      body: tests.length ? `${tests.length} test set${tests.length === 1 ? '' : 's'} ready · base vs base + prompt vs trained, marked pass or fail` : 'Write your own test questions (kept separate from training data), then mark each answer pass or fail.',
      done: tests.length > 0, href: '#/test', cta: tests.length ? 'Open Test' : 'Write test questions', icon: 'flask',
    },
    {
      n: 5, label: 'Serve', title: 'Use it from your apps',
      body: s.serve ? `API online at ${s.serve.url}` : 'Start a local OpenAI-compatible API with multiple keys, per-key prompts and daily limits, request logs and an unanswered-question list.',
      done: !!s.serve, href: '#/export', cta: s.serve ? 'Open Serve' : 'Open Serve', icon: 'server',
    },
  ];
  const doneCount = steps.filter(x => x.done).length;
  const sig = JSON.stringify([doneCount, steps.map(x => [x.done, x.body]), s.serve?.url]);
  if (sig === lastSig) return;
  lastSig = sig;

  root.innerHTML = `
    <div class="page-head">
      <div>
        <div class="eyebrow">Start here</div>
        <h2 class="page-title">Train a small model on this Mac</h2>
        <p class="lede">Five steps, all local: pick a small open model, add your data, train a LoRA adapter with MLX, compare answers, then serve an OpenAI-compatible API on localhost. No Docker, no cloud bill, no mocked numbers.</p>
      </div>
      <div class="head-stats"><div class="stat-inline"><span class="mono-label">Steps done</span><b>${doneCount}<small>/5</small></b></div></div>
    </div>
    <div class="home-steps">
      ${steps.map(st => `<section class="panel home-step ${st.done ? 'done' : ''}">
        <div class="home-step-head">
          <span class="home-step-num">${st.done ? icon('check', 13) : String(st.n).padStart(2, '0')}</span>
          <span class="tag ${st.done ? 'tag-lime' : ''}">${st.done ? 'Done' : st.label}</span>
          <span class="grow"></span>
          ${icon(st.icon, 18)}
        </div>
        <h3>${esc(st.title)}</h3>
        <p>${esc(st.body)}</p>
        <a class="btn ${!st.done && st.n === steps.find(x => !x.done)?.n ? 'btn-primary' : 'btn-secondary'} btn-sm" href="${st.href}">${esc(st.cta)} ${icon('arrow', 13)}</a>
      </section>`).join('')}
    </div>
    <section class="panel" style="margin-top:16px">
      <div class="panel-body stack-sm">
        <span class="section-label">What is real here</span>
        <p class="help">Every loss point, validation score, adapter weight delta and next-token probability comes from MLX running on this Mac. Prompt tokens are masked during training. Data, models and adapters live in <code>~/.crucible</code> (change it with <code>CRUCIBLE_DATA</code>). Training, evaluation and serving call no external API — only model and dataset downloads use the internet.</p>
        <div class="row">
          <a class="btn btn-ghost btn-sm" href="#/playground">${icon('chat', 13)} Open Playground</a>
          <a class="btn btn-ghost btn-sm" href="#/runs">${icon('runs', 13)} All runs</a>
          <a class="btn btn-ghost btn-sm" href="/guide" target="_blank" rel="noopener">${icon('file', 13)} User guide</a>
        </div>
      </div>
    </section>`;
}

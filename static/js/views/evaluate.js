// Evaluate: base vs base+adapter side-by-side on held-out prompts, with winner votes + win rate.
import { api, getWizard, setWizard } from '../api.js';
import { icon, esc, toast, fmtLoss, fmtInt, spinner, renderErrorPanel } from '../ui.js';

let root = null;
let ctx = null;
let stateRef = null;
let optsSig = '';
let runId = '';
let results = null; // {run_id, results:[{prompt, base, adapter}], identical:[]}
let voteSummary = { base: 0, adapter: 0, tie: 0, total: 0, adapter_win_rate: null };
let votedIdx = new Map();
let loadingEval = false;
let loadingPrompts = false;
let runsLoadedOnce = false;
let promptToken = 0;
let validPrompts = [];

export function mount(el, context, params) {
  ctx = context; root = el; stateRef = null; optsSig = ''; results = null; loadingEval = false; votedIdx = new Map();
  const wiz = getWizard();
  runId = params?.runId || wiz.evalRunId || '';
  runsLoadedOnce = false;
  root.innerHTML = `
    <div class="page-head">
      <div>
        <div class="eyebrow"><span class="eyebrow-rule"></span>EVALUATION</div>
        <h1>Which one actually learned?</h1>
        <p class="lede">Run the same prompts through the base model and the base + LoRA adapter, side by side. Vote on the better answer — every vote is stored locally and feeds the adapter win rate.</p>
      </div>
    </div>
    <div id="ev-gate"></div>
    <div id="ev-main" hidden>
      <section class="panel ev-form-panel" aria-label="Evaluation setup">
        <div class="panel-head"><span class="mono-label">01 / PICK A RUN &amp; PROMPTS</span><span class="mono-tag">GREEDY DECODING · TEMP 0</span></div>
        <div class="panel-body">
          <div class="form-grid">
            <div class="field">
              <label for="ev-run">Trained run</label>
              <select class="select" id="ev-run"></select>
            </div>
            <div class="field">
              <label for="ev-maxtok">Max new tokens</label>
              <select class="select" id="ev-maxtok">
                <option value="80">80 tokens · quick</option>
                <option value="160" selected>160 tokens · standard</option>
                <option value="240">240 tokens · longer</option>
              </select>
            </div>
          </div>
          <div class="field ev-prompts-field">
            <div class="label-row"><label for="ev-prompts">Test prompts <span class="label-hint">one per line · up to 10</span></label>
              <button class="btn btn-ghost btn-sm" id="ev-load-valid" type="button">${icon('refresh', 13)} Reload held-out prompts</button></div>
            <textarea class="textarea mono-input" id="ev-prompts" rows="5" placeholder="2 inch PVC pipe ka price kya hai?&#10;Cement ka bag kitne ka hai?" spellcheck="false"></textarea>
            <p class="help" id="ev-prompts-help">Prompts from the run's held-out validation split load automatically. Edit or add your own.</p>
          </div>
          <div class="ev-run-strip" id="ev-run-strip"></div>
          <div class="stage-actions">
            <button class="btn btn-primary btn-lg" id="ev-run-btn" type="button">${icon('evaluate', 15)} Compare base vs adapter</button>
            <span class="stage-note">Base and adapter each load once, then answer every prompt in order.</span>
          </div>
          <div id="ev-error" role="alert"></div>
        </div>
      </section>
      <section class="panel results-panel" aria-label="Evaluation results">
        <div class="panel-head">
          <div><span class="mono-label">02 / SIDE-BY-SIDE</span><h3 class="panel-title">Base vs base + adapter</h3></div>
          <span class="mono-tag" id="ev-results-meta">NOT RUN YET</span>
        </div>
        <div id="ev-summary" class="eval-summary"></div>
        <div id="ev-results" class="eval-results"></div>
      </section>
    </div>`;

  const $ = sel => root.querySelector(sel);
  $('#ev-run').addEventListener('change', e => { selectRun(e.target.value, true); });
  $('#ev-load-valid').addEventListener('click', () => loadValidPrompts(runId, true));
  $('#ev-run-btn').addEventListener('click', runEvaluation);
  $('#ev-results').addEventListener('click', onVoteClick);

  return {
    update(s) {
      if (!root) return;
      stateRef = s;
      renderRuns(s);
    },
    destroy() { root = null; promptToken++; },
  };
}

function doneRuns(s) {
  return (s?.runs || []).filter(r => r.status === 'done');
}

function renderRuns(s) {
  const runs = doneRuns(s);
  const gate = root.querySelector('#ev-gate');
  const main = root.querySelector('#ev-main');
  if (!runs.length) {
    gate.innerHTML = `<div class="empty gate">
      <span class="empty-ic">${icon('evaluate', 26)}</span>
      <h3>No trained adapter to evaluate yet</h3>
      <p>Finish a training run first. Then you can compare the base model against its LoRA adapter here.</p>
      <a class="btn btn-primary" href="#/train">${icon('train', 14)} Open training bench</a>
    </div>`;
    main.hidden = true;
    optsSig = '';
    return;
  }
  gate.innerHTML = '';
  main.hidden = false;
  const sig = JSON.stringify(runs.map(r => [r.id, r.model_slug, r.iters, r.final_train_loss, r.verdict?.label, r.fused_path]));
  if (sig === optsSig) return;
  optsSig = sig;
  const sel = root.querySelector('#ev-run');
  const prev = runId;
  sel.innerHTML = runs.map(r => `<option value="${esc(r.id)}">${esc(r.id)} · ${esc(r.model_slug)} · ${r.iters} iters · ${esc(r.verdict?.label || r.status)}</option>`).join('');
  const firstLoad = !runsLoadedOnce;
  runsLoadedOnce = true;
  if (prev && runs.some(r => r.id === prev) && !firstLoad) {
    sel.value = prev;
    runId = prev;
    renderRunStrip(runs.find(r => r.id === prev));
  } else if (firstLoad && prev && runs.some(r => r.id === prev)) {
    sel.value = prev;
    runId = prev;
    renderRunStrip(runs.find(r => r.id === prev));
    loadValidPrompts(runId, true);
    loadVotes(runId);
  } else {
    // Prefer wizard's last evaluated run, else latest done run (runs sorted newest first).
    const wizRun = getWizard().evalRunId;
    runId = runs.some(r => r.id === wizRun) ? wizRun : runs[0].id;
    sel.value = runId;
    selectRun(runId, true);
  }
}

function renderRunStrip(run) {
  const strip = root.querySelector('#ev-run-strip');
  if (!strip) return;
  if (!run) { strip.innerHTML = ''; return; }
  const v = run.verdict || {};
  strip.innerHTML = `<div class="ev-strip-grid">
    <div><span class="mono-label">MODEL</span><b>${esc(run.model_slug)}</b></div>
    <div><span class="mono-label">DATASET</span><b>${esc(run.dataset_name || run.dataset_id)}</b></div>
    <div><span class="mono-label">TRAIN LOSS</span><b>${fmtLoss(run.initial_train_loss)} → <em class="lime">${fmtLoss(run.final_train_loss)}</em></b></div>
    <div><span class="mono-label">VERDICT</span><b>${esc(v.label || '—')}</b></div>
  </div>`;
}

async function selectRun(id, loadPrompts) {
  runId = id;
  setWizard({ evalRunId: id });
  results = null; votedIdx = new Map(); voteSummary = { base: 0, adapter: 0, tie: 0, total: 0, adapter_win_rate: null };
  renderRunStrip(doneRuns(stateRef || {}).find(r => r.id === id));
  root.querySelector('#ev-error').innerHTML = '';
  renderSummary();
  renderResults();
  if (loadPrompts) await loadValidPrompts(id, true);
  await loadVotes(id);
}

async function loadValidPrompts(id, fillTextarea) {
  if (!id || !root) return;
  const token = ++promptToken;
  const help = root.querySelector('#ev-prompts-help');
  if (!fillTextarea && validPrompts.length) return;
  loadingPrompts = true;
  if (help) help.textContent = 'Loading held-out prompts from this run…';
  try {
    const data = await api(`/api/runs/${encodeURIComponent(id)}/valid?limit=3`);
    if (token !== promptToken || !root) return;
    validPrompts = (data.valid || []).map(v => v.prompt).filter(Boolean);
    const ta = root.querySelector('#ev-prompts');
    if (fillTextarea) ta.value = validPrompts.join('\n');
    if (help) help.textContent = validPrompts.length
      ? `${validPrompts.length} held-out validation prompt${validPrompts.length === 1 ? '' : 's'} loaded from the 10% split. Edit freely; one prompt per line, max 10.`
      : 'This run has no held-out prompts on disk. Type your own test prompts above — one per line, max 10.';
  } catch (err) {
    if (token === promptToken && help) help.textContent = `Could not load held-out prompts (${err.message}). Type your own above.`;
  } finally { loadingPrompts = false; }
}

async function loadVotes(id) {
  if (!id) return;
  try {
    const data = await api(`/api/votes/${encodeURIComponent(id)}`);
    if (runId !== id || !root) return;
    voteSummary = data.summary || voteSummary;
    renderSummary();
  } catch { /* non-fatal */ }
}

function renderSummary() {
  const box = root?.querySelector('#ev-summary');
  if (!box) return;
  const s = voteSummary;
  const total = s.total || 0;
  const pct = (n) => total ? (n * 100 / total).toFixed(1) : 0;
  box.innerHTML = `
    <div class="winrate-main">
      <span class="mono-label">ADAPTER WIN RATE</span>
      <div class="winrate-big">${s.adapter_win_rate === null || s.adapter_win_rate === undefined ? '—' : Number(s.adapter_win_rate).toFixed(1) + '%'}</div>
      <span class="mono-tag">${total ? `from ${total} local vote${total === 1 ? '' : 's'}` : 'no votes yet — vote below'}</span>
    </div>
    <div class="winrate-side">
      <div class="winrate-bar" role="img" aria-label="${total ? `Adapter ${s.adapter} votes, tie ${s.tie}, base ${s.base}` : 'No votes'}">
        ${total ? `<span class="wr-adapter" style="width:${pct(s.adapter)}%"></span><span class="wr-tie" style="width:${pct(s.tie)}%"></span><span class="wr-base" style="width:${pct(s.base)}%"></span>` : '<span class="wr-none"></span>'}
      </div>
      <div class="winrate-counts">
        <span><i class="dot-sq lime"></i>Adapter wins <b>${s.adapter}</b></span>
        <span><i class="dot-sq amber"></i>Ties <b>${s.tie}</b></span>
        <span><i class="dot-sq muted"></i>Base wins <b>${s.base}</b></span>
      </div>
      <p class="winrate-note">${total ? 'Win rate counts only votes cast on this screen. Ties are excluded from the numerator.' : 'Run a comparison, then pick the better answer per prompt. Votes are stored in data/app.db.'}</p>
    </div>`;
}

function renderResults() {
  if (!root) return;
  const box = root.querySelector('#ev-results');
  const meta = root.querySelector('#ev-results-meta');
  if (loadingEval) {
    meta.textContent = 'EVALUATING…';
    box.innerHTML = `<div class="eval-loading">
      <span class="spinner"></span>
      <div><strong>Running real forward passes…</strong><p>Loading the base model, generating answers; then loading the adapter and generating again. This takes a few seconds on Apple silicon.</p></div>
    </div>`;
    return;
  }
  if (!results) {
    meta.textContent = 'NOT RUN YET';
    box.innerHTML = `<div class="empty small">
      <span class="empty-ic">${icon('evaluate', 22)}</span>
      <h3>No comparison yet</h3>
      <p>Pick a run and prompts above, then run the side-by-side comparison. Results and voting buttons will appear here.</p>
    </div>`;
    return;
  }
  meta.textContent = `${results.results.length} PROMPT${results.results.length === 1 ? '' : 'S'} · ${results.run_id}`;
  box.innerHTML = results.results.map((r, i) => {
    const same = results.identical?.[i];
    const voted = votedIdx.has(i) ? votedIdx.get(i) : null;
    return `<article class="eval-card" data-eval-card="${i}">
      <div class="eval-prompt">
        <span class="eval-num">${String(i + 1).padStart(2, '0')}</span>
        <p>${esc(r.prompt)}</p>
        ${same ? '<span class="tag tag-amber">IDENTICAL OUTPUT</span>' : '<span class="tag tag-lime">OUTPUTS DIFFER</span>'}
      </div>
      <div class="eval-answers">
        <div class="answer answer-base">
          <div class="answer-head"><span class="answer-tag amber">BASE MODEL</span><span class="mono-tag">no adapter</span></div>
          <div class="answer-text">${esc(r.base || '(empty reply)')}</div>
        </div>
        <div class="answer answer-adapter">
          <div class="answer-head"><span class="answer-tag lime">BASE + ADAPTER</span><span class="mono-tag">${esc(runId)}</span></div>
          <div class="answer-text">${esc(r.adapter || '(empty reply)')}</div>
        </div>
      </div>
      <div class="eval-vote">
        <span class="mono-label">WHICH ANSWER IS BETTER?</span>
        <div class="vote-btns" role="group" aria-label="Vote for prompt ${i + 1}">
          <button class="btn btn-vote base ${voted === 'base' ? 'chosen' : ''}" data-vote="base" data-idx="${i}" ${voted ? 'disabled' : ''}>${icon('thumbUp', 13)} Base better</button>
          <button class="btn btn-vote tie ${voted === 'tie' ? 'chosen' : ''}" data-vote="tie" data-idx="${i}" ${voted ? 'disabled' : ''}>Tie</button>
          <button class="btn btn-vote adapter ${voted === 'adapter' ? 'chosen' : ''}" data-vote="adapter" data-idx="${i}" ${voted ? 'disabled' : ''}>${icon('thumbUp', 13)} Adapter better</button>
        </div>
        <span class="vote-status" data-vote-status="${i}">${voted ? `${icon('check', 13)} Vote saved · ${voted === 'adapter' ? 'adapter' : voted === 'base' ? 'base' : 'tie'}` : ''}</span>
      </div>
    </article>`;
  }).join('');
}

async function runEvaluation() {
  if (loadingEval || !root) return;
  const prompts = root.querySelector('#ev-prompts').value.split(/\r?\n/).map(s => s.trim()).filter(Boolean);
  const errEl = root.querySelector('#ev-error');
  errEl.innerHTML = '';
  if (!runId) { errEl.innerHTML = `<div class="inline-error">${icon('warn', 14)}<span>Pick a completed run first.</span></div>`; return; }
  if (!prompts.length) { errEl.innerHTML = `<div class="inline-error">${icon('warn', 14)}<span>Add at least one test prompt.</span></div>`; return; }
  if (prompts.length > 10) { errEl.innerHTML = `<div class="inline-error">${icon('warn', 14)}<span>Ten prompts max per comparison — remove a few lines.</span></div>`; return; }
  const maxTokens = Number(root.querySelector('#ev-maxtok').value);
  loadingEval = true; results = null; votedIdx = new Map();
  root.querySelector('#ev-run-btn').disabled = true;
  root.querySelector('#ev-run-btn').innerHTML = `${spinner('Evaluating…')}`;
  renderResults();
  try {
    const data = await api('/api/evaluate', { method: 'POST', body: { run_id: runId, prompts, max_tokens: maxTokens } });
    if (!root) return;
    results = data;
    const wiz = getWizard();
    setWizard({ evalChecked: { ...(wiz.evalChecked || {}), [runId]: true }, evalCheckedAt: Date.now(), evalRunId: runId });
    await loadVotes(runId);
    toast('Side-by-side comparison ready. Vote on each prompt.', 'success', 'Evaluation complete');
  } catch (err) {
    if (root) errEl.innerHTML = `<div class="inline-error">${icon('warn', 14)}<span>${esc(err.message)}</span></div>`;
    toast(err.message, 'error', 'Evaluation failed');
  } finally {
    loadingEval = false;
    if (root) {
      const btn = root.querySelector('#ev-run-btn');
      btn.disabled = false; btn.innerHTML = `${icon('evaluate', 15)} Compare base vs adapter`;
      renderResults();
    }
  }
}

async function onVoteClick(e) {
  const btn = e.target.closest('[data-vote]');
  if (!btn || !results) return;
  const idx = Number(btn.dataset.idx);
  const winner = btn.dataset.vote;
  const r = results.results[idx];
  if (!r || votedIdx.has(idx)) return;
  const card = btn.closest('.eval-card');
  card.querySelectorAll('[data-vote]').forEach(b => { b.disabled = true; });
  try {
    const data = await api('/api/votes', { method: 'POST', body: {
      run_id: runId, prompt: r.prompt, base_text: r.base, adapter_text: r.adapter, winner,
    } });
    votedIdx.set(idx, winner);
    voteSummary = data.summary;
    if (root) {
      renderSummary();
      card.querySelectorAll('[data-vote]').forEach(b => { if (b.dataset.vote === winner) b.classList.add('chosen'); });
      const st = card.querySelector(`[data-vote-status="${idx}"]`);
      if (st) st.innerHTML = `${icon('check', 13)} Vote saved · ${winner === 'adapter' ? 'adapter' : winner === 'base' ? 'base' : 'tie'}`;
    }
    toast('Vote recorded.', 'success', winner === 'adapter' ? 'Adapter wins this prompt' : winner === 'base' ? 'Base wins this prompt' : 'Tie');
  } catch (err) {
    card.querySelectorAll('[data-vote]').forEach(b => { b.disabled = false; });
    toast(err.message, 'error', 'Vote not saved');
  }
}

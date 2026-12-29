// Test: write/upload test questions separate from training data, compare base vs base+prompt vs trained, mark pass/fail.
import { api, getWizard, setWizard } from '../api.js';
import { icon, esc, toast, fmtInt, fmtDateTime, confirmDialog, spinner, helpDot, copyText } from '../ui.js';

let root = null;
let ctx = null;
let stateRef = null;
let sets = [];
let setsSig = '';
let selectedSetId = null;
let selectedSet = null;
let setDetailToken = 0;
let editorText = '';
let editorName = '';
let editorOpen = false;
let editorError = '';
let savingSet = false;
let runId = '';
let systemPrompt = '';
let maxTokens = 160;
let temperature = 0;
let comparing = false;
let compareError = '';
let results = null; // {results, scores, marks, total_items, truncated, system, run_id, test_set_id}
let loadingMarks = false;
let marksToken = 0;
// "Make test questions from a dataset" generator
let genDatasetId = '';
let genCount = 10;
let genPrompt = '';
let genReply = '';
let genBusy = false;

export function mount(el, context, params) {
  ctx = context; root = el; stateRef = null; sets = []; setsSig = ''; selectedSetId = null; selectedSet = null;
  editorText = ''; editorName = ''; editorOpen = false; editorError = ''; savingSet = false;
  runId = params?.runId || ''; systemPrompt = ''; maxTokens = 160; temperature = 0;
  comparing = false; compareError = ''; results = null; loadingMarks = false;
  genDatasetId = ''; genCount = 10; genPrompt = ''; genReply = ''; genBusy = false;

  root.innerHTML = `
    <div class="page-head">
      <div>
        <div class="eyebrow">Test</div>
        <h2 class="page-title">Test against the base model</h2>
        <p class="lede">Write or upload questions that are separate from your training data. Crucible asks the base model, the base model with your system prompt, and your trained adapter side by side — then you mark each answer pass or fail and see the score.</p>
      </div>
    </div>
    <div class="stack">
      <section class="panel" aria-label="Test questions">
        <div class="panel-head"><span class="section-label">1 · Test questions</span><span class="mono-tag">Keep these separate from training rows</span></div>
        <div class="panel-body">
          <div class="test-layout">
            <div class="stack-sm">
              <div class="row-between"><span class="mono-label">Saved test sets</span><span class="manual-note"></span></div>
              <div class="test-set-list" id="test-set-list"><div class="page-loading small"><span class="spinner"></span></div></div>
              <button class="btn btn-secondary btn-sm" type="button" id="test-new-btn">${icon('plus', 13)} New test set</button>
            </div>
            <div id="test-editor"></div>
          </div>
          <details class="test-gen" id="test-gen">
            <summary>${icon('wand', 14)} Make test questions from a dataset</summary>
            <div class="stack-sm test-gen-body">
              <p class="help">Pick a saved dataset and how many unseen questions you want. Crucible builds a prompt you can paste into any chat tool — the same chat where you created the data works best. Bring the reply back here to review and save it as a test set. No API key needed.</p>
              <div class="test-gen-controls">
                <div class="field"><label for="test-gen-dataset">Dataset</label><select class="select" id="test-gen-dataset"><option value="">Loading datasets…</option></select></div>
                <div class="field test-gen-count"><label for="test-gen-count">How many questions</label><input class="input" type="number" id="test-gen-count" min="4" max="20" step="1" value="${genCount}"></div>
                <button class="btn btn-secondary" type="button" id="test-gen-build">${icon('file', 14)} Build prompt</button>
              </div>
              <div id="test-gen-prompt-wrap" hidden>
                <div class="field">
                  <div class="row-between"><label for="test-gen-prompt">Prompt for any chat tool</label>
                    <button class="btn btn-ghost btn-sm" type="button" id="test-gen-copy">${icon('copy', 13)} Copy prompt</button></div>
                  <textarea class="textarea mono-input" id="test-gen-prompt" rows="7" readonly></textarea>
                  <p class="help">Paste this into ChatGPT, Claude, Gemini or any chat tool. The reply should be JSONL lines — paste it below.</p>
                </div>
              </div>
              <div class="field"><label for="test-gen-reply">Paste the reply here <span class="label-hint">JSONL, JSON or one question per line</span></label>
                <textarea class="textarea mono-input" id="test-gen-reply" rows="4" placeholder='{"prompt":"…","expected":"…"}'>${esc(genReply)}</textarea></div>
              <div id="test-gen-err"></div>
              <div class="row">
                <button class="btn btn-primary" type="button" id="test-gen-use">${icon('edit', 14)} Review &amp; save as test set</button>
                <span class="help">Opens the test set editor with your pasted questions so you can review and edit them before saving. Nothing is saved yet.</span>
              </div>
            </div>
          </details>
        </div>
      </section>

      <section class="panel" aria-label="Run comparison">
        <div class="panel-head"><span class="section-label">2 · Compare three answers</span><span class="mono-tag">first 20 questions per run</span></div>
        <div class="panel-body">
          <div class="test-run-bar">
            <div class="field"><label for="test-run">Trained run</label><select class="select" id="test-run"></select></div>
            <div class="field"><label class="setting-label" for="test-system">System prompt ${helpDot('system_prompt', { system_prompt: { what: 'Extra instruction given to the base+prompt arm and the trained model. Leave blank to reuse the run\'s saved system prompt.', safe: 'Blank, or the same instruction you use in serving.', when: 'Set it to compare a shared persona or rule across all three columns.' } }, 'System prompt')}</label>
              <input class="input" id="test-system" value="${esc(systemPrompt)}" placeholder="Optional — e.g. Answer only from the shop FAQ."></div>
            <button class="btn btn-primary" type="button" id="test-run-btn" disabled>${icon('play', 14)} Run comparison</button>
          </div>
          <details class="cmd-preview" style="margin-top:10px"><summary>Answer options</summary>
            <div class="form-grid" style="margin-top:8px;max-width:520px">
              <div class="field"><label for="test-max">Max answer tokens</label><select class="select" id="test-max"><option value="80">80</option><option value="160" selected>160</option><option value="240">240</option></select></div>
              <div class="field"><label for="test-temp">Temperature</label><select class="select" id="test-temp"><option value="0">0 · same answer every time</option><option value="0.3">0.3</option><option value="0.7">0.7</option></select></div>
            </div>
          </details>
          <div id="test-compare-note"></div>
        </div>
      </section>

      <div id="test-results"></div>
    </div>`;

  root.querySelector('#test-new-btn').addEventListener('click', () => { editorOpen = true; editorError = ''; renderEditor(); });
  root.querySelector('#test-set-list').addEventListener('click', onSetListClick);
  root.querySelector('#test-run').addEventListener('change', e => {
    runId = e.target.value; results = null; compareError = '';
    setWizard({ evalRunId: runId });
    renderResults(); loadMarks();
  });
  root.querySelector('#test-system').addEventListener('input', e => { systemPrompt = e.target.value; });
  root.querySelector('#test-max').addEventListener('change', e => { maxTokens = Number(e.target.value) || 160; });
  root.querySelector('#test-temp').addEventListener('change', e => { temperature = Number(e.target.value) || 0; });
  root.querySelector('#test-run-btn').addEventListener('click', runComparison);
  setupTestGen();
  renderEditor();

  return {
    update: s => {
      if (!root || !s) return;
      stateRef = s;
      renderSets(s);
      renderRunOptions(s);
      renderCompareNote(s);
      renderGenDatasets(s);
    },
    destroy: () => { root = null; },
  };
}

// ---------- make test questions from a dataset ----------

function setupTestGen() {
  const sel = root.querySelector('#test-gen-dataset');
  const countEl = root.querySelector('#test-gen-count');
  const buildBtn = root.querySelector('#test-gen-build');
  const wrap = root.querySelector('#test-gen-prompt-wrap');
  const promptEl = root.querySelector('#test-gen-prompt');
  const replyEl = root.querySelector('#test-gen-reply');
  const errEl = root.querySelector('#test-gen-err');
  const showError = msg => { if (errEl) errEl.innerHTML = msg ? `<div class="inline-error">${icon('warn', 14)}<span>${esc(msg)}</span></div>` : ''; };

  sel.addEventListener('change', () => {
    genDatasetId = sel.value;
    genPrompt = '';
    wrap.hidden = true;
    showError('');
  });
  countEl.addEventListener('input', () => { genCount = Number(countEl.value) || 10; });
  replyEl.addEventListener('input', () => { genReply = replyEl.value; showError(''); });

  buildBtn.addEventListener('click', async () => {
    if (genBusy) return;
    genDatasetId = sel.value;
    if (!genDatasetId) { toast('Pick a saved dataset first.', 'warn'); return; }
    const count = Math.max(4, Math.min(20, Math.round(Number(countEl.value) || 10)));
    countEl.value = String(count); genCount = count;
    genBusy = true; buildBtn.disabled = true; buildBtn.innerHTML = spinner('Building…'); showError('');
    try {
      const res = await api('/api/test-sets/prompt', { method: 'POST', body: { dataset_id: genDatasetId, count } });
      genPrompt = res.prompt || '';
      promptEl.value = genPrompt;
      wrap.hidden = !genPrompt;
      toast(`Prompt ready for ${res.count} questions from ${res.dataset_name}.`, 'success');
    } catch (err) {
      genPrompt = ''; wrap.hidden = true; showError(err.message);
      toast(err.message, 'error');
    }
    genBusy = false; buildBtn.disabled = false; buildBtn.innerHTML = `${icon('file', 14)} Build prompt`;
  });

  root.querySelector('#test-gen-copy').addEventListener('click', async () => {
    if (!genPrompt) return;
    await copyText(genPrompt, 'Prompt copied — paste it into any chat tool');
  });

  root.querySelector('#test-gen-use').addEventListener('click', () => {
    const text = replyEl.value.trim();
    if (!text) { showError("Paste the chat tool's reply first."); return; }
    const parsed = parseQuestionText(text);
    if (parsed.error) { showError(parsed.error); return; }
    const ds = (stateRef?.datasets || []).find(d => d.id === genDatasetId);
    editorOpen = true; editorError = '';
    editorName = `${ds?.name || 'Dataset'} — unseen questions`.slice(0, 80);
    editorText = text;
    genReply = text;
    showError('');
    renderEditor();
    root.querySelector('#test-editor')?.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
    toast(`Loaded ${parsed.items.length} question${parsed.items.length === 1 ? '' : 's'} into the editor — review and save.`, 'info');
  });
}

function renderGenDatasets(s) {
  const sel = root?.querySelector('#test-gen-dataset');
  if (!sel) return;
  const datasets = s.datasets || [];
  const sig = JSON.stringify(datasets.map(d => [d.id, d.name, d.rows]));
  if (sel.dataset.sig !== sig) {
    sel.dataset.sig = sig;
    const prev = genDatasetId || sel.value;
    sel.innerHTML = datasets.length
      ? '<option value="">Pick a dataset…</option>' + datasets.map(d => `<option value="${esc(d.id)}">${esc(d.name)} · ${fmtInt(d.rows)} rows</option>`).join('')
      : '<option value="">No saved datasets yet — make one in Data</option>';
    if (datasets.some(d => d.id === prev)) sel.value = prev;
    else sel.value = '';
    genDatasetId = sel.value;
  }
  const buildBtn = root.querySelector('#test-gen-build');
  if (buildBtn && !genBusy) buildBtn.disabled = !datasets.length;
}

// ---------- test sets ----------

function renderSets(s) {
  sets = s.test_sets || [];
  if (!selectedSetId || !sets.some(t => t.id === selectedSetId)) {
    selectedSetId = sets.length ? sets[0].id : null;
    selectedSet = null;
  }
  const sig = JSON.stringify(sets) + '|' + selectedSetId;
  if (sig !== setsSig) {
    setsSig = sig;
    const list = root.querySelector('#test-set-list');
    if (!sets.length) list.innerHTML = '<div class="inline-empty">No test sets yet. Create one on the right.</div>';
    else {
      list.innerHTML = sets.map(t => `<button type="button" class="test-set-row ${selectedSetId === t.id ? 'selected' : ''}" data-test-set="${esc(t.id)}">
        <span><strong>${esc(t.name)}</strong><small>${t.count} question${t.count === 1 ? '' : 's'} · ${esc(fmtDateTime(t.created_at))}</small></span>
        <span class="icon-btn xs" data-del-test-set="${esc(t.id)}" role="button" aria-label="Delete ${esc(t.name)}" title="Delete test set">${icon('trash', 13)}</span>
      </button>`).join('');
    }
    if (selectedSetId) loadSetDetail(selectedSetId);
    else { selectedSet = null; renderEditor(); }
  }
  if (s.test_sets && !editorOpen && sets.length && !selectedSet) renderEditor();
}

async function loadSetDetail(id) {
  const token = ++setDetailToken;
  try {
    const ts = await api(`/api/test-sets/${encodeURIComponent(id)}`);
    if (token !== setDetailToken || !root) return;
    selectedSet = ts;
    editorOpen = false;
    renderEditor();
    updateRunButton();
    loadMarks();
  } catch (err) { toast(err.message, 'error', 'Could not load test set'); }
}

function onSetListClick(e) {
  const del = e.target.closest('[data-del-test-set]');
  if (del) {
    e.stopPropagation();
    const id = del.dataset.delTestSet;
    const ts = sets.find(t => t.id === id);
    confirmDialog({ title: `Delete test set "${ts?.name || id}"?`, body: 'Its pass/fail marks for this test set are removed too. Training data is not affected.', confirmLabel: 'Delete test set', danger: true }).then(async ok => {
      if (!ok) return;
      try {
        await api(`/api/test-sets/${encodeURIComponent(id)}`, { method: 'DELETE' });
        if (selectedSetId === id) { selectedSetId = null; results = null; compareError = ''; }
        setsSig = '';
        toast('Test set deleted.', 'info');
        await ctx.refresh(true);
        renderResults();
      } catch (err) { toast(err.message, 'error'); }
    });
    return;
  }
  const row = e.target.closest('[data-test-set]');
  if (row) {
    selectedSetId = row.dataset.testSet;
    results = null; compareError = ''; editorOpen = false;
    setsSig = '';
    renderSets(stateRef || {});
    renderResults();
  }
}

function parseQuestionText(text) {
  let raw = String(text || '').trim();
  if (!raw) return { items: [], error: 'Add at least one test question.' };
  const fenced = raw.match(/```[a-zA-Z0-9_-]*\s*([\s\S]*?)```/);
  if (fenced) raw = fenced[1].trim();
  // JSON array or JSONL objects
  if (raw.startsWith('[') || raw.startsWith('{')) {
    try {
      const arr = raw.startsWith('[') ? JSON.parse(raw) : raw.split(/\r?\n/).filter(l => l.trim()).map(l => JSON.parse(l));
      const items = [];
      for (const o of arr) {
        if (typeof o === 'string') { if (o.trim()) items.push({ prompt: o.trim() }); }
        else if (o && typeof o === 'object') {
          const p = o.prompt ?? o.question;
          if (p && String(p).trim()) items.push({ prompt: String(p).trim(), expected: String(o.expected ?? o.answer ?? '').trim(), system: String(o.system ?? '').trim() });
        }
      }
      if (!items.length) return { items: [], error: 'No questions found in that JSON.' };
      return { items };
    } catch { /* fall through to line parsing */ }
  }
  const lines = raw.split(/\r?\n/).map(l => l.trim()).filter(l => l && !l.startsWith('#'));
  // CSV header containing question/prompt
  if (lines.length && lines[0].includes(',') && /(^|,)\s*(question|prompt)\s*(,|$)/i.test(lines[0])) {
    const headers = lines[0].split(',').map(h => h.trim().toLowerCase());
    const pi = headers.findIndex(h => h === 'prompt' || h === 'question');
    const ei = headers.findIndex(h => h === 'expected' || h === 'answer');
    const si = headers.findIndex(h => h === 'system');
    const items = lines.slice(1).map(line => {
      const cols = line.split(',');
      return { prompt: (cols[pi] || '').trim(), expected: ei >= 0 ? (cols[ei] || '').trim() : '', system: si >= 0 ? (cols[si] || '').trim() : '' };
    }).filter(x => x.prompt);
    if (!items.length) return { items: [], error: 'No questions found in that CSV.' };
    return { items };
  }
  const items = lines.map(line => {
    if (line.startsWith('{')) {
      try {
        const o = JSON.parse(line);
        const p = o.prompt ?? o.question;
        if (p) return { prompt: String(p).trim(), expected: String(o.expected ?? o.answer ?? '').trim(), system: String(o.system ?? '').trim() };
      } catch { /* plain line */ }
    }
    const parts = line.split('\t');
    return { prompt: parts[0].trim(), expected: (parts[1] || '').trim(), system: '' };
  }).filter(x => x.prompt);
  if (!items.length) return { items: [], error: 'Add at least one test question.' };
  return { items };
}

function renderEditor() {
  const box = root?.querySelector('#test-editor');
  if (!box) return;
  if (!editorOpen && selectedSet) {
    const items = selectedSet.items || [];
    box.innerHTML = `<div class="row-between" style="margin-bottom:8px">
        <div><span class="mono-label">Selected test set</span><h3 style="font-size:16px;margin-top:2px">${esc(selectedSet.name)} <small class="muted-text small-text">· ${items.length} question${items.length === 1 ? '' : 's'}</small></h3></div>
        <button class="btn btn-ghost btn-sm" type="button" id="test-edit-btn">${icon('edit', 13)} New test set</button>
      </div>
      <div class="ds-preview-wrap"><table class="data-table">
        <thead><tr><th>#</th><th>Question</th><th>Expected answer (optional)</th></tr></thead>
        <tbody>${items.slice(0, 12).map((it, i) => `<tr><td class="num">${String(i + 1).padStart(2, '0')}</td><td>${esc(it.prompt)}</td><td class="muted-text">${esc(it.expected || '—')}</td></tr>`).join('')}</tbody>
      </table></div>
      ${items.length > 12 ? `<p class="help" style="margin-top:6px">Showing first 12 of ${items.length}. Comparison uses the first 20.</p>` : ''}`;
    box.querySelector('#test-edit-btn')?.addEventListener('click', () => { editorOpen = true; editorError = ''; renderEditor(); });
    return;
  }
  if (!editorOpen) {
    box.innerHTML = `<div class="inline-empty"><div><p style="margin-bottom:8px">Create a test set with questions that are not in your training data.</p>
      <button class="btn btn-secondary btn-sm" type="button" id="test-open-editor">${icon('plus', 13)} Write test questions</button></div></div>`;
    box.querySelector('#test-open-editor')?.addEventListener('click', () => { editorOpen = true; editorError = ''; renderEditor(); });
    return;
  }
  if (!editorName && !editorText) editorName = '';
  box.innerHTML = `
    <div class="stack-sm upload-questions">
      <div class="field"><label for="test-set-name">Test set name</label>
        <input class="input" id="test-set-name" maxlength="80" placeholder="e.g. Shop FAQ — unseen questions" value="${esc(editorName)}"></div>
      <div class="field">
        <div class="row-between"><label for="test-set-text">Questions <span class="label-hint">one per line · optional expected answer after a Tab</span></label>
          <label class="btn btn-ghost btn-sm" for="test-set-file">${icon('upload', 13)} Upload file</label>
          <input type="file" id="test-set-file" accept=".txt,.csv,.jsonl,.json,text/plain,text/csv" hidden></div>
        <textarea class="textarea mono-input" id="test-set-text" rows="7" placeholder="2 inch PVC pipe ka price kya hai?&#10;Do you deliver to Pune?&#9;Yes, delivery to Pune takes 2 days.">${esc(editorText)}</textarea>
      </div>
      <p class="help">Plain lines, JSONL rows like <code>{"prompt":"…","expected":"…"}</code>, or CSV with a <code>question</code> / <code>expected</code> header. Up to 200 questions; the comparison runs the first 20.</p>
      <div id="test-editor-err">${editorError ? `<div class="inline-error">${icon('warn', 14)}<span>${esc(editorError)}</span></div>` : ''}</div>
      <div class="row">
        <button class="btn btn-primary" type="button" id="test-save-set" ${savingSet ? 'disabled' : ''}>${savingSet ? spinner('Saving…') : `${icon('check', 14)} Save test set`}</button>
        <button class="btn btn-ghost" type="button" id="test-cancel-edit">Cancel</button>
      </div>
    </div>`;
  const nameEl = box.querySelector('#test-set-name');
  const textEl = box.querySelector('#test-set-text');
  nameEl.addEventListener('input', () => { editorName = nameEl.value; });
  textEl.addEventListener('input', () => { editorText = textEl.value; });
  box.querySelector('#test-set-file').addEventListener('change', async e => {
    const f = e.target.files?.[0];
    if (!f) return;
    if (f.size > 1024 * 1024) { toast('File is larger than 1 MB. Paste only your test questions.', 'warn'); e.target.value = ''; return; }
    try {
      editorText = await f.text();
      if (textEl) textEl.value = editorText;
      if (!editorName) { editorName = f.name.replace(/\.[^.]+$/, ''); nameEl.value = editorName; }
      toast(`Loaded ${f.name}. Edit or save it as a test set.`, 'info');
    } catch { toast('Could not read that file.', 'error'); }
    e.target.value = '';
  });
  box.querySelector('#test-cancel-edit').addEventListener('click', () => {
    editorOpen = false; editorError = '';
    renderEditor();
  });
  box.querySelector('#test-save-set').addEventListener('click', saveTestSet);
}

async function saveTestSet() {
  const name = (root.querySelector('#test-set-name')?.value || '').trim() || 'My test questions';
  const text = root.querySelector('#test-set-text')?.value || '';
  const parsed = parseQuestionText(text);
  if (parsed.error) {
    editorError = parsed.error; renderEditor();
    root.querySelector('#test-set-text')?.focus();
    return;
  }
  savingSet = true; editorError = ''; renderEditor();
  try {
    const ts = await api('/api/test-sets', { method: 'POST', body: { name, items: parsed.items } });
    savingSet = false;
    editorText = ''; editorName = ''; editorOpen = false;
    selectedSetId = ts.id; selectedSet = ts; results = null; compareError = '';
    setsSig = '';
    toast(`Saved "${ts.name}" with ${ts.items?.length || parsed.items.length} questions.`, 'success', 'Test set ready');
    await ctx.refresh(true);
    if (!sets.some(t => t.id === ts.id)) {
      sets = [{ id: ts.id, name: ts.name, count: ts.items?.length || parsed.items.length, created_at: ts.created_at }, ...sets];
    }
    selectedSetId = ts.id; selectedSet = ts;
    setsSig = '';
    renderSets({ test_sets: sets });
    renderEditor();
    renderResults();
  } catch (err) {
    savingSet = false;
    editorError = err.message;
    renderEditor();
    toast(err.message, 'error', 'Test set not saved');
  }
}

// ---------- run options / compare ----------

function renderRunOptions(s) {
  const sel = root?.querySelector('#test-run');
  if (!sel) return;
  const runs = (s.runs || []).filter(r => r.has_adapter || r.status === 'done');
  const prev = runId || getWizard().evalRunId || '';
  if (!runs.some(r => r.id === prev)) runId = runs[0]?.id || '';
  const sig = JSON.stringify(runs.map(r => [r.id, r.model_slug, r.status])) + '|' + runId;
  if (sel.dataset.sig === sig) return;
  sel.dataset.sig = sig;
  sel.innerHTML = runs.length
    ? runs.map(r => `<option value="${esc(r.id)}" ${r.id === runId ? 'selected' : ''}>${esc(r.id)} · ${esc(r.model_slug)} · ${esc(r.status)}</option>`).join('')
    : '<option value="">No trained runs yet — train a model first</option>';
  sel.value = runId;
  updateRunButton();
}

function renderCompareNote(s) {
  const note = root?.querySelector('#test-compare-note');
  if (!note) return;
  if (!selectedSet) { note.innerHTML = `<p class="stage-note">Pick or create a test set first, then choose a trained run.</p>`; return; }
  if (!runId) { note.innerHTML = `<p class="stage-note">No trained run with an adapter yet. <a href="#/train">Train a model</a> first.</p>`; return; }
  if (!comparing && !results) {
    note.innerHTML = `<p class="stage-note">This runs ${Math.min(selectedSet.items?.length || 0, 20)} question(s) through the base model, the base model with the system prompt, and your trained adapter. On this Mac it can take a minute or more — keep this tab open.</p>`;
  } else if (!comparing) note.innerHTML = '';
  updateRunButton();
}

function updateRunButton() {
  const btn = root?.querySelector('#test-run-btn');
  const note = root?.querySelector('#test-compare-note');
  if (!btn) return;
  btn.disabled = comparing || !selectedSet || !runId || !selectedSetId;
  if (comparing) btn.innerHTML = spinner('Comparing…');
  else btn.innerHTML = `${icon('play', 14)} Run comparison`;
  if (comparing && note) note.innerHTML = `<div class="page-loading"><span class="spinner"></span><span>Running base, base + prompt, and trained on the first ${Math.min(selectedSet?.items?.length || 0, 20)} question(s)…</span></div>`;
}

async function loadMarks() {
  if (!selectedSetId || !runId || comparing) return;
  const token = ++marksToken;
  loadingMarks = true;
  try {
    const res = await api(`/api/test/marks?run_id=${encodeURIComponent(runId)}&test_set_id=${encodeURIComponent(selectedSetId)}`);
    if (token !== marksToken || !root) return;
    if (results && results.run_id === runId && results.test_set_id === selectedSetId) {
      results.marks = res.marks || {};
      results.scores = res.scores || results.scores;
    }
  } catch { /* no marks yet */ }
  loadingMarks = false;
}

async function runComparison() {
  if (comparing || !selectedSetId || !runId) return;
  comparing = true; compareError = ''; results = null;
  updateRunButton(); renderResults();
  try {
    const body = { test_set_id: selectedSetId, run_id: runId, max_tokens: maxTokens, temperature };
    if (systemPrompt.trim()) body.system = systemPrompt.trim();
    const res = await api('/api/test/run', { method: 'POST', body });
    results = res;
    comparing = false;
    toast(`Compared ${res.results.length} question(s). Mark each answer pass or fail to score it.`, 'success', 'Comparison finished');
  } catch (err) {
    comparing = false;
    compareError = err.message;
    toast(err.message, 'error', 'Comparison failed');
  }
  updateRunButton(); renderCompareNote(stateRef || {}); renderResults();
}

function scoreCard(label, col) {
  const sc = results.scores?.[col] || { passed: 0, marked: 0, total: results.results?.length || 0, pct: 0 };
  const best = Math.max(...['base', 'prompted', 'trained'].map(c => results.scores?.[c]?.passed || 0));
  const winner = best > 0 && sc.passed === best && col !== 'base' ? true : false;
  return `<div class="score-card ${best > 0 && sc.passed === best ? 'winner' : ''}">
    <span class="mono-label">${esc(label)}</span>
    <span class="score-pct">${sc.pct.toFixed(0)}%</span>
    <span class="small-text muted-text">${sc.passed} passed · ${sc.marked} marked · ${sc.total} total</span>
    <div class="score-bar"><span style="width:${Math.max(0, Math.min(100, sc.pct))}%"></span></div>
    ${best > 0 && sc.passed === best ? '<span class="mono-tag ok-text">Highest score</span>' : ''}
  </div>`;
}

function renderResults() {
  const box = root?.querySelector('#test-results');
  if (!box) return;
  if (comparing) { box.innerHTML = `<section class="panel"><div class="panel-body"><div class="page-loading"><span class="spinner"></span><span>Generating answers from base, base + system prompt, and trained…</span></div></div></section>`; return; }
  if (compareError) { box.innerHTML = `<div class="inline-error">${icon('warn', 15)}<span>${esc(compareError)}</span></div>`; return; }
  if (!results) { box.innerHTML = ''; return; }
  const res = results.results || [];
  const markOf = (key, col) => results.marks?.[`${key}:${col}`];
  const marks = results.marks || {};
  box.innerHTML = `<section class="panel">
    <div class="panel-head"><span class="section-label">Results · ${esc(results.run_id)}</span><span class="mono-tag">${res.length} of ${results.total_items} questions${results.truncated ? ' · first 20 shown' : ''}</span></div>
    <div class="panel-body">
      ${results.system ? `<div class="notice notice-info" style="margin-bottom:10px">${icon('info', 15)}<span>System prompt used: ${esc(results.system)}</span></div>` : ''}
      <div class="test-scores">
        ${scoreCard('Base model', 'base')}
        ${scoreCard('Base + system prompt', 'prompted')}
        ${scoreCard('Trained model', 'trained')}
      </div>
      ${results.truncated ? `<div class="notice notice-warn" style="margin-bottom:10px">${icon('warn', 15)}<span>This test set has ${results.total_items} questions. Comparison and scores use the first 20.</span></div>` : ''}
      <div class="stack-sm">
        ${res.map((r, idx) => `<article class="test-item">
          <div class="test-item-head">
            <div class="row"><span class="mono-tag">Q${idx + 1}</span>${r.item_key ? '' : ''}</div>
            <div class="test-q">${esc(r.prompt)}</div>
            ${r.expected ? `<div class="test-expected"><strong>Expected:</strong> ${esc(r.expected)}</div>` : ''}
            ${r.system ? `<div class="test-expected"><strong>Item system prompt:</strong> ${esc(r.system)}</div>` : ''}
          </div>
          <div class="test-cols">
            ${[['base', 'Base model'], ['prompted', 'Base + prompt'], ['trained', 'Trained']].map(([col, label]) => {
              const m = marks[`${r.item_key}:${col}`];
              return `<div class="test-col" data-col="${col}">
                <div class="test-col-head"><strong>${label}</strong>
                  <div class="mark-btns">
                    <button type="button" class="mark-btn pass ${m === true ? 'active' : ''}" data-mark="${esc(r.item_key)}" data-col="${col}" data-passed="1" aria-pressed="${m === true}">${icon('check', 11)} Pass</button>
                    <button type="button" class="mark-btn fail ${m === false ? 'active' : ''}" data-mark="${esc(r.item_key)}" data-col="${col}" data-passed="0" aria-pressed="${m === false}">${icon('x', 11)} Fail</button>
                  </div>
                </div>
                <div class="test-answer">${esc(r[col] || '(empty reply)')}</div>
              </div>`;
            }).join('')}
          </div>
        </article>`).join('')}
      </div>
    </div>
  </section>`;
  box.querySelectorAll('[data-mark]').forEach(btn => btn.addEventListener('click', () => setMark(btn)));
}

async function setMark(btn) {
  if (!results) return;
  const item_key = btn.dataset.mark, column = btn.dataset.col, passed = btn.dataset.passed === '1';
  btn.disabled = true;
  try {
    const res = await api('/api/test/marks', { method: 'POST', body: {
      run_id: results.run_id, test_set_id: results.test_set_id, item_key, column, passed,
    }});
    results.marks = res.marks || results.marks;
    results.scores = res.scores || results.scores;
    renderResults();
  } catch (err) { btn.disabled = false; toast(err.message, 'error', 'Could not save mark'); }
}

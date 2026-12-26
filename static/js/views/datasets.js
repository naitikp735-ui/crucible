// Datasets: upload JSONL/CSV, map columns, preview, validate, inspect saved datasets.
import { api, getWizard, setWizard } from '../api.js';
import { icon, esc, toast, fmtInt, fmtBytes, confirmDialog, spinner, fmtDateTime, renderErrorPanel } from '../ui.js';

const PROMPT_KEYS = ['prompt', 'question', 'instruction', 'input'];
const COMPLETION_KEYS = ['completion', 'answer', 'output', 'response'];

let root = null;
let ctx = null;
let stateRef = null;
let savedSig = '';
let selectedId = null;
let pending = null; // { filename, name, content, kind, headers, mapping }
let detailToken = 0;

export function mount(el, context) {
  ctx = context; root = el; stateRef = null; savedSig = ''; selectedId = null; pending = null;
  root.innerHTML = `
    <div class="page-head">
      <div>
        <div class="eyebrow"><span class="eyebrow-rule"></span>DATASET INTAKE</div>
        <h1>Teach it your data.</h1>
        <p class="lede">Upload chat-style JSONL or prompt/completion CSV. Rows are validated, deduplicated, trimmed of oversized examples, and split 90/10 into train and validation sets.</p>
      </div>
    </div>

    <section class="panel upload-panel" aria-label="Upload dataset">
      <div class="panel-head"><span class="mono-label">01 / UPLOAD &amp; VALIDATE</span><span class="mono-tag">MAX 5 MB · JSONL OR CSV</span></div>
      <div class="panel-body">
        <div class="upload-grid">
          <div>
            <input type="file" id="ds-file" accept=".jsonl,.json,.csv,text/csv,application/json" hidden>
            <label class="dropzone" id="dropzone" for="ds-file" tabindex="0">
              <span class="dropzone-ic">${icon('upload', 24)}</span>
              <strong id="dz-title">Drop a .jsonl or .csv here</strong>
              <span id="dz-sub">or click to choose a file from this Mac</span>
              <span class="dropzone-formats"><code>JSONL</code> <code>CSV</code></span>
            </label>
            <div class="schema-note">
              <span class="mono-label">ACCEPTED ROW SHAPES</span>
              <ul>
                <li><code>{"messages":[{"role":"user","content":"…"},{"role":"assistant","content":"…"}]}</code></li>
                <li><code>{"prompt":"…","completion":"…"}</code> — also <code>question/answer</code>, <code>instruction/output</code></li>
                <li>CSV columns: prompt + completion (or question + answer). Pick the columns below.</li>
              </ul>
            </div>
          </div>
          <div class="upload-form">
            <div class="field">
              <label for="ds-name">Dataset name</label>
              <input class="input" id="ds-name" type="text" maxlength="80" placeholder="e.g. Shop FAQ — Hindi + English">
            </div>
            <div class="field" id="ds-mapping" hidden>
              <span class="label-row"><span class="mono-label">CSV COLUMN MAPPING</span></span>
              <div class="form-grid">
                <div class="field">
                  <label for="ds-prompt-col">Prompt column</label>
                  <select class="select" id="ds-prompt-col"></select>
                </div>
                <div class="field">
                  <label for="ds-completion-col">Completion column</label>
                  <select class="select" id="ds-completion-col"></select>
                </div>
              </div>
              <p class="help">Prompt tokens are masked during training; the model learns only the completion.</p>
            </div>
            <div id="ds-file-preview"></div>
            <div class="upload-actions">
              <button class="btn btn-primary" id="ds-save" type="button" disabled>${icon('check', 14)} Validate &amp; save dataset</button>
              <button class="btn btn-ghost" id="ds-reset" type="button" hidden>Clear file</button>
            </div>
            <div id="ds-error" role="alert"></div>
            <div id="ds-result" aria-live="polite"></div>
          </div>
        </div>
      </div>
    </section>

    <section class="panel saved-panel" aria-label="Saved datasets">
      <div class="panel-head"><span class="mono-label">02 / SAVED DATASETS</span><span class="mono-tag" id="ds-count">0 DATASETS</span></div>
      <div id="ds-list" class="ds-list"><div class="page-loading"><span class="spinner"></span><span>Loading datasets…</span></div></div>
      <div id="ds-detail" class="ds-detail"></div>
    </section>`;

  const fileInput = root.querySelector('#ds-file');
  const dz = root.querySelector('#dropzone');
  fileInput.addEventListener('change', () => { if (fileInput.files?.[0]) handleFile(fileInput.files[0]); });
  dz.addEventListener('keydown', e => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); fileInput.click(); } });
  ['dragenter', 'dragover'].forEach(ev => dz.addEventListener(ev, e => { e.preventDefault(); dz.classList.add('dragging'); }));
  ['dragleave', 'drop'].forEach(ev => dz.addEventListener(ev, e => { e.preventDefault(); dz.classList.remove('dragging'); }));
  dz.addEventListener('drop', e => { const f = e.dataTransfer?.files?.[0]; if (f) handleFile(f); });
  root.querySelector('#ds-name').addEventListener('input', () => { if (pending) pending.name = root.querySelector('#ds-name').value; });
  root.querySelector('#ds-prompt-col').addEventListener('change', () => { if (pending) { pending.mapping.prompt = root.querySelector('#ds-prompt-col').value; renderFilePreview(); } });
  root.querySelector('#ds-completion-col').addEventListener('change', () => { if (pending) { pending.mapping.completion = root.querySelector('#ds-completion-col').value; renderFilePreview(); } });
  root.querySelector('#ds-save').addEventListener('click', saveDataset);
  root.querySelector('#ds-reset').addEventListener('click', clearPending);

  root.querySelector('#ds-list').addEventListener('click', onListClick);
  root.querySelector('#ds-detail').addEventListener('click', onDetailClick);

  return { update: s => { if (s) { stateRef = s; renderSaved(s); } }, destroy: () => { root = null; } };
}

// ---------- CSV mini-parser for mapping preview ----------
function parseCsvRows(text, limit = 2000) {
  const rows = []; let row = [], cell = '', inQ = false;
  for (let i = 0; i < text.length && rows.length < limit; i++) {
    const c = text[i];
    if (inQ) {
      if (c === '"') { if (text[i + 1] === '"') { cell += '"'; i++; } else inQ = false; }
      else cell += c;
    } else if (c === '"') inQ = true;
    else if (c === ',') { row.push(cell); cell = ''; }
    else if (c === '\n') { row.push(cell); rows.push(row); row = []; cell = ''; }
    else if (c === '\r') { /* skip */ }
    else cell += c;
  }
  if (cell.length || row.length) { row.push(cell); rows.push(row); }
  const nonEmpty = rows.filter(r => r.some(x => x.trim() !== ''));
  const headers = (nonEmpty.shift() || []).map(h => h.trim());
  return { headers, rows: nonEmpty, total: nonEmpty.length };
}

function guessCols(headers) {
  const lower = headers.map(h => h.toLowerCase());
  let p = PROMPT_KEYS.map(k => lower.indexOf(k)).find(i => i >= 0);
  let c = COMPLETION_KEYS.map(k => lower.indexOf(k)).find(i => i >= 0);
  if (p === undefined || p === null) p = 0;
  if (c === undefined || c === null) c = headers.findIndex((_, i) => i !== p);
  return { prompt: headers[p] || '', completion: headers[c] || '' };
}

function clearPending() {
  pending = null;
  const fi = root.querySelector('#ds-file');
  fi.value = '';
  root.querySelector('#ds-name').value = '';
  root.querySelector('#ds-mapping').hidden = true;
  root.querySelector('#ds-file-preview').innerHTML = '';
  root.querySelector('#ds-save').disabled = true;
  root.querySelector('#ds-reset').hidden = true;
  root.querySelector('#dz-title').textContent = 'Drop a .jsonl or .csv here';
  root.querySelector('#dz-sub').textContent = 'or click to choose a file from this Mac';
  dzSetError('');
}

function dzSetError(msg) {
  root.querySelector('#ds-error').innerHTML = msg ? `<div class="inline-error">${icon('warn', 14)}<span>${esc(msg)}</span></div>` : '';
}

async function handleFile(file) {
  dzSetError('');
  root.querySelector('#ds-result').innerHTML = '';
  if (file.size > 5 * 1024 * 1024) { dzSetError(`"${file.name}" is ${fmtBytes(file.size)} — the limit is 5 MB.`); clearPending(); return; }
  let content = '';
  try { content = await file.text(); } catch { dzSetError('Could not read that file.'); return; }
  if (!content.trim()) { dzSetError('That file is empty.'); return; }
  const ext = (file.name.split('.').pop() || '').toLowerCase();
  let kind = 'jsonl';
  if (ext === 'csv') kind = 'csv';
  else if (ext === 'jsonl' || ext === 'json') kind = 'jsonl';
  else kind = content.trimStart().startsWith('{') ? 'jsonl' : 'csv';

  const baseName = file.name.replace(/\.[^.]+$/, '');
  pending = { filename: file.name, content, kind, name: baseName, size: file.size, headers: [], mapping: { prompt: '', completion: '' } };
  root.querySelector('#dz-title').textContent = file.name;
  root.querySelector('#dz-sub').textContent = `${fmtBytes(file.size)} · ${kind.toUpperCase()} · loaded locally`;
  root.querySelector('#ds-name').value = baseName;
  root.querySelector('#ds-reset').hidden = false;

  if (kind === 'csv') {
    const parsed = parseCsvRows(content);
    if (parsed.headers.length < 2) {
      dzSetError('CSV needs a header row with at least two columns (prompt and completion).');
      pending = null; root.querySelector('#ds-save').disabled = true; return;
    }
    pending.headers = parsed.headers; pending.total = parsed.total;
    const guess = guessCols(parsed.headers);
    pending.mapping = guess;
    const pSel = root.querySelector('#ds-prompt-col');
    const cSel = root.querySelector('#ds-completion-col');
    const opts = (sel) => parsed.headers.map(h => `<option value="${esc(h)}">${esc(h)}</option>`).join('');
    pSel.innerHTML = opts(); cSel.innerHTML = opts();
    pSel.value = guess.prompt; cSel.value = guess.completion;
    root.querySelector('#ds-mapping').hidden = false;
  } else {
    root.querySelector('#ds-mapping').hidden = true;
    let total = 0, valid = 0;
    for (const line of content.split(/\r?\n/)) {
      if (!line.trim()) continue;
      total++;
      try {
        const obj = JSON.parse(line);
        if (obj && (Array.isArray(obj.messages) || obj.prompt !== undefined || obj.question !== undefined || obj.instruction !== undefined || obj.input !== undefined)) valid++;
      } catch { /* counted as invalid */ }
    }
    pending.total = total; pending.valid = valid;
  }
  root.querySelector('#ds-save').disabled = false;
  renderFilePreview();
}

function renderFilePreview() {
  const box = root.querySelector('#ds-file-preview');
  if (!pending) { box.innerHTML = ''; return; }
  let rows = [];
  let summary = '';
  if (pending.kind === 'csv') {
    const parsed = parseCsvRows(pending.content);
    const { prompt, completion } = pending.mapping;
    const pi = parsed.headers.indexOf(prompt), ci = parsed.headers.indexOf(completion);
    summary = `${fmtInt(parsed.total)} data rows · ${parsed.headers.length} columns · learning column “${completion}”, masking “${prompt}”`;
    rows = parsed.rows.slice(0, 3).map(r => ({
      q: pi >= 0 ? (r[pi] || '') : '', a: ci >= 0 ? (r[ci] || '') : '',
      bad: !(r[pi] || '').trim() || !(r[ci] || '').trim(),
    }));
  } else {
    summary = `${fmtInt(pending.total)} non-empty lines · ${fmtInt(pending.valid || 0)} look like valid JSONL rows`;
    const lines = pending.content.split(/\r?\n/).filter(l => l.trim()).slice(0, 3);
    rows = lines.map(line => {
      try {
        const o = JSON.parse(line);
        if (Array.isArray(o.messages)) {
          const u = o.messages.find(m => m.role === 'user')?.content || '';
          const a = o.messages.find(m => m.role === 'assistant')?.content || '';
          return { q: String(u), a: String(a) };
        }
        const q = o.prompt ?? o.question ?? o.instruction ?? o.input ?? '';
        const a = o.completion ?? o.answer ?? o.output ?? o.response ?? '';
        return { q: String(q), a: String(a) };
      } catch { return { q: '(invalid JSON — will be dropped)', a: '', bad: true }; }
    });
  }
  box.innerHTML = `<div class="file-preview">
    <div class="file-preview-head"><span class="mono-label">ROW PREVIEW · FIRST ${rows.length}</span><span class="mono-tag">${esc(summary)}</span></div>
    <div class="file-preview-table">${rows.map(r => `
      <div class="fp-row ${r.bad ? 'bad' : ''}">
        <div><span class="fp-tag">MASKED · PROMPT</span><p>${esc(r.q || '—')}</p></div>
        <div><span class="fp-tag lime">TRAINED · COMPLETION</span><p>${esc(r.a || '—')}</p></div>
      </div>`).join('') || '<div class="inline-empty">No preview rows.</div>'}</div>
  </div>`;
}

async function saveDataset() {
  if (!pending) return;
  if (pending.kind === 'csv' && (!pending.mapping.prompt || !pending.mapping.completion)) {
    dzSetError('Pick both a prompt column and a completion column.');
    return;
  }
  if (pending.kind === 'csv' && pending.mapping.prompt === pending.mapping.completion) {
    dzSetError('Prompt and completion columns must be different.');
    return;
  }
  const btn = root.querySelector('#ds-save');
  btn.disabled = true; btn.innerHTML = spinner('Validating rows…');
  dzSetError('');
  const payload = {
    name: (root.querySelector('#ds-name').value || pending.name || 'dataset').trim(),
    filename: pending.filename, content: pending.content,
  };
  if (pending.kind === 'csv') { payload.prompt_col = pending.mapping.prompt; payload.completion_col = pending.mapping.completion; }
  try {
    const ds = await api('/api/datasets', { method: 'POST', body: payload });
    const rep = ds.report || {};
    root.querySelector('#ds-result').innerHTML = `<div class="success-panel">
      <div class="success-head">${icon('check', 16)}<strong>Dataset saved · ${esc(ds.name)}</strong><span class="tag tag-lime">${esc(ds.id)}</span></div>
      <div class="report-grid">
        <div><span class="mono-label">VALID ROWS</span><b class="lime">${fmtInt(rep.valid)}</b></div>
        <div><span class="mono-label">TRAIN / VALID</span><b>${fmtInt(ds.train_rows)} / ${fmtInt(ds.valid_rows)}</b></div>
        <div><span class="mono-label">DROPPED EMPTY</span><b>${fmtInt(rep.dropped_empty)}</b></div>
        <div><span class="mono-label">DROPPED INVALID</span><b>${fmtInt(rep.dropped_invalid)}</b></div>
        <div><span class="mono-label">DROPPED DUPES</span><b>${fmtInt(rep.dropped_duplicates)}</b></div>
      </div>
    </div>`;
    toast('Dataset validated and saved.', 'success', ds.name);
    clearPending();
    selectedId = ds.id;
    await ctx.refresh(true);
    loadDetail(ds.id);
  } catch (err) {
    dzSetError(err.message);
    toast(err.message, 'error', 'Dataset not saved');
  } finally {
    btn.disabled = !pending;
    btn.innerHTML = `${icon('check', 14)} Validate &amp; save dataset`;
  }
}

// ---------- saved list + detail ----------

function renderSaved(s) {
  if (!root) return;
  const datasets = s.datasets || [];
  const sig = JSON.stringify(datasets.map(d => [d.id, d.name, d.rows, d.train_rows, d.valid_rows, d.created_at, d.builtin])) + '|' + selectedId;
  if (sig === savedSig) return;
  savedSig = sig;
  root.querySelector('#ds-count').textContent = `${datasets.length} DATASET${datasets.length === 1 ? '' : 'S'}`;
  if (!datasets.length) {
    root.querySelector('#ds-list').innerHTML = '<div class="inline-empty">No datasets saved yet.</div>';
    root.querySelector('#ds-detail').innerHTML = '';
    return;
  }
  if (!selectedId || !datasets.some(d => d.id === selectedId)) {
    selectedId = getWizard().datasetId && datasets.some(d => d.id === getWizard().datasetId) ? getWizard().datasetId : datasets[0].id;
  }
  const chosen = getWizard().datasetId;
  root.querySelector('#ds-list').innerHTML = datasets.map(ds => {
    const rep = ds.report || {};
    return `<div class="ds-row ${selectedId === ds.id ? 'selected' : ''}" data-ds-row="${esc(ds.id)}">
      <button class="ds-open" data-open-ds="${esc(ds.id)}" aria-expanded="${selectedId === ds.id}">
        <span class="ds-radio"><i></i></span>
        <span class="ds-main"><strong>${esc(ds.name)}</strong><small>${esc(ds.filename || ds.id)} · ${esc(ds.id)}</small></span>
        <span class="ds-meta"><span class="ds-stat"><i>ROWS</i>${fmtInt(ds.rows)}</span><span class="ds-stat"><i>TRAIN</i>${fmtInt(ds.train_rows)}</span><span class="ds-stat"><i>VALID</i>${fmtInt(ds.valid_rows)}</span></span>
        <span class="ds-tags">${ds.builtin ? '<span class="tag tag-lime">SAMPLE</span>' : '<span class="tag">CUSTOM</span>'}${rep.dropped_duplicates ? `<span class="tag tag-amber">${rep.dropped_duplicates} DUPES DROPPED</span>` : ''}</span>
      </button>
      <div class="ds-actions">
        <button class="btn btn-sm ${chosen === ds.id ? 'btn-secondary' : 'btn-ghost'}" data-use-ds="${esc(ds.id)}" ${chosen === ds.id ? 'aria-pressed="true"' : ''}>${chosen === ds.id ? `${icon('check', 12)} Selected` : 'Use for training'}</button>
        ${ds.builtin ? `<span class="mono-tag" title="Built-in sample cannot be deleted">LOCKED</span>` : `<button class="icon-btn" data-del-ds="${esc(ds.id)}" aria-label="Delete ${esc(ds.name)}" title="Delete dataset">${icon('trash', 15)}</button>`}
      </div>
    </div>`;
  }).join('');
  loadDetail(selectedId);
}

async function loadDetail(id) {
  const box = root.querySelector('#ds-detail');
  if (!box) return;
  const token = ++detailToken;
  box.innerHTML = `<div class="page-loading small"><span class="spinner"></span><span>Loading preview…</span></div>`;
  try {
    const ds = await api(`/api/datasets/${encodeURIComponent(id)}`);
    if (token !== detailToken || !root) return;
    const rep = ds.report || {};
    box.innerHTML = `
      <div class="ds-detail-head">
        <div><span class="mono-label">PREVIEW · ${esc(ds.name)}</span><h3>${fmtInt(ds.rows)} validated rows <small>· ${fmtInt(ds.train_rows)} train / ${fmtInt(ds.valid_rows)} valid</small></h3></div>
        <div class="ds-report-chips">
          <span class="tag">${fmtInt(rep.dropped_empty || 0)} empty dropped</span>
          <span class="tag">${fmtInt(rep.dropped_invalid || 0)} invalid dropped</span>
          <span class="tag">${fmtInt(rep.dropped_duplicates || 0)} dupes dropped</span>
        </div>
      </div>
      <div class="ds-preview-wrap"><table class="data-table preview-table">
        <thead><tr><th>#</th><th>PROMPT (MASKED)</th><th>COMPLETION (TRAINED)</th></tr></thead>
        <tbody>${(ds.preview || []).map((r, i) => `<tr><td class="num">${String(i + 1).padStart(2, '0')}</td><td>${esc(r.prompt)}</td><td>${esc(r.completion)}</td></tr>`).join('')}</tbody>
      </table></div>`;
  } catch (err) {
    if (token === detailToken) renderErrorPanel(box, err.message, () => loadDetail(id));
  }
}

async function onListClick(e) {
  const open = e.target.closest('[data-open-ds]');
  if (open) {
    selectedId = open.dataset.openDs; savedSig = ''; renderSaved(stateRef || {}); return;
  }
  const use = e.target.closest('[data-use-ds]');
  if (use) {
    setWizard({ datasetId: use.dataset.useDs });
    toast('Dataset selected for training.', 'success', use.dataset.useDs);
    savedSig = ''; renderSaved(stateRef || {});
    return;
  }
  const del = e.target.closest('[data-del-ds]');
  if (del) {
    const id = del.dataset.delDs;
    const ds = (stateRef?.datasets || []).find(d => d.id === id);
    const ok = await confirmDialog({
      title: `Delete ${ds?.name || id}?`, body: 'The dataset file is removed from data/datasets. Existing runs keep their own train/valid copies. This cannot be undone.',
      confirmLabel: 'Delete dataset', danger: true,
    });
    if (!ok) return;
    try {
      await api(`/api/datasets/${encodeURIComponent(id)}`, { method: 'DELETE' });
      if (getWizard().datasetId === id) setWizard({ datasetId: 'sample-hardware-shop' });
      if (selectedId === id) selectedId = null;
      toast('Dataset deleted.', 'info');
      savedSig = '';
      await ctx.refresh(true);
    } catch (err) { toast(err.message, 'error', 'Could not delete dataset'); }
  }
}

function onDetailClick() { /* reserved */ }

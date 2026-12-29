// Data: upload/train data, Hugging Face dataset search & import, Data Maker, and feedback exports.
import { api, getWizard, setWizard } from '../api.js';
import { icon, esc, toast, fmtInt, fmtBytes, fmtDateTime, confirmDialog, spinner, renderErrorPanel, copyText, helpDot } from '../ui.js';

const PROMPT_KEYS = ['prompt', 'question', 'instruction', 'input', 'messages', 'conversations'];
const COMPLETION_KEYS = ['completion', 'answer', 'output', 'response', 'chosen'];

let root = null;
let ctx = null;
let stateRef = null;
let activeTab = 'upload';
let savedSig = '';
let selectedId = null;
let pending = null; // upload file pending
let detailToken = 0;

// HF
let hfItems = [];
let hfQuery = '';
let hfSearching = false;
let hfError = '';
let hfInspect = {}; // id -> {loading, error, data, split, splitInput}
let hfImporting = {};

// Data Maker
let dm = {
  docs: '',
  examples: '',
  count: 24,
  prompt: '',
  paste: '',
  parseReport: null,
  raw: '',
  warning: '',
  generating: false,
  saving: false,
  examplesList: [], // {id, obj}
  nextId: 1,
  datasetPick: '',
};

// Feedback
let fb = { items: [], loading: false, error: '', kind: '', name: 'Feedback answers', busy: false, loaded: false };

export function mount(el, context) {
  ctx = context; root = el; stateRef = null; savedSig = ''; selectedId = null; pending = null;
  activeTab = 'upload';
  hfItems = []; hfQuery = ''; hfSearching = false; hfError = ''; hfInspect = {}; hfImporting = {};
  dm = { docs: '', examples: '', count: 24, prompt: '', paste: '', parseReport: null, raw: '', warning: '', generating: false, saving: false, examplesList: [], nextId: 1, datasetPick: '' };
  fb = { items: [], loading: false, error: '', kind: '', name: 'Feedback answers', busy: false, loaded: false };

  root.innerHTML = `
    <div class="page-head">
      <div>
        <div class="eyebrow">Data</div>
        <h2 class="page-title">Training data</h2>
        <p class="lede">Upload your own rows, import a Hugging Face dataset, or make new conversations from your documents. Everything is validated, split 90/10 into train and validation, and saved in your data folder.</p>
      </div>
    </div>
    <div class="tabs-row">
      <div class="tabs" role="tablist" aria-label="Data tools">
        <button class="tab" role="tab" data-dtab="upload">${icon('upload', 14)} Upload &amp; saved</button>
        <button class="tab" role="tab" data-dtab="hf">${icon('globe', 14)} Hugging Face</button>
        <button class="tab" role="tab" data-dtab="maker">${icon('wand', 14)} Data Maker</button>
        <button class="tab" role="tab" data-dtab="feedback">${icon('thumbUp', 14)} Feedback <span class="count" id="fb-tab-count"></span></button>
      </div>
      <span class="mono-tag" id="data-tab-note"></span>
    </div>
    <div id="data-panel"></div>`;

  root.querySelector('.tabs').addEventListener('click', e => {
    const btn = e.target.closest('[data-dtab]');
    if (!btn) return;
    switchTab(btn.dataset.dtab);
  });
  switchTab('upload');

  return {
    update: s => {
      if (!root || !s) return;
      stateRef = s;
      const c = root.querySelector('#fb-tab-count');
      if (c) c.textContent = s.feedback_count ? String(s.feedback_count) : '';
      if (activeTab === 'upload' && pending === null) savedUpdate(s);
    },
    destroy: () => { root = null; },
  };
}

function switchTab(tab) {
  activeTab = tab;
  if (!root) return;
  root.querySelectorAll('[data-dtab]').forEach(b => {
    const on = b.dataset.dtab === tab;
    b.classList.toggle('active', on);
    b.setAttribute('aria-selected', on ? 'true' : 'false');
  });
  const panel = root.querySelector('#data-panel');
  const note = root.querySelector('#data-tab-note');
  panel.innerHTML = '';
  if (tab === 'upload') { note.textContent = 'JSONL · CSV · multi-turn chats'; renderUpload(); }
  else if (tab === 'hf') { note.textContent = 'Live search on huggingface.co'; renderHf(); }
  else if (tab === 'maker') { note.textContent = 'Documents + examples → varied conversations'; renderMaker(); }
  else if (tab === 'feedback') { note.textContent = 'Thumbs-up and edited answers'; renderFeedback(); }
}

// =====================================================================
// UPLOAD & SAVED
// =====================================================================

function renderUpload() {
  const panel = root.querySelector('#data-panel');
  panel.innerHTML = `
    <div class="tab-panel">
      <section class="panel" aria-label="Upload dataset">
        <div class="panel-head"><span class="section-label">Upload &amp; validate</span><span class="mono-tag">Max 5 MB · JSONL or CSV</span></div>
        <div class="panel-body">
          <div class="upload-grid">
            <div>
              <input type="file" id="ds-file" accept=".jsonl,.json,.csv,text/csv,application/json" hidden>
              <label class="dropzone" id="dropzone" for="ds-file" tabindex="0">
                <span class="dropzone-ic">${icon('upload', 24)}</span>
                <strong id="dz-title">Drop a .jsonl or .csv here</strong>
                <span id="dz-sub">or click to choose a file from this Mac</span>
                <span class="dropzone-formats"><code>JSONL</code><code>CSV</code></span>
              </label>
              <div class="schema-note">
                <span class="mono-label">Accepted rows</span>
                <ul>
                  <li>Chat: <code>{"messages":[{"role":"user","content":"…"},{"role":"assistant","content":"…"}]}</code> — several turns allowed, optional <code>system</code> message</li>
                  <li>Pair: <code>{"prompt":"…","completion":"…"}</code>, optional <code>system</code> — also question/answer, instruction/output</li>
                  <li>Preference: <code>{"prompt":"…","chosen":"…","rejected":"…"}</code> for ORPO/DPO</li>
                  <li>CSV needs a header row; pick prompt, completion and optional system columns</li>
                </ul>
              </div>
            </div>
            <div class="upload-form">
              <div class="field">
                <label for="ds-name">Dataset name</label>
                <input class="input" id="ds-name" type="text" maxlength="80" placeholder="e.g. Shop FAQ — Hindi + English">
              </div>
              <div class="field" id="ds-mapping" hidden>
                <span class="label-row"><span class="mono-label">CSV column mapping</span></span>
                <div class="form-grid">
                  <div class="field">
                    <label class="setting-label" for="ds-prompt-col">Prompt column ${helpDot('dataset', { dataset: { what: 'Column holding the user question or prompt.', safe: 'prompt / question', when: 'Change when your CSV uses a different heading.' } }, 'Prompt column')}</label>
                    <select class="select" id="ds-prompt-col"></select>
                  </div>
                  <div class="field">
                    <label class="setting-label" for="ds-completion-col">Completion column ${helpDot('dataset', { dataset: { what: 'Column holding the answer the model learns to write.', safe: 'completion / answer', when: 'Change when your CSV uses a different heading.' } }, 'Completion column')}</label>
                    <select class="select" id="ds-completion-col"></select>
                  </div>
                  <div class="field span-2">
                    <label class="setting-label" for="ds-system-col">System column <span class="label-hint">optional</span> ${helpDot('dataset', { dataset: { what: 'Optional column with instructions that are kept as the system message everywhere (training, testing, serving).', safe: 'Leave as None if your rows do not have one.', when: 'Pick the column when every row has a shared instruction or persona.' } }, 'System column')}</label>
                    <select class="select" id="ds-system-col"></select>
                  </div>
                </div>
                <p class="help">Prompt tokens are masked during training; the model learns the completion.</p>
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
        <div class="panel-head"><span class="section-label">Saved datasets</span><span class="mono-tag" id="ds-count">0 datasets</span></div>
        <div id="ds-list" class="ds-list"></div>
        <div id="ds-detail" class="ds-detail"></div>
      </section>
    </div>`;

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
  root.querySelector('#ds-system-col').addEventListener('change', () => { if (pending) { pending.mapping.system = root.querySelector('#ds-system-col').value; renderFilePreview(); } });
  root.querySelector('#ds-save').addEventListener('click', saveDataset);
  root.querySelector('#ds-reset').addEventListener('click', clearPending);
  root.querySelector('#ds-list').addEventListener('click', onListClick);
  savedSig = '';
  if (stateRef) savedUpdate(stateRef);
}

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
  let s = ['system', 'system_prompt', 'instruction'].map(k => lower.indexOf(k)).find(i => i >= 0 && i !== p && i !== c);
  return { prompt: headers[p] || '', completion: headers[c] || '', system: s !== undefined && s !== null && s >= 0 ? headers[s] : '' };
}

function clearPending() {
  pending = null;
  root.querySelector('#ds-file').value = '';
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
  const el = root.querySelector('#ds-error');
  if (el) el.innerHTML = msg ? `<div class="inline-error">${icon('warn', 14)}<span>${esc(msg)}</span></div>` : '';
}

async function handleFile(file) {
  dzSetError('');
  if (root.querySelector('#ds-result')) root.querySelector('#ds-result').innerHTML = '';
  if (file.size > 5 * 1024 * 1024) { dzSetError(`"${file.name}" is ${fmtBytes(file.size)} — the limit is 5 MB.`); clearPending(); return; }
  let content = '';
  try { content = await file.text(); } catch { dzSetError('Could not read that file.'); return; }
  if (!content.trim()) { dzSetError('That file is empty.'); return; }
  const ext = (file.name.split('.').pop() || '').toLowerCase();
  let kind = 'jsonl';
  if (ext === 'csv') kind = 'csv';
  else if (ext === 'jsonl' || ext === 'json') kind = 'jsonl';
  else kind = content.trimStart().startsWith('{') || content.trimStart().startsWith('[') ? 'jsonl' : 'csv';

  const baseName = file.name.replace(/\.[^.]+$/, '');
  pending = { filename: file.name, content, kind, name: baseName, size: file.size, headers: [], mapping: { prompt: '', completion: '', system: '' } };
  root.querySelector('#dz-title').textContent = file.name;
  root.querySelector('#dz-sub').textContent = `${fmtBytes(file.size)} · ${kind} · loaded locally`;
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
    const sSel = root.querySelector('#ds-system-col');
    const opts = (sel, extra) => (extra ? `<option value="">None</option>` : '') + parsed.headers.map(h => `<option value="${esc(h)}">${esc(h)}</option>`).join('');
    pSel.innerHTML = opts(); cSel.innerHTML = opts(); sSel.innerHTML = opts(sSel, true);
    pSel.value = guess.prompt; cSel.value = guess.completion; sSel.value = guess.system;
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
      } catch { /* counted invalid */ }
    }
    pending.total = total; pending.valid = valid;
  }
  root.querySelector('#ds-save').disabled = false;
  renderFilePreview();
}

function previewFromJsonLine(line) {
  try {
    const o = JSON.parse(line);
    if (Array.isArray(o.messages)) {
      const sys = o.messages.find(m => m.role === 'system')?.content || '';
      const u = o.messages.find(m => m.role === 'user')?.content || '';
      const a = o.messages.filter(m => m.role === 'assistant').map(m => m.content).join(' / ') || '';
      return { system: String(sys), q: String(u), a: String(a), turns: o.messages.filter(m => m.role === 'assistant').length };
    }
    if (o.rejected !== undefined) {
      return { q: String(o.prompt ?? ''), a: `Chosen: ${String(o.chosen ?? '')}\nRejected: ${String(o.rejected ?? '')}`, bad: !o.prompt || !o.chosen };
    }
    const q = o.prompt ?? o.question ?? o.instruction ?? o.input ?? '';
    const a = o.completion ?? o.answer ?? o.output ?? o.response ?? '';
    return { system: String(o.system ?? o.system_prompt ?? ''), q: String(q), a: String(a), bad: !String(q).trim() || !String(a).trim() };
  } catch { return { q: '(invalid JSON — will be dropped)', a: '', bad: true }; }
}

function renderFilePreview() {
  const box = root.querySelector('#ds-file-preview');
  if (!box) return;
  if (!pending) { box.innerHTML = ''; return; }
  let rows = [];
  let summary = '';
  if (pending.kind === 'csv') {
    const parsed = parseCsvRows(pending.content);
    const { prompt, completion, system } = pending.mapping;
    const pi = parsed.headers.indexOf(prompt), ci = parsed.headers.indexOf(completion), si = system ? parsed.headers.indexOf(system) : -1;
    summary = `${fmtInt(parsed.total)} data rows · ${parsed.headers.length} columns · learning “${completion}”, masking “${prompt}”${system ? `, system “${system}”` : ''}`;
    rows = parsed.rows.slice(0, 3).map(r => ({
      system: si >= 0 ? (r[si] || '') : '',
      q: pi >= 0 ? (r[pi] || '') : '', a: ci >= 0 ? (r[ci] || '') : '',
      bad: !(r[pi] || '').trim() || !(r[ci] || '').trim(),
    }));
  } else {
    summary = `${fmtInt(pending.total)} non-empty lines · ${fmtInt(pending.valid || 0)} look like valid JSONL rows`;
    const lines = pending.content.split(/\r?\n/).filter(l => l.trim()).slice(0, 3);
    rows = lines.map(previewFromJsonLine);
  }
  box.innerHTML = `<div class="file-preview">
    <div class="file-preview-head"><span class="mono-label">Row preview · first ${rows.length}</span><span class="mono-tag">${esc(summary)}</span></div>
    <div class="file-preview-table">${rows.map(r => `
      <div class="fp-row ${r.bad ? 'bad' : ''}">
        <div><span class="fp-tag">Masked · Prompt</span>${r.system ? `<span class="preview-system">System: ${esc(r.system)}</span>` : ''}<p>${esc(r.q || '—')}</p>${r.turns > 1 ? `<span class="turn-badge">${r.turns} assistant turns (multi-turn)</span>` : ''}</div>
        <div><span class="fp-tag lime">Trained · Completion</span><p>${esc(r.a || '—')}</p></div>
      </div>`).join('') || '<div class="inline-empty">No preview rows.</div>'}</div>
  </div>`;
}

async function saveDataset() {
  if (!pending) return;
  if (pending.kind === 'csv' && (!pending.mapping.prompt || !pending.mapping.completion)) {
    dzSetError('Pick both a prompt column and a completion column.'); return;
  }
  if (pending.kind === 'csv' && pending.mapping.prompt === pending.mapping.completion) {
    dzSetError('Prompt and completion columns must be different.'); return;
  }
  const btn = root.querySelector('#ds-save');
  btn.disabled = true; btn.innerHTML = spinner('Validating rows…');
  dzSetError('');
  const payload = {
    name: (root.querySelector('#ds-name').value || pending.name || 'dataset').trim(),
    filename: pending.filename, content: pending.content,
  };
  if (pending.kind === 'csv') {
    payload.prompt_col = pending.mapping.prompt;
    payload.completion_col = pending.mapping.completion;
    if (pending.mapping.system) payload.system_col = pending.mapping.system;
  }
  try {
    const ds = await api('/api/datasets', { method: 'POST', body: payload });
    const rep = ds.report || {};
    root.querySelector('#ds-result').innerHTML = `<div class="success-panel">
      <div class="success-head">${icon('check', 16)}<strong>Dataset saved · ${esc(ds.name)}</strong><span class="tag tag-lime">${esc(ds.id)}</span></div>
      <div class="report-grid">
        <div><span class="mono-label">Usable rows</span><b class="lime">${fmtInt(rep.valid)}</b></div>
        <div><span class="mono-label">Train / valid</span><b>${fmtInt(ds.train_rows)} / ${fmtInt(ds.valid_rows)}</b></div>
        <div><span class="mono-label">Dropped empty</span><b>${fmtInt(rep.dropped_empty)}</b></div>
        <div><span class="mono-label">Dropped invalid</span><b>${fmtInt(rep.dropped_invalid)}</b></div>
        <div><span class="mono-label">Dropped duplicates</span><b>${fmtInt(rep.dropped_duplicates)}</b></div>
      </div>
    </div>`;
    toast('Dataset validated and saved.', 'success', ds.name);
    clearPending();
    selectedId = ds.id;
    setWizard({ datasetId: ds.id });
    await ctx.refresh(true);
    savedUpdate(stateRef || {}); loadDetail(ds.id);
  } catch (err) {
    dzSetError(err.message);
    toast(err.message, 'error', 'Dataset not saved');
  } finally {
    if (root) { btn.disabled = !pending; btn.innerHTML = `${icon('check', 14)} Validate &amp; save dataset`; }
  }
}

function savedUpdate(s) {
  if (!root) return;
  const datasets = s.datasets || [];
  const sig = JSON.stringify(datasets.map(d => [d.id, d.name, d.rows, d.train_rows, d.valid_rows, d.created_at, d.builtin])) + '|' + selectedId;
  if (sig === savedSig) return;
  savedSig = sig;
  const countEl = root.querySelector('#ds-count');
  if (countEl) countEl.textContent = `${datasets.length} dataset${datasets.length === 1 ? '' : 's'}`;
  const listEl = root.querySelector('#ds-list');
  const detailEl = root.querySelector('#ds-detail');
  if (!listEl) return;
  if (!datasets.length) {
    listEl.innerHTML = '<div class="inline-empty" style="margin:14px">No datasets saved yet.</div>';
    detailEl.innerHTML = '';
    return;
  }
  if (!selectedId || !datasets.some(d => d.id === selectedId)) {
    selectedId = getWizard().datasetId && datasets.some(d => d.id === getWizard().datasetId) ? getWizard().datasetId : datasets[0].id;
  }
  const chosen = getWizard().datasetId;
  listEl.innerHTML = datasets.map(ds => {
    const rep = ds.report || {};
    return `<div class="ds-row ${selectedId === ds.id ? 'selected' : ''}" data-ds-row="${esc(ds.id)}">
      <button class="ds-open" data-open-ds="${esc(ds.id)}" aria-expanded="${selectedId === ds.id}">
        <span class="ds-radio"><i></i></span>
        <span class="ds-main"><strong>${esc(ds.name)}</strong><small>${esc(ds.filename || ds.id)} · ${esc(ds.id)}</small></span>
        <span class="ds-meta"><span class="ds-stat"><i>Rows</i>${fmtInt(ds.rows)}</span><span class="ds-stat"><i>Train</i>${fmtInt(ds.train_rows)}</span><span class="ds-stat"><i>Valid</i>${fmtInt(ds.valid_rows)}</span></span>
        <span class="ds-tags">${rep.dropped_duplicates ? `<span class="tag tag-amber">${rep.dropped_duplicates} dupes dropped</span>` : ''}</span>
      </button>
      <div class="ds-actions">
        <button class="btn btn-sm ${chosen === ds.id ? 'btn-secondary' : 'btn-ghost'}" data-use-ds="${esc(ds.id)}" ${chosen === ds.id ? 'aria-pressed="true"' : ''}>${chosen === ds.id ? `${icon('check', 12)} Selected` : 'Use for training'}</button>
        <button class="icon-btn" data-del-ds="${esc(ds.id)}" aria-label="Delete ${esc(ds.name)}" title="Delete dataset">${icon('trash', 15)}</button>
      </div>
    </div>`;
  }).join('');
  loadDetail(selectedId);
}

async function loadDetail(id) {
  const box = root?.querySelector('#ds-detail');
  if (!box) return;
  const token = ++detailToken;
  box.innerHTML = `<div class="page-loading small"><span class="spinner"></span><span>Loading preview…</span></div>`;
  try {
    const ds = await api(`/api/datasets/${encodeURIComponent(id)}`);
    if (token !== detailToken || !root) return;
    const rep = ds.report || {};
    box.innerHTML = `
      <div class="ds-detail-head">
        <div><span class="mono-label">Preview · ${esc(ds.name)}</span><h3>${fmtInt(ds.rows)} validated rows <small>· ${fmtInt(ds.train_rows)} train / ${fmtInt(ds.valid_rows)} valid</small></h3></div>
        <div class="ds-report-chips">
          <span class="tag">${fmtInt(rep.dropped_empty || 0)} empty dropped</span>
          <span class="tag">${fmtInt(rep.dropped_invalid || 0)} invalid dropped</span>
          <span class="tag">${fmtInt(rep.dropped_duplicates || 0)} dupes dropped</span>
        </div>
      </div>
      <div class="ds-preview-wrap"><table class="data-table preview-table">
        <thead><tr><th>#</th><th>Prompt (masked)</th><th>Completion (trained)</th></tr></thead>
        <tbody>${(ds.preview || []).map((r, i) => `<tr><td class="num">${String(i + 1).padStart(2, '0')}</td><td>${r.system ? `<span class="preview-system">System: ${esc(r.system)}</span>` : ''}${esc(r.prompt)}</td><td>${esc(r.completion)}</td></tr>`).join('') || '<tr><td colspan="3" class="muted-text" style="padding:14px">No preview rows.</td></tr>'}</tbody>
      </table></div>`;
  } catch (err) {
    if (token === detailToken) renderErrorPanel(box, err.message, () => loadDetail(id));
  }
}

async function onListClick(e) {
  const open = e.target.closest('[data-open-ds]');
  if (open) { selectedId = open.dataset.openDs; savedSig = ''; savedUpdate(stateRef || {}); return; }
  const use = e.target.closest('[data-use-ds]');
  if (use) {
    setWizard({ datasetId: use.dataset.useDs });
    toast('Dataset selected for training.', 'success', use.dataset.useDs);
    savedSig = ''; savedUpdate(stateRef || {});
    return;
  }
  const del = e.target.closest('[data-del-ds]');
  if (del) {
    const id = del.dataset.delDs;
    const ds = (stateRef?.datasets || []).find(d => d.id === id);
    const ok = await confirmDialog({
      title: `Delete ${ds?.name || id}?`, body: 'The dataset file is removed from ~/.crucible/datasets. Existing runs keep their own train/valid copies. This cannot be undone.',
      confirmLabel: 'Delete dataset', danger: true,
    });
    if (!ok) return;
    try {
      await api(`/api/datasets/${encodeURIComponent(id)}`, { method: 'DELETE' });
      if (getWizard().datasetId === id) setWizard({ datasetId: null });
      if (selectedId === id) selectedId = null;
      toast('Dataset deleted.', 'info');
      savedSig = '';
      await ctx.refresh(true);
      savedUpdate(stateRef || {});
    } catch (err) { toast(err.message, 'error', 'Could not delete dataset'); }
  }
}

// =====================================================================
// HUGGING FACE SEARCH + IMPORT
// =====================================================================

function renderHf() {
  const panel = root.querySelector('#data-panel');
  panel.innerHTML = `
    <div class="tab-panel">
      <section class="panel">
        <div class="panel-head"><span class="section-label">Search Hugging Face datasets</span><span class="mono-tag">live · downloads, licence, size, columns</span></div>
        <div class="panel-body">
          <form id="hf-form" class="row" style="align-items:stretch">
            <input class="input grow" id="hf-q" type="search" placeholder="e.g. hindi instruction, alpaca, faq" value="${esc(hfQuery)}" aria-label="Search Hugging Face datasets">
            <button class="btn btn-primary" type="submit" id="hf-search-btn">${icon('search', 14)} Search</button>
          </form>
          <p class="help" style="margin-top:8px">Rows are downloaded only when you click Import. Download size is read from the repo files; some repos do not report it.</p>
        </div>
      </section>
      <div id="hf-results" class="stack"></div>
    </div>`;
  root.querySelector('#hf-form').addEventListener('submit', e => { e.preventDefault(); hfQuery = root.querySelector('#hf-q').value.trim(); runHfSearch(); });
  renderHfResults();
  if (hfQuery && !hfItems.length && !hfError && !hfSearching) runHfSearch();
}

async function runHfSearch() {
  hfSearching = true; hfError = '';
  renderHfResults();
  try {
    const res = await api(`/api/hf/datasets?q=${encodeURIComponent(hfQuery)}&limit=8`);
    hfItems = res.items || [];
  } catch (err) { hfError = err.message; hfItems = []; }
  hfSearching = false;
  renderHfResults();
}

function hfCardHtml(it) {
  const id = it.id;
  const insp = hfInspect[id];
  const busy = hfImporting[id];
  const sizeText = it.size_bytes ? fmtBytes(it.size_bytes) : 'size not reported';
  let inspectHtml = '';
  if (insp?.loading) inspectHtml = `<div class="hf-inspect"><div class="page-loading small"><span class="spinner"></span><span>Reading first rows from Hugging Face…</span></div></div>`;
  else if (insp?.error) inspectHtml = `<div class="hf-inspect"><div class="inline-error">${icon('warn', 14)}<span>${esc(insp.error)}</span></div></div>`;
  else if (insp?.data) {
    const d = insp.data;
    const cols = d.columns || [];
    const opt = (sel) => `<option value="">None</option>` + cols.map(c => `<option value="${esc(c)}" ${sel === c ? 'selected' : ''}>${esc(c)}</option>`).join('');
    const guessP = cols.find(c => /prompt|question|instruction|input|text/i.test(c)) || cols[0] || '';
    const guessC = cols.find(c => /completion|answer|output|response|chosen|label/i.test(c)) || cols[1] || cols[0] || '';
    const st = insp.mapState || (insp.mapState = { split: 'train', max_rows: 500, prompt_col: guessP, completion_col: guessC, system_col: '', name: id.split('/').pop() });
    const canImport = !cols.length || (st.prompt_col && st.completion_col) || (!st.prompt_col && !st.completion_col);
    inspectHtml = `<div class="hf-inspect" data-hf-panel="${esc(id)}">
      <div class="row-between">
        <div class="row"><span class="mono-label">Split</span><input class="input" style="width:110px" data-hf-field="split" value="${esc(st.split)}"></div>
        <span class="mono-tag">${cols.length} columns · first ${(d.rows || []).length} rows</span>
      </div>
      <div class="table-wrap hf-rows"><table class="data-table"><thead><tr>${cols.map(c => `<th>${esc(c)}</th>`).join('')}</tr></thead>
        <tbody>${(d.rows || []).map(r => `<tr>${cols.map(c => `<td class="hf-cell" title="${esc(typeof r[c] === 'object' ? JSON.stringify(r[c]) : r[c])}">${esc(typeof r[c] === 'object' ? JSON.stringify(r[c]) : r[c])}</td>`).join('')}</tr>`).join('')}</tbody></table></div>
      <div class="hf-map">
        <div class="field"><label>Prompt column</label><select class="select" data-hf-field="prompt_col">${opt(st.prompt_col)}</select></div>
        <div class="field"><label>Completion column</label><select class="select" data-hf-field="completion_col">${opt(st.completion_col)}</select></div>
        <div class="field"><label>System column <span class="label-hint">optional</span></label><select class="select" data-hf-field="system_col">${opt(st.system_col)}</select></div>
        <div class="field"><label>Dataset name</label><input class="input" data-hf-field="name" value="${esc(st.name)}"></div>
        <div class="field"><label>Max rows</label><input class="input" type="number" min="1" max="2000" data-hf-field="max_rows" value="${st.max_rows}"></div>
        <div class="field" style="grid-column:span 2"><label>Chat JSONL rows need no mapping — leave both columns as None to import the messages field as-is.</label>
          <button class="btn btn-secondary" type="button" data-hf-import="${esc(id)}" ${busy || !canImport ? 'disabled' : ''}>${busy ? spinner('Importing…') : `${icon('download', 14)} Import into Crucible`}</button></div>
      </div>
    </div>`;
  }
  return `<article class="hf-result" data-hf-card="${esc(id)}">
    <div class="hf-result-head">
      <div><div class="hf-id">${esc(id)}</div>
        <div class="hf-meta"><span>Downloads <b>${fmtInt(it.downloads)}</b></span><span>Likes <b>${fmtInt(it.likes)}</b></span><span>Licence <b>${esc(it.license || 'Unknown')}</b></span><span>Size <b>${esc(sizeText)}</b></span></div></div>
      <div class="row">
        <button class="btn btn-ghost btn-sm" type="button" data-hf-inspect="${esc(id)}">${icon('eye', 13)} ${insp?.data ? 'Refresh rows' : 'Preview columns & rows'}</button>
      </div>
    </div>
    ${(it.tags || []).length ? `<div class="hf-tags">${it.tags.slice(0, 6).map(t => `<span class="tag">${esc(t)}</span>`).join('')}</div>` : ''}
    ${inspectHtml}
  </article>`;
}

function renderHfResults() {
  const box = root?.querySelector('#hf-results');
  if (!box) return;
  if (hfSearching) { box.innerHTML = `<div class="page-loading"><span class="spinner"></span><span>Searching Hugging Face…</span></div>`; return; }
  if (hfError) { box.innerHTML = `<div class="inline-error">${icon('warn', 15)}<span>${esc(hfError)}</span></div>`; return; }
  if (!hfItems.length) { box.innerHTML = `<div class="inline-empty">Search above to see datasets from Hugging Face.</div>`; return; }
  box.innerHTML = hfItems.map(hfCardHtml).join('');
  box.onclick = onHfClick;
  box.onchange = onHfChange;
  box.oninput = onHfChange;
}

async function onHfClick(e) {
  const inspectBtn = e.target.closest('[data-hf-inspect]');
  if (inspectBtn) {
    const id = inspectBtn.dataset.hfInspect;
    const prev = hfInspect[id];
    hfInspect[id] = { ...(prev || {}), loading: true, error: '' };
    renderHfResults();
    try {
      const split = prev?.mapState?.split || 'train';
      const data = await api('/api/hf/datasets/inspect', { method: 'POST', body: { id, split } });
      hfInspect[id] = { loading: false, error: '', data, mapState: prev?.mapState || null };
    } catch (err) { hfInspect[id] = { loading: false, error: err.message }; }
    renderHfResults();
    return;
  }
  const impBtn = e.target.closest('[data-hf-import]');
  if (impBtn) {
    const id = impBtn.dataset.hfImport;
    const st = hfInspect[id]?.mapState || {};
    if (!!st.prompt_col !== !!st.completion_col) { toast('Choose both a prompt column and a completion column, or leave both None.', 'warn'); return; }
    if (st.system_col && !st.prompt_col) { toast('Pick prompt and completion columns to use a system column.', 'warn'); return; }
    hfImporting[id] = true; renderHfResults();
    try {
      const res = await api('/api/hf/datasets/import', { method: 'POST', body: {
        id, split: st.split || 'train', max_rows: Number(st.max_rows) || 500,
        prompt_col: st.prompt_col || null, completion_col: st.completion_col || null,
        system_col: st.system_col || null, name: st.name || id.split('/').pop(),
      }});
      toast(`Saved ${res.dataset.name} · ${fmtInt(res.fetched)} rows fetched.`, 'success', 'Imported from Hugging Face');
      hfImporting[id] = false;
      selectedId = res.dataset.id;
      await ctx.refresh(true);
      renderHfResults();
    } catch (err) {
      hfImporting[id] = false; renderHfResults();
      toast(err.message, 'error', 'Import failed');
    }
  }
}

function onHfChange(e) {
  const f = e.target.closest('[data-hf-field]');
  if (!f) return;
  const card = f.closest('[data-hf-panel]');
  if (!card) return;
  const id = card.dataset.hfPanel;
  const st = hfInspect[id]?.mapState;
  if (!st) return;
  const key = f.dataset.hfField;
  st[key] = f.type === 'number' ? Number(f.value) : f.value;
  if (key === 'prompt_col' || key === 'completion_col') {
    const cols = hfInspect[id]?.data?.columns || [];
    const canImport = !cols.length || (!!st.prompt_col === !!st.completion_col);
    const btn = card.querySelector('[data-hf-import]');
    if (btn) btn.disabled = !!hfImporting[id] || !canImport;
  }
}

// =====================================================================
// DATA MAKER
// =====================================================================

function renderMaker() {
  const panel = root.querySelector('#data-panel');
  const dsOpts = (stateRef?.datasets || []).map(d => `<option value="${esc(d.id)}">${esc(d.name)} · ${fmtInt(d.rows)} rows</option>`).join('');
  panel.innerHTML = `
    <div class="tab-panel">
      <section class="panel">
        <div class="panel-head"><span class="section-label">1 · Source documents &amp; examples</span><span class="mono-tag">grounded only in these documents</span></div>
        <div class="panel-body stack">
          <div class="notice notice-info">${icon('info', 15)}<span>Data Maker writes varied chat conversations: direct answers, follow-ups (multi-turn), missing-fact “I don't know” answers and off-topic refusals. It does not train anything by itself — you review every row before saving.</span></div>
          <div class="field">
            <label for="dm-docs">Source documents</label>
            <textarea class="textarea" id="dm-docs" rows="7" placeholder="Paste your FAQ, policy, product notes or manual text here.">${esc(dm.docs)}</textarea>
          </div>
          <div class="field">
            <div class="row-between"><label for="dm-examples">About 10 example conversations <span class="label-hint">optional but improves tone</span></label>
              <div class="row"><select class="select" id="dm-dataset-pick" style="max-width:220px"><option value="">Pick a saved dataset</option>${dsOpts}</select>
              <button class="btn btn-ghost btn-sm" type="button" id="dm-load-examples">${icon('download', 13)} Load examples</button></div></div>
            <textarea class="textarea mono-input" id="dm-examples" rows="6" placeholder='{"messages":[{"role":"user","content":"…"},{"role":"assistant","content":"…"}]}'>${esc(dm.examples)}</textarea>
          </div>
          <div class="row">
            <div class="field"><label for="dm-count">How many conversations</label><input class="input dm-count-input" id="dm-count" type="number" min="1" step="1" value="${dm.count}">
              <span class="label-hint">More conversations can use more storage — how many to make is up to you.</span></div>
            <button class="btn btn-secondary" type="button" id="dm-build" style="align-self:flex-end">${icon('file', 14)} Build prompt</button>
            <button class="btn btn-ghost" type="button" id="dm-copy" style="align-self:flex-end" ${dm.prompt ? '' : 'disabled'}>${icon('copy', 14)} Copy prompt</button>
          </div>
          ${dm.prompt ? `<div class="field"><label for="dm-prompt">Prompt for any chat tool</label>
            <textarea class="textarea mono-input" id="dm-prompt" rows="8" readonly>${esc(dm.prompt)}</textarea>
            <p class="help">Paste this into ChatGPT, Claude, Gemini or any chat tool, then paste its answer into step 3.</p></div>` : ''}
        </div>
      </section>

      <section class="panel">
        <div class="panel-head"><span class="section-label">2 · Optional: use your own cloud key</span><span class="mono-tag">$ cost · documents leave this Mac</span></div>
        <div class="panel-body stack">
          <div class="notice notice-warn">${icon('warn', 15)}<span><strong>Privacy &amp; cost warning:</strong> generating with your own cloud API key costs you money — the provider bills your key for the request. Your documents and examples are sent to the cloud provider you choose. The key is used for this one request only — Crucible does not save or log it. Prefer <em>Copy prompt</em> above if you do not want to pay or send anything.</span></div>
          <form id="dm-cloud-form" class="stack-sm">
            <div class="form-grid">
              <div class="field"><label for="dm-provider">Provider</label>
                <select class="select" id="dm-provider">
                  <option value="openai">OpenAI</option><option value="openrouter">OpenRouter</option>
                  <option value="anthropic">Anthropic</option><option value="custom">Custom OpenAI-compatible</option>
                </select></div>
              <div class="field"><label for="dm-model">Model <span class="label-hint">optional</span></label>
                <input class="input mono-input" id="dm-model" placeholder="gpt-4o-mini" autocomplete="off"></div>
              <div class="field span-2" id="dm-baseurl-field" hidden><label for="dm-baseurl">Base URL</label>
                <input class="input mono-input" id="dm-baseurl" placeholder="https://your-provider.example/v1" autocomplete="off"></div>
              <div class="field span-2"><label for="dm-key">Your API key <span class="label-hint">not stored</span></label>
                <div class="key-input-row"><input class="input mono-input" id="dm-key" type="password" placeholder="sk-…" autocomplete="off" spellcheck="false">
                  <button class="btn btn-ghost btn-sm" type="button" id="dm-key-toggle" aria-label="Show key">${icon('eye', 14)}</button></div></div>
            </div>
            <div class="row">
              <button class="btn btn-secondary" type="submit" id="dm-generate" ${dm.generating ? 'disabled' : ''}>${dm.generating ? spinner('Generating…') : `${icon('wand', 14)} Generate with my key`}</button>
              <span class="help">Uses this key for one request, then forgets it.</span>
            </div>
          </form>
          ${dm.warning ? `<div class="notice notice-warn">${icon('warn', 15)}<span>${esc(dm.warning)}</span></div>` : ''}
        </div>
      </section>

      <section class="panel">
        <div class="panel-head"><span class="section-label">3 · Paste or generate conversations</span><span class="mono-tag">JSONL or JSON array</span></div>
        <div class="panel-body stack">
          <div class="field">
            <label for="dm-paste">Paste the chat tool's reply</label>
            <textarea class="textarea mono-input" id="dm-paste" rows="5" placeholder='{"messages":[{"role":"user","content":"…"},{"role":"assistant","content":"…"}]}'>${esc(dm.paste)}</textarea>
            <p class="help">Every complete conversation in the reply is added — there is no cap. If the chat tool stops early or sends only part of the list, click <strong>Add to review list</strong> for this part, then ask it to continue, paste the next part here and click again. New rows are added to the list, not replaced.</p>
          </div>
          <div class="row">
            <button class="btn btn-secondary" type="button" id="dm-parse">${icon('plus', 14)} Add to review list</button>
            ${dm.parseReport ? `<span class="mono-tag">Parsed ${fmtInt(dm.parseReport.valid)} valid · ${fmtInt(dm.parseReport.dropped_invalid || 0)} invalid · ${fmtInt(dm.parseReport.dropped_duplicates || 0)} dupes</span>` : ''}
          </div>
        </div>
      </section>

      <section class="panel">
        <div class="panel-head"><span class="section-label">4 · Review before saving</span><span class="mono-tag" id="dm-review-count">${dm.examplesList.length} conversation${dm.examplesList.length === 1 ? '' : 's'}</span></div>
        <div class="panel-body stack">
          ${dm.examplesList.length ? `
            <div class="notice notice-info">${icon('info', 15)}<span>Edit the JSON of any row, or delete rows you do not want. Only rows with a valid <code>messages</code>, prompt/completion or preference shape will be saved.</span></div>
            <div class="stack-sm" id="dm-review-list">${dm.examplesList.map(ex => dmExampleHtml(ex)).join('')}</div>
            <div class="row">
              <input class="input grow" id="dm-save-name" placeholder="New dataset name" value="${esc(dm.saveName || 'Data Maker conversations')}" style="max-width:340px">
              <button class="btn btn-primary" type="button" id="dm-save" ${dm.saving ? 'disabled' : ''}>${dm.saving ? spinner('Saving…') : `${icon('check', 14)} Save ${dm.examplesList.length} conversations`}</button>
              <button class="btn btn-ghost" type="button" id="dm-clear">Clear list</button>
            </div>` : `<div class="inline-empty">No generated conversations yet. Use Copy prompt with your own chat tool, or generate above, then paste the reply and add it to the review list.</div>`}
        </div>
      </section>
    </div>`;

  bindMakerEvents(panel);
}

function dmExampleHtml(ex) {
  return `<div class="dm-example" data-dm-ex="${ex.id}">
    <div class="dm-example-head"><span class="mono-label">#${ex.id} · editable JSON</span>
      <button class="icon-btn" type="button" data-dm-del="${ex.id}" aria-label="Delete conversation ${ex.id}" title="Delete row">${icon('trash', 14)}</button></div>
    <textarea class="textarea" data-dm-edit="${ex.id}" spellcheck="false">${esc(JSON.stringify(ex.obj, null, 2))}</textarea>
    <div class="dm-example-err" role="alert"></div>
  </div>`;
}

function bindMakerEvents(panel) {
  const docs = panel.querySelector('#dm-docs');
  const ex = panel.querySelector('#dm-examples');
  const cnt = panel.querySelector('#dm-count');
  if (docs) docs.addEventListener('input', () => { dm.docs = docs.value; });
  if (ex) ex.addEventListener('input', () => { dm.examples = ex.value; });
  if (cnt) cnt.addEventListener('input', () => { dm.count = cnt.value === '' ? 0 : Number(cnt.value); });
  const pick = panel.querySelector('#dm-dataset-pick');
  if (pick) pick.value = dm.datasetPick || '';
  panel.querySelector('#dm-load-examples')?.addEventListener('click', async () => {
    const id = pick?.value || '';
    if (!id) { toast('Pick a saved dataset to load examples from.', 'warn'); return; }
    try {
      const res = await api(`/api/datasets/${encodeURIComponent(id)}/examples?limit=10`);
      dm.examples = res.content;
      if (ex) ex.value = res.content;
      dm.datasetPick = id;
      toast(`Loaded ${res.count} example conversations from ${res.name}.`, 'success');
    } catch (err) { toast(err.message, 'error'); }
  });
  panel.querySelector('#dm-build')?.addEventListener('click', async () => {
    if (!dm.docs.trim()) { toast('Paste source documents first.', 'warn'); return; }
    const count = Number(cnt?.value);
    if (!Number.isInteger(count) || count < 1) { toast('Enter a positive whole number of conversations.', 'warn'); return; }
    dm.count = count;
    try {
      const res = await api('/api/datamaker/prompt', { method: 'POST', body: { documents: dm.docs, examples: dm.examples, count } });
      dm.prompt = res.prompt; dm.warning = '';
      renderMaker();
    } catch (err) { toast(err.message, 'error'); }
  });
  panel.querySelector('#dm-copy')?.addEventListener('click', async () => {
    if (!dm.prompt) return;
    await copyText(dm.prompt, 'Prompt copied — paste it into any chat tool');
  });
  const prov = panel.querySelector('#dm-provider');
  const baseField = panel.querySelector('#dm-baseurl-field');
  const toggleBase = () => { if (baseField) baseField.hidden = prov.value !== 'custom'; };
  prov?.addEventListener('change', toggleBase);
  panel.querySelector('#dm-key-toggle')?.addEventListener('click', () => {
    const k = panel.querySelector('#dm-key');
    if (!k) return;
    k.type = k.type === 'password' ? 'text' : 'password';
  });
  panel.querySelector('#dm-cloud-form')?.addEventListener('submit', async e => {
    e.preventDefault();
    const keyEl = panel.querySelector('#dm-key');
    const apiKey = keyEl?.value.trim() || '';
    if (!dm.docs.trim()) { toast('Paste source documents first.', 'warn'); return; }
    if (!apiKey) { toast('Enter your own cloud API key, or use Copy prompt instead.', 'warn'); return; }
    const count = Number(cnt?.value);
    if (!Number.isInteger(count) || count < 1) { toast('Enter a positive whole number of conversations.', 'warn'); return; }
    dm.count = count;
    const provider = panel.querySelector('#dm-provider').value;
    const model = panel.querySelector('#dm-model').value.trim();
    const base_url = panel.querySelector('#dm-baseurl')?.value.trim() || '';
    const payload = { documents: dm.docs, examples: dm.examples, count, provider, model, base_url, api_key: apiKey };
    if (keyEl) keyEl.value = '';
    dm.generating = true; dm.warning = '';
    renderMaker();
    try {
      const res = await api('/api/datamaker/generate', { method: 'POST', body: payload });
      dm.generating = false;
      dm.raw = res.raw || '';
      dm.warning = res.warning || '';
      dm.parseReport = res.report || null;
      addMakerExamples(res.examples || []);
      toast(res.examples?.length ? `Got ${res.examples.length} conversations to review.` : 'Could not parse conversations — see warning.', res.examples?.length ? 'success' : 'warn');
    } catch (err) {
      dm.generating = false;
      toast(err.message, 'error', 'Cloud generation failed');
    }
    if (root && activeTab === 'maker') renderMaker();
  });
  const paste = panel.querySelector('#dm-paste');
  if (paste) paste.addEventListener('input', () => { dm.paste = paste.value; });
  panel.querySelector('#dm-parse')?.addEventListener('click', async () => {
    if (!dm.paste.trim()) { toast('Paste the generated conversations first.', 'warn'); return; }
    try {
      const res = await api('/api/datamaker/parse', { method: 'POST', body: { text: dm.paste } });
      dm.parseReport = res.report || null;
      const n = addMakerExamples(res.examples || []);
      const bad = res.report?.dropped_invalid || 0;
      if (n) dm.paste = '';
      toast(
        n ? `Added ${n} conversations (${dm.examplesList.length} in the list).` : 'No valid conversations found in that text.',
        n ? 'success' : 'warn',
        n && bad ? `Skipped ${bad} unreadable row${bad === 1 ? '' : 's'} — the reply may be cut off. Ask the chat tool to continue, paste the next part and add again.` : ''
      );
      renderMaker();
    } catch (err) { toast(err.message, 'error'); }
  });
  panel.querySelector('#dm-save-name')?.addEventListener('input', e => { dm.saveName = e.target.value; });
  panel.querySelectorAll('[data-dm-edit]').forEach(t => t.addEventListener('input', () => {
    const id = Number(t.dataset.dmEdit);
    const item = dm.examplesList.find(x => x.id === id);
    if (!item) return;
    const errEl = t.parentElement.querySelector('.dm-example-err');
    try { item.obj = JSON.parse(t.value); item.invalid = false; if (errEl) errEl.innerHTML = ''; }
    catch { item.invalid = true; if (errEl) errEl.innerHTML = `<span class="danger-text small-text">Invalid JSON — fix it or delete this row before saving.</span>`; }
    updateMakerReviewCount();
  }));
  panel.querySelectorAll('[data-dm-del]').forEach(b => b.addEventListener('click', () => {
    const id = Number(b.dataset.dmDel);
    dm.examplesList = dm.examplesList.filter(x => x.id !== id);
    renderMaker();
  }));
  panel.querySelector('#dm-clear')?.addEventListener('click', () => { dm.examplesList = []; renderMaker(); });
  panel.querySelector('#dm-save')?.addEventListener('click', saveMakerExamples);
}

function addMakerExamples(examples) {
  let n = 0;
  for (const obj of examples || []) {
    if (!obj || typeof obj !== 'object') continue;
    dm.examplesList.push({ id: dm.nextId++, obj, invalid: false });
    n++;
  }
  return n;
}

function updateMakerReviewCount() {
  const c = root?.querySelector('#dm-review-count');
  if (c) c.textContent = `${dm.examplesList.length} conversation${dm.examplesList.length === 1 ? '' : 's'}`;
}

async function saveMakerExamples() {
  if (!dm.examplesList.length) return;
  const invalid = dm.examplesList.filter(x => x.invalid);
  if (invalid.length) { toast(`Fix or delete ${invalid.length} invalid JSON row(s) first.`, 'error'); return; }
  const nameEl = root.querySelector('#dm-save-name');
  const name = (nameEl?.value || 'Data Maker conversations').trim() || 'Data Maker conversations';
  const content = dm.examplesList.map(x => JSON.stringify(x.obj)).join('\n') + '\n';
  dm.saving = true; renderMaker();
  try {
    const ds = await api('/api/datasets', { method: 'POST', body: { name, filename: 'data-maker.jsonl', content } });
    dm.saving = false;
    dm.examplesList = []; dm.paste = ''; dm.prompt = ''; dm.parseReport = null;
    toast(`Saved ${ds.rows} usable rows as ${ds.name}.`, 'success', 'Dataset created');
    selectedId = ds.id;
    setWizard({ datasetId: ds.id });
    await ctx.refresh(true);
    switchTab('upload');
  } catch (err) {
    dm.saving = false; renderMaker();
    toast(err.message, 'error', 'Could not save conversations');
  }
}

// =====================================================================
// FEEDBACK LOOP
// =====================================================================

function renderFeedback() {
  const panel = root.querySelector('#data-panel');
  panel.innerHTML = `
    <div class="tab-panel">
      <section class="panel">
        <div class="panel-head"><span class="section-label">Feedback → new training file</span><span class="mono-tag">thumbs-up and edited answers</span></div>
        <div class="panel-body stack">
          <div class="notice notice-info">${icon('info', 15)}<span>Give a thumbs-up or edit an answer in Playground (or save feedback in Test). Turn reviewed feedback into a new dataset file, or export edited answers that differ from the original as prompt/chosen/rejected pairs for ORPO or DPO.</span></div>
          <div class="row-between">
            <div class="row">
              <input class="input" id="fb-name" placeholder="Training file name" value="${esc(fb.name)}" style="width:260px" aria-label="Feedback training file name">
              <button class="btn btn-primary" type="button" id="fb-export" ${fb.busy ? 'disabled' : ''}>${fb.busy ? spinner('Saving…') : `${icon('download', 14)} Save as training file`}</button>
              <button class="btn btn-secondary" type="button" id="fb-export-pref" ${fb.busy ? 'disabled' : ''}>${icon('wand', 14)} Save edited as preference file</button>
            </div>
            <div class="row">
              <select class="select" id="fb-kind" style="width:auto" aria-label="Filter feedback">
                <option value="">All feedback</option><option value="up" ${fb.kind === 'up' ? 'selected' : ''}>Thumbs up only</option><option value="edited" ${fb.kind === 'edited' ? 'selected' : ''}>Edited only</option>
              </select>
              <button class="btn btn-ghost btn-sm" type="button" id="fb-reload">${icon('refresh', 13)} Reload</button>
            </div>
          </div>
          <div id="fb-list"></div>
        </div>
      </section>
    </div>`;
  panel.querySelector('#fb-name')?.addEventListener('input', e => { fb.name = e.target.value; });
  panel.querySelector('#fb-kind')?.addEventListener('change', e => { fb.kind = e.target.value; loadFeedback(); });
  panel.querySelector('#fb-reload')?.addEventListener('click', () => loadFeedback());
  panel.querySelector('#fb-export')?.addEventListener('click', () => exportFeedback(false));
  panel.querySelector('#fb-export-pref')?.addEventListener('click', () => exportFeedback(true));
  renderFeedbackList();
  loadFeedback();
}

function renderFeedbackList() {
  const box = root?.querySelector('#fb-list');
  if (!box) return;
  if (fb.loading) { box.innerHTML = `<div class="page-loading small"><span class="spinner"></span><span>Loading feedback…</span></div>`; return; }
  if (fb.error) { box.innerHTML = `<div class="inline-error">${icon('warn', 14)}<span>${esc(fb.error)}</span></div>`; return; }
  if (!fb.items.length) { box.innerHTML = `<div class="inline-empty">No feedback yet. Open Playground, generate an answer, then press the thumbs-up button or edit the answer.</div>`; return; }
  box.innerHTML = `<div class="stack-sm">${fb.items.map(it => {
    const edited = it.kind === 'edited' && it.edited && it.edited !== it.response && it.response;
    return `<article class="fb-item" data-fb-id="${it.id}">
      <div class="fb-item-head">
        <div class="row"><span class="tag ${it.kind === 'up' ? 'tag-lime' : 'tag-info'}">${it.kind === 'up' ? `${icon('thumbUp', 11)} Thumbs up` : `${icon('edit', 11)} Edited answer`}</span>
          <span class="mono-tag">${esc(it.model_ref || it.run_id || 'model')} · ${esc(fmtDateTime(it.created_at))}</span></div>
        <button class="icon-btn" type="button" data-fb-del="${it.id}" aria-label="Delete feedback" title="Delete feedback">${icon('trash', 14)}</button>
      </div>
      ${it.system_prompt ? `<div class="preview-system">System: ${esc(it.system_prompt)}</div>` : ''}
      <div class="fb-q"><strong>Prompt</strong>${esc(it.prompt)}</div>
      ${edited ? `<div class="fb-a"><strong>Original</strong><span class="fb-orig">${esc(it.response)}</span></div>` : ''}
      <div class="fb-a"><strong>${it.kind === 'edited' ? 'Edited answer' : 'Answer'}</strong>${esc(it.kind === 'edited' ? it.edited : it.response)}</div>
    </article>`;
  }).join('')}</div>`;
  box.querySelectorAll('[data-fb-del]').forEach(b => b.addEventListener('click', async () => {
    const id = b.dataset.fbDel;
    try {
      await api(`/api/feedback/${id}`, { method: 'DELETE' });
      fb.items = fb.items.filter(x => String(x.id) !== String(id));
      renderFeedbackList();
      await ctx.refresh(true);
    } catch (err) { toast(err.message, 'error'); }
  }));
}

async function loadFeedback() {
  fb.loading = true; fb.error = '';
  renderFeedbackList();
  try {
    const res = await api(`/api/feedback${fb.kind ? `?kind=${encodeURIComponent(fb.kind)}` : ''}`);
    fb.items = res.items || [];
  } catch (err) { fb.error = err.message; }
  fb.loading = false;
  renderFeedbackList();
}

async function exportFeedback(asPreference) {
  const nameEl = root?.querySelector('#fb-name');
  const name = (nameEl?.value || fb.name || '').trim() || (asPreference ? 'Feedback preference pairs' : 'Feedback answers');
  fb.busy = true;
  renderFeedback();
  try {
    const res = await api('/api/feedback/export', { method: 'POST', body: { name, as_preference: asPreference } });
    toast(`${res.count} row${res.count === 1 ? '' : 's'} saved as dataset "${res.dataset.name}".`, 'success', 'New training file ready');
    if (asPreference) { /* preference file saved */ }
    selectedId = res.dataset.id;
    setWizard({ datasetId: res.dataset.id });
    await ctx.refresh(true);
    fb.busy = false;
    switchTab('upload');
  } catch (err) {
    fb.busy = false;
    renderFeedback();
    toast(err.message, 'error', 'Could not export feedback');
  }
}

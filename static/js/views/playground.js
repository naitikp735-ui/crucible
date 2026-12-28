// Playground: stream chat against a base model, trained adapter or fused model.
// Thumbs-up and edited answers are saved to the backend as feedback and can be
// exported as a new training file (or preference pairs) from Data → Feedback.
import { api, getWizard, setWizard, streamChat } from '../api.js';
import { icon, esc, toast, copyText, spinner, fmtNum } from '../ui.js';

const SUGGESTIONS = [
  '2 inch PVC pipe ka price kya hai?',
  'Cement ka bag kitne ka hai?',
  'Explain LoRA in one sentence.',
];

let root = null;
let ctx = null;
let threads = {};
let modelKey = '';
let paramsRef = {};
const settings = { temperature: 0.7, maxTokens: 400, systemPrompt: '' };
let streaming = false;
let abortCtrl = null;
let optsSig = '';
let stateRef = null;
let savingIdx = null;

export function mount(el, context, params) {
  ctx = context; root = el; paramsRef = params || {};
  threads = {}; modelKey = ''; optsSig = ''; streaming = false; abortCtrl = null; savingIdx = null;
  root.innerHTML = `
    <div class="page-head">
      <div>
        <div class="eyebrow">Playground</div>
        <h2 class="page-title">Ask it anything</h2>
        <p class="lede">Stream a reply from the base model, a trained adapter or a fused model. Thumbs-up and edited answers are saved as feedback you can turn into a new training file in Data → Feedback.</p>
      </div>
    </div>
    <div class="chat-layout">
      <section class="panel chat-panel" aria-label="Chat">
        <div class="chat-top">
          <div class="chat-model-line">
            <span class="status-dot"></span>
            <span class="mono-tag" id="pg-model-line">No model</span>
          </div>
          <button class="btn btn-ghost btn-sm" id="pg-clear" type="button">${icon('refresh', 13)} New chat</button>
        </div>
        <div class="chat-messages" id="pg-messages" aria-live="polite" aria-label="Conversation"></div>
        <form class="composer" id="pg-composer">
          <label class="sr-only" for="pg-input">Message</label>
          <textarea class="composer-input" id="pg-input" rows="1" placeholder="Ask about cement, pipes, stock…" title="Enter to send · Shift+Enter for a new line" aria-describedby="pg-input-hint"></textarea>
          <span class="sr-only" id="pg-input-hint">Press Enter to send, Shift+Enter for a new line.</span>
          <div class="composer-actions">
            <button class="btn btn-primary" id="pg-send" type="submit">${icon('arrow', 14)} Send</button>
            <button class="btn btn-danger" id="pg-stop" type="button" hidden>${icon('stop', 13)} Stop</button>
          </div>
        </form>
      </section>
      <aside class="panel chat-controls" aria-label="Generation settings">
        <div class="panel-head"><span class="section-label">Generation</span><span class="mono-tag">Local</span></div>
        <div class="panel-body chat-controls-body">
          <div class="field">
            <label for="pg-model">Model</label>
            <select class="select" id="pg-model"></select>
          </div>
          <div class="field">
            <div class="label-row"><label for="pg-temp">Temperature</label><output class="mono-val" id="pg-temp-val">0.70</output></div>
            <input type="range" id="pg-temp" min="0" max="1.5" step="0.05" value="${settings.temperature}">
            <div class="range-scale"><span>0 · precise</span><span>1.5 · wild</span></div>
          </div>
          <div class="field">
            <label for="pg-maxtok">Max new tokens</label>
            <select class="select" id="pg-maxtok">
              ${[128, 256, 400, 700].map(n => `<option value="${n}" ${n === settings.maxTokens ? 'selected' : ''}>${n} tokens</option>`).join('')}
            </select>
          </div>
          <div class="field">
            <label for="pg-system">System prompt <span class="label-hint">optional</span></label>
            <textarea class="textarea" id="pg-system" rows="3" placeholder="e.g. You are a helpful hardware shop assistant.">${esc(settings.systemPrompt)}</textarea>
          </div>
          <div class="notice notice-info" id="pg-stage-note">Send one message with a base model to sanity-check it before training.</div>
          <a class="btn btn-ghost btn-sm btn-block" href="#/datasets">${icon('data', 13)} Data &amp; feedback ${icon('arrow', 13)}</a>
        </div>
      </aside>
    </div>`;

  const input = root.querySelector('#pg-input');
  const composer = root.querySelector('#pg-composer');
  composer.addEventListener('submit', e => { e.preventDefault(); send(); });
  input.addEventListener('keydown', e => {
    if (e.key === 'Enter' && !e.shiftKey && !e.isComposing) { e.preventDefault(); send(); }
  });
  input.addEventListener('input', () => autoGrow(input));
  root.querySelector('#pg-clear').addEventListener('click', () => {
    if (streaming) abortCtrl?.abort();
    threads[modelKey] = [];
    renderMessages();
    input.focus();
  });
  root.querySelector('#pg-stop').addEventListener('click', () => { abortCtrl?.abort(); });
  root.querySelector('#pg-model').addEventListener('change', e => switchModel(e.target.value));
  const temp = root.querySelector('#pg-temp');
  temp.addEventListener('input', () => {
    settings.temperature = Number(temp.value);
    root.querySelector('#pg-temp-val').textContent = settings.temperature.toFixed(2);
  });
  root.querySelector('#pg-maxtok').addEventListener('change', e => { settings.maxTokens = Number(e.target.value); });
  root.querySelector('#pg-system').addEventListener('input', e => { settings.systemPrompt = e.target.value; });
  root.querySelector('#pg-messages').addEventListener('click', onMessageClick);
  root.querySelector('#pg-messages').addEventListener('input', onMessageInput);

  return { update: s => { if (s) { stateRef = s; render(s); } }, destroy: () => { abortCtrl?.abort(); root = null; } };
}

function autoGrow(el) {
  el.style.height = 'auto';
  el.style.height = `${Math.min(140, Math.max(42, el.scrollHeight))}px`;
}

function buildOptions(s) {
  const labels = new Map((s.models || []).map(m => [m.slug, m.label]));
  const opts = [];
  for (const m of (s.models || []).filter(m => m.downloaded && m.kind !== 'fused')) {
    opts.push({ value: `model:${m.slug}`, group: 'Base models', label: m.label, sub: `${m.params || ''} · base` });
  }
  for (const r of (s.runs || []).filter(r => r.status === 'done')) {
    opts.push({ value: `run:${r.id}`, group: 'Trained adapters', label: `${r.id} · ${labels.get(r.model_slug) || r.model_slug}`, sub: 'base + LoRA adapter' });
  }
  for (const r of (s.runs || []).filter(r => r.fused_path)) {
    opts.push({ value: `fused:${r.id}`, group: 'Fused models', label: `Fused ${r.id}`, sub: 'adapter baked into weights' });
  }
  return opts;
}

function resolveModel(opt) {
  const idx = opt.indexOf(':');
  const kind = opt.slice(0, idx), ref = opt.slice(idx + 1);
  return { kind, ref };
}

function render(s) {
  if (!root) return;
  const opts = buildOptions(s);
  const sig = JSON.stringify(opts.map(o => [o.value, o.label]));
  const select = root.querySelector('#pg-model');
  if (sig !== optsSig) {
    optsSig = sig;
    const groups = [...new Set(opts.map(o => o.group))];
    select.innerHTML = groups.length
      ? groups.map(g => `<optgroup label="${esc(g)}">${opts.filter(o => o.group === g).map(o => `<option value="${esc(o.value)}">${esc(o.label)}</option>`).join('')}</optgroup>`).join('')
      : '<option value="">No models available</option>';
    const wantedFromParams = paramsRef.model && opts.some(o => o.value === `model:${paramsRef.model}`) ? `model:${paramsRef.model}` : null;
    paramsRef.model = null;
    if (wantedFromParams) modelKey = wantedFromParams;
    else if (!modelKey || !opts.some(o => o.value === modelKey)) {
      const active = s.active_model || getWizard().model;
      const preferred = active && opts.some(o => o.value === `model:${active}`) ? `model:${active}` : null;
      modelKey = preferred || opts[0]?.value || '';
    }
    select.value = modelKey;
    syncModelMeta(s);
    renderMessages();
  } else if (stateRef && root) {
    syncModelMeta(s);
  }
}

function currentOpt(s) {
  return buildOptions(s).find(o => o.value === modelKey) || null;
}

function syncModelMeta(s) {
  if (!root) return;
  const opt = currentOpt(s);
  const line = root.querySelector('#pg-model-line');
  if (line) line.textContent = opt ? `${opt.group} · ${opt.label}` : 'No model available';
  const wiz = getWizard();
  const baseSlug = modelKey.startsWith('model:') ? modelKey.slice(6) : null;
  const checked = !!(baseSlug && wiz.chatChecked?.[baseSlug]);
  const note = root.querySelector('#pg-stage-note');
  if (note) {
    note.textContent = baseSlug
      ? (checked ? 'Base model tested. You can now compare an adapter or continue to Data.' : 'Send one message with this base model to sanity-check it before training.')
      : 'Adapter and fused replies do not clear the base-model check. Switch to a base model to compare before training.';
  }
}

function switchModel(value) {
  if (streaming) { abortCtrl?.abort(); streaming = false; }
  modelKey = value; renderMessages(); syncModelMeta(stateRef);
}

function loadThread() {
  if (!threads[modelKey]) threads[modelKey] = [];
  return threads[modelKey];
}

function renderMessages() {
  if (!root) return;
  const box = root.querySelector('#pg-messages');
  const msgs = loadThread();
  box.innerHTML = '';
  if (!msgs.length) {
    const empty = document.createElement('div');
    empty.className = 'chat-empty';
    empty.innerHTML = `<div class="chat-empty-mark">${icon('chat', 24)}</div>
      <h3>Fresh context. Zero tokens.</h3>
      <p>Ask the base model something before training, then compare the trained model's answer later.</p>
      <div class="suggestions">${SUGGESTIONS.map(q => `<button type="button" class="suggestion" data-suggest="${esc(q)}">${esc(q)}</button>`).join('')}</div>`;
    box.appendChild(empty);
    empty.querySelectorAll('[data-suggest]').forEach(b => b.addEventListener('click', () => {
      const input = root.querySelector('#pg-input');
      input.value = b.dataset.suggest; autoGrow(input); input.focus(); send();
    }));
    return;
  }
  msgs.forEach((m, i) => box.appendChild(messageEl(m, i)));
  scrollBottom(true);
}

function messageEl(m, index) {
  const row = document.createElement('div');
  row.className = `msg msg-${m.role}`;
  row.dataset.index = index;
  const meta = document.createElement('div');
  meta.className = 'msg-meta';
  const role = document.createElement('span');
  role.className = 'msg-role';
  role.innerHTML = m.role === 'user' ? `${icon('chat', 12)} You` : `${icon('brain', 12)} Assistant`;
  meta.appendChild(role);
  const info = document.createElement('span');
  info.className = 'msg-info';
  if (m.role === 'assistant') {
    if (m.streaming) info.textContent = m.modelLabel ? `${m.modelLabel} · generating…` : 'generating…';
    else if (m.aborted) info.textContent = 'stopped before completion';
    else if (m.error) info.textContent = 'generation failed';
    else if (m.stats) info.textContent = `${m.modelLabel || ''} · ${m.stats.tokens} tok · ${fmtNum(m.stats.tps, 0)} tok/s · ${m.stats.peak_memory_gb} GB`;
    else info.textContent = m.modelLabel || '';
  } else {
    info.textContent = new Date().toLocaleTimeString('en-GB', { hour: '2-digit', minute: '2-digit' });
  }
  meta.appendChild(info);
  row.appendChild(meta);

  const editing = !!m.editing && m.role === 'assistant';
  if (editing) {
    const box = document.createElement('div');
    box.className = 'edit-box';
    const ta = document.createElement('textarea');
    ta.className = 'textarea';
    ta.dataset.editDraft = String(index);
    ta.value = m.editDraft ?? (m.edited || m.content || '');
    ta.setAttribute('aria-label', 'Edit answer');
    box.appendChild(ta);
    const actions = document.createElement('div');
    actions.className = 'fb-row';
    const busy = savingIdx === index;
    actions.innerHTML = `
      <button type="button" class="btn btn-primary btn-sm" data-edit-save="${index}" ${busy ? 'disabled' : ''}>${busy ? spinner('Saving…') : `${icon('check', 13)} Save as training answer`}</button>
      <button type="button" class="btn btn-ghost btn-sm" data-edit-cancel="${index}" ${busy ? 'disabled' : ''}>Cancel</button>
      <span class="fb-note">Your edited answer is saved as feedback, not used for training until you export it.</span>`;
    box.appendChild(actions);
    row.appendChild(box);
    return row;
  }

  const body = document.createElement('div');
  body.className = 'msg-text';
  body.textContent = (m.edited || m.content) || '';
  if (m.streaming) body.classList.add('streaming');
  if (m.role === 'assistant' && !m.content && m.streaming) body.innerHTML = '<span class="thinking"><i></i><i></i><i></i></span>';
  row.appendChild(body);

  if (m.role === 'assistant' && !m.streaming && (m.content || m.edited) && !m.error) {
    const tools = document.createElement('div');
    tools.className = 'fb-row';
    const upActive = m.feedback === 'up';
    tools.innerHTML = `
      <button type="button" class="fb-btn ${upActive ? 'active' : ''}" data-feedback="up" aria-pressed="${upActive}" aria-label="${upActive ? 'Remove thumbs-up' : 'Good answer — save as training feedback'}" title="${upActive ? 'Remove thumbs-up' : 'Good answer — save as feedback'}">${icon('thumbUp', 14)}</button>
      <button type="button" class="btn btn-ghost btn-sm" data-edit="${index}" title="Rewrite this answer and save the edit as feedback">${icon('edit', 12)} ${m.edited ? 'Edit again' : 'Edit answer'}</button>
      <button type="button" class="fb-btn" data-copy-reply aria-label="Copy response" title="Copy response">${icon('copy', 13)}</button>
      ${m.edited ? '<span class="tag tag-lime">Edited answer saved</span>' : ''}
      ${upActive ? '<span class="tag tag-lime">Thumbs-up saved</span>' : ''}
      ${(m.edited || upActive) ? '<a class="fb-note" href="#/datasets">Export as training file in Data → Feedback</a>' : ''}`;
    row.appendChild(tools);
  }
  if (m.error) {
    const err = document.createElement('div');
    err.className = 'inline-error';
    err.innerHTML = `${icon('warn', 14)}<span></span>`;
    err.querySelector('span').textContent = m.error;
    row.appendChild(err);
  }
  return row;
}

function scrollBottom(force = false) {
  if (!root) return;
  const box = root.querySelector('#pg-messages');
  if (!box) return;
  const near = box.scrollHeight - box.scrollTop - box.clientHeight < 160;
  if (force || near) box.scrollTop = box.scrollHeight;
}

function onMessageInput(e) {
  const ta = e.target.closest('[data-edit-draft]');
  if (!ta) return;
  const idx = Number(ta.dataset.editDraft);
  const m = loadThread()[idx];
  if (m) m.editDraft = ta.value;
}

async function onMessageClick(e) {
  const box = root.querySelector('#pg-messages');
  const row = e.target.closest('.msg');
  if (!row) return;
  const idx = Number(row.dataset.index);
  const msgs = loadThread();
  const m = msgs[idx];
  if (!m) return;

  const fb = e.target.closest('[data-feedback]');
  if (fb) {
    if (!m.content || savingIdx !== null) return;
    savingIdx = idx; renderMessages();
    try {
      if (m.feedback === 'up') {
        if (m.feedbackId) await api(`/api/feedback/${encodeURIComponent(m.feedbackId)}`, { method: 'DELETE' });
        m.feedback = null; m.feedbackId = null;
        toast('Thumbs-up removed.', 'info');
      } else {
        const payload = feedbackBase(m);
        payload.kind = 'up';
        const res = await api('/api/feedback', { method: 'POST', body: payload });
        m.feedback = 'up'; m.feedbackId = res.id;
        toast('Saved as training feedback. Export it from Data → Feedback.', 'success', 'Thumbs-up saved');
      }
      ctx?.refresh?.(true);
    } catch (err) {
      toast(err.message, 'error', 'Feedback not saved');
    } finally {
      savingIdx = null;
      if (root) renderMessages();
    }
    return;
  }

  const editBtn = e.target.closest('[data-edit]');
  if (editBtn) {
    m.editing = true;
    m.editDraft = m.edited || m.content || '';
    renderMessages();
    const ta = root.querySelector(`[data-edit-draft="${idx}"]`);
    if (ta) { ta.focus(); ta.setSelectionRange(ta.value.length, ta.value.length); }
    return;
  }
  const cancelBtn = e.target.closest('[data-edit-cancel]');
  if (cancelBtn) {
    m.editing = false; m.editDraft = undefined;
    renderMessages();
    return;
  }
  const saveBtn = e.target.closest('[data-edit-save]');
  if (saveBtn) {
    if (savingIdx !== null) return;
    const draft = (root.querySelector(`[data-edit-draft="${idx}"]`)?.value || '').trim();
    if (!draft) { toast('The edited answer cannot be empty.', 'error'); return; }
    savingIdx = idx;
    m.editDraft = draft;
    renderMessages();
    try {
      if (m.editedId) {
        try { await api(`/api/feedback/${encodeURIComponent(m.editedId)}`, { method: 'DELETE' }); } catch { /* old row already gone */ }
        m.editedId = null;
      }
      const payload = feedbackBase(m);
      payload.kind = 'edited';
      payload.edited = draft;
      const res = await api('/api/feedback', { method: 'POST', body: payload });
      m.edited = draft; m.editedId = res.id; m.editing = false; m.editDraft = undefined;
      toast('Edited answer saved as training feedback.', 'success', 'Edit saved');
      ctx?.refresh?.(true);
    } catch (err) {
      toast(err.message, 'error', 'Edit not saved');
    } finally {
      savingIdx = null;
      if (root) renderMessages();
    }
    return;
  }

  const copyBtn = e.target.closest('[data-copy-reply]');
  if (copyBtn) copyText(m.edited || m.content, 'Reply copied');
}

function feedbackBase(m) {
  const model = resolveModel(modelKey);
  const runId = (model.kind === 'run' || model.kind === 'fused') ? model.ref : '';
  return {
    run_id: runId,
    model_ref: modelKey,
    prompt: m.prompt || '',
    response: m.content || '',
    system_prompt: settings.systemPrompt.trim(),
  };
}

async function send() {
  if (streaming || !root) return;
  const opt = currentOpt(stateRef || {});
  if (!opt) { toast('No model available. Download a model first.', 'error'); return; }
  const input = root.querySelector('#pg-input');
  const text = input.value.trim();
  if (!text) { input.focus(); return; }
  const msgs = loadThread();
  const model = resolveModel(modelKey);

  const userMsg = { role: 'user', content: text };
  msgs.push(userMsg);
  const asstMsg = { role: 'assistant', content: '', streaming: true, modelLabel: opt.label, prompt: text };
  msgs.push(asstMsg);
  threads[modelKey] = msgs;
  input.value = ''; autoGrow(input);

  streaming = true;
  abortCtrl = new AbortController();
  setBusy(true);
  renderMessages();

  const history = [];
  if (settings.systemPrompt.trim()) history.push({ role: 'system', content: settings.systemPrompt.trim() });
  msgs.slice(0, -1).slice(-20).forEach(m => { const c = m.edited || m.content; if (c) history.push({ role: m.role, content: c }); });

  const idx = msgs.length - 1;
  const row = root.querySelector(`.msg[data-index="${idx}"] .msg-text`);

  await streamChat({
    model, messages: history, temperature: settings.temperature, max_tokens: settings.maxTokens,
  }, {
    signal: abortCtrl.signal,
    onToken: tok => {
      asstMsg.content += tok;
      if (row) {
        row.classList.remove('streaming');
        row.textContent = asstMsg.content;
        row.classList.add('streaming');
      }
      scrollBottom();
    },
    onDone: ev => {
      asstMsg.streaming = false;
      if (ev?.aborted) {
        asstMsg.aborted = true;
      } else {
        if (ev?.text !== undefined) asstMsg.content = ev.text;
        asstMsg.stats = { tokens: ev?.tokens ?? 0, tps: ev?.tps ?? 0, peak_memory_gb: ev?.peak_memory_gb ?? 0 };
        if (model.kind === 'model') {
          const wiz = getWizard();
          setWizard({ chatChecked: { ...(wiz.chatChecked || {}), [model.ref]: true }, chatCheckedAt: Date.now() });
        }
      }
      finishSend();
    },
    onError: err => {
      asstMsg.streaming = false;
      asstMsg.error = err.message || 'Generation failed';
      finishSend(true);
    },
  });
}

function setBusy(busy) {
  if (!root) return;
  const sendBtn = root.querySelector('#pg-send');
  const stopBtn = root.querySelector('#pg-stop');
  if (sendBtn) sendBtn.disabled = busy;
  if (stopBtn) stopBtn.hidden = !busy;
  root.querySelector('.chat-panel')?.classList.toggle('is-streaming', busy);
}

function finishSend(isError = false) {
  streaming = false; abortCtrl = null;
  if (!root) return;
  setBusy(false);
  renderMessages();
  syncModelMeta(stateRef || {});
  if (isError) toast('Generation failed. See the message for details.', 'error');
  root.querySelector('#pg-input')?.focus();
}

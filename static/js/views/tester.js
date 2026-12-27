// API Tester: send real requests to the loopback-only OpenAI-compatible endpoint and show the truth.
import { api } from '../api.js';
import { icon, esc, toast, copyText, spinner, fmtDateTime } from '../ui.js';

const DEFAULT_URL = 'http://127.0.0.1:8080/v1/chat/completions';
const DEFAULT_PROMPT = '2 inch PVC pipe ka price kya hai?';
const ATTEMPTS_KEY = 'crucible.tester.attempts.v1';

let root = null;
let ctxRef = null;
let stateRef = null;
let urlTouched = false;
let keyTouched = false;
let urlValue = '';
let keyValue = '';
let modelValue = 'crucible';
let promptValue = DEFAULT_PROMPT;
let tempValue = 0.2;
let maxTokensValue = 160;
let sending = false;
let result = null;
let attempts = [];
let showRaw = false;
let showPreview = true;
let keyVisible = false;
let lastMetaSig = '';

function loadAttempts() {
  try {
    const raw = JSON.parse(localStorage.getItem(ATTEMPTS_KEY) || '[]');
    return Array.isArray(raw) ? raw.slice(0, 12) : [];
  } catch { return []; }
}

function saveAttempts() {
  try { localStorage.setItem(ATTEMPTS_KEY, JSON.stringify(attempts.slice(0, 12))); } catch { /* ignore */ }
}

export function mount(el, ctx) {
  root = el; ctxRef = ctx;
  urlTouched = false; keyTouched = false; urlValue = ''; keyValue = '';
  modelValue = 'crucible'; promptValue = DEFAULT_PROMPT; tempValue = 0.2; maxTokensValue = 160;
  sending = false; result = null; showRaw = false; showPreview = true; keyVisible = false;
  attempts = loadAttempts();
  lastMetaSig = '';

  root.innerHTML = `
    <div class="page-head">
      <div>
        <div class="eyebrow"><span class="eyebrow-rule"></span>API tester</div>
        <h1>Test the local API for real.</h1>
        <p class="lede">Send a real chat request to the local OpenAI-compatible server and see the actual HTTP status, latency, reply and raw JSON. Requests only go to <code>127.0.0.1</code>, <code>localhost</code> or <code>::1</code> — wrong or missing keys return a real <code>401</code>, and an offline server returns a real connection error.</p>
      </div>
    </div>
    <div class="tester-grid">
      <section class="panel tester-request-panel" aria-label="Request">
        <div class="panel-head"><span class="mono-label">Request</span><span class="mono-tag" id="tester-server-tag">Checking server…</span></div>
        <div class="panel-body">
          <form id="tester-form" novalidate>
            <div class="field">
              <label for="tester-url">Endpoint URL <span class="label-hint">loopback only</span></label>
              <input class="input mono-input" id="tester-url" name="url" type="url" inputmode="url" autocomplete="off" spellcheck="false" placeholder="${DEFAULT_URL}">
              <p class="help">Any path under <code>/v1</code> is normalised to <code>/v1/chat/completions</code>. Other hosts are refused before anything is sent.</p>
            </div>
            <div class="field">
              <div class="label-row"><label for="tester-key">API key <span class="label-hint">bearer token</span></label>
                <button type="button" class="btn btn-ghost btn-sm" id="tester-use-server-key">${icon('key', 13)} Use running server key</button>
              </div>
              <div class="key-input-row">
                <input class="input mono-input" id="tester-key" name="api_key" type="password" autocomplete="off" spellcheck="false" placeholder="crk_… (leave empty to test a missing key)">
                <button type="button" class="icon-btn" id="tester-key-toggle" aria-label="Show API key" title="Show API key">${icon('key', 15)}</button>
              </div>
              <div class="key-quick-row">
                <button type="button" class="key-chip" data-key-mode="wrong">${icon('x', 12)} Wrong key (expect 401)</button>
                <button type="button" class="key-chip" data-key-mode="empty">${icon('x', 12)} Empty key (expect 401)</button>
              </div>
            </div>
            <div class="form-grid tester-form-grid">
              <div class="field">
                <label for="tester-model">Model <span class="label-hint">reported as crucible</span></label>
                <input class="input mono-input" id="tester-model" name="model" type="text" value="crucible" autocomplete="off" spellcheck="false">
              </div>
              <div class="field">
                <label for="tester-temp">Temperature</label>
                <input class="input mono-input" id="tester-temp" name="temperature" type="number" min="0" max="2" step="0.1" value="0.2" inputmode="decimal">
              </div>
              <div class="field">
                <label for="tester-max">Max tokens</label>
                <input class="input mono-input" id="tester-max" name="max_tokens" type="number" min="16" max="1200" step="1" value="160" inputmode="numeric">
              </div>
            </div>
            <div class="field">
              <label for="tester-prompt">Prompt</label>
              <textarea class="textarea" id="tester-prompt" name="prompt" rows="3" placeholder="Ask the model something…">${esc(DEFAULT_PROMPT)}</textarea>
            </div>
            <div class="tester-actions">
              <button class="btn btn-primary btn-lg" id="tester-send" type="submit">${icon('play', 14)} Send request</button>
              <span class="plan-block-note" id="tester-hint">Loopback only. The key never leaves this Mac.</span>
            </div>
          </form>
        </div>
      </section>
      <div class="tester-right">
        <section class="panel tester-result-panel" aria-label="Latest result">
          <div class="panel-head"><span class="mono-label">Latest response</span><span class="mono-tag" id="tester-result-tag">No request sent yet</span></div>
          <div class="panel-body" id="tester-result"></div>
        </section>
        <section class="panel tester-history-panel" aria-label="Recent attempts">
          <div class="panel-head"><span class="mono-label">Recent attempts</span><span class="mono-tag" id="tester-history-count">0</span></div>
          <div class="panel-body" id="tester-history"></div>
        </section>
      </div>
    </div>`;

  const form = root.querySelector('#tester-form');
  const urlInput = root.querySelector('#tester-url');
  const keyInput = root.querySelector('#tester-key');
  const modelInput = root.querySelector('#tester-model');
  const promptInput = root.querySelector('#tester-prompt');
  const tempInput = root.querySelector('#tester-temp');
  const maxInput = root.querySelector('#tester-max');

  urlInput.addEventListener('input', () => { urlTouched = true; urlValue = urlInput.value; });
  keyInput.addEventListener('input', () => { keyTouched = true; keyValue = keyInput.value; });
  modelInput.addEventListener('input', () => { modelValue = modelInput.value; });
  promptInput.addEventListener('input', () => { promptValue = promptInput.value; });
  tempInput.addEventListener('input', () => { tempValue = Number(tempInput.value); });
  maxInput.addEventListener('input', () => { maxTokensValue = Number(maxInput.value); });

  root.querySelector('#tester-key-toggle').addEventListener('click', () => {
    keyVisible = !keyVisible;
    keyInput.type = keyVisible ? 'text' : 'password';
    const b = root.querySelector('#tester-key-toggle');
    b.setAttribute('aria-label', keyVisible ? 'Hide API key' : 'Show API key');
    b.title = keyVisible ? 'Hide API key' : 'Show API key';
    b.innerHTML = icon(keyVisible ? 'x' : 'key', 15);
  });

  root.querySelector('#tester-use-server-key').addEventListener('click', () => setKeyFromServer(true));
  root.querySelectorAll('[data-key-mode]').forEach(btn => btn.addEventListener('click', () => {
    const mode = btn.dataset.keyMode;
    if (mode === 'wrong') {
      keyTouched = true; keyValue = 'crk_wrong_key_for_401_test'; keyInput.value = keyValue; keyInput.type = 'text'; keyVisible = true;
      root.querySelector('#tester-key-toggle').innerHTML = icon('x', 15);
      toast('Filled a deliberately wrong key. Send to see the real 401.', 'info');
    } else if (mode === 'empty') {
      keyTouched = true; keyValue = ''; keyInput.value = '';
      toast('Key field cleared. Send to see the real 401.', 'info');
    } else {
      setKeyFromServer(true);
    }
  }));

  form.addEventListener('submit', e => { e.preventDefault(); sendProbe(); });

  root.querySelector('#tester-result').addEventListener('click', e => {
    const rawBtn = e.target.closest('[data-tester-toggle-raw]');
    if (rawBtn) { showRaw = !showRaw; renderResult(); return; }
    const prevBtn = e.target.closest('[data-tester-toggle-preview]');
    if (prevBtn) { showPreview = !showPreview; renderResult(); return; }
    const copyBtn = e.target.closest('[data-tester-copy]');
    if (copyBtn && result) {
      const what = copyBtn.dataset.testerCopy;
      if (what === 'reply') copyText(result.reply || '', 'Reply copied');
      else if (what === 'raw') copyText(result.raw || JSON.stringify(result.json || {}, null, 2), 'Raw response copied');
      else if (what === 'preview') copyText(JSON.stringify(result.request_preview || {}, null, 2), 'Request preview copied');
    }
  });
  root.querySelector('#tester-history').addEventListener('click', e => {
    const row = e.target.closest('[data-attempt-index]');
    if (row) { result = attempts[Number(row.dataset.attemptIndex)]; showRaw = false; renderResult(); }
  });

  applyServerDefaults(ctx.getState(), true);
  renderMeta();
  renderResult();
  renderHistory();
  return {
    update(s) { stateRef = s; applyServerDefaults(s, false); renderMeta(); },
    destroy() { root = null; },
  };
}

function serverInfo(s) {
  if (!s) return null;
  return s.serve || null;
}

function applyServerDefaults(s, first) {
  if (!root) return;
  const serve = serverInfo(s);
  const urlInput = root.querySelector('#tester-url');
  const keyInput = root.querySelector('#tester-key');
  if (!urlInput || !keyInput) return;
  if (!urlTouched) {
    urlValue = serve ? `${serve.url}/chat/completions` : DEFAULT_URL;
    urlInput.value = urlValue;
  }
  if (!keyTouched) {
    keyValue = serve?.api_key || '';
    keyInput.value = keyValue;
  }
  const metaSig = JSON.stringify([serve ? [serve.url, serve.api_key, serve.source_kind, serve.ref, serve.started_at] : null, urlTouched, keyTouched]);
  if (first || metaSig !== lastMetaSig) {
    lastMetaSig = metaSig;
    renderMeta();
  }
}

function setKeyFromServer(notify) {
  const serve = serverInfo(stateRef || ctxRef?.getState());
  if (!serve) {
    toast('No API server is currently running. Start one in Export & serve first.', 'warn', 'No server key');
    return;
  }
  keyTouched = true; keyValue = serve.api_key;
  const keyInput = root?.querySelector('#tester-key');
  if (keyInput) {
    keyInput.value = keyValue;
    keyInput.type = 'text'; keyVisible = true;
    const b = root.querySelector('#tester-key-toggle');
    if (b) { b.innerHTML = icon('x', 15); b.setAttribute('aria-label', 'Hide API key'); b.title = 'Hide API key'; }
  }
  if (notify) toast('Filled the key from the running API server.', 'success', 'Server key');
  lastMetaSig = '';
}

function renderMeta() {
  if (!root) return;
  const serve = serverInfo(stateRef || ctxRef?.getState());
  const tag = root.querySelector('#tester-server-tag');
  if (tag) {
    if (serve) {
      tag.innerHTML = `<span class="dot dot-lime"></span> Server online · ${esc(serve.url)} · ${esc(serve.label || serve.ref || '')}`;
      tag.classList.add('tester-online');
    } else {
      tag.innerHTML = `<span class="dot"></span> Server offline — requests will show a real connection error`;
      tag.classList.remove('tester-online');
    }
  }
  const statusNote = root.querySelector('#tester-hint');
  if (statusNote) {
    statusNote.textContent = serve
      ? `Sending to ${serve.url}/chat/completions. Other loopback ports are allowed too.`
      : 'No managed API server is online. Start one in Export & serve, or test a loopback server you started yourself.';
  }
}

function statusInfo(r) {
  if (r.http_status === 200 && r.ok) return { cls: 'ok', label: 'HTTP 200', text: 'Success' };
  if (r.http_status) return { cls: 'bad', label: `HTTP ${r.http_status}`, text: r.http_status === 401 ? 'Unauthorized' : r.http_status === 404 ? 'Not found' : 'Request failed' };
  return { cls: 'warn', label: 'Connection error', text: 'Server unreachable' };
}

function renderResult() {
  if (!root) return;
  const box = root.querySelector('#tester-result');
  const tag = root.querySelector('#tester-result-tag');
  if (!box) return;
  if (sending) {
    box.innerHTML = `<div class="page-loading">${spinner('Waiting for the real endpoint to answer…')}</div>`;
    if (tag) tag.textContent = 'Sending…';
    return;
  }
  if (!result) {
    box.innerHTML = `<div class="inline-empty tester-empty">${icon('key', 22)}<div><strong>Nothing tested yet</strong><p>Start the API in Export &amp; serve, then send a request. Or test the failure paths: a wrong key should return a real 401, and an offline server should show a connection error.</p></div></div>`;
    if (tag) tag.textContent = 'No request sent yet';
    return;
  }
  const r = result;
  const st = statusInfo(r);
  if (tag) tag.innerHTML = `<span class="tester-status-dot ${st.cls}"></span>${esc(st.label)} · ${esc(String(r.ms))} ms`;
  const rawText = r.raw || (r.json ? JSON.stringify(r.json, null, 2) : '');
  const preview = r.request_preview || {};
  const previewHeaders = preview.headers || {};
  const previewText = preview.key_present
    ? `POST ${preview.url || ''}\nAuthorization: ${previewHeaders.Authorization || 'Bearer …'}\nContent-Type: application/json\n\n${JSON.stringify(preview.body || {}, null, 2)}`
    : `POST ${preview.url || ''}\n(no Authorization header — testing an empty key)\nContent-Type: application/json\n\n${JSON.stringify(preview.body || {}, null, 2)}`;
  box.innerHTML = `
    <div class="tester-result ${st.cls}">
      <div class="tester-result-head">
        <span class="http-badge ${st.cls}">${esc(st.label)}</span>
        <div class="tester-result-main">
          <strong>${esc(st.text)}</strong>
          <small>${esc(String(r.tested_at ? new Date(r.tested_at * 1000).toLocaleTimeString('en-GB', { hour: '2-digit', minute: '2-digit', second: '2-digit' }) : ''))} · ${esc(String(r.ms))} ms · response model ${esc(r.response_model || '—')}</small>
        </div>
        ${r.reply !== null && r.reply !== undefined ? `<button class="btn btn-ghost btn-sm" data-tester-copy="reply">${icon('copy', 12)} Copy reply</button>` : ''}
      </div>
      ${r.error ? `<div class="inline-error ${r.http_status ? '' : 'amber'}">${icon('warn', 15)}<span>${esc(r.error)}</span></div>` : ''}
      ${r.reply !== null && r.reply !== undefined ? `<div class="tester-reply"><span class="mono-label">Model reply</span><p>${esc(r.reply)}</p></div>` : ''}
    </div>
    <div class="tester-details">
      <div class="tester-detail-block">
        <div class="tester-detail-head"><span class="mono-label">Request preview (key masked)</span><button class="btn btn-ghost btn-sm" data-tester-toggle-preview>${showPreview ? 'Hide' : 'Show'}</button><button class="btn btn-ghost btn-sm" data-tester-copy="preview">${icon('copy', 12)} Copy</button></div>
        ${showPreview ? `<pre class="code-block" tabindex="0"><code>${esc(previewText)}</code></pre>` : ''}
      </div>
      <div class="tester-detail-block">
        <div class="tester-detail-head"><span class="mono-label">Raw response JSON</span><button class="btn btn-ghost btn-sm" data-tester-toggle-raw>${showRaw ? 'Hide' : 'Show'}</button><button class="btn btn-ghost btn-sm" data-tester-copy="raw">${icon('copy', 12)} Copy</button></div>
        ${showRaw ? `<pre class="code-block" tabindex="0"><code>${esc(rawText || '(empty response body)')}</code></pre>` : `<span class="mono-tag">${esc(String(rawText.length))} chars · click Show to inspect the exact body</span>`}
      </div>
    </div>`;
}

function renderHistory() {
  if (!root) return;
  const box = root.querySelector('#tester-history');
  const count = root.querySelector('#tester-history-count');
  if (!box) return;
  if (count) count.textContent = `${attempts.length} stored locally`;
  if (!attempts.length) {
    box.innerHTML = `<div class="inline-empty">Recent attempts appear here after you send a request.</div>`;
    return;
  }
  box.innerHTML = attempts.map((a, i) => {
    const st = statusInfo(a);
    const prompt = a.request_preview?.body?.messages?.[0]?.content || '';
    const keyMode = a.request_preview?.key_present ? 'key sent' : 'no key';
    return `<button type="button" class="attempt-row" data-attempt-index="${i}">
      <span class="http-badge ${st.cls}">${esc(st.label)}</span>
      <span class="attempt-main"><strong>${esc(prompt.slice(0, 72))}${prompt.length > 72 ? '…' : ''}</strong>
        <small>${esc(fmtDateTime(a.tested_at))} · ${esc(String(a.ms))} ms · ${esc(keyMode)} · ${esc(a.response_model || st.text)}</small></span>
      <span class="attempt-arrow">${icon('arrow', 13)}</span>
    </button>`;
  }).join('');
}

async function sendProbe() {
  if (sending) return;
  if (!root) return;
  const url = (root.querySelector('#tester-url')?.value || '').trim();
  const apiKey = root.querySelector('#tester-key')?.value || '';
  const model = (root.querySelector('#tester-model')?.value || 'crucible').trim() || 'crucible';
  const prompt = (root.querySelector('#tester-prompt')?.value || '').trim();
  const temperature = Number(root.querySelector('#tester-temp')?.value ?? 0.2);
  const maxTokens = Number(root.querySelector('#tester-max')?.value ?? 160);
  if (!url) { toast('Enter a loopback endpoint URL.', 'error', 'Endpoint URL missing'); return; }
  if (!prompt) { toast('Enter a prompt to send.', 'error', 'Prompt missing'); return; }
  urlValue = url; keyValue = apiKey; modelValue = model; promptValue = prompt;
  tempValue = temperature; maxTokensValue = maxTokens;
  sending = true; showRaw = false;
  renderResult();
  const btn = root.querySelector('#tester-send');
  if (btn) { btn.disabled = true; btn.innerHTML = spinner('Waiting for reply…'); }
  try {
    const data = await api('/api/serve/probe', {
      method: 'POST',
      body: { url, api_key: apiKey, model, prompt, temperature, max_tokens: maxTokens },
    });
    result = { ...data, prompt_preview: prompt };
    attempts = [{ ...result }, ...attempts].slice(0, 12);
    saveAttempts();
    const st = statusInfo(result);
    toast(`${st.label} · ${result.ms} ms${result.reply ? ' · reply received' : result.error ? ' · ' + result.error.slice(0, 80) : ''}`, result.ok ? 'success' : result.http_status ? 'error' : 'warn', 'Request finished');
  } catch (err) {
    result = {
      ok: false, http_status: null, ms: 0, reply: null, json: null, raw: '', error: err.message,
      response_model: null, tested_at: Date.now() / 1000,
      request_preview: { method: 'POST', url, headers: { 'Content-Type': 'application/json', Authorization: apiKey ? 'Bearer ••••' : '(none)' }, body: { model, messages: [{ role: 'user', content: prompt }], temperature, max_tokens: maxTokens }, key_present: !!apiKey },
    };
    toast(err.message, 'error', 'Request not sent');
  } finally {
    sending = false;
    if (root) {
      const b = root.querySelector('#tester-send');
      if (b) { b.disabled = false; b.innerHTML = `${icon('play', 14)} Send request`; }
      renderResult();
      renderHistory();
    }
  }
}

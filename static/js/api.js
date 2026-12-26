// API client + tiny wizard persistence layer.

export async function api(path, { method = 'GET', body, signal } = {}) {
  const opts = { method, headers: {}, signal };
  if (body !== undefined) {
    opts.headers['Content-Type'] = 'application/json';
    opts.body = JSON.stringify(body);
  }
  let res;
  try {
    res = await fetch(path, opts);
  } catch (e) {
    if (e.name === 'AbortError') throw e;
    throw new Error('Cannot reach the Crucible server. Is ./run.sh still running?');
  }
  const text = await res.text();
  let data = null;
  try { data = text ? JSON.parse(text) : null; } catch { data = null; }
  if (!res.ok) {
    const msg = data?.detail || data?.error?.message || data?.error || `Request failed (HTTP ${res.status})`;
    const err = new Error(typeof msg === 'string' ? msg : JSON.stringify(msg));
    err.status = res.status;
    throw err;
  }
  return data;
}

const WIZARD_KEY = 'crucible.wizard.v1';

const WIZARD_DEFAULTS = {
  model: null,
  datasetId: 'sample-hardware-shop',
  chatChecked: {},
  chatCheckedAt: null,
  evalChecked: {},
  evalCheckedAt: null,
  activeStep: 0,
  chatDraft: '',
  evalRunId: null,
};

let wizard = null;

function loadWizard() {
  try {
    const raw = JSON.parse(localStorage.getItem(WIZARD_KEY) || 'null');
    return { ...WIZARD_DEFAULTS, ...(raw && typeof raw === 'object' ? raw : {}) };
  } catch {
    return { ...WIZARD_DEFAULTS };
  }
}

export function getWizard() {
  if (!wizard) wizard = loadWizard();
  return wizard;
}

export function setWizard(patch) {
  wizard = { ...getWizard(), ...patch };
  try { localStorage.setItem(WIZARD_KEY, JSON.stringify(wizard)); } catch { /* storage full/blocked */ }
  return wizard;
}

// POST /api/chat and parse the SSE-ish stream. Returns when done.
export async function streamChat(body, { onToken, onDone, onError, signal } = {}) {
  let res;
  try {
    res = await fetch('/api/chat', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
      signal,
    });
  } catch (e) {
    if (e.name === 'AbortError') { onDone?.({ aborted: true }); return; }
    onError?.(new Error('Cannot reach the Crucible server.'));
    return;
  }
  if (!res.ok) {
    let msg = `Request failed (HTTP ${res.status})`;
    try { const j = await res.json(); msg = j.detail || j.error || msg; } catch { /* ignore */ }
    onError?.(new Error(msg));
    return;
  }
  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  let buf = '';
  let finished = false;
  try {
    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buf += decoder.decode(value, { stream: true });
      let idx;
      while ((idx = buf.indexOf('\n\n')) !== -1) {
        const chunk = buf.slice(0, idx);
        buf = buf.slice(idx + 2);
        const line = chunk.split('\n').find(l => l.startsWith('data: '));
        if (!line) continue;
        let ev;
        try { ev = JSON.parse(line.slice(6)); } catch { continue; }
        if (ev.event === 'token') onToken?.(ev.text || '');
        else if (ev.event === 'done') { finished = true; onDone?.(ev); }
        else if (ev.event === 'error') { finished = true; onError?.(new Error(ev.error || 'Generation failed')); }
      }
    }
    if (!finished) {
      if (signal?.aborted) onDone?.({ aborted: true });
      else onError?.(new Error('The model process ended unexpectedly.'));
    }
  } catch (e) {
    if (e.name === 'AbortError') onDone?.({ aborted: true });
    else onError?.(e);
  }
}

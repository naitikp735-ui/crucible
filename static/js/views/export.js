// Serve: local OpenAI-compatible API, multiple keys with prompts + daily limits, request logs,
// unanswered questions, fuse + bundle export, and API tester link.
import { api } from '../api.js';
import { icon, esc, toast, copyText, confirmDialog, spinner, fmtLoss, fmtInt, fmtBytes, fmtDateTime } from '../ui.js';

let root = null;
let ctx = null;
let stateRef = null;
let runId = '';
let runsSig = '';
let fuseSig = '';
let apiSig = '';
let keysSig = '';
let keysDirty = false;
let logsSig = '';
let sourceChoice = null;
let manualSource = false;
let snippetTab = 'curl';
let keyVisible = false;
let testResult = null;
let testLoading = false;
let prevFused = false;
let runsLoadedOnce = false;
let bundleInfo = null;
let bundleBusy = false;
let newKeyRaw = null; // {key, label} shown once after creation
let logs = { items: [], unanswered: [], loading: false, error: '', tab: 'logs', filterKey: '', fetchedAt: 0, loaded: false };
let lastLogsFetch = 0;

export function mount(el, context, params) {
  ctx = context; root = el; stateRef = null; runId = params?.runId || '';
  runsSig = ''; fuseSig = ''; apiSig = ''; keysSig = ''; keysDirty = false; logsSig = '';
  sourceChoice = null; manualSource = false; snippetTab = 'curl'; keyVisible = false;
  testResult = null; testLoading = false; prevFused = false; runsLoadedOnce = false;
  bundleInfo = null; bundleBusy = false; newKeyRaw = null;
  logs = { items: [], unanswered: [], loading: false, error: '', tab: 'logs', filterKey: '', fetchedAt: 0, loaded: false };
  lastLogsFetch = 0;

  root.innerHTML = `
    <div class="page-head">
      <div>
        <div class="eyebrow">Serve</div>
        <h2 class="page-title">Local API</h2>
        <p class="lede">Serve a base model, a LoRA adapter or a fused model on <code>127.0.0.1</code> with an OpenAI-compatible endpoint. Give each key its own system prompt and daily request limit, then read real request logs and the questions your model could not answer.</p>
      </div>
    </div>
    <div id="ex-gate"></div>
    <div class="stack" style="gap:16px">
      <section class="panel" aria-label="Local API server">
        <div class="panel-head"><span class="section-label">1 · API server</span><span class="mono-tag">OpenAI-compatible · Bearer key · localhost only</span></div>
        <div id="api-body" class="panel-body"></div>
      </section>

      <section class="panel" aria-label="API keys">
        <div class="panel-head"><div><span class="section-label">2 · API keys, prompts &amp; daily limits</span><div class="panel-sub">Keys are stored in this Mac's Crucible database. Limit 0 means unlimited.</div></div><span class="mono-tag" id="keys-count"></span></div>
        <div class="panel-body stack" id="keys-body"></div>
      </section>

      <section class="panel" aria-label="Request logs">
        <div class="panel-head"><div><span class="section-label">3 · Request logs &amp; unanswered questions</span><div class="panel-sub">Recorded by the local proxy from real API requests.</div></div><span class="mono-tag" id="logs-count"></span></div>
        <div class="panel-body stack" id="logs-body"></div>
      </section>

      <section class="panel" aria-label="Fuse adapter and bundle">
        <div class="panel-head"><span class="section-label">4 · Fuse adapter &amp; portable bundle</span><span class="mono-tag">mlx_lm fuse · zip with SHA-256 manifest</span></div>
        <div id="fuse-body" class="panel-body"></div>
      </section>
    </div>`;

  root.addEventListener('click', onClick);
  root.addEventListener('change', onChange);
  root.addEventListener('input', onInput);
  fetchLogs();
  return {
    update(s) {
      if (!root) return;
      stateRef = s;
      render(s);
      if (s.serve && !logs.loading && Date.now() - lastLogsFetch > 4500) fetchLogs();
    },
    destroy() { root = null; },
  };
}

function doneRuns(s) {
  return (s?.runs || []).filter(r => r.status === 'done');
}

function currentRun(s) {
  return doneRuns(s).find(r => r.id === runId) || null;
}

function ckptText(v) {
  return v === undefined || v === null || v === '' || String(v) === 'final' ? 'final' : `step ${v}`;
}

function ckptIsBest(run, v) {
  if (!run || run.best_step === undefined || run.best_step === null) return false;
  if (String(v) === String(run.best_step)) return true;
  return String(v) === 'final' && Number(run.best_step) === Number(run.iters);
}

function needsBestCkpt(run) {
  if (!run || run.verdict?.code !== 'overfitting') return false;
  if (run.best_step === undefined || run.best_step === null) return false;
  return !ckptIsBest(run, run.active_checkpoint ?? 'final');
}

function serveCkptText(s, serve) {
  if (!serve || !serve.ref) return '';
  const r = (s?.runs || []).find(x => x.id === serve.ref);
  if (!r) return '';
  if (serve.source_kind === 'run') return ckptText(r.active_checkpoint ?? 'final');
  if (serve.source_kind === 'fused') return r.fused_checkpoint != null ? ckptText(r.fused_checkpoint) : '';
  return '';
}

function render(s) {
  if (!root) return;
  const runs = doneRuns(s);
  const gate = root.querySelector('#ex-gate');
  if (!runs.length) {
    gate.innerHTML = `<div class="inline-note" style="margin-bottom:14px">${icon('info', 15)}<span>No finished training runs yet. You can still serve any downloaded base model below — fuse and bundle export unlock after a run finishes.</span> <a class="btn btn-ghost btn-sm" href="#/train">${icon('train', 13)} Open Train</a></div>`;
    runId = '';
    runsSig = ''; fuseSig = ''; apiSig = ''; runsLoadedOnce = false;
  } else {
    gate.innerHTML = '';
    const rsig = JSON.stringify(runs.map(r => [r.id, r.fused_path, r.model_slug, r.active_checkpoint, r.fused_stale]));
    const needsSelect = !runId || !runs.some(r => r.id === runId);
    if (rsig !== runsSig || needsSelect || !runsLoadedOnce) {
      if (needsSelect) runId = (runs.find(r => r.fused_path) || runs[0]).id;
      runsSig = rsig; runsLoadedOnce = true;
      fuseSig = ''; apiSig = ''; prevFused = false;
    }
    const run = currentRun(s);
    const isFused = !!run?.fused_path;
    if (isFused && !prevFused) {
      prevFused = true;
      if (!manualSource || sourceChoice === 'run') { sourceChoice = 'fused'; manualSource = false; apiSig = ''; }
    } else if (!isFused) {
      prevFused = false;
    }
  }
  renderApi(s);
  renderKeys(s);
  renderLogs();
  renderFuse(s);
}

// ---------- 1 · API server ----------

function sourceOptions(s, run) {
  const opts = [];
  const overfit = run?.verdict?.code === 'overfitting' ? 'Overfit' : '';
  if (run?.fused_path) {
    const fusedCk = run.fused_checkpoint;
    const fusedDesc = fusedCk !== undefined && fusedCk !== null
      ? `${runId} · adapter baked in · checkpoint ${ckptText(fusedCk)}${ckptIsBest(run, fusedCk) ? ' · best validation' : ''}`
      : `${runId} · adapter baked in · checkpoint not recorded (re-fuse to update)`;
    opts.push({ value: 'fused', kind: 'fused', ref: runId, title: 'Fused model', desc: fusedDesc, badge: 'Recommended', warn: overfit });
  }
  if (run) {
    const activeCk = run.active_checkpoint ?? 'final';
    opts.push({ value: 'run', kind: 'run', ref: runId, title: 'Base + adapter', desc: `${runId} · checkpoint ${ckptText(activeCk)}${ckptIsBest(run, activeCk) ? ' · best validation' : ''} · LoRA applied at load time`, warn: overfit });
  }
  const bases = (s.models || []).filter(m => m.downloaded && m.kind !== 'fused');
  bases.sort((a, b) => (b.slug === s.active_model ? 1 : 0) - (a.slug === s.active_model ? 1 : 0));
  for (const m of bases) {
    opts.push({ value: `base:${m.slug}`, kind: 'model', ref: m.slug, title: m.label, desc: m.slug === s.active_model ? 'active base model · no adapter' : 'base model only · no adapter' });
  }
  return opts;
}

function pickSource(opts) {
  if (sourceChoice && opts.some(o => o.value === sourceChoice)) return opts.find(o => o.value === sourceChoice);
  const first = opts[0];
  sourceChoice = first?.value || null;
  return first;
}

function snippets(serve) {
  const url = `${serve.url}/chat/completions`;
  const key = serve.api_key;
  const prompt = '2 inch PVC pipe ka price kya hai?';
  const curl = `curl -s ${url} \\
  -H "Authorization: Bearer ${key}" \\
  -H "Content-Type: application/json" \\
  -d '{"model":"crucible","messages":[{"role":"user","content":"${prompt}"}],"temperature":0.2,"max_tokens":120}'`;
  const js = `const res = await fetch("${url}", {
  method: "POST",
  headers: {
    "Authorization": "Bearer ${key}",
    "Content-Type": "application/json"
  },
  body: JSON.stringify({
    model: "crucible",
    messages: [{ role: "user", content: "${prompt}" }],
    temperature: 0.2,
    max_tokens: 120
  })
});
const data = await res.json();
console.log(data.choices[0].message.content);`;
  return { curl, js };
}

function testResultHtml() {
  if (testLoading || !testResult) return '';
  if (testResult.error) return `<div class="inline-error">${icon('warn', 14)}<span>${esc(testResult.error)}</span></div>`;
  return `<div class="test-reply">
    <div class="test-reply-head">${icon('check', 14)}<strong>Reply via local API</strong><span class="mono-tag">${esc(testResult.model || 'crucible')} · ${testResult.ms} ms</span></div>
    <p>${esc(testResult.reply)}</p>
  </div>`;
}

function refreshTestBox() {
  const el = root?.querySelector('#ex-test-result');
  if (el) el.innerHTML = testResultHtml();
  const btn = root?.querySelector('#ex-test');
  if (btn) { btn.disabled = testLoading; btn.innerHTML = testLoading ? spinner('Waiting for reply…') : `${icon('play', 13)} Send test request from this page`; }
}

function renderApi(s) {
  const body = root.querySelector('#api-body');
  if (!body) return;
  const run = currentRun(s);
  const serve = s.serve;
  const job = s.job;
  const serveJob = job && job.kind === 'serve' ? job : null;
  const serveStarting = serveJob && serveJob.status === 'running' && !serve;
  const serveFailed = serveJob && serveJob.status === 'failed';
  const anyBusy = job && job.status === 'running';
  const opts = sourceOptions(s, run);
  const chosen = pickSource(opts);

  const sig = JSON.stringify({
    serve: serve ? [serve.url, serve.api_key, serve.ref, serve.source_kind, serve.started_at, serve.api_key_id, serve.label] : null,
    servedRun: serve && serve.source_kind !== 'model' ? (() => { const r = (s.runs || []).find(x => x.id === serve.ref); return r ? [r.active_checkpoint ?? 'final', r.best_step ?? null, r.verdict?.code || '', r.fused_checkpoint ?? null] : null; })() : null,
    serveStarting: serveStarting ? [serveJob.status, serveJob.progress?.pct, serveJob.progress?.detail, (serveJob.log_tail || []).slice(-3)] : null,
    serveFailed: serveFailed ? [serveJob.error, serveJob.finished_at] : null,
    anyBusy: anyBusy ? [job.kind, job.ref, job.status] : null,
    chosen: chosen?.value, opts: opts.map(o => [o.value, o.desc, o.warn || '', o.badge || '']), runId, snippetTab, keyVisible, testLoading, testResult,
    runCk: run ? [run.active_checkpoint ?? 'final', run.best_step ?? null, run.verdict?.code || '', run.fused_checkpoint ?? null, !!run.fused_exists, !!run.fused_path, run.fused_stale, run.iters] : null,
  });
  if (sig === apiSig) return;
  apiSig = sig;

  if (serve) {
    const sn = snippets(serve);
    const active = snippetTab === 'curl' ? sn.curl : sn.js;
    const serveCk = serveCkptText(s, serve);
    const servedRun = serve.source_kind === 'model' ? null : (s.runs || []).find(x => x.id === serve.ref);
    let onlineWarn = '';
    if (servedRun && serve.source_kind === 'run' && needsBestCkpt(servedRun)) {
      onlineWarn = `<div class="notice notice-warn api-warn-row">${icon('warn', 15)}
        <span><strong>${esc(servedRun.id)}</strong> is serving its <strong>${esc(ckptText(servedRun.active_checkpoint ?? 'final'))}</strong> adapter, but its verdict is ${esc(servedRun.verdict?.label || 'overfitting')}. Stop the API server below, then click <strong>Use best checkpoint (step ${esc(servedRun.best_step)})</strong> to serve the better one.</span>
      </div>`;
    }
    body.innerHTML = `
      <div class="api-online">
        <div class="api-online-head">
          <div><span class="live-tag"><i></i>API online</span><h3>Local OpenAI-compatible endpoint</h3></div>
          <span class="tag tag-lime">${serve.source_kind === 'model' ? `Base model · ${esc(serve.label || serve.ref)}` : serve.source_kind === 'fused' ? `Fused ${esc(serve.ref)}${serveCk ? ` · checkpoint ${esc(serveCk)}` : ''}` : `${esc(serve.ref)} adapter${serveCk ? ` · checkpoint ${esc(serveCk)}` : ''}`}</span>
        </div>
        ${onlineWarn}
        <div class="api-info-grid">
          <div class="api-info"><span class="mono-label">Base URL</span><div class="copy-line"><code>${esc(serve.base_url)}</code><button class="icon-btn" data-ex-action="copy-url" aria-label="Copy base URL" title="Copy base URL">${icon('copy', 14)}</button></div></div>
          <div class="api-info"><span class="mono-label">Chat endpoint</span><div class="copy-line"><code>${esc(serve.url)}/chat/completions</code></div></div>
          <div class="api-info"><span class="mono-label">Model name</span><div class="copy-line"><code>crucible</code><span class="mono-tag">any model string is accepted</span></div></div>
          <div class="api-info"><span class="mono-label">Default key · Bearer</span>
            <div class="copy-line"><code id="ex-key">${keyVisible ? esc(serve.api_key) : esc(serve.api_key.slice(0, 10)) + '••••••••••••••••'}</code>
              <button class="icon-btn" data-ex-action="toggle-key" aria-label="${keyVisible ? 'Hide' : 'Reveal'} API key" title="${keyVisible ? 'Hide' : 'Reveal'} key">${icon(keyVisible ? 'x' : 'key', 14)}</button>
              <button class="icon-btn" data-ex-action="copy-key" aria-label="Copy API key" title="Copy API key">${icon('copy', 14)}</button>
            </div>
          </div>
        </div>
        <div class="api-security">${icon('key', 14)}<span>Every route except health is rejected with <code>401</code> without a valid <code>Authorization: Bearer &lt;key&gt;</code>. Any key in section 2 works here; add more keys below to give each client its own prompt and daily limit. Bind address: <code>127.0.0.1:${serve.public_port}</code>.</span></div>
        <div class="snippet-tabs" role="tablist" aria-label="Client snippets">
          <button role="tab" aria-selected="${snippetTab === 'curl'}" class="snippet-tab ${snippetTab === 'curl' ? 'active' : ''}" data-ex-snippet="curl">curl</button>
          <button role="tab" aria-selected="${snippetTab === 'js'}" class="snippet-tab ${snippetTab === 'js' ? 'active' : ''}" data-ex-snippet="js">JavaScript fetch</button>
          <span class="grow"></span>
          <button class="btn btn-ghost btn-sm" data-ex-action="copy-snippet">${icon('copy', 13)} Copy snippet</button>
        </div>
        <pre class="code-block" id="ex-snippet" tabindex="0" aria-label="${snippetTab === 'curl' ? 'curl' : 'JavaScript'} request snippet"><code>${esc(active)}</code></pre>
        <div class="api-test-row">
          <button class="btn btn-secondary btn-sm" id="ex-test" data-ex-action="test" ${testLoading ? 'disabled' : ''}>${testLoading ? spinner('Waiting for reply…') : `${icon('play', 13)} Send test request from this page`}</button>
          <span class="mono-tag">Sends “2 inch PVC pipe ka price kya hai?” through the key-protected endpoint.</span>
        </div>
        <div id="ex-test-result" class="test-result">${testResultHtml()}</div>
        <div class="api-stop-row">
          <button class="btn btn-danger" data-ex-action="stop-serve">${icon('stop', 13)} Stop API server</button>
          <a class="btn btn-secondary" href="#/tester">${icon('key', 13)} Open API tester</a>
          <span class="mono-tag">Running since ${new Date(serve.started_at * 1000).toLocaleTimeString('en-GB', { hour: '2-digit', minute: '2-digit', second: '2-digit' })}</span>
        </div>
      </div>`;
    return;
  }

  let statusHtml = '';
  if (serveStarting) {
    const p = serveJob.progress || {};
    statusHtml = `<div class="job-banner running compact">
      <div class="job-banner-top"><div class="job-banner-title">${spinner()}<strong>Starting API server…</strong></div><span class="tag tag-lime">Starting</span></div>
      <div class="progress"><span style="width:${Math.max(0, Math.min(100, Number(p.pct) || 12))}%"></span></div>
      <div class="job-banner-foot"><span>${esc(p.detail || 'loading model into MLX server…')}</span><button class="btn btn-ghost btn-sm" data-ex-action="stop-serve">${icon('stop', 12)} Cancel</button></div>
      ${(serveJob.log_tail || []).length ? `<div class="fuse-log">${(serveJob.log_tail || []).slice(-3).map(l => `<div>${esc(l)}</div>`).join('')}</div>` : ''}
    </div>`;
  } else if (serveFailed) {
    statusHtml = `<div class="inline-error">${icon('warn', 15)}<span>API server failed to start: ${esc(serveJob.error || 'unknown error')}</span></div>
      ${(serveJob.log_tail || []).length ? `<div class="fuse-log">${serveJob.log_tail.slice(-4).map(l => `<div>${esc(l)}</div>`).join('')}</div>` : ''}`;
  }

  const startDisabled = serveStarting || anyBusy || !chosen;
  let why = '';
  if (serveStarting) why = 'Server is starting…';
  else if (anyBusy) why = `${job.label || job.kind} is running. Only one managed job at a time.`;
  let warnHtml = '';
  if (run && needsBestCkpt(run)) {
    const best = run.best_step;
    const servingThis = s.serve && s.serve.source_kind === 'run' && s.serve.ref === runId;
    warnHtml = `<div class="notice notice-warn api-warn-row">${icon('warn', 15)}
      <span><strong>${esc(runId)}</strong> verdict: ${esc(run.verdict?.label || 'overfitting')}. Active adapter is <strong>${esc(ckptText(run.active_checkpoint ?? 'final'))}</strong>; best validation checkpoint is <strong>step ${esc(best)}</strong>.${run.fused_exists ? ' A fused model keeps its baked checkpoint until you re-fuse.' : ''}</span>
      <button class="btn btn-secondary btn-sm" type="button" data-ex-action="use-best-ckpt" ${servingThis ? 'disabled' : ''} title="${servingThis ? 'Stop the API server first' : `Switch the active adapter to step ${esc(best)}`}">Use best checkpoint (step ${esc(best)})</button>
    </div>`;
  }
  body.innerHTML = `
    <div class="api-intro">
      <p>The API server loads one model once, then answers <code>/v1/chat/completions</code>, <code>/v1/completions</code> and <code>/v1/models</code>. Crucible puts a bearer-auth proxy in front of MLX's server and binds it to localhost only.</p>
    </div>
    <fieldset class="source-set" ${serveStarting || anyBusy ? 'disabled' : ''}>
      <legend class="mono-label">What should the API serve?</legend>
      ${opts.length ? opts.map(o => `
        <label class="source-opt ${chosen?.value === o.value ? 'selected' : ''}">
          <input type="radio" name="ex-source" value="${esc(o.value)}" ${chosen?.value === o.value ? 'checked' : ''}>
          <span class="choice-radio"><i></i></span>
          <span class="source-main"><strong>${esc(o.title)}</strong><small>${esc(o.desc)}</small></span>
          <span class="source-tags">${o.warn ? `<span class="tag tag-amber">${esc(o.warn)}</span>` : ''}${o.badge ? `<span class="tag tag-lime">${esc(o.badge)}</span>` : `<span class="tag">${o.kind === 'run' ? 'Adapter' : o.kind === 'model' ? 'Base' : 'Fused'}</span>`}</span>
        </label>`).join('') : `<div class="inline-empty">No downloaded models yet. <a href="#/models">Download a model</a> first.</div>`}
    </fieldset>
    ${warnHtml}
    ${statusHtml}
    <div class="api-start-row">
      <div class="api-start-buttons">
        <button class="btn btn-primary btn-lg" data-ex-action="start-serve" ${startDisabled ? 'disabled' : ''}>${serveStarting ? spinner('Starting…') : `${icon('play', 14)} Start local API`}</button>
        <a class="btn btn-secondary btn-lg" href="#/tester">${icon('key', 14)} Open API tester</a>
      </div>
      <span class="plan-block-note">${esc(why || 'Binds 127.0.0.1:8080 (or next free port). Uses the default key from section 2.')}</span>
    </div>
    <div class="api-preview">
      <div class="api-preview-head"><span class="mono-label">Once running you get</span><span class="mono-tag">cURL + JS snippets</span></div>
      <ul>
        <li><code>POST /v1/chat/completions</code> — OpenAI chat format, streaming or JSON</li>
        <li><code>GET /v1/models</code> — requires a bearer key</li>
        <li>Multiple API keys, each with an optional system prompt and daily request limit</li>
      </ul>
      <pre class="code-block muted-code" aria-hidden="true"><code>curl -s http://127.0.0.1:8080/v1/chat/completions \\
  -H "Authorization: Bearer crk_…" \\
  -H "Content-Type: application/json" \\
  -d '{"model":"crucible","messages":[{"role":"user","content":"…"}]}'</code></pre>
    </div>`;
}

// ---------- 2 · API keys ----------

function renderKeys(s) {
  const body = root?.querySelector('#keys-body');
  if (!body) return;
  const keys = s.api_keys || [];
  const serveKeyId = s.serve?.api_key_id;
  const sig = JSON.stringify([keys.map(k => [k.id, k.key_masked, k.label, k.system_prompt, k.daily_limit, k.usage_today]), serveKeyId, newKeyRaw?.key]);
  if (!keysDirty && sig === keysSig) return;
  keysSig = sig;
  keysDirty = false;
  const countEl = root.querySelector('#keys-count');
  if (countEl) countEl.textContent = `${keys.length} key${keys.length === 1 ? '' : 's'}`;

  const rawBox = newKeyRaw ? `<div class="key-raw">
    <span class="mono-label">New key · copy it now</span>
    <code>${esc(newKeyRaw.key)}</code>
    <button class="btn btn-secondary btn-sm" type="button" data-key-copy-raw>${icon('copy', 13)} Copy</button>
    <button class="icon-btn" type="button" data-key-dismiss-raw aria-label="Dismiss new key" title="Dismiss">${icon('x', 14)}</button>
  </div>` : '';

  body.innerHTML = `
    <form id="key-create-form" class="stack-sm" autocomplete="off">
      <span class="mono-label">Create a key</span>
      <div class="key-create">
        <div class="field"><label for="nk-label">Label</label><input class="input" id="nk-label" maxlength="80" placeholder="e.g. Shop website"></div>
        <div class="field"><label for="nk-prompt">System prompt <span class="label-hint">optional</span></label><input class="input" id="nk-prompt" placeholder="Added to every chat request from this key"></div>
        <div class="field"><label for="nk-limit">Daily limit</label><input class="input" id="nk-limit" type="number" min="0" step="1" value="0" title="0 = unlimited"></div>
        <button class="btn btn-secondary" id="nk-create" type="submit">${icon('plus', 14)} Create key</button>
      </div>
      <p class="help">Daily limit counts chat/completion requests per key per day (0 = unlimited). The key is shown once after creation; only its masked form is kept in the list.</p>
    </form>
    ${rawBox}
    <div id="keys-list" class="stack-sm"></div>`;

  const list = body.querySelector('#keys-list');
  if (!keys.length) {
    list.innerHTML = '<div class="inline-empty">No API keys yet. Create one above, or start the API server to create the default key.</div>';
    return;
  }
  list.innerHTML = keys.map(k => {
    const limit = Number(k.daily_limit) || 0;
    const used = Number(k.usage_today) || 0;
    const usageText = limit > 0 ? `${fmtInt(used)} / ${fmtInt(limit)} today${used >= limit ? ' · limit reached' : ''}` : `${fmtInt(used)} today · unlimited`;
    return `<div class="key-row-form" data-key-row="${k.id}">
      <div class="field"><label class="mono-label" for="k-label-${k.id}">Label</label><input class="input" id="k-label-${k.id}" data-key-field="label" maxlength="80" value="${esc(k.label || '')}" placeholder="unnamed"></div>
      <div class="field"><label class="mono-label" for="k-prompt-${k.id}">System prompt for this key</label><input class="input" id="k-prompt-${k.id}" data-key-field="system_prompt" value="${esc(k.system_prompt || '')}" placeholder="Optional — merged with any client system message"></div>
      <div class="field"><label class="mono-label" for="k-limit-${k.id}">Daily limit</label><input class="input" id="k-limit-${k.id}" data-key-field="daily_limit" type="number" min="0" step="1" value="${limit}"></div>
      <div class="row" style="align-self:end;padding-bottom:3px">
        <button class="btn btn-secondary btn-sm" type="button" data-key-save="${k.id}">${icon('check', 13)} Save</button>
        <button class="icon-btn" type="button" data-key-delete="${k.id}" aria-label="Delete key ${esc(k.label || k.key_masked)}" title="Delete key">${icon('trash', 14)}</button>
      </div>
      <div class="row-between" style="grid-column:1/-1">
        <span class="mono-tag">${esc(k.key_masked)} · ${esc(usageText)}${k.created_at ? ` · created ${esc(fmtDateTime(k.created_at))}` : ''}</span>
        <span class="row">${serveKeyId === k.id ? '<span class="tag tag-lime">In use by API server</span>' : ''}${k.id === keys[0]?.id ? '<span class="tag">Default for start</span>' : ''}</span>
      </div>
    </div>`;
  }).join('');
}

// ---------- 3 · logs & unanswered ----------

function setLogsCount() {
  const el = root?.querySelector('#logs-count');
  if (!el) return;
  const u = logs.items.filter(x => x.unanswered).length;
  el.textContent = `${logs.items.length} logged · ${u} unanswered`;
}

async function fetchLogs(silent = false) {
  if (logs.loading || !root) return;
  logs.loading = true; logs.error = '';
  lastLogsFetch = Date.now();
  if (!silent) renderLogs();
  try {
    const [resLogs, resUn] = await Promise.all([
      api(`/api/serve/logs?limit=100${logs.filterKey ? `&key_id=${encodeURIComponent(logs.filterKey)}` : ''}`),
      api('/api/serve/unanswered?limit=100'),
    ]);
    logs.items = resLogs.logs || [];
    logs.unanswered = resUn.items || [];
    logs.loaded = true;
  } catch (err) {
    logs.error = err.message || 'Could not load request logs';
  }
  logs.loading = false;
  logs.fetchedAt = Date.now();
  if (root) renderLogs();
}

function renderLogs() {
  const body = root?.querySelector('#logs-body');
  if (!body) return;
  const sig = JSON.stringify([logs.loading, logs.error, logs.tab, logs.filterKey, logs.items.map(x => [x.id, x.unanswered, x.status]), logs.unanswered.map(x => x.id)]);
  if (sig === logsSig) { setLogsCount(); return; }
  logsSig = sig;
  setLogsCount();
  const keys = stateRef?.api_keys || [];
  const keyOpts = keys.map(k => `<option value="${k.id}" ${String(logs.filterKey) === String(k.id) ? 'selected' : ''}>${esc(k.label || k.key_masked)}</option>`).join('');
  const shown = logs.tab === 'logs' ? logs.items : logs.unanswered;

  let content = '';
  if (logs.loading && !logs.loaded) {
    content = `<div class="page-loading"><span class="spinner"></span><span>Loading request logs…</span></div>`;
  } else if (logs.error) {
    content = `<div class="inline-error">${icon('warn', 14)}<span>${esc(logs.error)}</span></div>`;
  } else if (!shown.length) {
    content = logs.tab === 'logs'
      ? `<div class="inline-empty">No API requests logged yet. Start the API server, send a request, then refresh.</div>`
      : `<div class="inline-empty">No unanswered questions detected. Crucible flags replies that say it does not know or cannot find the answer; you can also mark any request above.</div>`;
  } else if (logs.tab === 'logs') {
    content = shown.map(l => {
      const ok = l.status >= 200 && l.status < 300;
      return `<div class="log-row" data-log-id="${l.id}">
        <div class="log-row-head">
          <span class="http-badge ${ok ? 'ok' : 'err'}">${esc(String(l.status || '—'))}</span>
          <span class="mono-tag">${esc(fmtDateTime(l.ts))}</span>
          <span class="tag">${esc(l.key_label || 'key')}</span>
          <span class="mono-tag">${esc(l.method || 'POST')} ${esc(l.path || '')} · ${fmtInt(l.latency_ms || 0)} ms</span>
          ${l.unanswered ? '<span class="tag tag-amber">Unanswered</span>' : ''}
          <span class="grow"></span>
          <button class="btn btn-ghost btn-sm" type="button" data-mark-unanswered="${l.id}" data-unanswered="${l.unanswered ? '0' : '1'}">${l.unanswered ? 'Mark answered' : 'Mark unanswered'}</button>
        </div>
        <div class="log-prompt">${esc(l.prompt || '(no prompt captured)')}</div>
        <div class="log-response">${esc(l.response || '(no response captured)')}</div>
      </div>`;
    }).join('');
  } else {
    content = shown.map(l => `<div class="unanswered-item" data-log-id="${l.id}">
      <div class="grow">
        <p>${esc(l.prompt || '(no prompt captured)')}</p>
        <div class="mono-tag" style="margin-top:4px">${esc(l.key_label || 'key')} · ${esc(fmtDateTime(l.ts))} · ${esc(String(l.status || ''))}${l.manual ? ' · marked by you' : ' · detected from reply'}</div>
        ${l.response ? `<div class="log-response" style="margin-top:4px">${esc(l.response)}</div>` : ''}
      </div>
      <button class="btn btn-secondary btn-sm" type="button" data-mark-unanswered="${l.id}" data-unanswered="0">${icon('check', 13)} Mark answered</button>
    </div>`).join('');
  }

  body.innerHTML = `
    <div class="row-between">
      <div class="tabs" role="tablist" aria-label="Log views">
        <button class="tab ${logs.tab === 'logs' ? 'active' : ''}" role="tab" aria-selected="${logs.tab === 'logs'}" data-logs-tab="logs">Request logs <span class="count">${logs.items.length}</span></button>
        <button class="tab ${logs.tab === 'unanswered' ? 'active' : ''}" role="tab" aria-selected="${logs.tab === 'unanswered'}" data-logs-tab="unanswered">Unanswered <span class="count">${logs.unanswered.length}</span></button>
      </div>
      <div class="row">
        <select class="select" id="logs-key-filter" aria-label="Filter logs by API key" style="width:auto;min-height:32px;padding:4px 8px;font-size:12.5px">
          <option value="">All keys</option>${keyOpts}
        </select>
        <button class="btn btn-ghost btn-sm" type="button" id="logs-refresh" ${logs.loading ? 'disabled' : ''}>${logs.loading ? spinner('Loading…') : `${icon('refresh', 13)} Refresh`}</button>
        <button class="btn btn-ghost btn-sm" type="button" id="logs-clear" ${logs.items.length ? '' : 'disabled'}>${icon('trash', 13)} Clear logs</button>
      </div>
    </div>
    <div class="stack-sm" id="logs-content">${content}</div>`;
}

// ---------- 4 · fuse & bundle ----------

function runOptionsHtml(runs, selected) {
  return runs.map(r => `<option value="${esc(r.id)}" ${r.id === selected ? 'selected' : ''}>${esc(r.id)} · ${esc(r.model_slug)} · ${r.iters} iters${r.fused_path ? ' · fused' : ''}</option>`).join('');
}

function renderFuse(s) {
  const body = root?.querySelector('#fuse-body');
  if (!body) return;
  const runs = doneRuns(s);
  const run = currentRun(s);
  if (!run) {
    const sig = `empty|${(s.models || []).filter(m => m.downloaded).map(m => m.slug).join(',')}`;
    if (sig === fuseSig) return;
    fuseSig = sig;
    body.innerHTML = `<div class="fuse-explain">
      <p>No completed run yet. Train an adapter first to fuse it into its base weights. Meanwhile, section 1 can serve a base model on its own.</p>
      <div class="fuse-actions"><a class="btn btn-secondary btn-block" href="#/train">${icon('train', 14)} Open Train</a></div>
    </div>`;
    return;
  }
  const job = s.job;
  const fuseJob = job && job.kind === 'fuse' && job.ref === runId ? job : null;
  const anyBusy = job && job.status === 'running';
  const sig = JSON.stringify({
    runId, fused: run?.fused_path || null, runs: runs.map(r => [r.id, r.fused_path, r.iters, r.active_checkpoint, r.fused_stale]),
    fuseJob: fuseJob ? [fuseJob.status, fuseJob.progress?.pct, fuseJob.progress?.detail, fuseJob.error, (fuseJob.log_tail || []).slice(-3)] : null,
    anyBusy, serve: !!s.serve, bundle: bundleInfo?.sha256 || null, bundleBusy, active: run.active_checkpoint,
  });
  if (sig === fuseSig) return;
  fuseSig = sig;

  let statusHtml = '';
  if (fuseJob && fuseJob.status === 'running') {
    const p = fuseJob.progress || {};
    statusHtml = `<div class="fuse-progress">
      <div class="job-banner-title">${spinner()}<strong>Fusing weights…</strong></div>
      <div class="progress"><span style="width:${Math.max(0, Math.min(100, Number(p.pct) || 0))}%"></span></div>
      <div class="job-banner-foot"><span>${esc(p.detail || 'working…')}</span><button class="btn btn-ghost btn-sm" data-ex-action="stop-fuse">${icon('stop', 12)} Stop</button></div>
      ${(fuseJob.log_tail || []).length ? `<div class="fuse-log">${(fuseJob.log_tail || []).slice(-3).map(l => `<div>${esc(l)}</div>`).join('')}</div>` : ''}
    </div>`;
  } else if (fuseJob && fuseJob.status === 'failed') {
    statusHtml = `<div class="inline-error">${icon('warn', 15)}<span>${esc(fuseJob.error || 'Fuse failed')}</span></div>
      <div class="fuse-log">${(fuseJob.log_tail || []).slice(-4).map(l => `<div>${esc(l)}</div>`).join('')}</div>`;
  }
  if (fuseJob && fuseJob.status === 'stopped') {
    statusHtml += `<div class="inline-error amber">${icon('info', 15)}<span>Fuse was stopped. Partial fused files were discarded on the next run.</span></div>`;
  }

  let fuseState;
  if (run.fused_exists) {
    fuseState = `<div class="fused-ok">
      <div class="fused-ok-head">${icon('check', 16)}<strong>Fused model on disk</strong><span class="tag tag-lime">Ready</span></div>
      <code>${esc(run.fused_path)}</code>
      <p>Adapter weights are baked into the base model. It loads without the adapter folder and is ready for the API server.</p>
      ${run.fused_stale ? `<div class="inline-error amber">${icon('info', 15)}<span>Fused from checkpoint <b>${esc(String(run.config?.fused_checkpoint))}</b>, but the active checkpoint is now <b>${esc(String(run.active_checkpoint))}</b>. Re-fuse to match.</span></div>` : ''}
    </div>`;
  } else {
    fuseState = `<div class="fuse-explain">
      <div class="fuse-diagram" aria-hidden="true">
        <span class="fd-box">Base<br><i>4-bit MLX</i></span><span class="fd-op">+</span>
        <span class="fd-box lime">LoRA ΔW<br><i>${esc(runId)}</i></span><span class="fd-op">→</span>
        <span class="fd-box amber">Fused<br><i>standalone</i></span>
      </div>
      <p>Fusing runs <code>mlx_lm fuse</code> once and writes a standalone model to <code>~/.crucible/fused/${esc(runId)}/</code>. It usually takes a few seconds and roughly doubles disk use for this run.</p>
    </div>`;
  }

  const canFuse = !anyBusy && !s.serve;
  const btnLabel = run.fused_exists ? 'Re-fuse adapter' : 'Fuse adapter into base model';
  const disabledReason = anyBusy ? 'Another job is running. Stop it first.' : s.serve ? 'Stop the API server before fusing.' : '';
  body.innerHTML = `
    <div class="field">
      <label for="ex-run">Completed run</label>
      <select class="select" id="ex-run" ${s.serve || (job && job.status === 'running' && job.kind === 'fuse') ? 'disabled' : ''}>${runOptionsHtml(runs, runId)}</select>
    </div>
    <div class="fuse-run-facts">
      <div><span class="mono-label">Model</span><b>${esc(run.model_slug)}</b></div>
      <div><span class="mono-label">Dataset</span><b>${esc(run.dataset_name || run.dataset_id)}</b></div>
      <div><span class="mono-label">Final loss</span><b>${fmtLoss(run.final_train_loss)} <small>from ${fmtLoss(run.initial_train_loss)}</small></b></div>
      <div><span class="mono-label">Verdict</span><b>${esc(run.verdict?.label || '—')}</b></div>
    </div>
    ${fuseState}
    ${statusHtml}
    <div class="fuse-actions">
      <button class="btn btn-secondary btn-block" data-ex-action="fuse" ${canFuse ? '' : 'disabled'} title="${esc(disabledReason)}">
        ${icon('spark', 14)} ${esc(btnLabel)}
      </button>
      ${disabledReason ? `<p class="help">${esc(disabledReason)}</p>` : `<p class="help">Uses <code>mlx_lm fuse --model … --adapter-path … --save-path …</code></p>`}
    </div>
    <div class="ex-bundle-block">
      <div class="section-bar"><span class="mono-label">Portable bundle</span><span class="mono-tag">Zip · manifest + SHA-256</span></div>
      <p class="help">Download a portable zip with the fused MLX model (if built), active adapter, data, logs, proof, a PEFT-converted GPU adapter with scripts, and Mac serve scripts.</p>
      <div class="fuse-actions">
        <button class="btn btn-secondary btn-block" data-ex-action="export" ${anyBusy || bundleBusy ? 'disabled' : ''}>${bundleBusy ? spinner('Packaging bundle…') : `${icon('download', 14)} Download portable bundle (.zip)`}</button>
        ${run.fused_exists ? `<button class="btn btn-ghost btn-block" data-ex-action="remove-fused" ${anyBusy ? 'disabled' : ''}>${icon('trash', 13)} Remove fused copy (keeps adapter + bundle)</button>` : ''}
      </div>
      ${bundleInfo ? `<div class="bundle-result"><div class="bundle-result-head">${icon('check', 15)}<strong>${esc(bundleInfo.filename)}</strong><span class="tag tag-lime">${fmtBytes(bundleInfo.size_bytes)}</span></div><div class="bundle-meta">${bundleInfo.file_count} files · SHA-256 <code title="${esc(bundleInfo.sha256)}">${esc(bundleInfo.sha256_short)}…</code> · ${bundleInfo.includes_fused_model ? 'fused model included' : 'no fused model'} · ${bundleInfo.includes_peft_adapter ? 'PEFT adapter included' : 'no PEFT adapter'} · <a href="${esc(bundleInfo.download_url)}" download="${esc(bundleInfo.filename)}">download again</a></div>${(bundleInfo.warnings || []).length ? `<div class="bundle-warn">${bundleInfo.warnings.map(w => esc(w)).join(' · ')}</div>` : ''}</div>` : ''}
    </div>`;
}

// ---------- events ----------

function onInput(e) {
  if (e.target.closest('[data-key-row]')) keysDirty = true;
}

async function onChange(e) {
  if (e.target.id === 'ex-run') {
    if (stateRef?.serve) return;
    runId = e.target.value;
    sourceChoice = null; manualSource = false; testResult = null; prevFused = false; bundleInfo = null;
    fuseSig = ''; apiSig = '';
    render(stateRef);
    return;
  }
  if (e.target.name === 'ex-source') {
    sourceChoice = e.target.value;
    manualSource = true;
    apiSig = '';
    renderApi(stateRef);
    return;
  }
  if (e.target.id === 'logs-key-filter') {
    logs.filterKey = e.target.value;
    logs.loaded = false;
    fetchLogs();
    return;
  }
}

async function onClick(e) {
  const snippetTabBtn = e.target.closest('[data-ex-snippet]');
  if (snippetTabBtn) { snippetTab = snippetTabBtn.dataset.exSnippet; apiSig = ''; renderApi(stateRef); return; }

  const logsTab = e.target.closest('[data-logs-tab]');
  if (logsTab) { logs.tab = logsTab.dataset.logsTab; renderLogs(); return; }
  if (e.target.closest('#logs-refresh')) { fetchLogs(); return; }
  if (e.target.closest('#logs-clear')) {
    if (!logs.items.length) return;
    const ok = await confirmDialog({ title: 'Clear request logs?', body: 'Removes all recorded API requests, including the unanswered list. API keys and their limits stay. This cannot be undone.', confirmLabel: 'Clear logs', danger: true });
    if (!ok) return;
    try {
      const res = await api('/api/serve/logs/clear', { method: 'POST' });
      toast(`Cleared ${fmtInt(res.cleared || 0)} log row(s).`, 'success');
      logs.loaded = false;
      await fetchLogs();
    } catch (err) { toast(err.message, 'error', 'Could not clear logs'); }
    return;
  }
  const markBtn = e.target.closest('[data-mark-unanswered]');
  if (markBtn) {
    const id = markBtn.dataset.markUnanswered;
    const unanswered = markBtn.dataset.unanswered === '1';
    markBtn.disabled = true;
    try {
      await api(`/api/serve/logs/${encodeURIComponent(id)}`, { method: 'POST', body: { unanswered } });
      toast(unanswered ? 'Marked as unanswered.' : 'Marked as answered.', 'success');
      logs.loaded = false;
      await fetchLogs(true);
    } catch (err) { markBtn.disabled = false; toast(err.message, 'error'); }
    return;
  }

  // API keys
  if (e.target.closest('#nk-create') || e.target.closest('#key-create-form')) {
    // handled by form submit below; stop double-handling
  }
  const saveKeyBtn = e.target.closest('[data-key-save]');
  if (saveKeyBtn) {
    const row = saveKeyBtn.closest('[data-key-row]');
    const id = saveKeyBtn.dataset.keySave;
    const val = f => row.querySelector(`[data-key-field="${f}"]`)?.value ?? '';
    saveKeyBtn.disabled = true;
    try {
      const updated = await api(`/api/keys/${encodeURIComponent(id)}`, { method: 'PATCH', body: {
        label: val('label').trim(),
        system_prompt: val('system_prompt'),
        daily_limit: Number(val('daily_limit')) || 0,
      }});
      keysDirty = false; keysSig = '';
      toast(`Saved key “${updated.label || updated.key_masked}”.`, 'success');
      if (ctx) await ctx.refresh(true);
      renderKeys(stateRef || {});
    } catch (err) {
      toast(err.message, 'error', 'Key not saved');
      if (saveKeyBtn) saveKeyBtn.disabled = false;
    }
    return;
  }
  const delKeyBtn = e.target.closest('[data-key-delete]');
  if (delKeyBtn) {
    const id = delKeyBtn.dataset.keyDelete;
    const key = (stateRef?.api_keys || []).find(k => String(k.id) === String(id));
    const ok = await confirmDialog({
      title: `Delete key “${key?.label || key?.key_masked || id}”?`,
      body: 'Requests using this key will be rejected with 401. Its past request logs stay. This cannot be undone.',
      confirmLabel: 'Delete key', danger: true,
    });
    if (!ok) return;
    try {
      await api(`/api/keys/${encodeURIComponent(id)}`, { method: 'DELETE' });
      keysDirty = false; keysSig = '';
      toast('API key deleted.', 'info');
      if (ctx) await ctx.refresh(true);
      renderKeys(stateRef || {});
    } catch (err) { toast(err.message, 'error', 'Could not delete key'); }
    return;
  }
  if (e.target.closest('[data-key-copy-raw]')) {
    if (newKeyRaw?.key) copyText(newKeyRaw.key, 'New API key copied');
    return;
  }
  if (e.target.closest('[data-key-dismiss-raw]')) {
    newKeyRaw = null; keysSig = ''; renderKeys(stateRef || {});
    return;
  }

  const btn = e.target.closest('[data-ex-action]');
  if (!btn) return;
  const action = btn.dataset.exAction;
  const s = stateRef || {};
  const run = currentRun(s);

  if (action === 'use-best-ckpt') {
    const step = run?.best_step;
    if (!run || step === undefined || step === null) return;
    btn.disabled = true; btn.innerHTML = spinner('Switching…');
    try {
      await api(`/api/runs/${encodeURIComponent(runId)}/checkpoint`, { method: 'POST', body: { step: Number(step) } });
      toast(`Active adapter switched to step ${step} (best validation).`, 'success', 'Checkpoint switched');
      runsSig = ''; apiSig = ''; fuseSig = '';
      await ctx.refresh(true);
      render(stateRef || {});
    } catch (err) {
      toast(err.message, 'error', 'Checkpoint not switched');
      apiSig = ''; renderApi(stateRef || {});
    }
    return;
  }
  if (action === 'fuse') {
    if (!run) return;
    if (run.fused_path) {
      const ok = await confirmDialog({ title: `Re-fuse ${runId}?`, body: 'The existing fused model folder for this run is replaced by a fresh fuse from the current adapter.', confirmLabel: 'Re-fuse model' });
      if (!ok) return;
    }
    btn.disabled = true; btn.innerHTML = spinner('Starting fuse…');
    try {
      await api(`/api/runs/${encodeURIComponent(runId)}/fuse`, { method: 'POST' });
      toast('Fusing adapter into base weights…', 'info', 'Fuse started');
      await ctx.refresh(true);
    } catch (err) { toast(err.message, 'error', 'Fuse not started'); fuseSig = ''; render(stateRef); }
    return;
  }
  if (action === 'export') {
    if (!run || bundleBusy) return;
    bundleBusy = true; fuseSig = ''; renderFuse(stateRef);
    try {
      bundleInfo = await api(`/api/runs/${encodeURIComponent(runId)}/export`, { method: 'POST' });
      toast(`Bundle built: ${bundleInfo.filename} (${fmtBytes(bundleInfo.size_bytes)}).`, 'success', 'Portable bundle ready');
      const a = document.createElement('a');
      a.href = `${bundleInfo.download_url}?t=${Date.now()}`; a.download = bundleInfo.filename;
      document.body.appendChild(a); a.click(); a.remove();
    } catch (err) { toast(err.message, 'error', 'Bundle not built'); }
    finally { bundleBusy = false; fuseSig = ''; renderFuse(stateRef || {}); }
    return;
  }
  if (action === 'remove-fused') {
    if (!run) return;
    const ok = await confirmDialog({
      title: 'Remove fused copy?',
      body: 'This frees the standalone fused model folder but keeps the run, adapter, checkpoints, proof and any exported bundle. You can fuse again later.',
      confirmLabel: 'Remove fused copy', danger: true,
    });
    if (!ok) return;
    try {
      const res = await api(`/api/runs/${encodeURIComponent(runId)}/fused`, { method: 'DELETE' });
      toast(`Fused copy removed · ${fmtBytes(res.freed_bytes || 0)} freed.`, 'success', 'Disk space freed');
      if (sourceChoice === 'fused') sourceChoice = null;
      runsSig = ''; fuseSig = ''; apiSig = '';
      await ctx.refresh(true); render(stateRef || {});
    } catch (err) { toast(err.message, 'error', 'Could not remove fused copy'); }
    return;
  }
  if (action === 'stop-fuse' || action === 'stop-serve') {
    btn.disabled = true;
    try {
      await api('/api/job/stop', { method: 'POST' });
      if (action === 'stop-serve' && s.serve) await api('/api/serve/stop', { method: 'POST' });
      toast(action === 'stop-serve' ? 'Stopping API server…' : 'Stopping fuse…', 'info');
      if (action === 'stop-serve') { testResult = null; }
      await ctx.refresh(true);
    } catch (err) { toast(err.message, 'error'); btn.disabled = false; }
    return;
  }
  if (action === 'start-serve') {
    const opts = sourceOptions(s, run);
    const chosen = pickSource(opts);
    if (!chosen) { toast('Nothing to serve. Pick a model or run.', 'error'); return; }
    btn.disabled = true; btn.innerHTML = spinner('Starting…');
    testResult = null;
    try {
      await api('/api/serve/start', { method: 'POST', body: { source_kind: chosen.kind, ref: chosen.ref } });
      toast('Loading model into the local API server…', 'info', 'API starting');
      apiSig = '';
      await ctx.refresh(true);
    } catch (err) { toast(err.message, 'error', 'API not started'); apiSig = ''; renderApi(stateRef); }
    return;
  }
  if (action === 'copy-url') { if (s.serve) copyText(s.serve.base_url, 'Base URL copied'); return; }
  if (action === 'copy-key') { if (s.serve) copyText(s.serve.api_key, 'API key copied'); return; }
  if (action === 'copy-snippet') {
    if (!s.serve) return;
    const sn = snippets(s.serve);
    copyText(snippetTab === 'curl' ? sn.curl : sn.js, `${snippetTab === 'curl' ? 'curl' : 'JavaScript'} snippet copied`);
    return;
  }
  if (action === 'toggle-key') {
    keyVisible = !keyVisible;
    apiSig = '';
    renderApi(stateRef || {});
    return;
  }
  if (action === 'test') {
    if (testLoading) return;
    testLoading = true; testResult = null; apiSig = ''; refreshTestBox();
    try {
      const data = await api('/api/serve/test', { method: 'POST' });
      testResult = { reply: data.reply, model: data.model, ms: data.ms };
    } catch (err) {
      testResult = { error: err.message };
    } finally {
      testLoading = false;
      if (root) { apiSig = ''; renderApi(stateRef || {}); fetchLogs(true); }
    }
  }
}

// Create-key form uses submit so Enter works.
document.addEventListener('submit', async e => {
  if (!root || e.target.id !== 'key-create-form') return;
  e.preventDefault();
  const labelEl = root.querySelector('#nk-label');
  const promptEl = root.querySelector('#nk-prompt');
  const limitEl = root.querySelector('#nk-limit');
  const btn = root.querySelector('#nk-create');
  if (!labelEl) return;
  const payload = {
    label: labelEl.value.trim(),
    system_prompt: promptEl?.value || '',
    daily_limit: Number(limitEl?.value) || 0,
  };
  btn.disabled = true; btn.innerHTML = spinner('Creating…');
  try {
    const res = await api('/api/keys', { method: 'POST', body: payload });
    newKeyRaw = { key: res.key, label: res.label || 'key' };
    labelEl.value = ''; if (promptEl) promptEl.value = ''; if (limitEl) limitEl.value = '0';
    keysDirty = false; keysSig = '';
    toast('API key created. Copy it now — it is shown only once.', 'success');
    if (ctx) await ctx.refresh(true);
    renderKeys(stateRef || {});
  } catch (err) {
    toast(err.message, 'error', 'Key not created');
    if (btn) { btn.disabled = false; btn.innerHTML = `${icon('plus', 14)} Create key`; }
  }
});

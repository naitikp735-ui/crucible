// Export & Serve: fuse LoRA adapter into base weights, then serve a key-protected local OpenAI-compatible API.
import { api, getWizard } from '../api.js';
import { icon, esc, toast, copyText, confirmDialog, spinner, fmtLoss, fmtDuration, fmtBytes } from '../ui.js';

let root = null;
let ctx = null;
let stateRef = null;
let runId = '';
let runsSig = '';
let fuseSig = '';
let apiSig = '';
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

export function mount(el, context, params) {
  ctx = context; root = el; stateRef = null; runId = params?.runId || ''; runsSig = ''; fuseSig = ''; apiSig = '';
  sourceChoice = null; manualSource = false; snippetTab = 'curl'; keyVisible = false; testResult = null; testLoading = false; prevFused = false; runsLoadedOnce = false; bundleInfo = null; bundleBusy = false;
  root.innerHTML = `
    <div class="page-head">
      <div>
        <div class="eyebrow"><span class="eyebrow-rule"></span>Export &amp; serve</div>
        <h1>Fuse, serve, or take it with you.</h1>
        <p class="lede">Fuse a LoRA adapter into the base weights, or serve any downloaded base model directly — even with zero training runs. The OpenAI-compatible API listens on <code>127.0.0.1</code> and every request needs the generated bearer key. Nothing leaves this Mac.</p>
      </div>
    </div>
    <div id="ex-gate"></div>
    <div id="ex-main" class="export-grid">
      <section class="panel fuse-panel" aria-label="Fuse adapter">
        <div class="panel-head"><span class="mono-label">01 / Fuse adapter</span><span class="mono-tag">mlx_lm fuse</span></div>
        <div id="fuse-body" class="panel-body"></div>
      </section>
      <section class="panel api-panel" aria-label="Local API server">
        <div class="panel-head"><span class="mono-label">02 / Local API</span><span class="mono-tag">OpenAI-compatible · Bearer key</span></div>
        <div id="api-body" class="panel-body"></div>
      </section>
    </div>`;

  root.addEventListener('click', onClick);
  root.addEventListener('change', onChange);
  return {
    update(s) { if (!root) return; stateRef = s; render(s); },
    destroy() { root = null; },
  };
}

function doneRuns(s) {
  return (s?.runs || []).filter(r => r.status === 'done');
}

function currentRun(s) {
  return doneRuns(s).find(r => r.id === runId) || null;
}

function render(s) {
  if (!root) return;
  const runs = doneRuns(s);
  const gate = root.querySelector('#ex-gate');
  const main = root.querySelector('#ex-main');
  main.hidden = false;
  if (!runs.length) {
    gate.innerHTML = `<div class="inline-note export-gate-note">${icon('info', 15)}<span>No finished training runs yet. You can still serve any downloaded base model below — fuse and bundle export unlock after a run finishes.</span> <a class="btn btn-ghost btn-sm" href="#/train">${icon('train', 13)} Open training bench</a></div>`;
    runId = '';
    runsSig = ''; fuseSig = ''; apiSig = ''; runsLoadedOnce = false;
  } else {
    gate.innerHTML = '';
    const rsig = JSON.stringify(runs.map(r => [r.id, r.fused_path, r.model_slug, r.active_checkpoint, r.fused_stale]));
    const needsSelect = !runId || !runs.some(r => r.id === runId);
    if (rsig !== runsSig || needsSelect || !runsLoadedOnce) {
      // Prefer route param, else a fused run, else newest done run.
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
  renderFuse(s);
  renderApi(s);
}

function runOptionsHtml(runs, selected) {
  return runs.map(r => `<option value="${esc(r.id)}" ${r.id === selected ? 'selected' : ''}>${esc(r.id)} · ${esc(r.model_slug)} · ${r.iters} iters${r.fused_path ? ' · fused' : ''}</option>`).join('');
}

// ---------- Fuse panel ----------

function renderFuse(s) {
  const body = root.querySelector('#fuse-body');
  const runs = doneRuns(s);
  const run = currentRun(s);
  if (!run) {
    const sig = `empty|${(s.models || []).filter(m => m.downloaded).map(m => m.slug).join(',')}`;
    if (sig === fuseSig) return;
    fuseSig = sig;
    body.innerHTML = `<div class="fuse-explain">
      <p>No completed run yet. Train an adapter first to fuse it into its base weights. Meanwhile, the API panel can serve a base model on its own.</p>
      <div class="fuse-actions"><a class="btn btn-primary btn-block" href="#/train">${icon('train', 14)} Open training bench</a></div>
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
  if (run.fused_path) {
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
      <p>Fusing runs <code>mlx_lm fuse</code> once and writes a standalone model to <code>data/models/fused/${esc(runId)}/</code>. It usually takes a few seconds and roughly doubles disk use for this run.</p>
    </div>`;
  }

  const canFuse = !anyBusy && !s.serve;
  const btnLabel = run.fused_path ? 'Re-fuse adapter' : 'Fuse adapter into base model';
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
      <button class="btn ${run.fused_path ? 'btn-secondary' : 'btn-primary'} btn-block" data-ex-action="fuse" ${canFuse ? '' : 'disabled'} title="${esc(disabledReason)}">
        ${icon('spark', 14)} ${esc(btnLabel)}
      </button>
      ${disabledReason ? `<p class="help">${esc(disabledReason)}</p>` : `<p class="help">Uses <code>mlx_lm fuse --model … --adapter-path … --save-path …</code></p>`}
    </div>
    <div class="ex-bundle-block">
      <div class="section-bar"><span class="mono-label">Portable bundle</span><span class="mono-tag">Zip · manifest + SHA-256</span></div>
      <p class="help">Download a portable zip with the fused MLX model (if built), active adapter, data, logs, proof, a PEFT-converted GPU adapter with scripts, and Mac serve scripts.</p>
      <div class="fuse-actions">
        <button class="btn btn-primary btn-block" data-ex-action="export" ${anyBusy || bundleBusy ? 'disabled' : ''}>${bundleBusy ? spinner('Packaging bundle…') : `${icon('download', 14)} Download portable bundle (.zip)`}</button>
        ${run.fused_exists ? `<button class="btn btn-ghost btn-block" data-ex-action="remove-fused" ${anyBusy ? 'disabled' : ''}>${icon('trash', 13)} Remove fused copy (keeps adapter + bundle)</button>` : ''}
      </div>
      ${bundleInfo ? `<div class="bundle-result"><div class="bundle-result-head">${icon('check', 15)}<strong>${esc(bundleInfo.filename)}</strong><span class="tag tag-lime">${fmtBytes(bundleInfo.size_bytes)}</span></div><div class="bundle-meta">${bundleInfo.file_count} files · SHA-256 <code title="${esc(bundleInfo.sha256)}">${esc(bundleInfo.sha256_short)}…</code> · ${bundleInfo.includes_fused_model ? 'fused model included' : 'no fused model'} · ${bundleInfo.includes_peft_adapter ? 'PEFT adapter included' : 'no PEFT adapter'} · <a href="${esc(bundleInfo.download_url)}" download="${esc(bundleInfo.filename)}">download again</a></div>${(bundleInfo.warnings || []).length ? `<div class="bundle-warn">${bundleInfo.warnings.map(w => esc(w)).join(' · ')}</div>` : ''}</div>` : ''}
    </div>`;
}

// ---------- API panel ----------

function sourceOptions(s, run) {
  const opts = [];
  if (run?.fused_path) {
    opts.push({ value: 'fused', kind: 'fused', ref: runId, title: 'Fused model', desc: `${runId} · adapter baked in · checkpoint ${run.active_checkpoint ?? 'final'}`, badge: 'Recommended' });
  }
  if (run) {
    opts.push({ value: 'run', kind: 'run', ref: runId, title: 'Base + adapter', desc: `${runId} · LoRA applied at load time` });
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

function snippets(s, serve) {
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

function renderApi(s) {
  const body = root.querySelector('#api-body');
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
    serve: serve ? [serve.url, serve.api_key, serve.ref, serve.source_kind, serve.started_at] : null,
    serveStarting: serveStarting ? [serveJob.status, serveJob.progress?.pct, serveJob.progress?.detail, (serveJob.log_tail || []).slice(-3)] : null,
    serveFailed: serveFailed ? [serveJob.error, serveJob.finished_at] : null,
    anyBusy: anyBusy ? [job.kind, job.ref, job.status] : null,
    chosen: chosen?.value, opts: opts.map(o => o.value), runId, snippetTab, keyVisible,
    jobLog: serveStarting ? (serveJob.log_tail || []).slice(-3) : null,
  });
  if (sig === apiSig) return;
  apiSig = sig;

  if (serve) {
    const sn = snippets(s, serve);
    const active = snippetTab === 'curl' ? sn.curl : sn.js;
    body.innerHTML = `
      <div class="api-online">
        <div class="api-online-head">
          <div><span class="live-tag"><i></i>API online</span><h3>Local OpenAI-compatible endpoint</h3></div>
          <span class="tag tag-lime">${serve.source_kind === 'model' ? `Base model · ${esc(serve.label || serve.ref)}` : serve.source_kind === 'fused' ? `Fused ${esc(serve.ref)}` : `${esc(serve.ref)} adapter`}</span>
        </div>
        <div class="api-info-grid">
          <div class="api-info"><span class="mono-label">Base URL</span><div class="copy-line"><code>${esc(serve.base_url)}</code><button class="icon-btn" data-ex-action="copy-url" aria-label="Copy base URL" title="Copy base URL">${icon('copy', 14)}</button></div></div>
          <div class="api-info"><span class="mono-label">Chat endpoint</span><div class="copy-line"><code>${esc(serve.url)}/chat/completions</code></div></div>
          <div class="api-info"><span class="mono-label">Model name</span><div class="copy-line"><code>crucible</code><span class="mono-tag">any model string is accepted</span></div></div>
          <div class="api-info"><span class="mono-label">API key · Bearer</span>
            <div class="copy-line"><code id="ex-key">${keyVisible ? esc(serve.api_key) : esc(serve.api_key.slice(0, 10)) + '••••••••••••••••'}</code>
              <button class="icon-btn" data-ex-action="toggle-key" aria-label="${keyVisible ? 'Hide' : 'Reveal'} API key" title="${keyVisible ? 'Hide' : 'Reveal'} key">${icon(keyVisible ? 'x' : 'key', 14)}</button>
              <button class="icon-btn" data-ex-action="copy-key" aria-label="Copy API key" title="Copy API key">${icon('copy', 14)}</button>
            </div>
          </div>
        </div>
        <div class="api-security">${icon('key', 14)}<span>Every route except health is rejected with <code>401</code> without <code>Authorization: Bearer &lt;key&gt;</code>. Bind address: <code>127.0.0.1:${serve.public_port}</code>.</span></div>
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

  // Not serving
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
  body.innerHTML = `
    <div class="api-intro">
      <p>The API server loads one model once, then answers <code>/v1/chat/completions</code>, <code>/v1/completions</code> and <code>/v1/models</code>. Crucible puts a bearer-auth proxy in front of MLX's server and binds it to localhost only.</p>
    </div>
    <fieldset class="source-set" ${serveStarting || anyBusy ? 'disabled' : ''}>
      <legend class="mono-label">What should the API serve?</legend>
      ${opts.map(o => `
        <label class="source-opt ${chosen?.value === o.value ? 'selected' : ''}">
          <input type="radio" name="ex-source" value="${esc(o.value)}" ${chosen?.value === o.value ? 'checked' : ''}>
          <span class="choice-radio"><i></i></span>
          <span class="source-main"><strong>${esc(o.title)}</strong><small>${esc(o.desc)}</small></span>
          ${o.badge ? `<span class="tag tag-lime">${esc(o.badge)}</span>` : `<span class="tag">${o.kind === 'run' ? 'Adapter' : o.kind === 'model' ? 'Base' : 'Fused'}</span>`}
        </label>`).join('')}
    </fieldset>
    ${statusHtml}
    <div class="api-start-row">
      <button class="btn btn-primary btn-lg" data-ex-action="start-serve" ${startDisabled ? 'disabled' : ''}>${serveStarting ? spinner('Starting…') : `${icon('play', 14)} Start local API`}</button>
      <a class="btn btn-secondary btn-lg" href="#/tester">${icon('key', 14)} Open API tester</a>
      <span class="plan-block-note">${esc(why || 'Binds 127.0.0.1:8080 (or next free port). Key is generated fresh on every start.')}</span>
    </div>
    <div class="api-preview">
      <div class="api-preview-head"><span class="mono-label">Once running you get</span><span class="mono-tag">cURL + JS snippets</span></div>
      <ul>
        <li><code>POST /v1/chat/completions</code> — OpenAI chat format, streaming or JSON</li>
        <li><code>GET /v1/models</code> — requires the bearer key</li>
        <li>Generated key <code>crk_…</code> shown once, copyable; <code>401</code> without it</li>
      </ul>
      <pre class="code-block muted-code" aria-hidden="true"><code>curl -s http://127.0.0.1:8080/v1/chat/completions \\
  -H "Authorization: Bearer crk_…" \\
  -H "Content-Type: application/json" \\
  -d '{"model":"crucible","messages":[{"role":"user","content":"…"}]}'</code></pre>
    </div>`;
}

function testResultHtml() {
  if (testLoading) return '';
  if (!testResult) return '';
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

// ---------- events ----------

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
  }
}

async function onClick(e) {
  const snippetTabBtn = e.target.closest('[data-ex-snippet]');
  if (snippetTabBtn) { snippetTab = snippetTabBtn.dataset.exSnippet; apiSig = ''; renderApi(stateRef); return; }
  const btn = e.target.closest('[data-ex-action]');
  if (!btn) return;
  const action = btn.dataset.exAction;
  const s = stateRef || {};
  const run = currentRun(s);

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
      body: 'This frees the standalone fused model folder (about 276 MB) but keeps the run, adapter, checkpoints, proof and any exported bundle. You can fuse again later.',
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
    const sn = snippets(s, s.serve);
    copyText(snippetTab === 'curl' ? sn.curl : sn.js, `${snippetTab === 'curl' ? 'curl' : 'JavaScript'} snippet copied`);
    return;
  }
  if (action === 'toggle-key') {
    keyVisible = !keyVisible;
    const el = root.querySelector('#ex-key');
    if (el && s.serve) el.textContent = keyVisible ? s.serve.api_key : s.serve.api_key.slice(0, 10) + '••••••••••••••••';
    const b = root.querySelector('[data-ex-action="toggle-key"]');
    if (b) { b.title = keyVisible ? 'Hide key' : 'Reveal key'; b.setAttribute('aria-label', `${keyVisible ? 'Hide' : 'Reveal'} API key`); b.innerHTML = icon(keyVisible ? 'x' : 'key', 14); }
    return;
  }
  if (action === 'test') {
    if (testLoading) return;
    testLoading = true; testResult = null; refreshTestBox();
    try {
      const data = await api('/api/serve/test', { method: 'POST' });
      testResult = { reply: data.reply, model: data.model, ms: data.ms };
    } catch (err) {
      testResult = { error: err.message };
    } finally {
      testLoading = false;
      if (root) refreshTestBox();
    }
  }
}

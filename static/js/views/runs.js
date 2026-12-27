// Runs archive: table of every run with open (loss + brain replay) and delete.
import { api } from '../api.js';
import { icon, esc, toast, fmtLoss, fmtNum, fmtDuration, fmtDateTime, confirmDialog } from '../ui.js';

let root = null;
let ctx = null;
let sig = '';

export function mount(el, ctxObj) {
  ctx = ctxObj; root = el; sig = '';
  root.innerHTML = `
    <div class="page-head">
      <div>
        <div class="eyebrow"><span class="eyebrow-rule"></span>Runs</div>
        <h1>Every burn, on record.</h1>
        <p class="lede">Each run keeps its real loss log, validation curve, adapter, checkpoints and brain snapshots on disk. Open any run to replay Loss and Brain exactly as they were recorded.</p>
      </div>
    </div>
    <div id="runs-stats" class="runs-stats"></div>
    <section class="panel runs-panel" aria-label="Runs">
      <div class="panel-head"><span class="mono-label">All runs</span><span class="mono-tag" id="runs-count">0 runs</span></div>
      <div id="runs-body"></div>
    </section>`;

  root.querySelector('#runs-body').addEventListener('click', onClick);
  return { update(s) { if (root) render(s); }, destroy() { root = null; } };
}

function statusChip(status) {
  const map = { running: 'status-running', done: 'status-done', failed: 'status-failed', stopped: 'status-stopped', queued: 'status-queued' };
  return `<span class="status-chip ${map[status] || ''}"><i></i>${esc(String(status || 'unknown').replace(/^./, ch => ch.toUpperCase()))}</span>`;
}

function render(s) {
  const runs = s.runs || [];
  const nextSig = JSON.stringify({
    runs: runs.map(r => [r.id, r.status, r.initial_train_loss, r.final_train_loss, r.final_val_loss, r.verdict?.label, r.fused_path, r.duration_s, r.error]),
    job: s.job ? [s.job.kind, s.job.ref, s.job.status] : null,
    serve: s.serve ? s.serve.ref : null,
  });
  if (nextSig === sig) return;
  sig = nextSig;

  const done = runs.filter(r => r.status === 'done');
  const fused = runs.filter(r => r.fused_path).length;
  const best = done.filter(r => typeof r.final_train_loss === 'number').sort((a, b) => a.final_train_loss - b.final_train_loss)[0];
  root.querySelector('#runs-stats').innerHTML = `
    <div class="run-stat"><span class="mono-label">Total runs</span><b>${String(runs.length).padStart(2, '0')}</b><small>${runs.filter(r => r.status === 'failed').length} failed · ${runs.filter(r => r.status === 'stopped').length} stopped</small></div>
    <div class="run-stat"><span class="mono-label">Completed</span><b class="lime">${String(done.length).padStart(2, '0')}</b><small>with verdict + adapter</small></div>
    <div class="run-stat"><span class="mono-label">Best final train loss</span><b>${best ? fmtLoss(best.final_train_loss) : '—'}</b><small>${best ? esc(best.id) + ' · ' + esc(best.model_slug) : 'no completed run yet'}</small></div>
    <div class="run-stat"><span class="mono-label">Fused models</span><b class="amber">${String(fused).padStart(2, '0')}</b><small>ready for local API</small></div>`;

  root.querySelector('#runs-count').textContent = `${runs.length} run${runs.length === 1 ? '' : 's'}`;
  const body = root.querySelector('#runs-body');
  if (!runs.length) {
    body.innerHTML = `<div class="empty">
      <span class="empty-ic">${icon('runs', 24)}</span>
      <h3>No runs logged yet</h3>
      <p>Your training runs and their brain replays will appear here.</p>
      <a class="btn btn-primary" href="#/train">${icon('train', 14)} Start a training run</a>
    </div>`;
    return;
  }
  const job = s.job;
  const activeRunRef = job && job.status === 'running' && (job.kind === 'train' || job.kind === 'fuse' || job.kind === 'serve') ? (job.ref || '') : '';
  const serveRef = s.serve?.ref || '';
  body.innerHTML = `<div class="table-wrap"><table class="data-table runs-table">
    <thead><tr>
      <th>Run</th><th>Setup</th><th>Loss (train)</th><th>Verdict</th><th>Time</th><th class="right">Actions</th>
    </tr></thead>
    <tbody>${runs.map(r => {
      const v = r.verdict || {};
      const delta = (typeof r.initial_train_loss === 'number' && typeof r.final_train_loss === 'number' && r.initial_train_loss)
        ? ((r.final_train_loss - r.initial_train_loss) / r.initial_train_loss) * 100 : null;
      const vClass = v.code === 'improved' ? 'tag-lime' : v.code === 'worse' || v.code === 'overfitting' ? 'tag-amber' : '';
      const lockedByJob = activeRunRef === r.id;
      const lockedByServe = !!serveRef && serveRef === r.id;
      const activeNote = lockedByJob ? 'Active job' : lockedByServe ? 'Serving API' : '';
      return `<tr data-run-row="${esc(r.id)}" class="${lockedByJob ? 'is-active' : ''}">
        <td>
          <a class="run-id-link" href="#/train/${esc(r.id)}">${esc(r.id)}</a>
          <div class="run-status-cell">${statusChip(r.status)}</div>
        </td>
        <td>
          <strong class="cell-main">${esc(r.model_slug)}</strong>
          <small class="cell-sub">${esc(r.dataset_name || r.dataset_id)} · ${r.iters} iters${r.fused_path ? ' · fused' : ''}</small>
        </td>
        <td>
          <div class="loss-cell"><span class="cell-main">${fmtLoss(r.initial_train_loss)} <i>→</i> <b class="lime">${fmtLoss(r.final_train_loss)}</b></span>${delta !== null ? `<small class="cell-sub">${delta <= 0 ? '−' : '+'}${Math.abs(delta).toFixed(1)}% vs first tick</small>` : `<small class="cell-sub">${r.status === 'running' ? 'training…' : 'no loss recorded'}</small>`}</div>
        </td>
        <td>${v.label ? `<span class="tag ${vClass}">${esc(v.label)}</span>${typeof r.final_val_loss === 'number' ? `<small class="cell-sub block">valid ${fmtLoss(r.final_val_loss)}</small>` : ''}` : r.error ? `<span class="cell-error" title="${esc(r.error)}">${esc(r.error.slice(0, 42))}${r.error.length > 42 ? '…' : ''}</span>` : '<span class="cell-sub">pending</span>'}</td>
        <td><span class="cell-main mono-num">${fmtDuration(r.duration_s)}</span><small class="cell-sub block">${fmtDateTime(r.finished_at || r.created_at)}</small></td>
        <td class="right">
          <div class="row-actions">
            <a class="btn btn-ghost btn-sm" href="#/train/${esc(r.id)}">${icon('brain', 13)} ${r.status === 'running' ? 'Live' : 'Open replay'}</a>
            <button class="icon-btn danger" data-del-run="${esc(r.id)}" ${lockedByJob || lockedByServe ? `disabled title="${activeNote}"` : `title="Delete ${esc(r.id)}"`} aria-label="Delete run ${esc(r.id)}">${icon('trash', 15)}</button>
          </div>
        </td>
      </tr>`;
    }).join('')}</tbody>
  </table></div>
  <div class="runs-foot">${icon('info', 13)}<span>Brain snapshots and loss logs are stored in <code>data/runs/&lt;id&gt;/</code>; adapters in <code>data/adapters/&lt;id&gt;/</code>. Deleting a run removes its folder, adapter and fused copy.</span></div>`;
}

async function onClick(e) {
  const del = e.target.closest('[data-del-run]');
  if (!del) return;
  const id = del.dataset.delRun;
  const ok = await confirmDialog({
    title: `Delete ${id}?`,
    body: 'This removes the run record, loss log, brain snapshots, checkpoints, LoRA adapter and any fused copy of this run. The dataset and base model are not touched. This cannot be undone.',
    confirmLabel: 'Delete run', danger: true,
  });
  if (!ok) return;
  try {
    await api(`/api/runs/${encodeURIComponent(id)}`, { method: 'DELETE' });
    toast(`${id} deleted with its adapter and fused copy.`, 'info', 'Run deleted');
    sig = '';
    await ctx.refresh(true);
  } catch (err) {
    toast(err.message, 'error', 'Could not delete run');
  }
}

// Small UI toolkit: icons, toasts, modal confirm, clipboard, formatting.

const ICONS = {
  home: '<path d="M3 11.5 12 4l9 7.5"/><path d="M5.5 10v9.5h13V10"/><path d="M9.5 19.5v-6h5v6"/>',
  models: '<path d="M12 3 4 7.2v9.6L12 21l8-4.2V7.2L12 3Z"/><path d="M4 7.2 12 11.5l8-4.3"/><path d="M12 11.5V21"/>',
  chat: '<path d="M4 5.5h16v11H9l-5 3.5v-14.5Z"/><path d="M8 9.5h8M8 12.5h5"/>',
  data: '<ellipse cx="12" cy="5.5" rx="7.5" ry="3"/><path d="M4.5 5.5v6c0 1.7 3.4 3 7.5 3s7.5-1.3 7.5-3v-6"/><path d="M4.5 11.5v6c0 1.7 3.4 3 7.5 3s7.5-1.3 7.5-3v-6"/>',
  train: '<path d="M3 12h4l2.5-7 5 14 2.5-7h4"/>',
  evaluate: '<path d="M12 4v16"/><path d="M5 7h14"/><path d="M5 7 2.5 13h5L5 7Z"/><path d="M19 7l-2.5 6h5L19 7Z"/><path d="M8 20h8"/>',
  export: '<path d="M12 3v11"/><path d="m8 10 4 4 4-4"/><path d="M4.5 15.5v4h15v-4"/>',
  runs: '<path d="M4 6.5h16M4 12h16M4 17.5h16"/><circle cx="7" cy="6.5" r="1.4" fill="currentColor" stroke="none"/><circle cx="7" cy="12" r="1.4" fill="currentColor" stroke="none"/><circle cx="7" cy="17.5" r="1.4" fill="currentColor" stroke="none"/>',
  stop: '<rect x="6" y="6" width="12" height="12" rx="1" fill="currentColor" stroke="none"/>',
  x: '<path d="m6 6 12 12M18 6 6 18"/>',
  check: '<path d="m4.5 12.5 5 5 10-11"/>',
  arrow: '<path d="M4 12h15"/><path d="m13 6 6 6-6 6"/>',
  copy: '<rect x="8" y="8" width="11" height="12" rx="1.5"/><path d="M16 8V5.5A1.5 1.5 0 0 0 14.5 4h-9A1.5 1.5 0 0 0 4 5.5v10A1.5 1.5 0 0 0 5.5 17H8"/>',
  upload: '<path d="M12 16V4"/><path d="m7 8.5 5-5 5 5"/><path d="M4 16v4h16v-4"/>',
  play: '<path d="M7 4.5v15l12-7.5-12-7.5Z" fill="currentColor" stroke="none"/>',
  trash: '<path d="M4.5 7h15"/><path d="M9 7V4.5h6V7"/><path d="M6.5 7l1 12.5h9l1-12.5"/><path d="M10 10.5v6M14 10.5v6"/>',
  download: '<path d="M12 4v12"/><path d="m7 11.5 5 5 5-5"/><path d="M4 20h16"/>',
  refresh: '<path d="M20 12a8 8 0 1 1-2.4-5.7"/><path d="M20 4.5v5h-5"/>',
  key: '<circle cx="8" cy="15" r="4"/><path d="m11 12 8-8M16 7l2.5 2.5M13.5 9.5 16 12"/>',
  link: '<path d="M10 14a4 4 0 0 0 5.7 0l3-3A4 4 0 0 0 13 5.3l-1.4 1.4"/><path d="M14 10a4 4 0 0 0-5.7 0l-3 3A4 4 0 0 0 11 18.7l1.4-1.4"/>',
  menu: '<path d="M4 7h16M4 12h16M4 17h16"/>',
  brain: '<circle cx="12" cy="12" r="3"/><circle cx="5" cy="6" r="1.8"/><circle cx="19" cy="6" r="1.8"/><circle cx="5" cy="18" r="1.8"/><circle cx="19" cy="18" r="1.8"/><path d="m6.4 7.2 3.3 3.2M17.6 7.2l-3.3 3.2M6.4 16.8l3.3-3.2M17.6 16.8l-3.3-3.2"/>',
  chevron: '<path d="m8 10 4 4 4-4"/>',
  info: '<circle cx="12" cy="12" r="8.5"/><path d="M12 11v5.5"/><circle cx="12" cy="7.8" r="1" fill="currentColor" stroke="none"/>',
  warn: '<path d="M12 4 2.8 20h18.4L12 4Z"/><path d="M12 10v4.5"/><circle cx="12" cy="17.2" r="1" fill="currentColor" stroke="none"/>',
  thumbUp: '<path d="M7 10.5v9H4v-9h3Z"/><path d="M7 10.5 11 4c1.6 0 2.5 1.2 2.2 2.8L12.7 9H18a2 2 0 0 1 2 2.4l-1.2 6A2 2 0 0 1 16.8 19H7"/>',
  thumbDown: '<path d="M7 13.5v-9H4v9h3Z"/><path d="M7 13.5 11 20c1.6 0 2.5-1.2 2.2-2.8L12.7 15H18a2 2 0 0 0 2-2.4l-1.2-6A2 2 0 0 0 16.8 5H7"/>',
  stopCircle: '<circle cx="12" cy="12" r="8.5"/><rect x="9" y="9" width="6" height="6" rx="1" fill="currentColor" stroke="none"/>',
  spark: '<path d="M12 3v4M12 17v4M3 12h4M17 12h4M5.6 5.6l2.8 2.8M15.6 15.6l2.8 2.8M18.4 5.6l-2.8 2.8M8.4 15.6l-2.8 2.8"/>',
  clock: '<circle cx="12" cy="12" r="8.5"/><path d="M12 7v5.5l3.5 2"/>',
  chip: '<rect x="6" y="6" width="12" height="12" rx="1.5"/><rect x="9.5" y="9.5" width="5" height="5"/><path d="M9 3v3M15 3v3M9 18v3M15 18v3M3 9h3M3 15h3M18 9h3M18 15h3"/>',
  edit: '<path d="M4 20h4l10-10-4-4L4 16v4Z"/><path d="m13.5 6.5 4 4"/>',
  plus: '<path d="M12 5v14M5 12h14"/>',
  search: '<circle cx="10.5" cy="10.5" r="6.5"/><path d="m16 16 4.5 4.5"/>',
  globe: '<circle cx="12" cy="12" r="8.5"/><path d="M3.5 12h17M12 3.5c2.5 2.4 3.8 5.2 3.8 8.5s-1.3 6.1-3.8 8.5c-2.5-2.4-3.8-5.2-3.8-8.5S9.5 5.9 12 3.5Z"/>',
  file: '<path d="M6 3.5h8l4 4v13H6v-17Z"/><path d="M14 3.5v4h4"/><path d="M9 12h6M9 15.5h6"/>',
  lock: '<rect x="5" y="10.5" width="14" height="10" rx="2"/><path d="M8.5 10.5V8a3.5 3.5 0 0 1 7 0v2.5"/>',
  wand: '<path d="m5 19 9-9"/><path d="m12 5 1.5 3.5L17 10l-3.5 1.5L12 15l-1.5-3.5L7 10l3.5-1.5L12 5Z"/><path d="M18.5 15.5 19 17l1.5.5L19 18l-.5 1.5L18 18l-1.5-.5L18 17l.5-1.5Z"/>',
  flask: '<path d="M9 3.5h6"/><path d="M10 3.5v6L5 19a1.5 1.5 0 0 0 1.4 2h11.2A1.5 1.5 0 0 0 19 19l-5-9.5v-6"/><path d="M7.5 14h9"/>',
  eye: '<path d="M2.5 12s3.5-6.5 9.5-6.5S21.5 12 21.5 12 18 18.5 12 18.5 2.5 12 2.5 12Z"/><circle cx="12" cy="12" r="3"/>',
  send: '<path d="M4 12 20 4l-5 16-4-7-7-1Z"/>',
  dots: '<circle cx="5" cy="12" r="1.3" fill="currentColor" stroke="none"/><circle cx="12" cy="12" r="1.3" fill="currentColor" stroke="none"/><circle cx="19" cy="12" r="1.3" fill="currentColor" stroke="none"/>',
  server: '<rect x="4" y="4" width="16" height="6" rx="1.5"/><rect x="4" y="14" width="16" height="6" rx="1.5"/><path d="M7.5 7h.01M7.5 17h.01"/>',
};

export function icon(name, size = 18, cls = '') {
  const body = ICONS[name] || ICONS.info;
  return `<svg class="ic ${cls}" width="${size}" height="${size}" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">${body}</svg>`;
}

export function esc(value) {
  return String(value ?? '')
    .replaceAll('&', '&amp;').replaceAll('<', '&lt;').replaceAll('>', '&gt;')
    .replaceAll('"', '&quot;').replaceAll("'", '&#39;');
}

export function fmtLoss(v, digits = 3) {
  if (v === null || v === undefined || Number.isNaN(Number(v))) return '—';
  return Number(v).toFixed(digits);
}

export function fmtNum(v, digits = 1) {
  if (v === null || v === undefined || Number.isNaN(Number(v))) return '—';
  return Number(v).toLocaleString('en-US', { maximumFractionDigits: digits, minimumFractionDigits: digits });
}

export function fmtInt(v) {
  if (v === null || v === undefined) return '—';
  return Math.round(Number(v)).toLocaleString('en-US');
}

export function fmtPct(v, digits = 1) {
  if (v === null || v === undefined || Number.isNaN(Number(v))) return '—';
  return `${Number(v).toFixed(digits)}%`;
}

export function fmtDuration(sec) {
  if (sec === null || sec === undefined || Number.isNaN(Number(sec))) return '—';
  sec = Number(sec);
  if (sec < 60) return `${sec.toFixed(1)}s`;
  const m = Math.floor(sec / 60);
  const s = Math.round(sec % 60);
  if (m < 60) return `${m}m ${s}s`;
  return `${Math.floor(m / 60)}h ${m % 60}m`;
}

export function fmtClock(ts) {
  if (!ts) return '—';
  const d = new Date(Number(ts) * 1000);
  return d.toLocaleTimeString('en-GB', { hour: '2-digit', minute: '2-digit', second: '2-digit' });
}

export function fmtDateTime(ts) {
  if (!ts) return '—';
  const d = new Date(Number(ts) * 1000);
  return d.toLocaleString('en-GB', { day: '2-digit', month: 'short', hour: '2-digit', minute: '2-digit' });
}

export function timeAgo(ts) {
  if (!ts) return '—';
  const diff = Math.max(0, Date.now() / 1000 - Number(ts));
  if (diff < 60) return `${Math.floor(diff)}s ago`;
  if (diff < 3600) return `${Math.floor(diff / 60)}m ago`;
  if (diff < 86400) return `${Math.floor(diff / 3600)}h ago`;
  return `${Math.floor(diff / 86400)}d ago`;
}

export function fmtBytes(n) {
  if (n === null || n === undefined) return '—';
  const v = Number(n);
  if (!isFinite(v)) return '—';
  if (v < 1024) return `${v} B`;
  if (v < 1048576) return `${(v / 1024).toFixed(1)} KB`;
  if (v < 1073741824) return `${(v / 1048576).toFixed(1)} MB`;
  return `${(v / 1073741824).toFixed(2)} GB`;
}

// Help dot: "?" beside a setting. Popover shows what it does, safe value, when to change.
export function helpDot(key, help, label = '') {
  const item = (help || {})[key];
  if (!item) return '';
  const a = esc;
  return `<button type="button" class="help-dot" data-help-dot aria-label="Help: ${a(label || key)}" aria-expanded="false"
    data-help-title="${a(label || key)}" data-help-what="${a(item.what || '')}"
    data-help-safe="${a(item.safe || '')}" data-help-when="${a(item.when || '')}">?</button>`;
}

let helpPop = null;
let helpAnchor = null;
let helpOpenedAt = 0;
function closeHelpDot() {
  if (helpPop) { helpPop.remove(); helpPop = null; }
  if (helpAnchor) { helpAnchor.setAttribute('aria-expanded', 'false'); helpAnchor = null; }
}
export function initHelpDots() {
  if (window.__crucibleHelpDots) return;
  window.__crucibleHelpDots = true;
  document.addEventListener('click', e => {
    const btn = e.target.closest('[data-help-dot]');
    if (!btn) { closeHelpDot(); return; }
    e.preventDefault();
    e.stopPropagation();
    if (helpAnchor === btn) { closeHelpDot(); return; }
    closeHelpDot();
    helpAnchor = btn;
    helpOpenedAt = performance.now();
    btn.setAttribute('aria-expanded', 'true');
    helpPop = document.createElement('div');
    helpPop.className = 'help-pop';
    helpPop.setAttribute('role', 'dialog');
    helpPop.innerHTML = `<strong>${esc(btn.dataset.helpTitle || '')}</strong>
      <div class="help-pop-row"><span>What it does</span><p>${esc(btn.dataset.helpWhat || '')}</p></div>
      <div class="help-pop-row"><span>Safe value</span><p>${esc(btn.dataset.helpSafe || '')}</p></div>
      <div class="help-pop-row"><span>When to change</span><p>${esc(btn.dataset.helpWhen || '')}</p></div>`;
    document.body.appendChild(helpPop);
    const r = btn.getBoundingClientRect();
    const pw = Math.min(300, window.innerWidth - 24);
    helpPop.style.width = `${pw}px`;
    let left = r.left - 8;
    if (left + pw > window.innerWidth - 12) left = window.innerWidth - pw - 12;
    helpPop.style.left = `${Math.max(12, left)}px`;
    const ph = helpPop.offsetHeight;
    let top = r.bottom + 8;
    if (top + ph > window.innerHeight - 12) top = Math.max(12, r.top - ph - 8);
    helpPop.style.top = `${top}px`;
  });
  document.addEventListener('keydown', e => { if (e.key === 'Escape') closeHelpDot(); });
  window.addEventListener('scroll', () => {
    if (performance.now() - helpOpenedAt > 250) closeHelpDot();
  }, true);
}

export function toast(message, kind = 'info', title = '') {
  const root = document.getElementById('toasts');
  if (!root) return;
  const el = document.createElement('div');
  el.className = `toast toast-${kind}`;
  const ico = kind === 'success' ? 'check' : kind === 'error' ? 'warn' : kind === 'warn' ? 'warn' : 'info';
  el.innerHTML = `<span class="toast-ic">${icon(ico, 16)}</span>
    <div class="toast-body">${title ? `<strong>${esc(title)}</strong>` : ''}<span>${esc(message)}</span></div>
    <button class="toast-x" aria-label="Dismiss notification">${icon('x', 14)}</button>`;
  const remove = () => { el.classList.add('out'); setTimeout(() => el.remove(), 180); };
  el.querySelector('.toast-x').addEventListener('click', remove);
  root.appendChild(el);
  while (root.children.length > 4) root.firstElementChild.remove();
  setTimeout(remove, kind === 'error' ? 7000 : 4200);
}

export async function copyText(text, label = 'Copied to clipboard') {
  try {
    await navigator.clipboard.writeText(text);
    toast(label, 'success');
  } catch {
    const ta = document.createElement('textarea');
    ta.value = text; ta.style.position = 'fixed'; ta.style.opacity = '0';
    document.body.appendChild(ta); ta.select();
    try { document.execCommand('copy'); toast(label, 'success'); }
    catch { toast('Could not copy — select and copy manually', 'error'); }
    ta.remove();
  }
}

export function confirmDialog({ title, body = '', confirmLabel = 'Confirm', cancelLabel = 'Cancel', danger = false }) {
  return new Promise(resolve => {
    const root = document.getElementById('modal-root');
    const prev = document.activeElement;
    root.hidden = false;
    root.innerHTML = `<div class="modal-backdrop" data-close></div>
      <div class="modal" role="dialog" aria-modal="true" aria-labelledby="modal-title">
        <div class="modal-head"><span class="mono-label">${danger ? 'Confirm · destructive' : 'Confirm'}</span>
          <button class="icon-btn" data-close aria-label="Close dialog">${icon('x', 16)}</button></div>
        <h2 id="modal-title">${esc(title)}</h2>
        ${body ? `<p class="modal-body">${esc(body)}</p>` : ''}
        <div class="modal-actions">
          <button class="btn btn-ghost" data-close>${esc(cancelLabel)}</button>
          <button class="btn ${danger ? 'btn-danger' : 'btn-primary'}" id="modal-confirm">${esc(confirmLabel)}</button>
        </div>
      </div>`;
    const close = val => {
      root.hidden = true; root.innerHTML = '';
      document.removeEventListener('keydown', onKey, true);
      if (prev && prev.focus) prev.focus();
      resolve(val);
    };
    const onKey = e => {
      if (e.key === 'Escape') { e.preventDefault(); close(false); }
      if (e.key === 'Tab') {
        const f = [...root.querySelectorAll('button')];
        if (!f.length) return;
        const i = f.indexOf(document.activeElement);
        if (e.shiftKey && i <= 0) { e.preventDefault(); f[f.length - 1].focus(); }
        else if (!e.shiftKey && i === f.length - 1) { e.preventDefault(); f[0].focus(); }
      }
    };
    root.querySelectorAll('[data-close]').forEach(el => el.addEventListener('click', () => close(false)));
    document.getElementById('modal-confirm').addEventListener('click', () => close(true));
    document.addEventListener('keydown', onKey, true);
    document.getElementById('modal-confirm').focus();
  });
}

export function spinner(label = '') {
  return `<span class="spinner" aria-hidden="true"></span>${label ? `<span>${esc(label)}</span>` : ''}`;
}

export function renderEmpty(container, { iconName = 'info', title, body = '', actionHtml = '' }) {
  container.innerHTML = `<div class="empty">
    <span class="empty-ic">${icon(iconName, 26)}</span>
    <h3>${esc(title)}</h3>
    ${body ? `<p>${esc(body)}</p>` : ''}
    ${actionHtml}
  </div>`;
}

export function renderErrorPanel(container, message, onRetry) {
  container.innerHTML = `<div class="error-panel" role="alert">
    <span class="err-ic">${icon('warn', 18)}</span>
    <div><strong>Something went wrong</strong><p>${esc(message)}</p></div>
    <button class="btn btn-ghost btn-sm" data-retry>${icon('refresh', 14)} Retry</button>
  </div>`;
  const b = container.querySelector('[data-retry]');
  if (b && onRetry) b.addEventListener('click', onRetry);
}

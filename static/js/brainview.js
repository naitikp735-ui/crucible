// Live "brain" projection: real LoRA delta norms as a layered hex-node graph.
// Node size/brightness = normalized L2 norm of scale * B @ A per (layer, module).
// Pulses are triggered only by real training log ticks / new real checkpoints.

const MODULES = ['q', 'k', 'v', 'o', 'gate', 'up', 'down'];
const MODULE_FULL = { q: 'q_proj', k: 'k_proj', v: 'v_proj', o: 'o_proj', gate: 'gate_proj', up: 'up_proj', down: 'down_proj' };
const COL = {
  bg: '#12171C', grid: 'rgba(139, 150, 162,0.07)', rail: 'rgba(139, 150, 162,0.11)',
  text: '#8B96A2', dim: '#67717C', lime: '#7FD4E8', amber: '#E6B56F', edge: 'rgba(127, 212, 232,0.32)',
};

function hexPath(ctx, x, y, r, rot = Math.PI / 6) {
  ctx.beginPath();
  for (let i = 0; i < 6; i++) {
    const a = rot + (i * Math.PI) / 3;
    const px = x + Math.cos(a) * r, py = y + Math.sin(a) * r;
    if (i === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
  }
  ctx.closePath();
}

function lerp(a, b, t) { return a + (b - a) * t; }
function lerpRgb(c1, c2, t) {
  return `rgb(${Math.round(lerp(c1[0], c2[0], t))},${Math.round(lerp(c1[1], c2[1], t))},${Math.round(lerp(c1[2], c2[2], t))})`;
}

function pointOnPath(pts, u) {
  if (pts.length === 0) return { x: 0, y: 0 };
  if (pts.length === 1) return pts[0];
  const lens = [];
  let total = 0;
  for (let i = 1; i < pts.length; i++) {
    const l = Math.hypot(pts[i].x - pts[i - 1].x, pts[i].y - pts[i - 1].y);
    lens.push(l); total += l;
  }
  let target = Math.max(0, Math.min(1, u)) * total;
  for (let i = 0; i < lens.length; i++) {
    if (target <= lens[i] || i === lens.length - 1) {
      const f = lens[i] ? Math.min(1, target / lens[i]) : 0;
      return { x: lerp(pts[i].x, pts[i + 1].x, f), y: lerp(pts[i].y, pts[i + 1].y, f) };
    }
    target -= lens[i];
  }
  return pts[pts.length - 1];
}

export class BrainRenderer {
  constructor(canvas, tooltipEl) {
    this.canvas = canvas;
    this.tooltip = tooltipEl;
    this.ctx = canvas.getContext('2d');
    this.data = null;
    this.index = 0;
    this.w = 640; this.h = 420;
    this.nodes = [];
    this.hoverKey = null;
    this.pulses = [];
    this._raf = null;
    this._lastFrame = 0;
    this._pulseSeed = 0;
    this.reduced = window.matchMedia?.('(prefers-reduced-motion: reduce)')?.matches ?? false;
    this._onMove = e => this._move(e);
    this._onLeave = () => { this.hoverKey = null; if (this.tooltip) this.tooltip.hidden = true; this.draw(); };
    this._onVis = () => {
      if (document.hidden) { this._stopLoop(); this.pulses = []; }
      else this.draw();
    };
    canvas.addEventListener('mousemove', this._onMove);
    canvas.addEventListener('mouseleave', this._onLeave);
    document.addEventListener('visibilitychange', this._onVis);
    this.ro = new ResizeObserver(() => this.resize());
    this.ro.observe(canvas.parentElement);
    this.resize();
  }

  setData(data, index = null) {
    this.data = data;
    const n = Math.max(0, (data?.snapshots || []).length - 1);
    this.index = index === null || index === undefined ? n : Math.max(0, Math.min(n, index));
    if (this.index > n) this.index = n;
    this.draw();
  }

  resize() {
    const parent = this.canvas.parentElement;
    if (!parent) return;
    const rect = parent.getBoundingClientRect();
    const w = Math.max(300, Math.round(rect.width));
    const h = Math.max(340, Math.round(rect.height || 420));
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    this.w = w; this.h = h;
    this.canvas.width = Math.round(w * dpr);
    this.canvas.height = Math.round(h * dpr);
    this.canvas.style.width = `${w}px`;
    this.canvas.style.height = `${h}px`;
    this.ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    this.draw();
  }

  snapshot() {
    const snaps = this.data?.snapshots || [];
    return snaps[this.index] || null;
  }

  _layout() {
    const snap = this.snapshot();
    const layers = [...new Set((snap?.deltas || []).map(d => d.layer))].sort((a, b) => a - b);
    if (!layers.length) return null;
    const pad = { l: 54, r: 26, t: 48, b: 34 };
    const plotW = this.w - pad.l - pad.r;
    const plotH = this.h - pad.t - pad.b;
    const rows = layers.length;
    const pos = new Map();
    layers.forEach((layer, ri) => {
      MODULES.forEach((mod, ci) => {
        const x = pad.l + (plotW * ci) / (MODULES.length - 1);
        const y = rows === 1 ? pad.t + plotH / 2 : pad.t + (1 - ri / (rows - 1)) * plotH;
        pos.set(`${layer}:${mod}`, { x, y, layer, module: mod, row: ri, col: ci });
      });
    });
    return { snap, layers, rows, cols: MODULES, pos, pad, plotW, plotH };
  }

  draw() {
    const ctx = this.ctx;
    if (!ctx) return;
    const { w, h } = this;
    ctx.clearRect(0, 0, w, h);
    ctx.fillStyle = COL.bg; ctx.fillRect(0, 0, w, h);
    const lay = this._layout();
    this.nodes = [];
    if (!lay) {
      this._drawEmpty();
      return;
    }
    const { snap, layers, rows, pos, pad, plotW, plotH } = lay;
    const deltaMap = new Map();
    let peakKey = null, peakNorm = -1;
    for (const d of snap.deltas || []) {
      const key = `${d.layer}:${d.module}`;
      deltaMap.set(key, d);
      if (d.norm > peakNorm) { peakNorm = d.norm; peakKey = key; }
    }

    // blueprint micro-grid
    ctx.strokeStyle = COL.grid; ctx.lineWidth = 1;
    for (let x = pad.l; x <= w - pad.r + 1; x += 24) {
      ctx.beginPath(); ctx.moveTo(Math.round(x) + 0.5, pad.t - 16); ctx.lineTo(Math.round(x) + 0.5, h - pad.b + 8); ctx.stroke();
    }
    for (let y = pad.t - 6; y <= h - pad.b + 1; y += 24) {
      ctx.beginPath(); ctx.moveTo(pad.l - 12, Math.round(y) + 0.5); ctx.lineTo(w - pad.r + 8, Math.round(y) + 0.5); ctx.stroke();
    }

    // layer rails + labels + layer-to-layer real edges
    ctx.font = '10px "JetBrains Mono", ui-monospace, monospace';
    ctx.textBaseline = 'middle';
    for (const layer of layers) {
      const any = pos.get(`${layer}:q`);
      ctx.strokeStyle = COL.rail; ctx.lineWidth = 1;
      ctx.beginPath(); ctx.moveTo(pad.l - 16, Math.round(any.y) + 0.5); ctx.lineTo(w - pad.r + 14, Math.round(any.y) + 0.5); ctx.stroke();
      ctx.strokeStyle = 'rgba(139, 150, 162,0.35)';
      ctx.beginPath(); ctx.moveTo(pad.l - 22, Math.round(any.y) + 0.5); ctx.lineTo(pad.l - 16, Math.round(any.y) + 0.5); ctx.stroke();
      ctx.fillStyle = COL.text; ctx.textAlign = 'right';
      ctx.fillText(`L${layer}`, pad.l - 26, any.y);
    }

    // Vertical edges between adjacent trained layers (same module) — wiring strength follows real norms.
    for (let i = 0; i < layers.length - 1; i++) {
      const lo = layers[i], hi = layers[i + 1];
      for (const mod of MODULES) {
        const a = pos.get(`${lo}:${mod}`), b = pos.get(`${hi}:${mod}`);
        const na = deltaMap.get(`${lo}:${mod}`)?.n ?? 0;
        const nb = deltaMap.get(`${hi}:${mod}`)?.n ?? 0;
        const avg = (na + nb) / 2;
        ctx.strokeStyle = `rgba(127, 212, 232,${(0.10 + 0.34 * avg).toFixed(3)})`;
        ctx.lineWidth = 1 + 0.9 * avg;
        ctx.beginPath(); ctx.moveTo(a.x, a.y); ctx.lineTo(b.x, b.y); ctx.stroke();
        // tiny upward chevron at midpoint
        const mx = (a.x + b.x) / 2, my = (a.y + b.y) / 2;
        ctx.strokeStyle = `rgba(127, 212, 232,${(0.18 + 0.4 * avg).toFixed(3)})`;
        ctx.lineWidth = 1;
        ctx.beginPath(); ctx.moveTo(mx - 2.5, my + 2.5); ctx.lineTo(mx, my); ctx.lineTo(mx + 2.5, my + 2.5); ctx.stroke();
      }
    }

    // Horizontal intra-layer wiring: attention chain q→k→v→o, MLP chain gate→up→down, bridge o→gate.
    const chains = [['q', 'k', 'v', 'o'], ['o', 'gate'], ['gate', 'up', 'down']];
    for (const layer of layers) {
      for (const chain of chains) {
        for (let i = 0; i < chain.length - 1; i++) {
          const a = pos.get(`${layer}:${chain[i]}`), b = pos.get(`${layer}:${chain[i + 1]}`);
          ctx.strokeStyle = 'rgba(139, 150, 162,0.24)'; ctx.lineWidth = 1;
          ctx.beginPath(); ctx.moveTo(a.x, a.y); ctx.lineTo(b.x, b.y); ctx.stroke();
        }
      }
    }

    // Column headers
    ctx.textAlign = 'center'; ctx.textBaseline = 'middle';
    MODULES.forEach((mod) => {
      const p = pos.get(`${layers[0]}:${mod}`);
      ctx.fillStyle = mod === 'gate' || mod === 'down' ? '#ABB6C1' : '#8B96A2';
      ctx.font = '600 10.5px "JetBrains Mono", ui-monospace, monospace';
      ctx.fillText(mod, p.x, 20);
      ctx.fillStyle = 'rgba(139, 150, 162,0.5)';
      ctx.fillRect(Math.round(p.x) - 0.5, 30, 1, 6);
    });
    ctx.fillStyle = COL.dim; ctx.font = '9px "JetBrains Mono", ui-monospace, monospace';
    ctx.textAlign = 'left'; ctx.fillText('Input', pad.l - 46, h - 14);
    ctx.textAlign = 'right'; ctx.fillText('Output', w - pad.r + 14, h - 14);
    ctx.strokeStyle = 'rgba(139, 150, 162,0.4)'; ctx.lineWidth = 1;
    ctx.beginPath(); ctx.moveTo(pad.l, h - 14); ctx.lineTo(pad.l + 30, h - 14); ctx.moveTo(pad.l + 30, h - 14); ctx.lineTo(pad.l + 25, h - 17); ctx.moveTo(pad.l + 30, h - 14); ctx.lineTo(pad.l + 25, h - 11); ctx.stroke();

    // Nodes
    for (const layer of layers) {
      for (const mod of MODULES) {
        const key = `${layer}:${mod}`;
        const p = pos.get(key);
        const d = deltaMap.get(key);
        const n = Math.max(0, Math.min(1, d?.n ?? 0));
        const r = d ? 4.2 + 7.4 * Math.pow(n, 0.72) : 2.4;
        const isPeak = key === peakKey && deltaMap.size > 1;
        const hovered = this.hoverKey === key;
        const node = { ...p, key, r: r + 4, d, isPeak };
        this.nodes.push(node);

        if (d) {
          // flat technical hex node; no blur/glow
          hexPath(ctx, p.x, p.y, r);
          ctx.fillStyle = lerpRgb([32, 42, 48], [127, 212, 232], 0.12 + 0.88 * n);
          ctx.fill();
          ctx.strokeStyle = isPeak ? COL.amber : `rgba(127, 212, 232,${(0.28 + 0.55 * n).toFixed(3)})`;
          ctx.lineWidth = isPeak ? 1.6 : 1;
          ctx.stroke();
          // inner tick: tiny core dot at high signal
          if (n > 0.55) {
            ctx.beginPath(); ctx.arc(p.x, p.y, 1.5, 0, Math.PI * 2);
            ctx.fillStyle = 'rgba(13, 16, 20,0.78)'; ctx.fill();
          }
          if (isPeak) {
            hexPath(ctx, p.x, p.y, r + 4.5);
            ctx.strokeStyle = 'rgba(230, 181, 111,0.6)'; ctx.lineWidth = 1; ctx.stroke();
          }
          if (hovered) {
            hexPath(ctx, p.x, p.y, r + 7);
            ctx.strokeStyle = '#E8EDF2'; ctx.lineWidth = 1.2; ctx.stroke();
          }
        } else {
          ctx.beginPath(); ctx.arc(p.x, p.y, r, 0, Math.PI * 2);
          ctx.fillStyle = '#232A32'; ctx.fill();
        }
      }
    }
    this._lay = lay;

    // Pulses (only while real ticks are arriving)
    if (this.pulses.length) {
      for (const pu of this.pulses) {
        if (pu.t < 0) continue;
        const head = pointOnPath(pu.pts, pu.t);
        const tail = pointOnPath(pu.pts, Math.max(0, pu.t - 0.10));
        ctx.strokeStyle = pu.color; ctx.globalAlpha = 0.45; ctx.lineWidth = 1.6;
        ctx.beginPath(); ctx.moveTo(tail.x, tail.y); ctx.lineTo(head.x, head.y); ctx.stroke();
        ctx.globalAlpha = 1;
        ctx.save();
        ctx.translate(head.x, head.y); ctx.rotate(Math.PI / 4);
        ctx.fillStyle = pu.color; ctx.fillRect(-2.4, -2.4, 4.8, 4.8);
        ctx.restore();
      }
    }
  }

  _drawEmpty() {
    const ctx = this.ctx, { w, h } = this;
    ctx.strokeStyle = COL.grid; ctx.lineWidth = 1;
    for (let x = 24; x < w; x += 24) { ctx.beginPath(); ctx.moveTo(x + 0.5, 0); ctx.lineTo(x + 0.5, h); ctx.stroke(); }
    for (let y = 24; y < h; y += 24) { ctx.beginPath(); ctx.moveTo(0, y + 0.5); ctx.lineTo(w, y + 0.5); ctx.stroke(); }
    ctx.textAlign = 'center'; ctx.textBaseline = 'middle';
    ctx.fillStyle = '#8B96A2'; ctx.font = '600 12px "JetBrains Mono", ui-monospace, monospace';
    ctx.fillText('Waiting for first real checkpoint', w / 2, h / 2 - 10);
    ctx.fillStyle = '#67717C'; ctx.font = '10px "JetBrains Mono", ui-monospace, monospace';
    ctx.fillText('snapshots are read from real adapter weights as they are saved', w / 2, h / 2 + 12);
  }

  _move(e) {
    if (!this.nodes.length) return;
    const rect = this.canvas.getBoundingClientRect();
    const x = e.clientX - rect.left, y = e.clientY - rect.top;
    let best = null, bd = Infinity;
    for (const n of this.nodes) {
      if (!n.d) continue;
      const d = Math.hypot(n.x - x, n.y - y);
      if (d < n.r && d < bd) { bd = d; best = n; }
    }
    const key = best?.key || null;
    if (key !== this.hoverKey) { this.hoverKey = key; this.draw(); }
    if (!best || !this.tooltip) { if (this.tooltip) this.tooltip.hidden = true; return; }
    this.tooltip.innerHTML = `<div class="tt-head">L${best.layer} · ${MODULE_FULL[best.module]}</div>
      <div class="tt-row"><span>Δ norm (Frobenius)</span><b>${best.d.norm.toFixed(4)}</b></div>
      <div class="tt-row"><span>normalized</span><b>${(best.d.n * 100).toFixed(1)}%</b></div>`;
    this.tooltip.hidden = false;
    const left = best.x > this.w * 0.65 ? best.x - 200 : best.x + 18;
    this.tooltip.style.left = `${Math.max(6, left)}px`;
    this.tooltip.style.top = `${Math.max(6, best.y - 26)}px`;
  }

  // Called only on a real log tick / new real snapshot.
  pulse() {
    if (this.reduced || document.hidden) return;
    const lay = this._lay;
    if (!lay || !lay.layers.length) return;
    const { layers, pos, cols } = lay;
    const seed = ++this._pulseSeed;
    const rnd = (n) => (Math.sin(seed * 91.7 + n * 37.3) * 43758.5453) % 1;
    const abs = (n) => Math.abs(rnd(n));
    const now = performance.now();
    // Vertical flows along 4-5 module columns bottom → top
    const shuffled = [...cols].sort((a, b) => abs(a.charCodeAt(0) * 3.1) - abs(b.charCodeAt(0) * 2.7));
    shuffled.slice(0, 4).forEach((mod, i) => {
      const pts = layers.map(layer => pos.get(`${layer}:${mod}`));
      this.pulses.push({ pts, t: -0.12 * i, dur: 1350 + abs(i + 1) * 500, color: i === 0 ? COL.amber : COL.lime });
    });
    // One horizontal intra-layer spark across the attention or MLP chain
    const layer = layers[Math.floor(abs(1.7) * layers.length) % layers.length];
    const chain = abs(2.3) > 0.5 ? ['q', 'k', 'v', 'o'] : ['gate', 'up', 'down'];
    const hp = chain.map(m => pos.get(`${layer}:${m}`));
    this.pulses.push({ pts: hp, t: -0.25, dur: 900, color: COL.lime });
    this._startLoop(now);
  }

  _startLoop(now) {
    if (this._raf) return;
    this._lastFrame = 0;
    const tick = (ts) => {
      this._raf = null;
      if (document.hidden) { this.pulses = []; return; }
      if (ts - this._lastFrame < 1000 / 30) { this._raf = requestAnimationFrame(tick); return; }
      const dt = this._lastFrame ? Math.min(100, ts - this._lastFrame) : 16;
      this._lastFrame = ts;
      let alive = false;
      for (const p of this.pulses) {
        p.t += dt / p.dur;
        if (p.t < 1.08) alive = true;
      }
      this.pulses = this.pulses.filter(p => p.t < 1.08);
      this.draw();
      if (alive) this._raf = requestAnimationFrame(tick);
    };
    this._raf = requestAnimationFrame(tick);
  }

  _stopLoop() {
    if (this._raf) cancelAnimationFrame(this._raf);
    this._raf = null;
  }

  destroy() {
    this._stopLoop();
    this.pulses = [];
    this.ro?.disconnect();
    this.canvas.removeEventListener('mousemove', this._onMove);
    this.canvas.removeEventListener('mouseleave', this._onLeave);
    document.removeEventListener('visibilitychange', this._onVis);
  }
}

export function pickProbSnapshot(brain, step) {
  const snaps = (brain?.snapshots || []).filter(s => s.probs && s.probs.length);
  if (!snaps.length) return null;
  const before = snaps.filter(s => s.step <= step);
  return before.length ? before[before.length - 1] : snaps[0];
}

export function confidenceStripHtml(brain, snap) {
  const base = brain?.base_probs;
  const probSnap = snap ? pickProbSnapshot(brain, snap.step) : null;
  if (!base || !probSnap) {
    return `<div class="conf-empty">Next-token probabilities are measured on real forward passes at checkpoint steps. Waiting for the first probed checkpoint…</div>`;
  }
  const adapter = probSnap.probs;
  const row = (label, cls, items) => `
    <div class="prob-row ${cls}">
      <div class="prob-label"><span class="prob-tag">${label}</span><span class="prob-sub">${cls === 'base' ? 'base model' : '+ adapter'}</span></div>
      <div class="prob-tokens">
        ${items.map(p => `<div class="prob-token" title="${(p.prob * 100).toFixed(2)}%">
          <div class="prob-top"><span class="tok">${escapeTok(p.token)}</span><span class="pct">${(p.prob * 100).toFixed(1)}%</span></div>
          <div class="prob-bar"><span style="width:${Math.max(1.5, Math.min(100, p.prob * 100)).toFixed(1)}%"></span></div>
        </div>`).join('')}
      </div>
    </div>`;
  return `<div class="conf-head">
      <div><span class="mono-label">Confidence strip</span><span class="conf-probe">“${escapeTok(brain.probe_prompt || '')}”</span></div>
      <span class="mono-tag">top-5 next-token · step ${probSnap.step}${probSnap.step !== snap.step ? ` (latest probed)` : ''}</span>
    </div>
    ${row('Base', 'base', base)}
    ${row('Adapter', 'adapter', adapter)}`;
}

function escapeTok(s) {
  return String(s ?? '').replaceAll('&', '&amp;').replaceAll('<', '&lt;').replaceAll('>', '&gt;').replaceAll('"', '&quot;');
}

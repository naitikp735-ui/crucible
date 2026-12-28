// Loss chart (canvas) + loss sparkline (SVG). Real numbers only — no synthetic points.
// Draws raw training loss and a moving-average smoothed line, plus validation loss.

function cssColor(name, fallback) {
  try {
    const v = getComputedStyle(document.documentElement).getPropertyValue(name).trim();
    return v || fallback;
  } catch { return fallback; }
}

function rgba(hex, a) {
  const h = String(hex || '').replace('#', '');
  if (h.length !== 6) return `rgba(131,156,178,${a})`;
  return `rgba(${parseInt(h.slice(0, 2), 16)},${parseInt(h.slice(2, 4), 16)},${parseInt(h.slice(4, 6), 16)},${a})`;
}

function themeColors() {
  const panel = cssColor('--panel', '#ffffff');
  const info = cssColor('--info', '#839cb2');
  const warn = cssColor('--warn', '#a8927c');
  const text2 = cssColor('--text-2', '#666666');
  const rule = cssColor('--rule', '#cccccc');
  return {
    bg: panel,
    grid: rgba(rule, 0.35),
    gridStrong: rgba(rule, 0.7),
    axis: text2,
    text: text2,
    train: info,
    smooth: cssColor('--text', '#000000'),
    valid: warn,
    crosshair: rgba(text2, 0.45),
    pointFill: panel,
  };
}

export function smoothSeries(points, alpha = 0.25) {
  // Exponential moving average over the real logged points.
  const out = [];
  let ema = null;
  for (const p of points || []) {
    if (!Array.isArray(p) || !isFinite(p[1])) continue;
    const v = Number(p[1]);
    ema = ema === null ? v : alpha * v + (1 - alpha) * ema;
    out.push([Number(p[0]), ema]);
  }
  return out;
}

function niceCeil(v) {
  if (!isFinite(v) || v <= 0) return 1;
  const exp = Math.floor(Math.log10(v));
  const f = v / 10 ** exp;
  const nf = f <= 1 ? 1 : f <= 2 ? 2 : f <= 2.5 ? 2.5 : f <= 5 ? 5 : 10;
  return nf * 10 ** exp;
}

function fmtTick(v) {
  if (Math.abs(v) >= 100 || Number.isInteger(v)) return String(Math.round(v * 10) / 10);
  return v.toFixed(v < 1 ? 2 : 1);
}

export class LossChart {
  constructor(canvas, tooltipEl) {
    this.canvas = canvas;
    this.tooltip = tooltipEl;
    this.ctx = canvas.getContext('2d');
    this.train = [];
    this.valid = [];
    this.hoverX = null;
    this.w = 600;
    this.h = 280;
    this.pad = { l: 46, r: 16, t: 16, b: 30 };
    this._onMove = e => this._move(e);
    this._onLeave = () => { this.hoverX = null; if (this.tooltip) this.tooltip.hidden = true; this.draw(); };
    this._onTheme = () => this.draw();
    canvas.addEventListener('mousemove', this._onMove);
    canvas.addEventListener('mouseleave', this._onLeave);
    this.mq = window.matchMedia('(prefers-color-scheme: dark)');
    this.mq.addEventListener?.('change', this._onTheme);
    this.ro = new ResizeObserver(() => this.resize());
    this.ro.observe(canvas.parentElement);
    this.resize();
  }

  resize() {
    const parent = this.canvas.parentElement;
    if (!parent) return;
    const rect = parent.getBoundingClientRect();
    const w = Math.max(280, Math.round(rect.width));
    const h = Math.max(220, Math.round(rect.height || 280));
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    this.w = w; this.h = h;
    this.canvas.width = Math.round(w * dpr);
    this.canvas.height = Math.round(h * dpr);
    this.canvas.style.width = `${w}px`;
    this.canvas.style.height = `${h}px`;
    this.ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    this.draw();
  }

  setData(train, valid) {
    this.train = (train || []).filter(p => Array.isArray(p) && isFinite(p[1]));
    this.valid = (valid || []).filter(p => Array.isArray(p) && isFinite(p[1]));
    this.draw();
  }

  _scales() {
    const pts = [...this.train, ...this.valid];
    const losses = pts.map(p => Number(p[1]));
    let yMin = Math.min(...losses);
    let yMax = Math.max(...losses);
    if (yMax - yMin < 0.25) { yMax += 0.2; yMin = Math.max(0, yMin - 0.2); }
    const padY = (yMax - yMin) * 0.12;
    yMax += padY; yMin = Math.max(0, yMin - padY);
    yMax = niceCeil(yMax);
    const iters = pts.map(p => Number(p[0]));
    const xMin = 0;
    const xMax = Math.max(1, Math.max(...iters));
    const { l, r, t, b } = this.pad;
    return {
      xMin, xMax, yMin, yMax,
      X: x => l + ((x - xMin) / (xMax - xMin)) * (this.w - l - r),
      Y: y => t + (1 - (y - yMin) / (yMax - yMin)) * (this.h - t - b),
    };
  }

  _move(e) {
    const rect = this.canvas.getBoundingClientRect();
    this.hoverX = e.clientX - rect.left;
    this.draw();
    this._tooltipAt();
  }

  _tooltipAt() {
    if (!this.tooltip || this.hoverX === null) return;
    const pts = [...this.train, ...this.valid];
    if (!pts.length) { this.tooltip.hidden = true; return; }
    const s = this._scales();
    const iters = [...new Set(pts.map(p => Number(p[0])))].sort((a, b) => a - b);
    let best = iters[0], bestD = Infinity;
    for (const it of iters) {
      const d = Math.abs(s.X(it) - this.hoverX);
      if (d < bestD) { bestD = d; best = it; }
    }
    const nearest = (arr) => {
      let pick = null, pd = Infinity;
      for (const p of arr) {
        const d = Math.abs(Number(p[0]) - best);
        if (d < pd) { pd = d; pick = p; }
      }
      return pick && pd <= Math.max(1, s.xMax * 0.06) ? pick : null;
    };
    const tr = nearest(this.train), va = nearest(this.valid), sm = nearest(smoothSeries(this.train));
    if (!tr && !va) { this.tooltip.hidden = true; return; }
    const c = themeColors();
    const px = s.X(best);
    const leftSide = px > this.w * 0.62;
    this.tooltip.innerHTML = `<div class="tt-head">ITER ${best}</div>
      ${tr ? `<div class="tt-row"><span class="tt-dot" style="background:${c.train}"></span><span>train loss</span><b>${Number(tr[1]).toFixed(3)}</b></div>` : ''}
      ${sm ? `<div class="tt-row"><span class="tt-dot" style="background:${c.smooth}"></span><span>smoothed</span><b>${Number(sm[1]).toFixed(3)}</b></div>` : ''}
      ${va ? `<div class="tt-row"><span class="tt-dot" style="background:${c.valid}"></span><span>valid loss</span><b>${Number(va[1]).toFixed(3)}</b></div>` : ''}`;
    this.tooltip.hidden = false;
    this.tooltip.style.left = `${Math.max(4, leftSide ? px - 158 : px + 14)}px`;
    this.tooltip.style.top = '12px';
  }

  draw() {
    const { ctx, w, h } = this;
    if (!ctx) return;
    const C = themeColors();
    const mono = '10px ui-monospace, "IBM Plex Mono", monospace';
    ctx.clearRect(0, 0, w, h);
    ctx.fillStyle = C.bg;
    ctx.fillRect(0, 0, w, h);
    const { l, r, t, b } = this.pad;
    const plotW = w - l - r, plotH = h - t - b;

    if (!this.train.length && !this.valid.length) {
      ctx.strokeStyle = C.grid; ctx.lineWidth = 1;
      for (let i = 0; i <= 4; i++) {
        const y = t + (plotH * i) / 4;
        ctx.beginPath(); ctx.moveTo(l, y + 0.5); ctx.lineTo(w - r, y + 0.5); ctx.stroke();
      }
      for (let i = 0; i <= 6; i++) {
        const x = l + (plotW * i) / 6;
        ctx.beginPath(); ctx.moveTo(x + 0.5, t); ctx.lineTo(x + 0.5, h - b); ctx.stroke();
      }
      ctx.fillStyle = C.text;
      ctx.font = `500 ${mono}`;
      ctx.textAlign = 'center'; ctx.textBaseline = 'middle';
      ctx.fillText('Waiting for first log tick…', l + plotW / 2, t + plotH / 2);
      ctx.textAlign = 'left';
      return;
    }

    const s = this._scales();
    const yTicks = 4;
    ctx.font = mono;
    ctx.textBaseline = 'middle';
    for (let i = 0; i <= yTicks; i++) {
      const val = s.yMin + ((s.yMax - s.yMin) * i) / yTicks;
      const y = s.Y(val);
      ctx.strokeStyle = i === 0 ? C.gridStrong : C.grid;
      ctx.beginPath(); ctx.moveTo(l, Math.round(y) + 0.5); ctx.lineTo(w - r, Math.round(y) + 0.5); ctx.stroke();
      ctx.fillStyle = C.axis; ctx.textAlign = 'right';
      ctx.fillText(fmtTick(val), l - 8, y);
    }
    const xTicks = Math.min(8, Math.max(2, Math.floor(plotW / 70)));
    ctx.textAlign = 'center'; ctx.textBaseline = 'top';
    for (let i = 0; i <= xTicks; i++) {
      const val = s.xMin + ((s.xMax - s.xMin) * i) / xTicks;
      const x = s.X(val);
      ctx.strokeStyle = C.grid;
      ctx.beginPath(); ctx.moveTo(Math.round(x) + 0.5, t); ctx.lineTo(Math.round(x) + 0.5, h - b); ctx.stroke();
      ctx.fillStyle = C.axis;
      ctx.fillText(String(Math.round(val)), x, h - b + 9);
    }
    ctx.fillStyle = C.axis; ctx.textAlign = 'left';
    ctx.fillText('Iteration', l, h - 12);

    if (this.train.length) {
      // Raw train line (light) + area.
      const grad = ctx.createLinearGradient(0, t, 0, h - b);
      grad.addColorStop(0, rgba(C.train, 0.18));
      grad.addColorStop(1, rgba(C.train, 0));
      ctx.beginPath();
      this.train.forEach((p, i) => {
        const x = s.X(Number(p[0])), y = s.Y(Number(p[1]));
        if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
      });
      ctx.lineTo(s.X(Number(this.train[this.train.length - 1][0])), h - b);
      ctx.lineTo(s.X(Number(this.train[0][0])), h - b);
      ctx.closePath();
      ctx.fillStyle = grad; ctx.fill();

      ctx.beginPath();
      this.train.forEach((p, i) => {
        const x = s.X(Number(p[0])), y = s.Y(Number(p[1]));
        if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
      });
      ctx.strokeStyle = C.train; ctx.lineWidth = 1.3; ctx.globalAlpha = 0.55;
      ctx.lineJoin = 'round'; ctx.lineCap = 'round'; ctx.stroke();
      ctx.globalAlpha = 1;

      // Smoothed line.
      const sm = smoothSeries(this.train);
      if (sm.length > 1) {
        ctx.beginPath();
        sm.forEach((p, i) => {
          const x = s.X(Number(p[0])), y = s.Y(Number(p[1]));
          if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
        });
        ctx.strokeStyle = C.smooth; ctx.lineWidth = 2.2; ctx.lineJoin = 'round'; ctx.lineCap = 'round'; ctx.stroke();
      }

      // Current value marker.
      const last = this.train[this.train.length - 1];
      const lx = s.X(Number(last[0])), ly = s.Y(Number(last[1]));
      ctx.strokeStyle = C.grid; ctx.setLineDash([3, 4]); ctx.lineWidth = 1;
      ctx.beginPath(); ctx.moveTo(lx + 0.5, t); ctx.lineTo(lx + 0.5, h - b); ctx.stroke();
      ctx.setLineDash([]);
      ctx.beginPath(); ctx.arc(lx, ly, 3.8, 0, Math.PI * 2);
      ctx.fillStyle = C.pointFill; ctx.fill();
      ctx.strokeStyle = C.train; ctx.lineWidth = 2; ctx.stroke();
    }

    if (this.valid.length) {
      if (this.valid.length > 1) {
        ctx.beginPath();
        this.valid.forEach((p, i) => {
          const x = s.X(Number(p[0])), y = s.Y(Number(p[1]));
          if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
        });
        ctx.strokeStyle = C.valid; ctx.lineWidth = 1.8; ctx.lineJoin = 'round'; ctx.setLineDash([5, 4]); ctx.stroke();
        ctx.setLineDash([]);
      }
      for (const p of this.valid) {
        const x = s.X(Number(p[0])), y = s.Y(Number(p[1]));
        ctx.beginPath(); ctx.arc(x, y, 3.4, 0, Math.PI * 2);
        ctx.fillStyle = C.pointFill; ctx.fill();
        ctx.strokeStyle = C.valid; ctx.lineWidth = 1.8; ctx.stroke();
      }
    }

    if (this.hoverX !== null && this.hoverX >= l && this.hoverX <= w - r) {
      const pts = [...this.train, ...this.valid];
      const iters = [...new Set(pts.map(p => Number(p[0])))];
      let best = iters[0], bestD = Infinity;
      for (const it of iters) {
        const d = Math.abs(s.X(it) - this.hoverX);
        if (d < bestD) { bestD = d; best = it; }
      }
      const px = s.X(best);
      ctx.strokeStyle = C.crosshair; ctx.lineWidth = 1;
      ctx.beginPath(); ctx.moveTo(Math.round(px) + 0.5, t); ctx.lineTo(Math.round(px) + 0.5, h - b); ctx.stroke();
    }
  }

  destroy() {
    this.ro?.disconnect();
    this.mq?.removeEventListener?.('change', this._onTheme);
    this.canvas.removeEventListener('mousemove', this._onMove);
    this.canvas.removeEventListener('mouseleave', this._onLeave);
  }
}

export function sparklineSvg(points, { width = 240, height = 54, stroke = 'var(--info)' } = {}) {
  const pts = (points || []).filter(p => Array.isArray(p) && isFinite(p[1]));
  if (pts.length < 2) {
    return `<svg class="spark" viewBox="0 0 ${width} ${height}" width="${width}" height="${height}" role="img" aria-label="No loss history yet">
      <line x1="2" y1="${height / 2}" x2="${width - 2}" y2="${height / 2}" stroke="var(--line)" stroke-width="1" stroke-dasharray="3 4"/>
    </svg>`;
  }
  const xs = pts.map(p => Number(p[0])), ys = pts.map(p => Number(p[1]));
  const xMin = Math.min(...xs), xMax = Math.max(...xs) || 1;
  let yMin = Math.min(...ys), yMax = Math.max(...ys);
  if (yMax - yMin < 0.05) { yMax += 0.1; yMin = Math.max(0, yMin - 0.1); }
  const pad = 4;
  const X = x => pad + ((x - xMin) / (xMax - xMin || 1)) * (width - pad * 2);
  const Y = y => pad + (1 - (y - yMin) / (yMax - yMin)) * (height - pad * 2);
  const line = arr => arr.map((p, i) => `${i === 0 ? 'M' : 'L'}${X(Number(p[0])).toFixed(1)},${Y(Number(p[1])).toFixed(1)}`).join(' ');
  const sm = smoothSeries(pts);
  const d = line(pts);
  const ds = line(sm);
  const area = `${d} L${X(Number(pts[pts.length - 1][0])).toFixed(1)},${height - pad} L${X(Number(pts[0][0])).toFixed(1)},${height - pad} Z`;
  const last = pts[pts.length - 1];
  return `<svg class="spark" viewBox="0 0 ${width} ${height}" width="${width}" height="${height}" role="img" aria-label="Loss curve from ${ys[0].toFixed(3)} to ${ys[ys.length - 1].toFixed(3)}">
    <path d="${area}" fill="${stroke}" opacity="0.10"/>
    <path d="${d}" fill="none" stroke="${stroke}" stroke-width="1" opacity="0.45" stroke-linejoin="round" stroke-linecap="round"/>
    <path d="${ds}" fill="none" stroke="${stroke}" stroke-width="1.8" stroke-linejoin="round" stroke-linecap="round"/>
    <circle cx="${X(Number(last[0])).toFixed(1)}" cy="${Y(Number(last[1])).toFixed(1)}" r="2.4" fill="${stroke}"/>
  </svg>`;
}

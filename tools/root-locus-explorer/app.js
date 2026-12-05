(function () {
  'use strict';

  /* ===== Complex arithmetic helpers ===== */
  function cAdd(a, b) { return { r: a.r + b.r, i: a.i + b.i }; }
  function cSub(a, b) { return { r: a.r - b.r, i: a.i - b.i }; }
  function cMul(a, b) { return { r: a.r * b.r - a.i * b.i, i: a.r * b.i + a.i * b.r }; }
  function cDiv(a, b) {
    var d = b.r * b.r + b.i * b.i;
    if (d < 1e-30) return { r: 0, i: 0 };
    return { r: (a.r * b.r + a.i * b.i) / d, i: (a.i * b.r - a.r * b.i) / d };
  }
  function cAbs(a) { return Math.hypot(a.r, a.i); }

  /* ===== Polynomial utilities (descending powers of s) ===== */
  function trimPoly(p) {
    var i = 0;
    while (i < p.length - 1 && Math.abs(p[i]) < 1e-12) i++;
    return p.slice(i);
  }

  function parseCoeffs(str) {
    var cleaned = (str || '').trim().replace(/[,;]+/g, ' ');
    if (!cleaned) return null;
    var parts = cleaned.split(/\s+/);
    var out = [];
    for (var i = 0; i < parts.length; i++) {
      var v = Number(parts[i]);
      if (!Number.isFinite(v)) return null;
      out.push(v);
    }
    return trimPoly(out);
  }

  function polyEvalC(p, z) {
    var res = { r: p[0], i: 0 };
    for (var i = 1; i < p.length; i++) {
      res = cAdd(cMul(res, z), { r: p[i], i: 0 });
    }
    return res;
  }

  function polyEvalR(p, x) {
    var res = p[0];
    for (var i = 1; i < p.length; i++) res = res * x + p[i];
    return res;
  }

  function polyDeriv(p) {
    var n = p.length - 1;
    if (n <= 0) return [0];
    var d = [];
    for (var i = 0; i < n; i++) d.push(p[i] * (n - i));
    return trimPoly(d);
  }

  function polyMul(a, b) {
    var res = new Array(a.length + b.length - 1).fill(0);
    for (var i = 0; i < a.length; i++) {
      for (var j = 0; j < b.length; j++) res[i + j] += a[i] * b[j];
    }
    return trimPoly(res);
  }

  function polySub(a, b) {
    var n = Math.max(a.length, b.length);
    var res = new Array(n).fill(0);
    for (var i = 0; i < a.length; i++) res[n - a.length + i] += a[i];
    for (var j = 0; j < b.length; j++) res[n - b.length + j] -= b[j];
    return trimPoly(res);
  }

  function polyAddScaled(den, num, K) {
    var n = Math.max(den.length, num.length);
    var res = new Array(n).fill(0);
    for (var i = 0; i < den.length; i++) res[n - den.length + i] += den[i];
    for (var j = 0; j < num.length; j++) res[n - num.length + j] += K * num[j];
    return trimPoly(res);
  }

  /* Aberth-Ehrlich complex polynomial root solver */
  function polyRoots(rawP, seedRoots) {
    var p = trimPoly(rawP);
    var deg = p.length - 1;
    if (deg <= 0) return [];
    var lead = p[0];
    var monic = p.map(function (c) { return c / lead; });

    if (deg === 1) return [{ r: -monic[1], i: 0 }];
    if (deg === 2) {
      var b = monic[1], c = monic[2];
      var disc = b * b - 4 * c;
      if (disc >= 0) {
        var sq = Math.sqrt(disc);
        return [{ r: (-b + sq) / 2, i: 0 }, { r: (-b - sq) / 2, i: 0 }];
      }
      var s = Math.sqrt(-disc) / 2;
      return [{ r: -b / 2, i: s }, { r: -b / 2, i: -s }];
    }

    var dp = polyDeriv(monic);
    var maxCoeff = 0;
    for (var k = 1; k < monic.length; k++) maxCoeff = Math.max(maxCoeff, Math.abs(monic[k]));
    var radius = 1 + maxCoeff;
    var roots = [];

    if (seedRoots && seedRoots.length === deg) {
      for (var sIdx = 0; sIdx < deg; sIdx++) {
        // Tiny deterministic jitter avoids stalling at exact repeated roots
        roots.push({
          r: seedRoots[sIdx].r + 1e-6 * Math.cos(1.3 * sIdx + 0.4),
          i: seedRoots[sIdx].i + 1e-6 * Math.sin(1.3 * sIdx + 0.4)
        });
      }
    } else {
      for (var m = 0; m < deg; m++) {
        var angle = (2 * Math.PI * m) / deg + 0.17;
        roots.push({ r: radius * Math.cos(angle), i: radius * Math.sin(angle) });
      }
    }

    for (var iter = 0; iter < 140; iter++) {
      var maxStep = 0;
      for (var i = 0; i < deg; i++) {
        var zi = roots[i];
        var pz = polyEvalC(monic, zi);
        if (cAbs(pz) < 1e-13) continue;
        var dpz = polyEvalC(dp, zi);
        if (cAbs(dpz) < 1e-14) {
          roots[i] = { r: zi.r + 1e-4 * Math.cos(i + iter), i: zi.i + 1e-4 * Math.sin(i + iter) };
          continue;
        }
        var newton = cDiv(pz, dpz);
        var sum = { r: 0, i: 0 };
        for (var j = 0; j < deg; j++) {
          if (i === j) continue;
          var diff = cSub(zi, roots[j]);
          if (cAbs(diff) > 1e-14) sum = cAdd(sum, cDiv({ r: 1, i: 0 }, diff));
        }
        var denom = cSub({ r: 1, i: 0 }, cMul(newton, sum));
        var w = cDiv(newton, denom);
        roots[i] = cSub(zi, w);
        var step = cAbs(w);
        if (step > maxStep) maxStep = step;
      }
      if (maxStep < 1e-11) break;
    }

    for (var rIdx = 0; rIdx < roots.length; rIdx++) {
      if (Math.abs(roots[rIdx].i) < 1e-7) roots[rIdx].i = 0;
    }
    return roots;
  }

  /* Match new roots to previous branch order via greedy min-distance assignment */
  function matchBranches(prev, curr) {
    var n = prev.length;
    if (curr.length !== n) return curr;
    var used = new Array(n).fill(false);
    var out = new Array(n);
    var pairs = [];
    for (var i = 0; i < n; i++) {
      for (var j = 0; j < n; j++) {
        pairs.push({ i: i, j: j, d: Math.hypot(prev[i].r - curr[j].r, prev[i].i - curr[j].i) });
      }
    }
    pairs.sort(function (a, b) { return a.d - b.d; });
    var assigned = new Array(n).fill(false);
    for (var p = 0; p < pairs.length; p++) {
      var pr = pairs[p];
      if (!assigned[pr.i] && !used[pr.j]) {
        out[pr.i] = curr[pr.j];
        assigned[pr.i] = true;
        used[pr.j] = true;
      }
    }
    return out;
  }

  function formatPoly(p) {
    var n = p.length - 1;
    var terms = [];
    for (var i = 0; i < p.length; i++) {
      var c = p[i];
      if (Math.abs(c) < 1e-10) continue;
      var pow = n - i;
      var sign = c < 0 ? '−' : '+';
      var mag = Math.abs(c);
      var coeffStr = (Math.abs(mag - 1) < 1e-9 && pow > 0) ? '' : (Number.isInteger(mag) ? String(mag) : mag.toFixed(2).replace(/\.?0+$/, ''));
      var varStr = pow === 0 ? '' : (pow === 1 ? 's' : 's^' + pow);
      if (terms.length === 0) {
        terms.push((c < 0 ? '−' : '') + coeffStr + varStr);
      } else {
        terms.push(' ' + sign + ' ' + coeffStr + varStr);
      }
    }
    return terms.length ? terms.join('') : '0';
  }

  /* ===== State ===== */
  var state = {
    num: [1],
    den: [1, 2, 0],
    K: 2,
    kMax: 60,
    poles: [],
    zeros: [],
    breakaways: [],
    asymptotes: null,
    branches: [], // array of branches, each [{r, i, K}, ...]
    clPoles: [],
    bounds: { xMin: -6, xMax: 2, yMax: 4 }
  };

  /* ===== DOM elements ===== */
  var numInput = document.getElementById('num-input');
  var denInput = document.getElementById('den-input');
  var kSlider = document.getElementById('k-slider');
  var kNumber = document.getElementById('k-number');
  var chkAsymptotes = document.getElementById('chk-asymptotes');
  var chkZeta = document.getElementById('chk-zeta');
  var chkBreakaway = document.getElementById('chk-breakaway');
  var tfDisplay = document.getElementById('tf-display');
  var msgBox = document.getElementById('msg-box');
  var hoverReadout = document.getElementById('hover-readout');
  var polesReadout = document.getElementById('poles-readout');
  var rlCanvas = document.getElementById('rl-canvas');
  var stepCanvas = document.getElementById('step-canvas');

  /* ===== Root locus geometry computation ===== */
  function computeLocus() {
    var num = state.num;
    var den = state.den;
    var n = den.length - 1;
    var m = num.length - 1;

    state.poles = polyRoots(den);
    state.zeros = m > 0 ? polyRoots(num) : [];

    // Breakaway / break-in points: roots of N'(s)D(s) - N(s)D'(s) = 0 with K = -D(s)/N(s) > 0
    var dN = polyDeriv(num);
    var dD = polyDeriv(den);
    var brkPoly = polySub(polyMul(dN, den), polyMul(num, dD));
    var brkCand = polyRoots(brkPoly);
    var breakaways = [];
    for (var b = 0; b < brkCand.length; b++) {
      var z = brkCand[b];
      var nz = polyEvalC(num, z);
      if (cAbs(nz) < 1e-10) continue;
      var dz = polyEvalC(den, z);
      var kVal = cDiv({ r: -dz.r, i: -dz.i }, nz);
      if (Math.abs(kVal.i) < 1e-3 && kVal.r > 1e-6 && Number.isFinite(kVal.r)) {
        breakaways.push({ r: z.r, i: z.i, K: kVal.r });
      }
    }
    state.breakaways = breakaways;

    // Asymptotes
    var excess = n - m;
    if (excess > 0) {
      var sumP = 0, sumZ = 0;
      for (var i = 0; i < state.poles.length; i++) sumP += state.poles[i].r;
      for (var j = 0; j < state.zeros.length; j++) sumZ += state.zeros[j].r;
      var sigmaA = (sumP - sumZ) / excess;
      var angles = [];
      var signFactor = (num[0] / den[0]) >= 0 ? 1 : 0; // standard 180 deg vs 0 deg locus
      for (var a = 0; a < excess; a++) {
        angles.push(((2 * a + signFactor) * Math.PI) / excess);
      }
      state.asymptotes = { sigma: sigmaA, angles: angles, excess: excess };
    } else {
      state.asymptotes = null;
    }

    // Build adaptive K grid
    var refScale = 1;
    for (var pi = 0; pi < state.poles.length; pi++) refScale = Math.max(refScale, cAbs(state.poles[pi]));
    for (var zi = 0; zi < state.zeros.length; zi++) refScale = Math.max(refScale, cAbs(state.zeros[zi]));
    var kMaxBase = Math.max(50, Math.pow(refScale + 2, Math.max(1, excess)) * 4);
    for (var bi = 0; bi < breakaways.length; bi++) {
      kMaxBase = Math.max(kMaxBase, breakaways[bi].K * 8);
    }
    state.kMax = Math.min(2000, Math.max(40, kMaxBase));

    var kList = [0];
    var steps = 220;
    for (var s = 1; s <= steps; s++) {
      var u = s / steps;
      var kv = state.kMax * Math.pow(u, 3.2);
      kList.push(kv);
    }
    for (var bk = 0; bk < breakaways.length; bk++) {
      var kb = breakaways[bk].K;
      if (kb > 0 && kb < state.kMax) {
        kList.push(kb * 0.96, kb * 0.99, kb, kb * 1.01, kb * 1.04);
      }
    }
    kList.sort(function (a, b) { return a - b; });

    var branches = [];
    for (var br = 0; br < n; br++) branches.push([]);

    var prev = state.poles.slice();
    for (var idx = 0; idx < kList.length; idx++) {
      var K = kList[idx];
      var charPoly = polyAddScaled(den, num, K);
      var rts = (idx === 0) ? state.poles.slice() : polyRoots(charPoly, prev);
      if (idx > 0 && rts.length === n) {
        rts = matchBranches(prev, rts);
      }
      if (rts.length === n) {
        for (var bIdx = 0; bIdx < n; bIdx++) {
          branches[bIdx].push({ r: rts[bIdx].r, i: rts[bIdx].i, K: K });
        }
        prev = rts;
      }
    }
    state.branches = branches;

    // Determine nice s-plane view bounds around poles, zeros, breakaways, centroid
    var xs = [-1, 1], ys = [2];
    state.poles.forEach(function (p) { xs.push(p.r); ys.push(Math.abs(p.i)); });
    state.zeros.forEach(function (z) { xs.push(z.r); ys.push(Math.abs(z.i)); });
    breakaways.forEach(function (bkPt) { xs.push(bkPt.r); ys.push(Math.abs(bkPt.i)); });
    if (state.asymptotes && Number.isFinite(state.asymptotes.sigma)) xs.push(state.asymptotes.sigma);

    var minX = Math.min.apply(null, xs);
    var maxX = Math.max.apply(null, xs);
    var maxY = Math.max.apply(null, ys);
    var span = Math.max(4, maxX - minX, maxY * 2);
    state.bounds = {
      xMin: Math.min(minX - span * 0.55, -2.5),
      xMax: Math.max(maxX + span * 0.45, 2.0),
      yMax: Math.max(maxY + span * 0.5, span * 0.55, 2.5)
    };
  }

  /* ===== Closed-loop step response via RK4 ===== */
  function simulateStep(num, den, K) {
    var clDen = polyAddScaled(den, num, K);
    var clNum = num.map(function (c) { return c * K; });
    var n = clDen.length - 1;
    if (n <= 0) return { t: [0, 1], y: [0, 0], stable: true };

    var lead = clDen[0];
    var a = clDen.map(function (c) { return c / lead; });
    var bPad = new Array(n + 1).fill(0);
    for (var i = 0; i < clNum.length; i++) {
      var pos = n + 1 - clNum.length + i;
      if (pos >= 0 && pos <= n) bPad[pos] = clNum[i] / lead;
    }
    var D = bPad[0];
    var cVec = new Array(n);
    for (var j = 0; j < n; j++) cVec[j] = bPad[n - j] - a[n - j] * D;

    // Choose simulation horizon from closed-loop poles
    var poles = state.clPoles;
    var maxReal = -Infinity, minSlow = Infinity, maxMag = 0.5;
    for (var p = 0; p < poles.length; p++) {
      maxReal = Math.max(maxReal, poles[p].r);
      maxMag = Math.max(maxMag, cAbs(poles[p]));
      if (poles[p].r < -1e-4) minSlow = Math.min(minSlow, Math.abs(poles[p].r));
    }
    var tEnd = 10;
    if (maxReal > 0.05) {
      tEnd = Math.min(12, Math.max(2, 4.5 / maxReal));
    } else if (Number.isFinite(minSlow) && minSlow > 0) {
      tEnd = Math.min(35, Math.max(3, 7.5 / minSlow));
    }

    var steps = Math.min(1600, Math.max(400, Math.ceil(tEnd * maxMag * 18)));
    var dt = tEnd / steps;
    var x = new Array(n).fill(0);

    function deriv(xv) {
      var dx = new Array(n);
      for (var k = 0; k < n - 1; k++) dx[k] = xv[k + 1];
      var last = 1; // unit step input u = 1
      for (var k2 = 0; k2 < n; k2++) last -= a[n - k2] * xv[k2];
      dx[n - 1] = last;
      return dx;
    }

    function output(xv) {
      var y = D;
      for (var k = 0; k < n; k++) y += cVec[k] * xv[k];
      return y;
    }

    var tArr = [0], yArr = [output(x)];
    for (var s = 1; s <= steps; s++) {
      var k1 = deriv(x);
      var x2 = x.map(function (v, idx) { return v + 0.5 * dt * k1[idx]; });
      var k2 = deriv(x2);
      var x3 = x.map(function (v, idx) { return v + 0.5 * dt * k2[idx]; });
      var k3 = deriv(x3);
      var x4 = x.map(function (v, idx) { return v + dt * k3[idx]; });
      var k4 = deriv(x4);
      for (var idx2 = 0; idx2 < n; idx2++) {
        x[idx2] += (dt / 6) * (k1[idx2] + 2 * k2[idx2] + 2 * k3[idx2] + k4[idx2]);
      }
      var yv = output(x);
      if (!Number.isFinite(yv) || Math.abs(yv) > 1e5) {
        tArr.push(s * dt);
        yArr.push(Math.sign(yv || 1) * 1e5);
        break;
      }
      tArr.push(s * dt);
      yArr.push(yv);
    }
    return { t: tArr, y: yArr };
  }

  /* ===== Canvas helpers ===== */
  function setupCanvas(canvas) {
    var dpr = window.devicePixelRatio || 1;
    var rect = canvas.getBoundingClientRect();
    var w = Math.max(100, Math.round(rect.width));
    var h = Math.max(100, Math.round(rect.height));
    if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
      canvas.width = Math.round(w * dpr);
      canvas.height = Math.round(h * dpr);
    }
    var ctx = canvas.getContext('2d');
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    return { ctx: ctx, w: w, h: h };
  }

  function makeRLMapper(w, h) {
    var pad = { l: 44, r: 16, t: 14, b: 30 };
    var pw = w - pad.l - pad.r;
    var ph = h - pad.t - pad.b;
    var b = state.bounds;
    // Equal aspect ratio in s-plane so damping angles are true!
    var xSpan = b.xMax - b.xMin;
    var ySpan = 2 * b.yMax;
    var scale = Math.min(pw / xSpan, ph / ySpan);
    var cx = (b.xMin + b.xMax) / 2;
    return {
      pad: pad, pw: pw, ph: ph, scale: scale, cx: cx,
      toX: function (re) { return pad.l + pw / 2 + (re - cx) * scale; },
      toY: function (im) { return pad.t + ph / 2 - im * scale; },
      fromX: function (px) { return cx + (px - pad.l - pw / 2) / scale; },
      fromY: function (py) { return -(py - pad.t - ph / 2) / scale; }
    };
  }

  var BRANCH_COLORS = ['#0f766e', '#2563eb', '#7c3aed', '#c2410c', '#0284c7', '#be185d'];

  function drawRootLocus() {
    var c = setupCanvas(rlCanvas);
    var ctx = c.ctx, w = c.w, h = c.h;
    ctx.clearRect(0, 0, w, h);

    var m = makeRLMapper(w, h);
    var pad = m.pad;
    var x0 = m.toX(0), y0 = m.toY(0);

    ctx.save();
    ctx.beginPath();
    ctx.rect(pad.l, pad.t, m.pw, m.ph);
    ctx.clip();

    // Subtle RHP tint
    if (x0 < pad.l + m.pw) {
      ctx.fillStyle = 'rgba(220, 38, 38, 0.04)';
      ctx.fillRect(Math.max(x0, pad.l), pad.t, pad.l + m.pw - Math.max(x0, pad.l), m.ph);
    }

    // Damping ratio zeta rays & natural frequency circles
    if (chkZeta.checked) {
      var zetas = [0.3, 0.5, 0.707, 0.866];
      var maxR = Math.hypot(m.pw, m.ph) / m.scale;
      ctx.strokeStyle = 'rgba(15, 118, 110, 0.14)';
      ctx.lineWidth = 1;
      ctx.setLineDash([3, 4]);
      zetas.forEach(function (z) {
        var ang = Math.acos(z);
        ctx.beginPath();
        ctx.moveTo(x0, y0);
        ctx.lineTo(m.toX(-maxR * Math.cos(ang)), m.toY(maxR * Math.sin(ang)));
        ctx.moveTo(x0, y0);
        ctx.lineTo(m.toX(-maxR * Math.cos(ang)), m.toY(-maxR * Math.sin(ang)));
        ctx.stroke();
      });
      var stepR = Math.pow(10, Math.floor(Math.log10(maxR / 4)));
      if (maxR / stepR > 10) stepR *= 2;
      for (var r = stepR; r < maxR; r += stepR) {
        ctx.beginPath();
        ctx.arc(x0, y0, r * m.scale, Math.PI / 2, 1.5 * Math.PI);
        ctx.stroke();
      }
      ctx.setLineDash([]);
      ctx.fillStyle = 'rgba(15, 118, 110, 0.55)';
      ctx.font = '10px "Source Sans 3", sans-serif';
      [0.5, 0.707].forEach(function (z) {
        var ang = Math.acos(z);
        var rad = (m.ph * 0.36) / m.scale;
        ctx.fillText('ζ=' + z, m.toX(-rad * Math.cos(ang)) + 3, m.toY(rad * Math.sin(ang)) - 2);
      });
    }

    // Axes
    ctx.strokeStyle = 'rgba(30, 36, 48, 0.25)';
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(pad.l, y0); ctx.lineTo(pad.l + m.pw, y0);
    ctx.moveTo(x0, pad.t); ctx.lineTo(x0, pad.t + m.ph);
    ctx.stroke();

    // Asymptotes
    if (chkAsymptotes.checked && state.asymptotes) {
      var asy = state.asymptotes;
      var big = Math.hypot(m.pw, m.ph) / m.scale * 1.5;
      ctx.strokeStyle = 'rgba(90, 98, 112, 0.45)';
      ctx.lineWidth = 1.1;
      ctx.setLineDash([5, 5]);
      asy.angles.forEach(function (ang) {
        ctx.beginPath();
        ctx.moveTo(m.toX(asy.sigma), m.toY(0));
        ctx.lineTo(m.toX(asy.sigma + big * Math.cos(ang)), m.toY(big * Math.sin(ang)));
        ctx.stroke();
      });
      ctx.setLineDash([]);
      ctx.fillStyle = 'rgba(90, 98, 112, 0.8)';
      ctx.beginPath();
      ctx.arc(m.toX(asy.sigma), m.toY(0), 3, 0, Math.PI * 2);
      ctx.fill();
    }

    // Root locus branches
    for (var b = 0; b < state.branches.length; b++) {
      var pts = state.branches[b];
      if (!pts.length) continue;
      ctx.strokeStyle = BRANCH_COLORS[b % BRANCH_COLORS.length];
      ctx.lineWidth = 2.2;
      ctx.beginPath();
      var started = false;
      for (var i = 0; i < pts.length; i++) {
        var px = m.toX(pts[i].r), py = m.toY(pts[i].i);
        if (!started) { ctx.moveTo(px, py); started = true; }
        else {
          var prevX = m.toX(pts[i - 1].r), prevY = m.toY(pts[i - 1].i);
          if (Math.hypot(px - prevX, py - prevY) > 65) ctx.moveTo(px, py);
          else ctx.lineTo(px, py);
        }
      }
      ctx.stroke();
    }

    // Breakaway / break-in points
    if (chkBreakaway.checked) {
      state.breakaways.forEach(function (bk) {
        var bx = m.toX(bk.r), by = m.toY(bk.i);
        ctx.fillStyle = '#d97706';
        ctx.strokeStyle = '#fff';
        ctx.lineWidth = 1.2;
        ctx.beginPath();
        ctx.moveTo(bx, by - 5.5); ctx.lineTo(bx + 5.5, by);
        ctx.lineTo(bx, by + 5.5); ctx.lineTo(bx - 5.5, by);
        ctx.closePath();
        ctx.fill(); ctx.stroke();
      });
    }

    // Open-loop poles (x)
    ctx.strokeStyle = '#1d4ed8';
    ctx.lineWidth = 2.2;
    state.poles.forEach(function (p) {
      var px = m.toX(p.r), py = m.toY(p.i), r = 5.5;
      ctx.beginPath();
      ctx.moveTo(px - r, py - r); ctx.lineTo(px + r, py + r);
      ctx.moveTo(px - r, py + r); ctx.lineTo(px + r, py - r);
      ctx.stroke();
    });

    // Open-loop zeros (o)
    ctx.strokeStyle = '#0f766e';
    ctx.fillStyle = '#fff';
    ctx.lineWidth = 2.2;
    state.zeros.forEach(function (z) {
      var zx = m.toX(z.r), zy = m.toY(z.i);
      ctx.beginPath();
      ctx.arc(zx, zy, 5.5, 0, Math.PI * 2);
      ctx.fill(); ctx.stroke();
    });

    // Current closed-loop poles at gain K
    state.clPoles.forEach(function (cp) {
      var cx = m.toX(cp.r), cy = m.toY(cp.i);
      ctx.fillStyle = cp.r > 1e-4 ? '#dc2626' : (Math.abs(cp.r) <= 1e-4 ? '#d97706' : '#16a34a');
      ctx.strokeStyle = '#fff';
      ctx.lineWidth = 1.5;
      ctx.fillRect(cx - 5, cy - 5, 10, 10);
      ctx.strokeRect(cx - 5, cy - 5, 10, 10);
    });

    ctx.restore();

    // Axis ticks and labels
    ctx.fillStyle = '#5a6270';
    ctx.font = '11px "Source Sans 3", sans-serif';
    var xLeft = m.fromX(pad.l), xRight = m.fromX(pad.l + m.pw);
    var yTop = m.fromY(pad.t), yBot = m.fromY(pad.t + m.ph);
    var tickStep = niceStep((xRight - xLeft) / 6);

    ctx.textAlign = 'center';
    for (var tx = Math.ceil(xLeft / tickStep) * tickStep; tx <= xRight; tx += tickStep) {
      var ptx = m.toX(tx);
      ctx.fillText(fmtTick(tx), ptx, h - 10);
    }
    ctx.textAlign = 'right';
    for (var ty = Math.ceil(yBot / tickStep) * tickStep; ty <= yTop; ty += tickStep) {
      var pty = m.toY(ty);
      if (pty > pad.t + 8 && pty < pad.t + m.ph - 6) {
        ctx.fillText(fmtTick(ty) + 'j', pad.l - 6, pty + 3.5);
      }
    }
    ctx.textAlign = 'right';
    ctx.fillText('Re(s)', w - 18, h - 10);
    ctx.textAlign = 'left';
    ctx.fillText('Im(s)', pad.l + 4, pad.t + 12);
  }

  function niceStep(raw) {
    if (!Number.isFinite(raw) || raw <= 0) return 1;
    var pow = Math.pow(10, Math.floor(Math.log10(raw)));
    var n = raw / pow;
    if (n <= 1.5) return pow;
    if (n <= 3.5) return 2 * pow;
    if (n <= 7.5) return 5 * pow;
    return 10 * pow;
  }

  function fmtTick(v) {
    if (Math.abs(v) < 1e-9) return '0';
    return Number(v.toFixed(2)).toString();
  }

  function drawStepResponse(sim) {
    var c = setupCanvas(stepCanvas);
    var ctx = c.ctx, w = c.w, h = c.h;
    ctx.clearRect(0, 0, w, h);

    var pad = { l: 44, r: 16, t: 16, b: 30 };
    var pw = w - pad.l - pad.r;
    var ph = h - pad.t - pad.b;

    var t = sim.t, y = sim.y;
    var tMax = t[t.length - 1] || 1;
    var yMin = 0, yMax = 1.2;
    for (var i = 0; i < y.length; i++) {
      var yc = Math.max(-50, Math.min(50, y[i]));
      if (yc < yMin) yMin = yc;
      if (yc > yMax) yMax = yc;
    }
    var yPad = (yMax - yMin) * 0.12 || 0.2;
    yMin -= yPad * 0.5;
    yMax += yPad;

    function toX(tv) { return pad.l + (tv / tMax) * pw; }
    function toY(yv) { return pad.t + ph - ((yv - yMin) / (yMax - yMin)) * ph; }

    // Grid
    ctx.strokeStyle = 'rgba(0,0,0,0.06)';
    ctx.lineWidth = 1;
    var yStep = niceStep((yMax - yMin) / 5);
    ctx.fillStyle = '#5a6270';
    ctx.font = '11px "Source Sans 3", sans-serif';
    ctx.textAlign = 'right';
    for (var gy = Math.ceil(yMin / yStep) * yStep; gy <= yMax; gy += yStep) {
      var pgy = toY(gy);
      ctx.beginPath(); ctx.moveTo(pad.l, pgy); ctx.lineTo(pad.l + pw, pgy); ctx.stroke();
      ctx.fillText(fmtTick(gy), pad.l - 6, pgy + 3.5);
    }

    var tStep = niceStep(tMax / 5);
    ctx.textAlign = 'center';
    for (var gt = 0; gt <= tMax + 1e-9; gt += tStep) {
      var pgt = toX(gt);
      ctx.beginPath(); ctx.moveTo(pgt, pad.t); ctx.lineTo(pgt, pad.t + ph); ctx.stroke();
      ctx.fillText(fmtTick(gt) + 's', pgt, h - 10);
    }

    // Reference y = 1 line
    if (1 >= yMin && 1 <= yMax) {
      ctx.strokeStyle = 'rgba(220, 38, 38, 0.45)';
      ctx.setLineDash([5, 4]);
      ctx.beginPath();
      ctx.moveTo(pad.l, toY(1));
      ctx.lineTo(pad.l + pw, toY(1));
      ctx.stroke();
      ctx.setLineDash([]);
    }

    // Response curve
    ctx.save();
    ctx.beginPath();
    ctx.rect(pad.l, pad.t, pw, ph);
    ctx.clip();
    ctx.strokeStyle = '#0f766e';
    ctx.lineWidth = 2.2;
    ctx.beginPath();
    for (var k = 0; k < t.length; k++) {
      var px = toX(t[k]), py = toY(Math.max(yMin - 5, Math.min(yMax + 5, y[k])));
      if (k === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
    }
    ctx.stroke();
    ctx.restore();
  }

  /* ===== Metrics & UI update ===== */
  function updateMetrics(sim) {
    document.getElementById('m-k').textContent = state.K.toFixed(state.K >= 10 ? 2 : 3).replace(/\.?0+$/, '');

    var poles = state.clPoles;
    var maxRe = -Infinity;
    var dom = null;
    for (var i = 0; i < poles.length; i++) {
      if (poles[i].r > maxRe) { maxRe = poles[i].r; dom = poles[i]; }
    }
    var stEl = document.getElementById('m-stable');
    stEl.className = 'metric-value';
    var isStable = false;
    if (maxRe > 1e-4) {
      stEl.textContent = 'Unstable';
      stEl.classList.add('unstable');
    } else if (maxRe >= -1e-4) {
      stEl.textContent = 'Marginal';
      stEl.classList.add('marginal');
    } else {
      stEl.textContent = 'Stable';
      stEl.classList.add('stable');
      isStable = true;
    }

    if (dom) {
      var wn = cAbs(dom);
      var zeta = wn > 1e-9 ? -dom.r / wn : 0;
      document.getElementById('m-wn').textContent = wn.toFixed(2) + ' rad/s';
      document.getElementById('m-zeta').textContent = isStable ? zeta.toFixed(3) : '—';
    } else {
      document.getElementById('m-wn').textContent = '—';
      document.getElementById('m-zeta').textContent = '—';
    }

    // DC gain T(0)
    var n0 = polyEvalR(state.num, 0) * state.K;
    var d0 = polyEvalR(state.den, 0) + n0;
    var dc = Math.abs(d0) > 1e-10 ? (n0 / d0) : NaN;
    document.getElementById('m-dc').textContent = (isStable && Number.isFinite(dc)) ? dc.toFixed(3) : '—';

    // Overshoot & 2% settling time from step simulation
    if (isStable && Number.isFinite(dc) && Math.abs(dc) > 1e-4) {
      var y = sim.y, t = sim.t;
      var yPeak = dc >= 0 ? Math.max.apply(null, y) : Math.min.apply(null, y);
      var mp = Math.max(0, ((yPeak - dc) / dc) * 100);
      document.getElementById('m-mp').textContent = mp.toFixed(1) + '%';

      var band = 0.02 * Math.abs(dc);
      var ts = t[t.length - 1];
      for (var k = y.length - 1; k >= 0; k--) {
        if (Math.abs(y[k] - dc) > band) {
          ts = t[Math.min(k + 1, t.length - 1)];
          break;
        }
      }
      document.getElementById('m-ts').textContent = ts.toFixed(2) + ' s';
    } else {
      document.getElementById('m-mp').textContent = '—';
      document.getElementById('m-ts').textContent = '—';
    }

    document.getElementById('m-centroid').textContent =
      state.asymptotes ? state.asymptotes.sigma.toFixed(2) : 'None';

    polesReadout.textContent = 'Poles: ' + poles.map(function (p) {
      var re = p.r.toFixed(2);
      if (Math.abs(p.i) < 1e-3) return re;
      return re + (p.i >= 0 ? '+' : '−') + Math.abs(p.i).toFixed(2) + 'j';
    }).join(', ');
  }

  function sliderFromK(K) {
    if (K <= 0) return 0;
    var u = Math.pow(Math.min(K, state.kMax) / state.kMax, 1 / 3.0);
    return Math.round(u * 1000);
  }

  function kFromSlider(val) {
    var u = Number(val) / 1000;
    return state.kMax * Math.pow(u, 3.0);
  }

  function updateForGain() {
    var charPoly = polyAddScaled(state.den, state.num, state.K);
    state.clPoles = polyRoots(charPoly);
    var sim = simulateStep(state.num, state.den, state.K);
    drawRootLocus();
    drawStepResponse(sim);
    updateMetrics(sim);
  }

  function rebuildSystem(preserveK) {
    var num = parseCoeffs(numInput.value);
    var den = parseCoeffs(denInput.value);
    if (!num || !den || den.length < 2) {
      msgBox.textContent = 'Enter valid polynomial coefficients (denominator must have degree ≥ 1).';
      return;
    }
    if (num.length > den.length) {
      msgBox.textContent = 'Transfer function must be proper (deg N(s) ≤ deg D(s)).';
      return;
    }
    msgBox.textContent = '';
    state.num = num;
    state.den = den;
    tfDisplay.textContent = 'L(s) = (' + formatPoly(num) + ') / (' + formatPoly(den) + ')';
    computeLocus();
    if (!preserveK) state.K = Math.min(state.K, state.kMax);
    kSlider.value = sliderFromK(state.K);
    kNumber.value = Number(state.K.toFixed(3));
    updateForGain();
  }

  /* ===== Click / hover on Root Locus canvas to snap K ===== */
  function findNearestLocusPoint(mx, my) {
    var m = makeRLMapper(rlCanvas.getBoundingClientRect().width, rlCanvas.getBoundingClientRect().height);
    var best = null, bestDist = 28;
    for (var b = 0; b < state.branches.length; b++) {
      var pts = state.branches[b];
      for (var i = 0; i < pts.length; i++) {
        var d = Math.hypot(m.toX(pts[i].r) - mx, m.toY(pts[i].i) - my);
        if (d < bestDist) { bestDist = d; best = pts[i]; }
      }
    }
    return best;
  }

  rlCanvas.addEventListener('mousemove', function (e) {
    var rect = rlCanvas.getBoundingClientRect();
    var pt = findNearestLocusPoint(e.clientX - rect.left, e.clientY - rect.top);
    if (pt) {
      var imStr = Math.abs(pt.i) < 1e-3 ? '' : (pt.i >= 0 ? '+' : '−') + Math.abs(pt.i).toFixed(2) + 'j';
      hoverReadout.textContent = 's = ' + pt.r.toFixed(2) + imStr + '  (K ≈ ' + pt.K.toFixed(2) + ')';
    } else {
      hoverReadout.textContent = '';
    }
  });

  rlCanvas.addEventListener('mouseleave', function () { hoverReadout.textContent = ''; });

  rlCanvas.addEventListener('click', function (e) {
    var rect = rlCanvas.getBoundingClientRect();
    var pt = findNearestLocusPoint(e.clientX - rect.left, e.clientY - rect.top);
    if (pt) {
      state.K = pt.K;
      kSlider.value = sliderFromK(state.K);
      kNumber.value = Number(state.K.toFixed(3));
      updateForGain();
    }
  });

  /* ===== Event listeners ===== */
  numInput.addEventListener('input', function () { rebuildSystem(true); });
  denInput.addEventListener('input', function () { rebuildSystem(true); });

  kSlider.addEventListener('input', function () {
    state.K = kFromSlider(kSlider.value);
    kNumber.value = Number(state.K.toFixed(3));
    updateForGain();
  });

  kNumber.addEventListener('input', function () {
    var v = Number(kNumber.value);
    if (Number.isFinite(v) && v >= 0) {
      state.K = v;
      if (v > state.kMax) state.kMax = v * 1.5;
      kSlider.value = sliderFromK(state.K);
      updateForGain();
    }
  });

  [chkAsymptotes, chkZeta, chkBreakaway].forEach(function (el) {
    el.addEventListener('change', drawRootLocus);
  });

  document.querySelectorAll('.preset-btn').forEach(function (btn) {
    btn.addEventListener('click', function () {
      document.querySelectorAll('.preset-btn').forEach(function (b) { b.classList.remove('active'); });
      btn.classList.add('active');
      numInput.value = btn.getAttribute('data-num');
      denInput.value = btn.getAttribute('data-den');
      state.K = Number(btn.getAttribute('data-k')) || 1;
      rebuildSystem(true);
    });
  });

  window.addEventListener('resize', function () {
    updateForGain();
  });

  rebuildSystem(true);
})();

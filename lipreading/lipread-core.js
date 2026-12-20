/* lipread-core.js
 * Pure helper functions for the on-device lip reader.
 * They port the mouth preparation recipe of Auto-AVSR (Apache 2.0, Imperial College London)
 * so the browser feeds the model the same kind of 88x88 grayscale mouth clip.
 * Works in the browser (window.LipCore) and in Node (module.exports) for testing.
 */
(function (root, factory) {
  if (typeof module === 'object' && module.exports) module.exports = factory();
  else root.LipCore = factory();
})(typeof self !== 'undefined' ? self : this, function () {
  'use strict';

  // Mean face reference points: right eye, left eye, nose tip, mouth centre (256x256 space).
  const REF4 = [
    [102.0739430570659, 94.27230352389712],
    [156.3613054162131, 93.57815605186966],
    [129.00373787023733, 135.90343028603127],
    [129.31337322587925, 157.82299634918854]
  ];
  const MEAN = 0.421;
  const STD = 0.165;
  const SIZE = 88;
  const PATCH = 96;

  // Python style rounding (half to even) so crop boxes match the original code.
  function roundHalfEven(x) {
    const r = Math.round(x);
    if (Math.abs(x % 1) === 0.5 && r % 2 !== 0) return r - 1;
    return r;
  }

  // Same fixed point weights as OpenCV RGB to gray.
  function toGray(data, w, h, channels) {
    const out = new Uint8Array(w * h);
    for (let i = 0, j = 0; i < out.length; i++, j += channels) {
      out[i] = (data[j] * 4899 + data[j + 1] * 9617 + data[j + 2] * 1868 + 8192) >> 14;
    }
    return out;
  }

  // landmarks: array (one per frame) of null or four [x, y] points.
  function interpolateLandmarks(lms) {
    const out = lms.slice();
    const valid = [];
    out.forEach((l, i) => { if (l) valid.push(i); });
    if (!valid.length) return null;
    for (let k = 1; k < valid.length; k++) {
      const a = valid[k - 1];
      const b = valid[k];
      if (b - a > 1) {
        for (let i = 1; i < b - a; i++) {
          const t = i / (b - a);
          out[a + i] = out[a].map((p, j) => [
            p[0] + t * (out[b][j][0] - p[0]),
            p[1] + t * (out[b][j][1] - p[1])
          ]);
        }
      }
    }
    for (let i = 0; i < valid[0]; i++) out[i] = out[valid[0]];
    const last = valid[valid.length - 1];
    for (let i = last + 1; i < out.length; i++) out[i] = out[last];
    return out;
  }

  function mean4(pts) {
    let x = 0, y = 0;
    for (const p of pts) { x += p[0]; y += p[1]; }
    return [x / pts.length, y / pts.length];
  }

  function smoothLandmarks(lms, windowMargin) {
    const wmax = Math.floor((windowMargin === undefined ? 12 : windowMargin) / 2);
    const n = lms.length;
    return lms.map((cur, f) => {
      const wm = Math.min(wmax, f, n - 1 - f);
      const sm = [[0, 0], [0, 0], [0, 0], [0, 0]];
      let cnt = 0;
      for (let x = f - wm; x <= f + wm; x++) {
        for (let j = 0; j < 4; j++) { sm[j][0] += lms[x][j][0]; sm[j][1] += lms[x][j][1]; }
        cnt++;
      }
      for (let j = 0; j < 4; j++) { sm[j][0] /= cnt; sm[j][1] /= cnt; }
      const cm = mean4(cur);
      const sc = mean4(sm);
      const dx = cm[0] - sc[0];
      const dy = cm[1] - sc[1];
      return sm.map(p => [p[0] + dx, p[1] + dy]);
    });
  }

  // Least squares similarity transform (scale, rotation, shift) from src to dst.
  // Returns [a, b, tx, ty] meaning X = a*x - b*y + tx and Y = b*x + a*y + ty.
  function estimateSimilarity(src, dst) {
    const sc = mean4(src);
    const dc = mean4(dst);
    let num1 = 0, num2 = 0, den = 0;
    for (let i = 0; i < src.length; i++) {
      const px = src[i][0] - sc[0], py = src[i][1] - sc[1];
      const qx = dst[i][0] - dc[0], qy = dst[i][1] - dc[1];
      num1 += px * qx + py * qy;
      num2 += px * qy - py * qx;
      den += px * px + py * py;
    }
    const a = num1 / den;
    const b = num2 / den;
    return [a, b, dc[0] - (a * sc[0] - b * sc[1]), dc[1] - (b * sc[0] + a * sc[1])];
  }

  // Builds one 88x88 uint8 mouth image from a grayscale frame and its smoothed landmarks.
  function cropMouth(gray, w, h, lmk) {
    const M = estimateSimilarity(lmk, REF4);
    const a = M[0], b = M[1], tx = M[2], ty = M[3];
    const det = a * a + b * b;
    const m = lmk[3];
    const cx = a * m[0] - b * m[1] + tx;
    const cy = b * m[0] + a * m[1] + ty;
    const half = PATCH / 2;
    const clip = (v) => Math.min(Math.max(v, 0), 256);
    const xMin = roundHalfEven(clip(cx - half));
    const yMin = roundHalfEven(clip(cy - half));
    const off = (PATCH - SIZE) / 2;
    const out = new Uint8Array(SIZE * SIZE);
    for (let i = 0; i < SIZE; i++) {
      const Y = yMin + off + i;
      for (let j = 0; j < SIZE; j++) {
        const X = xMin + off + j;
        const dx = X - tx, dy = Y - ty;
        const sx = (a * dx + b * dy) / det;
        const sy = (-b * dx + a * dy) / det;
        const x0 = Math.floor(sx), y0 = Math.floor(sy);
        const fx = sx - x0, fy = sy - y0;
        const px = (xx, yy) => (xx < 0 || yy < 0 || xx >= w || yy >= h) ? 0 : gray[yy * w + xx];
        const v = px(x0, y0) * (1 - fx) * (1 - fy) + px(x0 + 1, y0) * fx * (1 - fy) +
                  px(x0, y0 + 1) * (1 - fx) * fy + px(x0 + 1, y0 + 1) * fx * fy;
        out[i * SIZE + j] = Math.max(0, Math.min(255, Math.round(v)));
      }
    }
    return out;
  }

  // uint8 mouth images to the normalised float tensor data [T, 88, 88] used by the model.
  function toTensorData(mouths) {
    const T = mouths.length;
    const data = new Float32Array(T * SIZE * SIZE);
    for (let t = 0; t < T; t++) {
      const m = mouths[t];
      const base = t * SIZE * SIZE;
      for (let i = 0; i < m.length; i++) data[base + i] = (m[i] / 255 - MEAN) / STD;
    }
    return data;
  }

  // Greedy CTC: best token per frame, collapse repeats, drop blank (0) and end token (V-1).
  function ctcGreedy(logProbs, T, V, tokens) {
    const ids = [];
    let prev = -1;
    for (let t = 0; t < T; t++) {
      let best = 0, bv = -Infinity;
      const base = t * V;
      for (let v = 0; v < V; v++) {
        const x = logProbs[base + v];
        if (x > bv) { bv = x; best = v; }
      }
      if (best !== prev) ids.push(best);
      prev = best;
    }
    const pieces = ids.filter(i => i !== 0 && i !== V - 1).map(i => tokens[i]);
    return pieces.join('').replace(/\u2581/g, ' ').replace(/\s+/g, ' ').trim();
  }

  // Frames are captured on a timer so resample them to the 25 fps grid the model expects.
  function resampleTo25(times) {
    if (!times.length) return [];
    const step = 40;
    const t0 = times[0];
    const n = Math.floor((times[times.length - 1] - t0) / step) + 1;
    const pick = [];
    let j = 0;
    for (let k = 0; k < n; k++) {
      const t = t0 + k * step;
      while (j + 1 < times.length && Math.abs(times[j + 1] - t) <= Math.abs(times[j] - t)) j++;
      pick.push(j);
    }
    return pick;
  }

  return { REF4, SIZE, toGray, interpolateLandmarks, smoothLandmarks, estimateSimilarity,
           cropMouth, toTensorData, ctcGreedy, resampleTo25, roundHalfEven };
});

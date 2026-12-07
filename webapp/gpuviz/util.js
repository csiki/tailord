export const clamp = (x, a, b) => Math.max(a, Math.min(b, x));
export function fmtT(ns) {
  if (!isFinite(ns)) return "—";
  if (Math.abs(ns) >= 1e6) return (ns / 1e6).toFixed(3) + " ms";
  if (Math.abs(ns) >= 1e3) return (ns / 1e3).toFixed(ns >= 1e5 ? 1 : 2) + " µs";
  return ns.toFixed(0) + " ns";
}
export function fmtB(b) {
  if (b >= 1e9) return (b / 1e9).toFixed(2) + " GB";
  if (b >= 1e6) return (b / 1e6).toFixed(1) + " MB";
  if (b >= 1e3) return (b / 1e3).toFixed(1) + " KB";
  return (b | 0) + " B";
}
export const pct = (x) => (isFinite(x) ? (x * 100).toFixed(x < 0.1 ? 1 : 0) : "—") + "%";
export function el(tag, attrs = {}, ...kids) {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v);
  for (const k of kids) e.append(k instanceof Node ? k : document.createTextNode(k));
  return e;
}
export function hexA(hex, a) {
  const h = hex.replace("#", "");
  const r = parseInt(h.slice(0, 2), 16), g = parseInt(h.slice(2, 4), 16), b = parseInt(h.slice(4, 6), 16);
  return `rgba(${r},${g},${b},${a})`;
}
export function fitCanvas(cv) {
  const r = cv.getBoundingClientRect();
  const d = window.devicePixelRatio || 1;
  const w = Math.max(10, Math.round(r.width * d)), h = Math.max(10, Math.round(r.height * d));
  if (cv.width !== w || cv.height !== h) { cv.width = w; cv.height = h; }
  const ctx = cv.getContext("2d");
  ctx.setTransform(d, 0, 0, d, 0, 0);
  return { ctx, W: r.width, H: r.height };
}

export const PIPE_LABEL = { fma: "FP32/IMAD", fp16: "FP16x2", alu: "INT/logic", xu: "SFU/conv", tensor: "Tensor", lsu: "LD/ST" };
export const PIPE_COLOR = { fma: "#5b9bff", fp16: "#7fd1ff", alu: "#c792ea", xu: "#ffcb6b", tensor: "#ff6b9a", lsu: "#5ce0b8",
  dram: "#ffb454", issue: "#e6edf3", sm: "#9aa7bd", warps: "#6c7a96" };


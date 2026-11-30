// Drawing helpers of the motion-planning demos (lecture 5): obstacles, the planar
// arm with capsule links, the C-space of the 2R arm (the torus [0, 2π)², grids sent
// by Python as base64 bytes, row j = θ2 upwards), and trees and paths that wrap
// around its borders. All on a PlaneView with flipY (y up).
import { alpha } from './theme.js';

export const TWO_PI = 2 * Math.PI;
export const CSPACE_RECT = { x0: 0, x1: TWO_PI, y0: 0, y1: TWO_PI };
export const deg = (rad) => rad * 180 / Math.PI;
export const fmtDeg = (rad) => `${deg(((rad % TWO_PI) + TWO_PI) % TWO_PI).toFixed(0)}°`;
export const fmtQ = (q) => `(${fmtDeg(q[0])}, ${fmtDeg(q[1])})`;

// b - a on the torus, componentwise in (-π, π].
export function wrapDiff(a, b) {
    return a.map((v, i) => {
        let d = (b[i] - v) % TWO_PI;
        if (d > Math.PI) d -= TWO_PI;
        if (d <= -Math.PI) d += TWO_PI;
        return d;
    });
}

export function unpack(b64) {
    const s = atob(b64);
    const out = new Uint8Array(s.length);
    for (let i = 0; i < s.length; i++) out[i] = s.charCodeAt(i);
    return out;
}

export function rgba(hex, a = 1) {
    const v = [1, 3, 5].map((i) => parseInt(hex.slice(i, i + 2), 16));
    return [...v, Math.round(255 * a)];
}

// Colours: obstacles A, B, C in greys (as in the slide figure), free components in light tints.
export const planColors = (p) => ({
    obstacles: [alpha(p.ink, 0.22), alpha(p.ink, 0.42), alpha(p.ink, 0.62), alpha(p.ink, 0.32), alpha(p.ink, 0.52)],
    obstacleRgba: [0.22, 0.42, 0.62, 0.32, 0.52].map((a) => rgba(p.ink, a)),
    components: [p.rod, p.series[1], p.gripL, p.series[2], p.gripR, p.aqua],
    limit: p.red, start: p.green, goal: p.red, q: p.accent, path: p.gripR, tree: p.rod, tree2: p.gripL,
});

// ------------------------------------------------------------------ grids
const cache = new Map();

// The image of a k x k byte grid, colorOf(value) -> [r, g, b, a] | null; cached per key.
function gridCanvas(key, bytes, k, colorOf) {
    if (cache.has(key)) return cache.get(key);
    const canvas = document.createElement('canvas');
    canvas.width = k; canvas.height = k;
    const ctx = canvas.getContext('2d');
    const img = ctx.createImageData(k, k);
    for (let j = 0; j < k; j++) {
        const row = k - 1 - j;                      // θ2 upwards
        for (let i = 0; i < k; i++) {
            const c = colorOf(bytes[j * k + i], i, j);
            if (!c) continue;
            const o = (row * k + i) * 4;
            img.data[o] = c[0]; img.data[o + 1] = c[1]; img.data[o + 2] = c[2]; img.data[o + 3] = c[3];
        }
    }
    ctx.putImageData(img, 0, 0);
    if (cache.size > 40) cache.delete(cache.keys().next().value);
    cache.set(key, canvas);
    return canvas;
}

// Paint a byte grid over a rectangle of the view (the C-space by default).
export function drawGrid(g, b64, k, colorOf, { key = '', rect = CSPACE_RECT } = {}) {
    const id = `${key}|${g.p.dark}|${b64.length}|${hash(b64)}`;
    const canvas = cache.has(id) ? cache.get(id) : gridCanvas(id, unpack(b64), k, colorOf);
    const [x0, y0] = g.view.toScreen([rect.x0, rect.y1]);
    const [x1, y1] = g.view.toScreen([rect.x1, rect.y0]);
    g.ctx.save();
    g.ctx.imageSmoothingEnabled = false;
    g.ctx.drawImage(canvas, x0, y0, x1 - x0, y1 - y0);
    g.ctx.restore();
}

function hash(s) {                                  // FNV-1a over the whole text
    let h = 0x811c9dc5;
    for (let i = 0; i < s.length; i++) { h ^= s.charCodeAt(i); h = Math.imul(h, 0x01000193); }
    return h >>> 0;
}

// The C-obstacles of a bitmask grid (bit b: obstacle b, bit 7: joint limits) and, optionally,
// the free components tinted (labels grid, 255 = not free).
export function drawCSpace(g, grid, { components = true, limits = true, key = '' } = {}) {
    const c = planColors(g.p);
    const ink = rgba(g.p.ink.startsWith('#') ? g.p.ink : '#1e1f2b', 1);
    const limit = rgba(c.limit, 0.28);
    drawGrid(g, grid.mask, grid.k, (v) => {
        if (!v) return null;
        if (v & 128) return limits ? limit : null;
        // darker where several obstacles overlap
        let a = 0;
        for (let b = 0; b < 7; b++) if (v & (1 << b)) a = Math.max(a, [0.22, 0.42, 0.62, 0.32, 0.52, 0.5, 0.5][b]);
        return [ink[0], ink[1], ink[2], Math.round(255 * a)];
    }, { key: `mask${key}` });
    if (components && grid.labels) {
        const tints = c.components.map((hex) => rgba(hex, 0.16));
        drawGrid(g, grid.labels, grid.k, (v) => (v === 255 ? null : tints[v % tints.length]), { key: `labels${key}` });
    }
}

// Frame of the C-space: border, grid lines every π/2, ticks in multiples of π.
export function cspaceFrame(g, { fill = true } = {}) {
    const p = g.p;
    const [x0, y0] = g.view.toScreen([0, TWO_PI]);
    const [x1, y1] = g.view.toScreen([TWO_PI, 0]);
    if (fill) { g.ctx.fillStyle = p.surface; g.ctx.fillRect(x0, y0, x1 - x0, y1 - y0); }
    return () => {
        for (let k = 1; k < 4; k++) {
            const v = k * Math.PI / 2;
            g.line([v, 0], [v, TWO_PI], { color: alpha(p.ink, 0.12), width: 1 });
            g.line([0, v], [TWO_PI, v], { color: alpha(p.ink, 0.12), width: 1 });
        }
        g.ctx.strokeStyle = p.lineStrong; g.ctx.lineWidth = 1.2; g.ctx.setLineDash([]);
        g.ctx.strokeRect(x0, y0, x1 - x0, y1 - y0);
        const labels = ['0', 'π/2', 'π', '3π/2', '2π'];
        labels.forEach((t, k) => {
            const v = k * Math.PI / 2;
            g.text([v, 0], t, { dy: 13, size: 10, align: 'center' });
            g.text([0, v], t, { dx: -5, dy: 4, size: 10, align: 'right' });
        });
        g.text([7 * Math.PI / 4, 0], 'θ₁', { dy: 13, size: 11, align: 'center', color: p.ink });
        g.text([0, 7 * Math.PI / 4], 'θ₂', { dx: -12, dy: 4, size: 11, align: 'right', color: p.ink });
    };
}

// ------------------------------------------------------------------ segments on the torus
// Draw many segments [a, b] (configurations) in one path. On the torus each segment is the
// short way round: if it leaves the square, it is drawn twice, shifted by 2π, and clipped.
export function drawSegments(g, segments, { torus = false, color, width = 1.2, dash, rect = CSPACE_RECT } = {}) {
    const ctx = g.ctx;
    ctx.save();
    if (torus) {
        const [x0, y0] = g.view.toScreen([rect.x0, rect.y1]);
        const [x1, y1] = g.view.toScreen([rect.x1, rect.y0]);
        ctx.beginPath(); ctx.rect(x0, y0, x1 - x0, y1 - y0); ctx.clip();
    }
    ctx.strokeStyle = color || g.p.ink; ctx.lineWidth = width; ctx.lineCap = 'round'; ctx.lineJoin = 'round';
    ctx.setLineDash(dash || []);
    ctx.beginPath();
    const seg = (a, b) => {
        const [sx, sy] = g.view.toScreen(a), [ex, ey] = g.view.toScreen(b);
        ctx.moveTo(sx, sy); ctx.lineTo(ex, ey);
    };
    for (const [a, b] of segments) {
        if (!a || !b) continue;
        if (!torus) { seg(a, b); continue; }
        const d = wrapDiff(a, b);
        const e = [a[0] + d[0], a[1] + d[1]];
        seg(a, e);
        if (e[0] < 0 || e[0] >= TWO_PI || e[1] < 0 || e[1] >= TWO_PI) seg([b[0] - d[0], b[1] - d[1]], b);
    }
    ctx.stroke();
    ctx.restore();
}

export function drawPath(g, Q, opts = {}) {
    if (!Q || Q.length < 2) return;
    drawSegments(g, Q.slice(1).map((q, i) => [Q[i], q]), opts);
}

// A tree: nodes (N x 2) and parents (N, -1 at the root).
export function drawTree(g, nodes, parents, opts = {}) {
    const segments = [];
    for (let i = 1; i < nodes.length; i++) if (parents[i] >= 0) segments.push([nodes[parents[i]], nodes[i]]);
    drawSegments(g, segments, opts);
}

export function drawNodes(g, nodes, { color, r = 1.8 } = {}) {
    const ctx = g.ctx;
    ctx.fillStyle = color || g.p.ink;
    ctx.beginPath();
    for (const q of nodes) {
        const [x, y] = g.view.toScreen(q);
        ctx.moveTo(x + r, y); ctx.arc(x, y, r, 0, TWO_PI);
    }
    ctx.fill();
}

// A configuration marker: filled disc with a ring, and an optional label.
export function drawMarker(g, q, { color, r = 6, label = '', ring } = {}) {
    g.point(q, { r, color, ring: ring || g.p.surface });
    if (label) g.text(q, label, { dx: r + 4, dy: -r, size: 11, color });
}

// ------------------------------------------------------------------ workspace
// shape: {kind: 'polygon', points} | {kind: 'disc', center, radius}
export function shapePoints(shape, sides = 48) {
    if (shape.kind === 'polygon') return shape.points;
    const [cx, cy] = shape.center;
    return Array.from({ length: sides }, (_, i) => [cx + shape.radius * Math.cos(TWO_PI * i / sides), cy + shape.radius * Math.sin(TWO_PI * i / sides)]);
}

export function shapeCentroid(shape) {
    if (shape.kind === 'disc') return shape.center;
    const n = shape.points.length;
    return shape.points.reduce((s, q) => [s[0] + q[0] / n, s[1] + q[1] / n], [0, 0]);
}

export function drawShape(g, shape, { fill, color, width = 1.2, label = '', labelColor } = {}) {
    g.polygon(shapePoints(shape), { fill: fill ?? alpha(g.p.ink, 0.3), color: color ?? alpha(g.p.ink, 0.7), width });
    if (label) g.text(shapeCentroid(shape), label, { dx: 0, dy: 4, size: 12, align: 'center', color: labelColor || g.p.ink });
}

export function drawObstacles(g, obstacles, { labels = true, fills } = {}) {
    const c = planColors(g.p);
    obstacles.forEach((o, i) => drawShape(g, o, { fill: (fills || c.obstacles)[i % 5], label: labels ? o.name : '' }));
}

// The arm with capsule links: points = base, joints, end effector; radius in world units.
export function drawCapsuleArm(g, points, radius, { color, ghost = false, width } = {}) {
    const ctx = g.ctx;
    const col = color || g.p.accent;
    const k = g.view.kx || g.view.k;
    ctx.save();
    ctx.lineCap = 'round'; ctx.lineJoin = 'round'; ctx.setLineDash([]);
    ctx.strokeStyle = ghost ? alpha(col, 0.16) : alpha(col, 0.3);
    ctx.lineWidth = Math.max(2, 2 * radius * k);
    ctx.beginPath();
    points.forEach((q, i) => { const [x, y] = g.view.toScreen(q); if (i) ctx.lineTo(x, y); else ctx.moveTo(x, y); });
    ctx.stroke();
    ctx.restore();
    g.polyline(points, { color: ghost ? alpha(col, 0.45) : col, width: width ?? (ghost ? 1.4 : 2.4) });
    if (!ghost) {
        points.slice(0, -1).forEach((q) => g.point(q, { r: 3.6, color: g.p.surface, ring: col }));
        g.point(points[points.length - 1], { r: 4.2, color: col, ring: g.p.surface });
    }
}

export function drawBase(g, { size = 0.18 } = {}) {
    const [x0, y0] = g.view.toScreen([-size, 0]);
    const [x1] = g.view.toScreen([size, 0]);
    g.ctx.fillStyle = alpha(g.p.ink, 0.14);
    g.ctx.fillRect(x0, y0, x1 - x0, 6);
    g.line([-size, 0], [size, 0], { color: g.p.ink, width: 1.3 });
}

// ------------------------------------------------------------------ pointer on a view
// Pointer handling with priority to the nearest marker (within radius px); a press away
// from every marker calls onFree(point) (and keeps calling it while dragging) if given.
export function enablePointer(view, { markers, onMarker, onFree, onEnd, radius = 14 }) {
    const c = view.canvas;
    let active = null;
    const local = (e) => { const r = c.getBoundingClientRect(); return [e.clientX - r.left, e.clientY - r.top]; };
    const nearest = ([mx, my]) => {
        let best = null, bestD = radius;
        markers().forEach((q, i) => {
            if (!q) return;
            const [sx, sy] = view.toScreen(q);
            const d = Math.hypot(sx - mx, sy - my);
            if (d <= bestD) { best = i; bestD = d; }
        });
        return best;
    };
    c.addEventListener('pointerdown', (e) => {
        const m = local(e);
        const i = nearest(m);
        if (i === null && !onFree) return;
        active = i === null ? 'free' : i;
        c.setPointerCapture(e.pointerId);
        e.preventDefault();
        if (active === 'free') onFree(view.toWorld(m)); else onMarker(active, view.toWorld(m));
    });
    c.addEventListener('pointermove', (e) => {
        const m = local(e);
        if (active === null) { c.style.cursor = nearest(m) !== null ? 'grab' : (onFree ? 'crosshair' : ''); return; }
        c.style.cursor = 'grabbing';
        if (active === 'free') onFree(view.toWorld(m)); else onMarker(active, view.toWorld(m));
    });
    const end = () => { if (active !== null) onEnd?.(active); active = null; };
    c.addEventListener('pointerup', end);
    c.addEventListener('pointercancel', end);
}

// Clamp a point of the C-space view into [0, 2π)².
export const intoTorus = ([x, y]) => [((x % TWO_PI) + TWO_PI) % TWO_PI, ((y % TWO_PI) + TWO_PI) % TWO_PI];

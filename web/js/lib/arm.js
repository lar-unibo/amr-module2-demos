// Planar arms of lecture 4 on a PlaneView (y up): ground, links, joints, end
// effector, targets, and an orientation arrow. Colours of the slides: the arm in
// the deck blue, the end effector in red, faded configurations for self-motions.
import { alpha } from './theme.js';

export const armColors = (p) => ({
    arm: p.accent, ghost: alpha(p.accent, 0.2), ee: p.red, target: p.red,
    successive: p.gripR, augmented: p.rod, point: p.aqua, rest: p.gripL, limit: p.red, buffer: p.series[2],
    tasks: [p.series[0], p.series[1], p.series[2]],
});

// A small grounded base at the origin.
export function drawGround(g, { size = 0.32 } = {}) {
    const { ctx } = g;
    const [x0, y0] = g.view.toScreen([-size, 0]);
    const [x1] = g.view.toScreen([size, 0]);
    const depth = 7;
    ctx.fillStyle = alpha(g.p.ink, 0.12);
    ctx.fillRect(x0, y0, x1 - x0, depth);
    g.line([-size, 0], [size, 0], { color: g.p.ink, width: 1.4 });
}

// points: base, joints, end effector (n+1 points).
export function drawArm(g, points, { color, width = 6, joints = true, ee = true, eeColor, dash, jointRadius = 4.2 } = {}) {
    if (!points || points.length < 2) return;
    const c = armColors(g.p);
    g.polyline(points, { color: color || c.arm, width, dash });
    if (joints) points.slice(0, -1).forEach((q) => g.point(q, { r: jointRadius, color: g.p.surface, ring: color || g.p.ink }));
    if (ee) g.point(points[points.length - 1], { r: jointRadius + 1, color: eeColor || c.ee, ring: g.p.surface });
}

// A target: a ring with a cross.
export function drawTarget(g, q, { color, r = 9, label = '' } = {}) {
    const [x, y] = g.view.toScreen(q);
    const { ctx } = g;
    ctx.strokeStyle = color || g.p.red;
    ctx.lineWidth = 1.8;
    ctx.setLineDash([]);
    ctx.beginPath(); ctx.arc(x, y, r, 0, 2 * Math.PI); ctx.stroke();
    ctx.beginPath(); ctx.moveTo(x - r - 4, y); ctx.lineTo(x + r + 4, y); ctx.moveTo(x, y - r - 4); ctx.lineTo(x, y + r + 4); ctx.stroke();
    if (label) g.text(q, label, { dx: r + 4, dy: -r, color: color || g.p.red, size: 11 });
}

// An arrow of a given world length at angle phi (rad), from q.
export function drawHeading(g, q, phi, { color, length = 0.35, width = 2, dash } = {}) {
    g.arrow(q, [q[0] + length * Math.cos(phi), q[1] + length * Math.sin(phi)], { color, width, head: 8, dash });
}

// A circular sector of radius r around q, from angle a0 to a1 (rad), filled.
export function drawSector(g, q, r, a0, a1, { fill, color, width = 1.2 } = {}) {
    const steps = Math.max(4, Math.ceil(Math.abs(a1 - a0) / 0.06));
    const pts = [q];
    for (let i = 0; i <= steps; i++) {
        const a = a0 + (a1 - a0) * i / steps;
        pts.push([q[0] + r * Math.cos(a), q[1] + r * Math.sin(a)]);
    }
    g.polygon(pts, { fill, color, width });
}

// Index of the drawn frame for time step k (frames are every `every` steps).
export const frameAt = (k, every, count) => Math.max(0, Math.min(count - 1, Math.round(k / every)));

export const deg = (rad) => rad * 180 / Math.PI;
export const wrapDeg = (d) => ((d + 180) % 360 + 360) % 360 - 180;

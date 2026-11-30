// Lecture 5, demo 2 - Distance and collision detection: sphere approximation.
import { cspaceFrame, drawBase, drawCapsuleArm, drawGrid, drawObstacles, enablePointer, fmtQ, intoTorus, planColors,
    rgba, shapeCentroid, TWO_PI } from '../lib/cspace.js';
import { alpha, palette } from '../lib/theme.js';
import { button, card, h, label, readouts, slider } from '../lib/ui.js';
import { niceRange } from '../lib/plot.js';
import { planeCard, plotCard } from '../lib/widgets.js';

export async function mount({ workspace, session, state, options }) {
    let S = state;
    if (options.preset) S = await session.call('preset', { name: options.preset });

    const arm = planeCard('Workspace', { rect: S.workspace, flipY: true }, {
        note: 'drag an obstacle',
        legendItems: (p) => [
            { label: 'exact closest points', color: p.red, kind: 'line' },
            { label: 'closest pair of spheres', color: p.gripR, kind: 'line' },
            { label: 'spheres of the robot', color: p.accent, kind: 'ring' },
            { label: 'spheres of the obstacles', color: p.inkSoft, kind: 'ring' },
        ],
    });
    const cs = planeCard('C-obstacles: exact and spheres', { rect: { x0: -0.45, x1: 6.5, y0: -0.5, y1: 6.45 }, flipY: true }, {
        note: 'drag $\\bq$',
        legendItems: (p) => [
            { label: 'collision for both', color: alpha(p.ink, 0.55), kind: 'dot' },
            { label: 'spheres only (false alarm)', color: p.gripR, kind: 'dot' },
            { label: 'exact only (missed)', color: p.red, kind: 'dot' },
        ],
    });
    for (const c of [arm, cs]) c.canvas.style.height = 'clamp(320px, 46vh, 470px)';

    // ---- controls
    const send = session.stream('set', (next) => { S = next; load(); });
    const kSlider = slider({ label: 'spheres per link $k$', min: 1, max: 12, step: 1, value: S.k, format: (v) => String(v),
        onInput: (v) => send({ k: v }) });
    const sideSlider = slider({ label: 'obstacle cover: $n\\times n$ cells', min: 1, max: 6, step: 1, value: S.side,
        format: (v) => `${v} × ${v}`, onInput: (v) => send({ side: v }) });
    const preset = (name) => async () => { S = await session.call('preset', { name }); load(); };
    const controls = card('Sphere model', 'slide 16');
    controls.body.append(kSlider.el, sideSlider.el,
        h('div', { class: 'toolbar' },
            button('one sphere per link', preset('one'), { small: true, title: 'k = 1: the start is rejected' }),
            button('slide 16', preset('slide16'), { small: true, title: 'forearm 0.12 from A, k = 3' }),
            button('more spheres', preset('fine'), { small: true, title: 'same configuration, k = 8' }),
            button('contact', preset('contact'), { small: true })));
    const values = readouts([
        { key: 'q', label: '$\\bq$' }, { key: 'exact', label: 'exact $\\text{dist}(\\bq,\\mathcal B)$' },
        { key: 'sph', label: 'spheres: $\\min_{ij}\\|r_i-b_j\\|-R_i-B_j$' }, { key: 'pairs', label: 'sphere pairs per check' },
    ]);
    const note = h('p', { class: 'equation-note' });
    controls.body.append(values.el, note);

    const area = card('C-obstacle area', '');
    const areaValues = readouts([
        { key: 'exact', label: 'exact $\\mathcal C_\\text{obs}$' }, { key: 'sph', label: 'with spheres' },
        { key: 'fa', label: 'false alarms' }, { key: 'miss', label: 'missed cells' }, { key: 'start', label: 'start, goal with spheres' },
    ]);
    area.body.append(areaValues.el);

    const distPlot = plotCard('Distance at $\\bq$ against the number of spheres', { xLabel: 'spheres per link k', x: [1, S.k_max] }, { size: 'tall' });
    const areaPlot = plotCard('C-obstacle area against the number of spheres', { xLabel: 'spheres per link k', x: [1, S.k_max], yLabel: 'fraction of C' }, { size: 'tall' });

    workspace.append(h('section', { class: 'views' }, arm.el, cs.el), h('section', { class: 'views' }, controls.el, area.el),
        h('section', { class: 'plots' }, distPlot.el, areaPlot.el));

    // ---- interaction
    const moveObstacle = session.stream('move_obstacle', (next) => { S = next; load(); });
    arm.view.enableDragMany({
        getPoints: () => S.obstacles.map(shapeCentroid),
        onDrag: (i, [x, y]) => moveObstacle({ index: i, x, y }),
        onEnd: async () => { S = await session.call('curve'); load(); }, radius: 26,
    });
    const setQ = session.stream('set_q', (next) => { Object.assign(S, next); status(); draw(); drawPlots(); });
    const inSquare = ([x, y]) => x >= 0 && x <= TWO_PI && y >= 0 && y <= TWO_PI;
    enablePointer(cs.view, { markers: () => [S.q], onMarker: (_, w) => setQ({ q: intoTorus(w) }), onFree: (w) => { if (inSquare(w)) setQ({ q: intoTorus(w) }); } });
    arm.view.redraw = draw;
    cs.view.redraw = draw;

    function circles(g, centres, radii, color, width = 1.2) {
        const ctx = g.ctx;
        ctx.save(); ctx.strokeStyle = color; ctx.lineWidth = width; ctx.setLineDash([]);
        ctx.beginPath();
        centres.forEach(([x, y], i) => {
            const [sx, sy] = g.view.toScreen([x, y]);
            const r = radii[i] * g.view.kx;
            ctx.moveTo(sx + r, sy); ctx.arc(sx, sy, r, 0, TWO_PI);
        });
        ctx.stroke(); ctx.restore();
    }

    function draw() {
        arm.view.draw((g) => {
            const p = g.p;
            g.frame({ step: 0.5, axes: false });
            drawObstacles(g, S.obstacles);
            circles(g, S.obstacle_spheres.centres, S.obstacle_spheres.radii, alpha(p.inkSoft, 0.75), 1);
            drawBase(g);
            drawCapsuleArm(g, S.points, S.radius, { color: S.exact > 0 ? p.accent : p.red });
            circles(g, S.robot_spheres.centres, S.robot_spheres.radii, alpha(p.accent, 0.7), 1.2);
            const [a, b] = S.pair_points;
            g.line(a, b, { color: p.gripR, width: 2.2 });
            g.point(a, { r: 3, color: p.gripR, ring: null }); g.point(b, { r: 3, color: p.gripR, ring: null });
            g.line(S.exact_pa, S.exact_pb, { color: p.red, width: 1.6, dash: [3, 3] });
            g.point(S.exact_pa, { r: 3, color: p.red, ring: null }); g.point(S.exact_pb, { r: 3, color: p.red, ring: null });
        });
        cs.view.draw((g) => {
            const p = g.p;
            const finish = cspaceFrame(g);
            const both = rgba(p.ink, 0.5), fa = rgba(p.gripR, 0.45), miss = rgba(p.red, 0.9);
            drawGrid(g, S.grid.compare, S.grid.k, (v) => (v === 3 ? both : v === 2 ? fa : v === 1 ? miss : null), { key: 'sph' });
            finish();
            const c = planColors(p);
            g.point(S.start, { r: 5, color: S.endpoints_rejected[0] ? p.red : c.start, ring: p.surface });
            g.text(S.start, 'start', { dx: 8, dy: -6, size: 10, color: c.start });
            g.point(S.goal, { r: 5, color: S.endpoints_rejected[1] ? p.red : c.goal, ring: p.surface });
            g.text(S.goal, 'goal', { dx: 8, dy: -6, size: 10, color: c.goal });
            g.point(S.q, { r: 6.5, color: p.surface, ring: p.accent });
            g.point(S.q, { r: 3.2, color: p.accent, ring: null });
        });
    }

    function drawPlots() {
        const p = palette();
        const ks = Array.from({ length: S.k_max }, (_, i) => i + 1);
        const lo = Math.min(0, S.exact, ...S.curve_q), hi = Math.max(0, S.exact, ...S.curve_q);
        distPlot.plot.opts.y = niceRange(lo - 0.05 * (hi - lo + 1e-3), hi + 0.05 * (hi - lo + 1e-3));
        distPlot.plot.set({
            series: [{ x: ks, y: S.curve_q, color: p.gripR, width: 2 }],
            markers: [{ x: S.k, y: S.curve_q[S.k - 1], color: p.gripR, r: 5 }],
            hlines: [{ y: S.exact, color: p.red, dash: [5, 4], width: 1.6 }, { y: 0, color: alpha(p.ink, 0.5), dash: [2, 3] }],
        });
        distPlot.setLegend([{ label: 'spheres', color: p.gripR }, { label: 'exact', color: p.red, dash: 'dashed' }]);
        areaPlot.plot.set({
            series: [{ x: ks, y: S.curve, color: p.gripR, width: 2 }],
            markers: [{ x: S.k, y: S.curve[S.k - 1], color: p.gripR, r: 5 }],
            hlines: [{ y: S.curve_exact, color: p.ink, dash: [5, 4], width: 1.6 }],
        });
        areaPlot.setLegend([{ label: `spheres, ${S.side} × ${S.side} cells per obstacle${S.curve_stale ? ' (updating…)' : ''}`, color: p.gripR },
            { label: 'exact', color: p.ink, dash: 'dashed' }]);
    }

    function status() {
        values.set('q', fmtQ(S.q));
        values.set('exact', `${S.exact.toFixed(3)} · ${S.exact_status}`, S.exact > 0.005 ? 'good' : 'bad');
        values.set('sph', `${S.spheres.toFixed(3)} · ${S.spheres_status}`, S.spheres > 0.005 ? 'good' : 'bad');
        values.set('pairs', `${S.robot_count} × ${S.obstacle_count} = ${S.pairs}`);
        let text;
        if (S.exact > 0.005 && S.spheres <= 0.005) text = 'False alarm: the robot is free, the sphere model reports a contact. Conservative: a planner would reject this configuration.';
        else if (S.exact > 0.005) text = `Both free. The sphere distance is smaller than the exact one (${S.spheres.toFixed(3)} ≤ ${S.exact.toFixed(3)}): it never overestimates it.`;
        else text = 'Both in contact or in penetration. With overlapping shapes the two numbers measure different things: only their sign matters.';
        note.replaceChildren(label(text));
    }

    function load() {
        kSlider.set(S.k); sideSlider.set(S.side);
        status();
        areaValues.set('exact', `${(100 * S.exact_fraction).toFixed(1)} %`);
        areaValues.set('sph', `${(100 * S.sphere_fraction).toFixed(1)} %`);
        areaValues.set('fa', `${(100 * S.false_alarm).toFixed(1)} % of C`, S.false_alarm > 0.1 ? 'bad' : '');
        areaValues.set('miss', String(S.missed), S.missed === 0 ? 'good' : 'bad');
        const rej = S.endpoints_rejected;
        areaValues.set('start', rej[0] || rej[1] ? `${rej[0] ? 'start' : ''}${rej[0] && rej[1] ? ', ' : ''}${rej[1] ? 'goal' : ''} rejected` : 'both free',
            rej[0] || rej[1] ? 'bad' : 'good');
        draw(); drawPlots();
    }

    load();
}

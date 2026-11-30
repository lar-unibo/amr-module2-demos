// Lecture 5, demo 5 - TrajOpt: sequential convex optimization.
import { dataTable } from '../lib/cams.js';
import { cspaceFrame, drawBase, drawCSpace, drawCapsuleArm, drawGrid, drawObstacles, drawPath, enablePointer, intoTorus,
    planColors, rgba } from '../lib/cspace.js';
import { drawTarget } from '../lib/arm.js';
import { playback } from '../lib/servo.js';
import { alpha, palette } from '../lib/theme.js';
import { button, card, h, label, readouts, segmented, slider } from '../lib/ui.js';
import { planeCard, plotCard } from '../lib/widgets.js';

export async function mount({ workspace, session, state, options }) {
    let S = state;
    if (options.preset) S = await session.call('preset', { name: options.preset });
    let it = 0, wp = 0;                            // iteration shown, waypoint of the arm

    const arm = planeCard('Workspace', { rect: S.workspace, flipY: true }, {
        note: 'drag the target (end-effector goal)',
        legendItems: (p) => [
            { label: 'arm at the waypoints', color: p.accent, kind: 'line' },
            { label: 'pairs closer than $d_\\text{check}$', color: p.red, kind: 'line' },
            { label: 'end-effector path', color: planColors(p).path, kind: 'line' },
        ],
    });
    const cs = planeCard('Trajectory in the C-space', { rect: { x0: -0.45, x1: 6.5, y0: -0.5, y1: 6.45 }, flipY: true }, {
        note: 'drag the start or the goal',
        legendItems: (p) => [
            { label: 'C-obstacles', color: alpha(p.ink, 0.55), kind: 'dot' },
            { label: '$\\text{sd}<d_\\text{safe}$', color: p.red, kind: 'dot' },
            { label: 'initialization', color: alpha(p.ink, 0.6), kind: 'dashed' },
            { label: 'current iterate', color: p.gripR, kind: 'line' },
        ],
    });
    for (const c of [arm, cs]) c.canvas.style.height = 'clamp(320px, 46vh, 470px)';

    // ---- playback of the iterations and of the motion
    const iterPlayer = playback({ onFrame: (k) => { it = k; showIteration(); }, format: (k, n) => `iterate ${k} / ${n - 1}` });
    const event = h('p', { class: 'equation-note' });
    const loops = readouts([
        { key: 'loops', label: 'penalty · convexify · trust region' }, { key: 'mu', label: 'penalty $\\mu$' },
        { key: 's', label: 'trust region $s$' }, { key: 'ratio', label: 'true / model improvement' },
        { key: 'cost', label: '$f=\\sum\\|\\bq_{k+1}-\\bq_k\\|^2$' }, { key: 'viol', label: 'violation $\\sum|g|^++\\sum|h|$' },
    ]);
    const iterCard = card('Iterations (slide 46)', 'one row per trust-region step');
    iterCard.body.append(iterPlayer.el, event, loops.el);
    const motionPlayer = playback({ onFrame: (k) => { wp = k; draw(); }, format: (k, n) => `waypoint ${k + 1} / ${n}` });
    const motionCard = card('Move the arm along the trajectory', '');
    motionCard.body.append(motionPlayer.el);

    // ---- controls
    const send = session.stream('set', (next) => { S = next; load(); });
    // the initializations depend on the kind of goal: rebuilt when their labels change
    const initHolder = h('span');
    let initChoice = null, initLabels = '';
    function setInitOptions() {
        const labels = S.inits.map((o) => o.label).join('|');
        if (labels === initLabels) return;
        initLabels = labels;
        initChoice = segmented({ options: S.inits.map((o) => ({ value: o.value, label: o.label })), value: S.init,
            onChange: async (v) => { S = await session.call('initialize', { init: v }); load(); } });
        initHolder.replaceChildren(initChoice.el);
    }
    setInitOptions();
    const kSlider = slider({ label: 'waypoints $K$', min: 6, max: 40, step: 1, value: S.K, format: (v) => String(v), onInput: (v) => send({ K: v }) });
    const safe = slider({ label: 'safety margin $d_\\text{safe}$', min: 0, max: 0.2, step: 0.01, value: S.d_safe, format: (v) => v.toFixed(2), onInput: (v) => send({ d_safe: v }) });
    const check = slider({ label: 'checker range $d_\\text{check}$', min: 0.05, max: 0.6, step: 0.01, value: S.d_check, format: (v) => v.toFixed(2), onInput: (v) => send({ d_check: v }) });
    const where = segmented({ options: [{ value: 'motion', label: 'along the motion' }, { value: 'waypoints', label: 'at the waypoints only' }],
        value: S.check, onChange: (v) => send({ check: v }) });
    const kind = segmented({ options: [{ value: 'joint', label: 'a configuration' }, { value: 'position', label: 'an end-effector position' }],
        value: S.kind, onChange: (v) => send({ kind: v }) });
    const preset = (name) => async () => { S = await session.call('preset', { name }); load(); };
    const controls = card('TrajOpt', 'slides 42–50');
    const tableHolder = h('div', { class: 'table-scroll' });
    controls.body.append(
        h('div', { class: 'toolbar', style: 'padding-top:0' },
            button('easy', preset('easy'), { small: true }),
            button('local minimum', preset('local'), { small: true, title: 'the straight line gets stuck' }),
            button('multiple initializations', preset('multi'), { small: true, title: 'TrajOpt-Multi' }),
            button('from RRT-Connect', preset('rrt'), { small: true, title: 'smooth a sampling-based path' }),
            button('end-effector goal', preset('position'), { small: true })),
        h('div', { class: 'choice-row' }, h('span', {}, 'initialization'), initHolder,
            button('try all straight lines', async () => { S = await session.call('initialize', { init: 'multi' }); load(); }, { small: true })),
        h('div', { class: 'choice-row' }, h('span', {}, 'goal'), kind.el),
        h('div', { class: 'choice-row' }, h('span', {}, 'collision constraint'), where.el),
        kSlider.el, safe.el, check.el);
    const values = readouts([
        { key: 'status', label: 'result' }, { key: 'cost', label: 'cost $f$' }, { key: 'its', label: 'iterations (QPs)' },
        { key: 'ms', label: 'time' }, { key: 'clear', label: 'smallest sd along the motion' }, { key: 'init', label: 'initialization: smallest sd' },
    ]);
    const note = h('p', { class: 'equation-note' });
    controls.body.append(values.el, note, tableHolder);

    const costPlot = plotCard('Cost and violation', { xLabel: 'iterate', logY: true }, { size: 'tall' });
    const loopPlot = plotCard('Penalty $\\mu$ and trust region $s$', { xLabel: 'iterate', logY: true }, { size: 'tall' });

    workspace.append(h('section', { class: 'views' }, arm.el, cs.el), h('section', { class: 'views' }, iterCard.el, motionCard.el),
        h('section', { class: 'views' }, controls.el, h('div', {}, costPlot.el, loopPlot.el)));

    // ---- interaction
    const setEnd = session.stream('set_endpoint', (next) => { S = next; load(); });
    enablePointer(cs.view, { markers: () => [S.start, S.goal], onMarker: (i, w) => setEnd({ which: i === 0 ? 'start' : 'goal', q: intoTorus(w) }) });
    const setPoint = session.stream('set_goal_point', (next) => { S = next; load(); });
    arm.view.enableDrag({ getPoint: () => S.goal_point, onDrag: ([x, y]) => setPoint({ x, y }), radius: 18 });
    arm.view.redraw = draw;
    cs.view.redraw = draw;

    const record = () => S.records[Math.min(it, S.records.length - 1)];

    function draw() {
        const R = record();
        arm.view.draw((g) => {
            const p = g.p, c = planColors(p);
            g.frame({ step: 0.5, axes: false });
            drawObstacles(g, S.obstacles, { labels: false });
            drawBase(g);
            if (S.kind === 'position') drawTarget(g, S.goal_point, { color: c.goal, label: 'target' });
            else drawCapsuleArm(g, S.goal_points, S.radius, { color: c.goal, ghost: true });
            if (!R) return;
            R.points.forEach((pts) => g.polyline(pts, { color: alpha(p.accent, 0.16), width: 1.4 }));
            g.polyline(R.points.map((f) => f[2]), { color: c.path, width: 1.8 });
            R.pairs.pa.forEach((a, i) => g.line(a, R.pairs.pb[i], { color: R.pairs.sd[i] < S.d_safe ? p.red : alpha(p.red, 0.4), width: 1.4 }));
            const k = Math.min(wp, R.points.length - 1);
            drawCapsuleArm(g, R.points[k], S.radius, { color: p.accent });
        });
        cs.view.draw((g) => {
            const p = g.p, c = planColors(p);
            const finish = cspaceFrame(g);
            drawCSpace(g, S.grid, { components: false, key: 'traj' });
            const lo = -0.5, hi = 1.5, margin = rgba(p.red, 0.3);
            drawGrid(g, S.grid.sd, S.grid.k, (v) => {
                if (v === 255) return null;
                const sd = lo + v / 254 * (hi - lo);
                return sd > 0 && sd < S.d_safe ? margin : null;
            }, { key: `margin${S.d_safe}` });
            finish();
            if (S.records.length) {
                drawPath(g, S.records[0].wrapped, { torus: true, color: alpha(p.ink, 0.55), width: 1.4, dash: [5, 4] });
                if (R) {
                    drawPath(g, R.wrapped, { torus: true, color: c.path, width: 2.6 });
                    R.wrapped.forEach((q) => g.point(q, { r: 2.6, color: c.path, ring: null }));
                    g.point(R.wrapped[Math.min(wp, R.wrapped.length - 1)], { r: 5, color: p.accent, ring: p.surface });
                }
            }
            g.point(S.start, { r: 6, color: c.start, ring: p.surface });
            g.text(S.start, 'start', { dx: 8, dy: -6, size: 10, color: c.start });
            g.point(S.goal, { r: 6, color: c.goal, ring: p.surface });
            g.text(S.goal, S.kind === 'position' ? 'goal (initial)' : 'goal', { dx: 8, dy: -6, size: 10, color: c.goal });
        });
    }

    function drawPlots() {
        const p = palette();
        const xs = S.records.map((_, i) => i);
        const pos = (v) => (v > 1e-9 ? v : NaN);
        costPlot.plot.set({
            series: [{ x: xs, y: S.records.map((r) => r.cost), color: p.accent, width: 2 },
                { x: xs, y: S.records.map((r) => pos(r.violation)), color: p.red, width: 2 }],
            vlines: [{ x: it, color: alpha(p.ink, 0.5), dash: [3, 3] }],
        });
        costPlot.setLegend([{ label: 'cost $f$', color: p.accent }, { label: 'violation (0 is not drawn)', color: p.red }]);
        loopPlot.plot.set({
            series: [{ x: xs, y: S.records.map((r) => r.mu), color: p.gripL, width: 2 },
                { x: xs, y: S.records.map((r) => r.s), color: p.gripR, width: 2 }],
            markers: S.records.slice(1).map((r, i) => ({ x: i + 1, y: r.s, color: r.accepted ? p.green : p.red, r: 3.5 })),
            vlines: [{ x: it, color: alpha(p.ink, 0.5), dash: [3, 3] }],
        });
        loopPlot.setLegend([{ label: '$\\mu$', color: p.gripL }, { label: '$s$ after the step', color: p.gripR },
            { label: 'accepted', color: p.green }, { label: 'rejected', color: p.red }]);
    }

    function showIteration() {
        const R = record();
        if (!R) return;
        const [pen, conv, tr] = R.loops;
        loops.set('loops', pen === null ? 'start' : `${pen} · ${conv} · ${tr}`);
        loops.set('mu', R.mu.toPrecision(3));
        loops.set('s', R.s_used === null ? R.s.toPrecision(2) : `${R.s_used.toPrecision(2)} → ${R.s.toPrecision(2)}`);
        loops.set('ratio', R.ratio === null ? '—' : R.ratio.toFixed(2), R.accepted === null ? '' : R.accepted ? 'good' : 'bad');
        loops.set('cost', R.cost.toFixed(3));
        loops.set('viol', R.violation.toExponential(1), R.max_violation <= 1e-3 ? 'good' : 'bad');
        let text = R.event === 'initialization' ? 'The initial trajectory.' : `Convex subproblem solved with ${R.active} linearized collision terms. `;
        if (R.event !== 'initialization') text += R.accepted ? 'The true merit improved enough: step accepted, trust region enlarged.' : 'The model promised more than the true merit gave: step rejected, trust region shrunk.';
        const extra = R.event.split(', ').slice(1).join(', ');
        if (extra) text += ` Then: ${extra}.`;
        event.replaceChildren(label(text));
        draw(); drawPlots();
    }

    function load() {
        setInitOptions();
        initChoice.set(S.init === 'multi' ? S.run_init : S.init); kSlider.set(S.K); safe.set(S.d_safe); check.set(S.d_check); where.set(S.check); kind.set(S.kind);
        const ok = S.feasible;
        values.set('status', S.status, ok ? 'good' : 'bad');
        values.set('cost', S.cost === undefined ? '—' : S.cost.toFixed(3));
        values.set('its', S.iterations === undefined ? '—' : `${S.iterations} (${S.qps})`);
        values.set('ms', `${S.total_ms.toFixed(0)} ms`);
        values.set('clear', S.clearance === undefined ? '—' : S.clearance.toFixed(3), S.clearance >= S.d_safe - 0.005 ? 'good' : 'bad');
        values.set('init', S.init_clearance === undefined ? '—' : S.init_clearance.toFixed(3), S.init_clearance > 0 ? 'good' : 'bad');
        let text = '';
        if (!S.records.length) text = S.status;
        else if (ok && S.clearance >= S.d_safe - 0.005) text = 'Feasible: every link keeps $d_\\text{safe}$ from every obstacle along the whole motion.';
        else if (ok) text = 'Feasible for the optimizer, which only checked the waypoints, but the arm passes through an obstacle between two of them.';
        else text = 'The penalty limit was reached with the constraints still violated: a local minimum. Try another initialization.';
        if (S.kind === 'position' && S.records.length) text += ` End-effector error ${S.ee_error.toExponential(1)}.`;
        note.replaceChildren(label(text));
        tableHolder.replaceChildren();
        if (S.table) {
            tableHolder.append(h('p', { class: 'equation-note' }, label('TrajOpt-Multi: every straight line, the best feasible result is kept.')),
                dataTable([{ key: 'init', label: 'initialization' }, { key: 'res', label: 'result' }, { key: 'cost', label: '$f$', digits: 3 },
                    { key: 'iterations', label: 'iterations', digits: 0 }, { key: 'ms', label: 'ms', digits: 0 }],
                S.table.map((r) => ({ ...r, res: r.feasible ? 'feasible' : 'stuck', className: r.chosen ? 'highlight' : '' }))));
        }
        it = Math.max(0, S.records.length - 1);
        iterPlayer.load(Math.max(1, S.records.length), 0.25, { at: 'end' });
        motionPlayer.load(S.K, 0.08, { at: 'start' });
        showIteration();
    }

    load();
}

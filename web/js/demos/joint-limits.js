// Lecture 4, demo 5 - Inequality task: a joint limit above the end effector, with activation functions.
import { armColors, drawArm, drawGround, drawSector, drawTarget, frameAt } from '../lib/arm.js';
import { cursor, playback } from '../lib/servo.js';
import { alpha, palette } from '../lib/theme.js';
import { button, card, h, label, readouts, segmented, slider } from '../lib/ui.js';
import { planeCard, plotCard, plotsGrid } from '../lib/widgets.js';

const RECT = { x0: -1.5, x1: 2.6, y0: -1.3, y1: 2.6 };
const MODES = [
    { value: 'none', label: 'no joint-limit task' },
    { value: 'switch', label: 'on/off at $q_M$' },
    { value: 'smooth', label: 'smooth $\\alpha$, plain $(AJ)^{\\#}A$' },
    { value: 'regularized', label: 'smooth $\\alpha$ + regularization' },
];

export async function mount({ workspace, session, state, options }) {
    let S = state;
    let k = 0;
    if (options.preset) S = await session.call('preset', { name: options.preset });
    if (options.mode) S = await session.call('set', { mode: options.mode });

    const scene = planeCard('Arm', { rect: RECT, flipY: true }, {
        note: 'drag the target',
        legendItems: (p) => [
            { label: 'arm', color: armColors(p).arm, kind: 'line' },
            { label: 'without the joint-limit task', color: alpha(p.ink, 0.3), kind: 'line' },
            { label: 'elbow: buffer', color: armColors(p).buffer, kind: 'line' },
            { label: 'beyond $q_M$', color: p.red, kind: 'line' },
        ],
    });
    scene.canvas.style.height = 'clamp(340px, 50vh, 500px)';
    const player = playback({ onFrame: (i) => { k = i; drawScene(); drawPlots(); } });
    const runCard = card('Run', 'priority: joint limit, then end-effector position, then $\\min\\|\\dot\\bq\\|$');
    runCard.body.append(player.el);

    // ---- controls
    const send = session.stream('set', (next) => { S = next; load(); });
    const mode = segmented({ options: MODES, value: S.mode, onChange: (v) => send({ mode: v }) });
    const sBeta = slider({ label: 'buffer $\\beta$ (the reference aims at $x^{*}=q_M-\\beta$)', min: 0.05, max: 0.8, step: 0.01, value: S.beta,
        format: (v) => `${v.toFixed(2)} rad`, onInput: (v) => send({ beta: v }) });
    const preset = (name) => async () => { S = await session.call('preset', { name }); load(); };
    const presets = h('div', { class: 'toolbar', style: 'padding-top:4px' },
        button('redundancy helps', preset('redundancy'), { small: true, title: 'reachable with q2 <= qM, but the minimum-norm motion folds past it' }),
        button('target sacrificed', preset('sacrifice'), { small: true, title: 'too close to the base: not reachable with q2 <= qM' }),
        button('far from the limit', preset('free'), { small: true }));
    const controls = card('Controller', '');
    controls.body.append(h('div', { class: 'choice-row' }, mode.el), sBeta.el, presets);
    const values = readouts([
        { key: 'q2', label: 'largest $q_2$ (limit $q_M=1.6$)' }, { key: 'free', label: 'largest $q_2$ without the task' },
        { key: 'err', label: 'final $\\|\\tilde\\bx\\|$' }, { key: 'jump', label: 'largest change of $\\dot\\bq$ in one step' },
        { key: 'flips', label: 'reversals of $\\dot\\bq$, last 3 s' }, { key: 'sat', label: 'time at the speed limit' },
    ]);
    const note = h('p', { class: 'equation-note' });
    controls.body.append(values.el, note);

    const q2Plot = plotCard('Elbow angle $q_2$', { xLabel: 't (s)' }, { size: 'tall' });
    const aPlot = plotCard('Activation $\\alpha$', { xLabel: 't (s)', y: [-0.05, 1.1] }, { size: 'tall' });
    const ePlot = plotCard('End-effector error $\\|\\tilde\\bx\\|$', { xLabel: 't (s)', logY: true }, { size: 'tall' });
    const vPlot = plotCard('Joint velocities $\\dot\\bq$', { xLabel: 't (s)', y: [-2.2, 2.2] }, { size: 'tall' });

    workspace.append(h('section', { class: 'views' }, scene.el, controls.el), runCard.el, plotsGrid(q2Plot, aPlot), plotsGrid(ePlot, vPlot));
    scene.view.redraw = drawScene;
    scene.view.enableDrag({ getPoint: () => S.target, onDrag: ([x, y]) => send({ target: [x, y] }), radius: 20 });

    const frameIndex = () => frameAt(k, 1, S.frames.length);
    const step = () => S.frames[frameIndex()];

    function drawScene() {
        scene.view.draw((g) => {
            const p = g.p, c = armColors(p);
            const i = frameIndex(), j = step();
            g.frame({ step: 0.5, axes: false });
            drawGround(g);
            if (S.mode !== 'none') drawArm(g, S.points_free[i], { color: alpha(p.ink, 0.22), width: 4, ee: false, jointRadius: 2.5 });
            const pts = S.points[i];
            // elbow range: buffer and forbidden zone, relative to link 1
            const base = S.q[j][0], elbow = pts[1], r = 0.42;
            drawSector(g, elbow, r, base + S.q_max - S.beta, base + S.q_max, { fill: alpha(c.buffer, 0.25), color: alpha(c.buffer, 0.6) });
            drawSector(g, elbow, r, base + S.q_max, base + S.q_max + 0.9, { fill: alpha(p.red, 0.15), color: alpha(p.red, 0.5) });
            g.polyline(S.ee_path.slice(0, i + 1), { color: alpha(c.ee, 0.6), width: 1.5 });
            drawArm(g, pts, { width: 6 });
            drawTarget(g, S.target, { color: c.target, label: 'target' });
        });
    }

    function drawPlots() {
        const p = palette(), c = armColors(p);
        const t = S.times, now = t[step()];
        q2Plot.plot.set({
            series: [{ x: t, y: S.q.map((q) => q[1]), color: c.arm, width: 2.2 }, { x: t, y: S.q2_free, color: alpha(p.ink, 0.4), width: 1.4, dash: [5, 4] }],
            hlines: [{ y: S.q_max, color: p.red, dash: [5, 4], width: 1.4 }, { y: S.q_max - S.beta, color: c.buffer, dash: [3, 3], width: 1.2 }],
            vlines: cursor(now, p),
        });
        q2Plot.setLegend([{ label: '$q_2$', color: c.arm }, { label: 'without the task', color: alpha(p.ink, 0.45), dash: 'dashed' },
            { label: '$q_M$', color: p.red, dash: 'dashed' }, { label: '$q_M-\\beta$', color: c.buffer, dash: 'dotted' }]);
        aPlot.plot.set({ series: [{ x: t, y: S.alpha, color: c.buffer, width: 2.2 }], vlines: cursor(now, p) });
        ePlot.plot.set({ series: [{ x: t, y: S.e_norm.map((v) => (v < 2e-6 ? NaN : v)), color: c.ee, width: 2.2 }], vlines: cursor(now, p) });
        vPlot.plot.set({
            series: [0, 1, 2].map((jj) => ({ x: t, y: S.qdot.map((v) => v[jj]), color: p.dof[jj], width: 1.6 })),
            hlines: [{ y: S.max_speed, dash: [2, 3] }, { y: -S.max_speed, dash: [2, 3] }], vlines: cursor(now, p),
        });
        vPlot.setLegend([0, 1, 2].map((jj) => ({ label: `$\\dot q_${jj + 1}$`, color: p.dof[jj] })));
    }

    function load() {
        mode.set(S.mode); sBeta.set(S.beta);
        values.set('q2', S.max_q2.toFixed(3), S.max_q2 > S.q_max + 1e-3 ? 'bad' : 'good');
        values.set('free', S.max_q2_free.toFixed(3), S.max_q2_free > S.q_max ? 'bad' : '');
        values.set('err', S.final_error < 1e-4 ? '< 1e-4' : S.final_error.toFixed(3), S.final_error < 1e-3 ? 'good' : '');
        values.set('jump', `${S.max_jump.toFixed(2)} rad/s`, S.max_jump > 1 ? 'bad' : '');
        values.set('flips', String(S.flips), S.flips > 10 ? 'bad' : '');
        values.set('sat', `${S.saturated.toFixed(2)} s`, S.saturated > 1 ? 'bad' : '');
        const texts = {
            none: 'Minimum-norm motion only: nothing keeps the elbow below $q_M$.',
            switch: 'The task switches fully on at $q_M$ and off just below it.',
            smooth: 'Any $\\alpha>0$ counts as fully active for $(AJ)^{\\#}A$: the elbow is locked at the edge of the buffer, $q_M-\\beta$.',
            regularized: 'The elbow is released gradually across the buffer; the freedom it gives back goes to the end effector.',
        };
        note.replaceChildren(label(texts[S.mode]));
        player.load(S.frames.length, (S.frames[1] - S.frames[0]) * S.dt, { at: 'end' });
    }

    load();
}

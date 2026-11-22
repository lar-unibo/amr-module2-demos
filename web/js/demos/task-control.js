// Lecture 4, demo 2 - Task control (CLIK) and a secondary task in the null space.
import { armColors, drawArm, drawGround, drawTarget, frameAt } from '../lib/arm.js';
import { cursor, playback } from '../lib/servo.js';
import { alpha, palette } from '../lib/theme.js';
import { button, card, fmt, h, label, readouts, segmented, slider, toggle } from '../lib/ui.js';
import { planeCard, plotCard, plotsGrid } from '../lib/widgets.js';

const RECT = { x0: -1.7, x1: 3.2, y0: -1.9, y1: 3.0 };

export async function mount({ workspace, session, state, options }) {
    let S = state;
    let k = 0;
    if (options.preset) S = await session.call('preset', { name: options.preset });

    const scene = planeCard('Arm', { rect: RECT, flipY: true }, {
        note: 'drag the target',
        legendItems: (p) => [
            { label: 'with $N\\dot\\bq_0$', color: armColors(p).arm, kind: 'line' },
            { label: 'without', color: alpha(p.accent, 0.3), kind: 'line' },
            { label: 'rest posture $\\bq_r$', color: armColors(p).rest, kind: 'dashed' },
            { label: 'desired $\\bx_d(t)$', color: p.red, kind: 'ring' },
        ],
    });
    scene.canvas.style.height = 'clamp(340px, 50vh, 500px)';
    const player = playback({ onFrame: (i) => { k = i; drawScene(); drawPlots(); } });
    const runCard = card('Run', '');
    runCard.body.append(player.el);

    // ---- controls
    const send = session.stream('set', (next) => { S = next; load(); });
    const reference = segmented({ options: [{ value: 'point', label: 'point ($\\dot\\bx_d=0$)' }, { value: 'circle', label: 'circle' }],
        value: S.reference, onChange: (v) => send({ reference: v }) });
    const gain = slider({ label: 'feedback gain $K=kI$', min: 0, max: 10, step: 0.1, value: S.k,
        format: (v) => (v === 0 ? 'off' : `${v.toFixed(1)} 1/s`), onInput: (v) => send({ k: v }) });
    const ff = toggle({ label: 'feedforward $\\dot\\bx_d$', value: S.feedforward, onChange: (v) => send({ feedforward: v }) });
    const secondary = slider({ label: 'secondary task $\\dot\\bq_0=-k_0(\\bq-\\bq_r)$, gain $k_0$', min: 0, max: 5, step: 0.1, value: S.k0,
        format: (v) => (v === 0 ? 'off' : v.toFixed(1)), onInput: (v) => send({ k0: v }) });
    const preset = (name) => async () => { S = await session.call('preset', { name }); load(); };
    const presets = h('div', { class: 'toolbar', style: 'padding-top:4px' },
        button('reach a point', preset('point'), { small: true }),
        button('+ secondary task', preset('secondary'), { small: true }),
        button('track a circle', preset('circle'), { small: true }),
        button('no feedback', preset('no-feedback'), { small: true, title: 'feedforward only' }));
    const controls = card('Controller', 'slide 24: $\\dot\\bq=J^\\#(\\dot\\bx_d+K\\tilde\\bx)+N\\dot\\bq_0$');
    controls.body.append(h('div', { class: 'choice-row' }, h('span', {}, 'reference'), reference.el, ff.el), gain.el, secondary.el, presets);
    const values = readouts([
        { key: 't5', label: 'time to 5 %: $\\ln 20/k$' }, { key: 'final', label: 'final $\\|\\tilde\\bx\\|$' },
        { key: 'late', label: 'largest $\\|\\tilde\\bx\\|$, second half' }, { key: 'gap', label: 'largest change of $\\|\\tilde\\bx\\|$ due to $N\\dot\\bq_0$' },
        { key: 'H', label: '$H=\\frac12\\|\\bq-\\bq_r\\|^2$ at the end, with / without' },
    ]);
    const note = h('p', { class: 'equation-note' });
    controls.body.append(values.el, note);

    const errorPlot = plotCard('Task error $\\|\\tilde\\bx\\|$', { xLabel: 't (s)', logY: true }, { size: 'tall' });
    const hPlot = plotCard('Secondary cost $H(\\bq)$', { xLabel: 't (s)' }, { size: 'tall' });

    workspace.append(h('section', { class: 'views' }, scene.el, controls.el), runCard.el, plotsGrid(errorPlot, hPlot));
    scene.view.redraw = drawScene;
    scene.view.enableDrag({ getPoint: () => S.target, onDrag: ([x, y]) => { if (S.reference === 'point') send({ target: [x, y] }); }, radius: 20 });

    const frameIndex = () => frameAt(k, 1, S.frames.length);
    const step = () => S.frames[frameIndex()];

    function drawScene() {
        scene.view.draw((g) => {
            const p = g.p, c = armColors(p);
            g.frame({ step: 0.5, axes: true });
            drawGround(g);
            const i = frameIndex(), j = step();
            if (S.k0 > 0) drawArm(g, S.rest_points, { color: alpha(c.rest, 0.7), width: 2, dash: [5, 4], ee: false, jointRadius: 2.5 });
            if (S.reference === 'circle') g.polyline(S.x_d, { color: alpha(p.red, 0.35), width: 1.2, dash: [4, 4] });
            g.polyline(S.x.slice(0, j + 1), { color: alpha(c.ee, 0.6), width: 1.6 });
            if (S.k0 > 0) drawArm(g, S.points_without[i], { color: alpha(p.accent, 0.28), width: 5, ee: false, jointRadius: 3 });
            drawArm(g, S.points[i], { width: 6 });
            drawTarget(g, S.x_d[j], { color: p.red, label: S.reference === 'point' ? 'x_d' : '' });
        });
    }

    function drawPlots() {
        const p = palette(), c = armColors(p);
        const t = S.times, now = t[step()];
        const series = [{ x: t, y: S.e_norm, color: c.arm, width: 2.2 }];
        const legend = [{ label: 'with $N\\dot\\bq_0$', color: c.arm }];
        if (S.k0 > 0) {
            series.push({ x: t, y: S.e_norm_without, color: p.gripR, width: 1.6, dash: [6, 4] });
            legend.push({ label: 'without', color: p.gripR, dash: 'dashed' });
        }
        if (S.e_model) {
            series.push({ x: t, y: S.e_model, color: alpha(p.ink, 0.55), width: 1.2, dash: [2, 3] });
            legend.push({ label: '$\\|\\tilde\\bx_0\\|e^{-kt}$', color: alpha(p.ink, 0.55), dash: 'dotted' });
        }
        errorPlot.plot.set({ series: series.map((s) => ({ ...s, y: s.y.map((v) => (v < 2e-6 ? NaN : v)) })), vlines: cursor(now, p) });
        errorPlot.setLegend(legend);
        hPlot.plot.set({
            series: [{ x: t, y: S.H, color: c.arm, width: 2.2 }, { x: t, y: S.H_without, color: p.gripR, width: 1.6, dash: [6, 4] }],
            vlines: cursor(now, p),
        });
        hPlot.setLegend([{ label: 'with $N\\dot\\bq_0$', color: c.arm }, { label: 'without', color: p.gripR, dash: 'dashed' }]);
    }

    function load() {
        reference.set(S.reference); gain.set(S.k); ff.set(S.feedforward); secondary.set(S.k0);
        values.set('t5', S.time_5pct === null ? '—' : `${S.time_5pct.toFixed(2)} s`);
        values.set('final', S.final_error.toExponential(1));
        values.set('late', S.max_error_late.toExponential(1));
        values.set('gap', S.k0 > 0 ? S.invariance_gap.toExponential(1) : '—');
        values.set('H', `${fmt(S.H[S.H.length - 1], 2)} / ${fmt(S.H_without[S.H_without.length - 1], 2)}`);
        let text = '';
        if (S.reference === 'point') {
            text = S.k > 0 ? `Regulation: $\\dot{\\tilde\\bx}=-K\\tilde\\bx$, a straight line on the log scale with slope $-k$.` : 'With $K=0$ and $\\dot\\bx_d=0$ nothing moves.';
        } else if (S.feedforward && S.k > 0) {
            text = 'Feedforward and feedback: the error stays at the level of the integration error.';
        } else if (S.feedforward) {
            text = 'Feedforward only: the joint velocities are integrated in open loop, and the end effector drifts away from the circle.';
        } else if (S.k > 0) {
            text = `Feedback only: the end effector lags behind the reference by about $R\\omega/k = ${(0.5 / S.k).toFixed(3)}$.`;
        }
        if (S.k0 > 0) text += ' The posture changes (lower $H$), the task error does not.';
        note.replaceChildren(label(text));
        player.load(S.frames.length, (S.frames[1] - S.frames[0]) * S.dt, { at: 'end' });
    }

    load();
}

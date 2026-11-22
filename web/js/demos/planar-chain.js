// Lecture 4, demo 4 - Example: n-link planar manipulator, three tasks, successive vs augmented projections.
import { armColors, deg, drawArm, drawGround, drawHeading, drawTarget } from '../lib/arm.js';
import { cursor, playback } from '../lib/servo.js';
import { alpha, palette } from '../lib/theme.js';
import { button, card, h, label, readouts, slider } from '../lib/ui.js';
import { planeCard, plotCard, plotsGrid } from '../lib/widgets.js';

const RECT = { x0: -1.6, x1: 2.4, y0: -0.9, y1: 2.5 };
const METHODS = { successive: 'Successive projections, $N_aN_b$', augmented: 'Augmented projections, $N_{ab}$' };
const KIND = { orthogonal: 'orthogonal', independent: 'independent', dependent: 'dependent' };

export async function mount({ workspace, session, state, options }) {
    let S = state;
    let k = 0;
    if (options.preset) S = await session.call('preset', { name: options.preset });

    const views = {};
    for (const [method, title] of Object.entries(METHODS)) {
        views[method] = planeCard(title, { rect: RECT, flipY: true }, {
            note: 'drag the targets',
            legendItems: method === 'successive' ? (p) => [
                { label: 'a: end-effector position', color: p.red, kind: 'ring' },
                { label: 'b: orientation', color: p.red, kind: 'dashed' },
                { label: 'c: end of link $m$', color: armColors(p).point, kind: 'ring' },
            ] : null,
        });
        views[method].canvas.style.height = 'clamp(300px, 44vh, 440px)';
    }
    const player = playback({ onFrame: (i) => { k = i; drawViews(); drawPlots(); } });
    const runCard = card('Run', '$\\dot\\bq=J_a^\\#K_a\\tilde\\bx_a+N_aJ_b^\\#K_b\\tilde x_b+\\bar NJ_c^\\#K_c\\tilde\\bx_c$');
    const finals = readouts([
        { key: 'successive', label: 'final $\\|\\tilde\\bx_a\\|$, $|\\tilde x_b|$, $\\|\\tilde\\bx_c\\|$, successive' },
        { key: 'augmented', label: 'final errors, augmented' },
    ]);
    runCard.body.append(player.el, finals.el);

    // ---- controls
    const send = session.stream('set', (next) => { S = next; load(); });
    const sN = slider({ label: 'joints $n$', min: 4, max: 12, step: 1, value: S.n, format: (v) => String(v), onInput: (v) => send({ n: v }) });
    const sM = slider({ label: 'task $c$: end of link $m$', min: 2, max: S.n - 1, step: 1, value: S.m, format: (v) => String(v), onInput: (v) => send({ m: v }) });
    const sB = slider({ label: 'task $b$: orientation $x_b^{*}$', min: -180, max: 180, step: 1, value: deg(S.x_b), format: (v) => `${v.toFixed(0)}°`,
        onInput: (v) => send({ x_b: v * Math.PI / 180 }) });
    const gains = ['a', 'b', 'c'].map((t, i) => slider({ label: `gain $K_${t}$`, min: 0.2, max: 10, log: true, value: S.gains[i], format: (v) => v.toFixed(2),
        onInput: (v) => send({ [`k${t}`]: v }) }));
    const preset = (name) => async () => { S = await session.call('preset', { name }); load(); };
    const presets = h('div', { class: 'toolbar', style: 'padding-top:4px' },
        button('compatible targets', preset('compatible'), { small: true }),
        button('c out of place', preset('conflict'), { small: true, title: 'the target of c moved: reachable, but not together with a and b' }),
        button('$m=n-2$', preset('dependent'), { small: true }));
    const controls = card('Chain and tasks', 'priority: $a$, then $b$, then $c$');
    controls.body.append(presets, sN.el, sM.el, sB.el, h('p', { class: 'slider-group-title' }, 'gains'), ...gains.map((g) => g.el));

    const rankCard = card('Independency of $c$', 'slide 43, at the start configuration');
    const ranks = readouts([
        { key: 'c', label: '$\\rho(J_c^T)$' }, { key: 'ab', label: '$\\rho([J_a^T\\ J_b^T])$' },
        { key: 'abc', label: '$\\rho([J_a^T\\ J_b^T\\ J_c^T])$' }, { key: 'verdict', label: '$c$ vs $[J_a;J_b]$' },
        { key: 'pairs', label: 'pairs $ab$, $ac$, $bc$' },
    ]);
    const rankNote = h('p', { class: 'equation-note' });
    rankCard.body.append(ranks.el, rankNote);

    const plots = {
        successive: plotCard('Errors, successive projections', { xLabel: 't (s)', logY: true }, { size: 'tall' }),
        augmented: plotCard('Errors, augmented projections', { xLabel: 't (s)', logY: true }, { size: 'tall' }),
    };

    workspace.append(h('section', { class: 'views' }, views.successive.el, views.augmented.el), runCard.el,
        h('section', { class: 'plots' }, controls.el, rankCard.el), plotsGrid(plots.successive, plots.augmented));
    for (const method of Object.keys(METHODS)) {
        views[method].view.redraw = drawViews;
        views[method].view.enableDragMany({
            getPoints: () => [S.x_a, S.x_c], radius: 20,
            onDrag: (i, [x, y]) => send(i === 0 ? { x_a: [x, y] } : { x_c: [x, y] }),
        });
    }

    function drawViews() {
        for (const method of Object.keys(METHODS)) {
            views[method].view.draw((g) => {
                const p = g.p, c = armColors(p);
                const run = S.runs[method];
                const i = Math.min(k, run.points.length - 1);
                g.frame({ step: 0.5, axes: false });
                drawGround(g, { size: 0.22 });
                drawArm(g, S.start_points, { color: alpha(p.ink, 0.15), width: 3, ee: false, joints: false });
                g.polyline(run.c_path.slice(0, i + 1), { color: alpha(c.point, 0.6), width: 1.4 });
                g.polyline(run.ee_path.slice(0, i + 1), { color: alpha(c.ee, 0.6), width: 1.4 });
                drawArm(g, run.points[i], { width: 4.5, jointRadius: 3.2 });
                drawHeading(g, run.points[i][S.n], run.phi[i], { color: c.arm, length: 0.35 });
                g.point(run.points[i][S.m], { r: 5.5, color: c.point, ring: p.surface });
                drawTarget(g, S.x_a, { color: c.ee, r: 8 });
                drawHeading(g, S.x_a, S.x_b, { color: c.ee, length: 0.45, dash: [4, 3] });
                drawTarget(g, S.x_c, { color: c.point, r: 8 });
            });
        }
    }

    function drawPlots() {
        const p = palette(), c = armColors(p);
        const colors = [c.ee, p.series[4], c.point];
        const now = S.times[Math.min(k * S.draw_every, S.times.length - 1)];
        for (const method of Object.keys(METHODS)) {
            const E = S.runs[method].errors;
            plots[method].plot.set({
                series: [0, 1, 2].map((j) => ({ x: S.times, y: E.map((e) => (e[j] < 2e-6 ? NaN : e[j])), color: colors[j], width: 2 })),
                vlines: cursor(now, p),
            });
            plots[method].setLegend([{ label: '$\\|\\tilde\\bx_a\\|$', color: colors[0] }, { label: '$|\\tilde x_b|$ (rad)', color: colors[1] },
                { label: '$\\|\\tilde\\bx_c\\|$', color: colors[2] }]);
        }
    }

    function load() {
        sN.set(S.n);
        const m = sM.el.querySelector('input');
        m.max = String(S.n - 1);
        sM.set(S.m); sB.set(deg(S.x_b));
        gains.forEach((g, i) => g.set(S.gains[i]));
        ranks.set('c', String(S.ranks.c));
        ranks.set('ab', String(S.ranks.ab));
        ranks.set('abc', String(S.ranks.abc), S.independent ? 'good' : 'bad');
        ranks.set('verdict', S.independent ? `independent: ${S.ranks.c} + ${S.ranks.ab} = ${S.ranks.abc}` : `dependent: ${S.ranks.c} + ${S.ranks.ab} > ${S.ranks.abc}`,
            S.independent ? 'good' : 'bad');
        const kinds = ['ab', 'ac', 'bc'].map((key) => KIND[S.pairs[key]]);
        ranks.set('pairs', kinds.every((x) => x === kinds[0]) ? `all ${kinds[0]}` : kinds.join(', '));
        rankNote.replaceChildren(label(S.independent
            ? `Independent and not orthogonal: augmented projections converge (slide 43); for successive ones the sufficient conditions do not apply.`
            : S.m === S.n - 2
                ? `With $m=n-2$ a single link joins point $c$ to the last link: its fixed length ties $\\bx_a$, $x_b$ and $\\bx_c$ together, so the five task variables have rank 4. Independency needs $m\\leq n-3$ ($m$ counts links; counted by the joint where $c$ sits, as on slide 43, $m\\leq n-2$).`
                : `With $m=n-1$, $\\bx_c$ follows from $\\bx_a$ and $x_b$: rank 3.`));
        for (const method of Object.keys(METHODS)) {
            const f = S.runs[method].final;
            const tone = f[1] > 0.02 ? 'bad' : '';
            finals.set(method, f.map((v) => (v < 5e-5 ? '0' : v.toFixed(4))).join(', '), tone);
        }
        player.load(S.runs.augmented.points.length, S.dt * S.draw_every, { at: 'end' });
    }

    load();
}

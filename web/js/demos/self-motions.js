// Lecture 4, demo 1 - Redundancy: self-motions and the null space.
import { armColors, deg, drawArm, drawGround, drawHeading } from '../lib/arm.js';
import { matrixTex, num, setTex } from '../lib/cams.js';
import { alpha, palette } from '../lib/theme.js';
import { button, card, fmt, h, label, readouts, segmented, slider } from '../lib/ui.js';
import { planeCard, plotCard } from '../lib/widgets.js';

const RECT = { x0: -1.7, x1: 3.2, y0: -1.9, y1: 3.0 };

export async function mount({ workspace, session, state, options }) {
    let S = state;
    if (options.preset) S = await session.call('preset', { name: options.preset });

    const scene = planeCard('Arm', { rect: RECT, flipY: true }, {
        note: 'drag the end effector',
        legendItems: (p) => [
            { label: 'arm', color: armColors(p).arm, kind: 'line' },
            { label: 'configurations of the self-motion', color: alpha(p.accent, 0.35), kind: 'line' },
            { label: 'end-effector velocity of joint $j$ alone, $J\\,e_j$', color: p.gripR, kind: 'line' },
        ],
    });
    scene.canvas.style.height = 'clamp(360px, 54vh, 540px)';

    // ---- controls
    const send = session.stream('set', (next) => { S = next; load(); });
    const drag = session.stream('drag', (next) => { S = next; load(); });
    const move = session.stream('self_motion', (next) => { S = next; load(false); });
    const selfMotion = slider({ label: 'follow the self-motion: path length $s$ in joint space', min: -4.5, max: 4.5, step: 0.05,
        value: S.s, format: (v) => `${v.toFixed(2)} rad`, onInput: (s) => move({ s }) });
    const task = segmented({ options: [{ value: 'position', label: 'position ($m=2$)' }, { value: 'pose', label: 'position + orientation ($m=3$)' }],
        value: S.task, onChange: (v) => send({ task: v }) });
    const joints = segmented({ options: [{ value: 3, label: '3' }, { value: 4, label: '4' }], value: S.n, onChange: (v) => send({ n: v }) });
    let pushOptions = null;
    const pushHolder = h('span');
    const setPushOptions = () => {
        pushOptions = segmented({ options: Array.from({ length: S.n }, (_, j) => ({ value: j, label: String(j + 1) })), value: S.joint,
            onChange: (v) => send({ joint: v }) });
        pushHolder.replaceChildren(pushOptions.el);
    };
    const preset = (name) => async () => { S = await session.call('preset', { name }); load(); };
    const presets = h('div', { class: 'toolbar', style: 'padding-top:4px' },
        button('slide 3', preset('slide'), { small: true, title: 'the 3-link arm of the figure, end effector at (1.9, 1.0)' }),
        button('stretched', preset('stretched'), { small: true, title: 'almost aligned: close to a singularity' }),
        button('position + orientation', preset('pose'), { small: true, title: 'm = n = 3: no redundancy' }),
        button('4 joints', preset('four'), { small: true, title: 'n = 4, m = 2: two degrees of redundancy' }));
    const controls = card('Redundancy', '');
    controls.body.append(
        h('div', { class: 'choice-row' }, h('span', {}, 'task'), task.el),
        h('div', { class: 'choice-row' }, h('span', {}, label('joints $n$')), joints.el, h('span', {}, label('start by pushing joint $j$')), pushHolder),
        selfMotion.el, presets);
    const counts = readouts([
        { key: 'nm', label: '$n$, $m$' }, { key: 'rank', label: '$\\rank J$' }, { key: 'null', label: '$\\dim\\mathcal N(J)=n-\\rank J$' },
        { key: 'sv', label: 'singular values of $J$' }, { key: 'inv', label: '$\\|J^\\#\\|=1/\\sigma_{\\min}$' },
        { key: 'drift', label: 'end-effector drift along the self-motion' },
    ]);
    const status = h('p', { class: 'equation-note' });
    controls.body.append(status, counts.el);

    const matrices = card('Jacobian, pseudoinverse, null projector', 'slides 23 and 25');
    const jTex = h('div', { class: 'matrix-tex' }), pTex = h('div', { class: 'matrix-tex' }), nTex = h('div', { class: 'matrix-tex' });
    const checks = h('p', { class: 'equation-note' });
    matrices.body.append(jTex, pTex, nTex, checks);

    const push = card('Pushing joint $j$', '$\\dot\\bq_0=e_j$');
    const pushTex = h('div', { class: 'matrix-tex' });
    const pushNote = h('p', { class: 'equation-note' });
    push.body.append(pushTex, pushNote);

    const anglesPlot = plotCard('Joint angles along the self-motion', { xLabel: 's (rad)', yLabel: 'deg' }, { size: 'tall' });

    workspace.append(h('section', { class: 'views' }, scene.el, h('div', {}, controls.el, push.el)),
        h('section', { class: 'plots' }, matrices.el, anglesPlot.el));
    scene.view.redraw = drawScene;
    scene.view.enableDrag({ getPoint: () => S.ee, onDrag: ([x, y]) => drag({ x, y }), radius: 22 });

    function drawScene() {
        scene.view.draw((g) => {
            const p = g.p, c = armColors(p);
            g.frame({ step: 0.5, axes: true });
            const R = S.reach;
            const circle = Array.from({ length: 121 }, (_, i) => [R * Math.cos(i * Math.PI / 60), R * Math.sin(i * Math.PI / 60)]);
            g.polyline(circle, { color: alpha(p.ink, 0.25), width: 1, dash: [4, 5] });
            g.text([R * 0.71, -R * 0.71], 'reach', { dx: 4, dy: 12, size: 10 });
            drawGround(g);
            for (const pts of S.path_points) drawArm(g, pts, { color: alpha(p.accent, 0.22), width: 4, ee: false, jointRadius: 3 });
            drawArm(g, S.points, { width: 6 });
            const ee = S.ee;
            if (S.task === 'pose') drawHeading(g, ee, S.phi, { color: c.ee, length: 0.5 });
            const v = S.ee_velocity_push;
            const k = 0.5 / Math.max(Math.hypot(v[0], v[1]), 0.5);
            g.arrow(ee, [ee[0] + k * v[0], ee[1] + k * v[1]], { color: p.gripR, width: 2.4, head: 9 });
            const [sx, sy] = g.view.toScreen(ee);
            g.ctx.strokeStyle = alpha(c.ee, 0.6); g.ctx.lineWidth = 1.2; g.ctx.setLineDash([3, 3]);
            g.ctx.beginPath(); g.ctx.arc(sx, sy, 13, 0, 2 * Math.PI); g.ctx.stroke(); g.ctx.setLineDash([]);
            g.text(ee, `x = (${ee[0].toFixed(2)}, ${ee[1].toFixed(2)})`, { dx: 16, dy: 18, color: c.ee, size: 11 });
            // joint numbers
            S.points.slice(0, -1).forEach((q, i) => g.text(q, String(i + 1), { dx: -12, dy: -8, size: 10, color: i === S.joint ? p.gripR : p.muted }));
        });
    }

    function drawAngles() {
        const p = palette();
        const s = Array.from({ length: S.path_q.length }, (_, i) => -S.s_max + i * S.s_step);
        anglesPlot.plot.set({
            series: S.path_q[0].map((_, j) => ({ x: s, y: S.path_q.map((q) => deg(q[j])), color: p.dof[j], width: j === S.joint ? 2.6 : 1.8 })),
            vlines: [{ x: S.s, color: alpha(p.ink, 0.5), dash: [3, 3] }],
        });
        anglesPlot.setLegend(S.path_q[0].map((_, j) => ({ label: `$q_${j + 1}$`, color: p.dof[j] })));
    }

    const vec = (v, digits = 2) => `\\begin{bmatrix} ${v.map((x) => (Math.abs(x) < 0.5 * 10 ** -digits ? '0' : x.toFixed(digits))).join(' \\\\ ')} \\end{bmatrix}`;

    function load(full = true) {
        if (full) {
            task.set(S.task); joints.set(S.n); setPushOptions();
            selfMotion.set(S.s);
        }
        selfMotion.disable(S.null_dim === 0);
        counts.set('nm', `${S.n}, ${S.m}`);
        counts.set('rank', String(S.rank));
        counts.set('null', String(S.null_dim), S.null_dim > 0 ? 'good' : 'bad');
        counts.set('sv', S.singular_values.map((v) => v.toFixed(3)).join(', '));
        counts.set('inv', S.inverse_sigma_min === null ? '∞' : fmt(S.inverse_sigma_min, 2), S.inverse_sigma_min > 10 ? 'bad' : '');
        counts.set('drift', S.null_dim ? S.ee_drift.toExponential(1) : '—');
        status.replaceChildren(label(S.null_dim === 0
            ? `$n=m$: $J$ is square and invertible, $N=0$. No self-motion: the end effector fixes every joint.`
            : S.null_dim === 1
                ? `$n-m=1$: one degree of redundancy. The configurations that keep $x$ form a curve (faded arms); the slider moves along it.`
                : `$n-m=${S.null_dim}$: the configurations that keep $x$ form a surface; the slider follows one curve on it, starting along $Ne_j$.`));
        setTex(jTex, matrixTex('J', S.J, 2));
        setTex(pTex, matrixTex('J^{\\#}', S.J_pinv, 2));
        setTex(nTex, matrixTex('N=I_n-J^{\\#}J', S.N, 2));
        checks.replaceChildren(label(`$\\max|JN| = ${num(S.check_JN, 3)}$, $\\max|N^2-N| = ${num(S.check_NN, 3)}$: $N$ projects onto the null space of $J$.`));
        const j = S.joint + 1;
        setTex(pushTex, `e_${j} = \\underbrace{${vec(S.push_range)}}_{J^{\\#}J\\,e_${j}} + \\underbrace{${vec(S.push_null)}}_{N e_${j}}`);
        pushNote.replaceChildren(label(`Joint ${j} alone moves the end effector at $J e_${j} = [${S.ee_velocity_push.map((v) => v.toFixed(2)).join(',\\,')}]^T$ (orange). `
            + `The projected part does not: $J N e_${j} = [${S.ee_velocity_null.map((v) => (Math.abs(v) < 5e-13 ? '0' : num(v, 3))).join(',\\,')}]^T$.`
            + (S.null_dim === 0 ? ' Here $N=0$: nothing is left of the push.' : '')));
        drawScene(); drawAngles();
    }

    load();
}

// Lecture 4, demo 3 - Successive and augmented projections: three scalar tasks in R^3, the matrix M, stability.
import { armColors } from '../lib/arm.js';
import { matrixTex, setTex } from '../lib/cams.js';
import { cursor, playback } from '../lib/servo.js';
import { alpha, palette } from '../lib/theme.js';
import { button, card, h, label, readouts, slider } from '../lib/ui.js';
import { plotCard, plotsGrid, view3dCard } from '../lib/widgets.js';

const TASKS = ['a', 'b', 'c'];
const KIND = { orthogonal: ['orthogonal', 'good'], independent: ['independent', ''], dependent: ['dependent', 'bad'] };
const STATUS = { converges: ['converges', 'good'], diverges: ['diverges', 'bad'], stalls: ['an error stays (zero eigenvalue)', 'bad'] };

export async function mount({ workspace, session, state, options }) {
    let S = state;
    let k = 0;
    if (options.preset) S = await session.call('preset', { name: options.preset });

    const space = view3dCard('Joint space $\\bq\\in\\R^3$', { up: 'z', center: [0, 0, 0.2], extent: 3.6, yaw: -0.7, pitch: 0.38 }, {
        note: 'drag to orbit · wheel to zoom',
        legendItems: (p) => {
            const c = armColors(p);
            return [
                { label: 'task planes $J_i\\bq=x_i^{*}$, normals $J_i^T$', color: c.tasks[0], kind: 'line' },
                { label: 'successive $N_aN_b$', color: c.successive, kind: 'line' },
                { label: 'augmented $N_{ab}$', color: c.augmented, kind: 'line' },
            ];
        },
    });
    space.canvas.style.height = 'clamp(360px, 54vh, 540px)';
    const player = playback({ onFrame: (i) => { k = i; drawSpace(); drawPlots(); } });
    const runCard = card('Run', '$\\dot\\bq=J_a^\\#K_a\\tilde x_a+N_aJ_b^\\#K_b\\tilde x_b+\\bar NJ_c^\\#K_c\\tilde x_c$');
    const statusEl = { successive: h('span', { class: 'run-status' }), augmented: h('span', { class: 'run-status' }) };
    runCard.body.append(player.el, h('div', { class: 'toolbar' }, statusEl.successive, statusEl.augmented));

    // ---- controls
    const send = session.stream('set', (next) => { S = next; load(); });
    const sAB = slider({ label: 'angle between $J_a$ and $J_b$', min: 0, max: 180, step: 1, value: S.ab, format: (v) => `${v.toFixed(0)}°`, onInput: (v) => send({ ab: v }) });
    const sAz = slider({ label: '$J_c$: azimuth in the plane of $J_a$, $J_b$', min: -180, max: 180, step: 1, value: S.azimuth, format: (v) => `${v.toFixed(0)}°`, onInput: (v) => send({ azimuth: v }) });
    const sEl = slider({ label: '$J_c$: elevation above that plane', min: 0, max: 90, step: 1, value: S.elevation, format: (v) => `${v.toFixed(0)}°`, onInput: (v) => send({ elevation: v }) });
    const gains = TASKS.map((t, i) => slider({ label: `gain $K_${t}$`, min: 0.1, max: 30, log: true, value: S.gains[i], format: (v) => v.toFixed(2),
        onInput: (v) => send({ [`k${t}`]: v }) }));
    const sOff = slider({ label: 'shift of the target of $c$', min: -1, max: 1, step: 0.05, value: S.offset, format: (v) => v.toFixed(2), onInput: (v) => send({ offset: v }) });
    const preset = (name) => async () => { S = await session.call('preset', { name }); load(); };
    const presets = h('div', { class: 'toolbar', style: 'padding-top:4px' },
        button('orthogonal', preset('orthogonal'), { small: true }),
        button('$a\\perp b$', preset('a-perp-b'), { small: true }),
        button('independent', preset('independent'), { small: true }),
        button('unstable', preset('unstable'), { small: true, title: 'J_c close to the plane of J_a, J_b, and a large gain on c' }),
        button('$b\\perp c$', preset('b-perp-c'), { small: true }),
        button('dependent', preset('dependent'), { small: true, title: 'J_c in the plane of J_a, J_b, with a shifted target' }));
    const controls = card('Three scalar tasks, $n=3$', '$x_i=J_i\\bq$, $J_i$ constant');
    controls.body.append(presets, sAB.el, sAz.el, sEl.el, h('p', { class: 'slider-group-title' }, 'gains and targets'), ...gains.map((g) => g.el), sOff.el);

    const relations = card('Task relationships', 'slides 31-32');
    const relTable = readouts([
        { key: 'ab', label: '$a$, $b$' }, { key: 'ac', label: '$a$, $c$' }, { key: 'bc', label: '$b$, $c$' },
        { key: 'c_ab', label: '$c$ and $[J_a;J_b]$' },
    ]);
    const relNote = h('p', { class: 'equation-note' });
    relations.body.append(relTable.el, relNote);

    const mCard = card('The matrix $M$', 'slides 34-37: $\\dot{\\tilde\\bx}=-M\\tilde\\bx$');
    const mBlocks = {};
    for (const method of ['successive', 'augmented']) {
        const tex = h('div', { class: 'matrix-tex' });
        const values = readouts([
            { key: 'eig', label: 'eigenvalues of $M$' }, { key: 'sym', label: 'smallest eigenvalue of $\\frac12(M+M^T)$' },
        ]);
        mBlocks[method] = { tex, values };
        const title = method === 'successive' ? 'Successive projections, $\\bar N=N_aN_b$' : 'Augmented projections, $\\bar N=N_{ab}$';
        mCard.body.append(h('p', { class: 'equation-note', style: 'font-weight:700;color:var(--ink)' }, label(title)), tex, values.el);
    }
    const mNote = h('p', { class: 'equation-note' });
    mCard.body.append(mNote);

    const plots = {
        successive: plotCard('Errors, successive projections', { xLabel: 't (s)', logY: true }, { size: 'tall' }),
        augmented: plotCard('Errors, augmented projections', { xLabel: 't (s)', logY: true }, { size: 'tall' }),
    };

    workspace.append(h('section', { class: 'views' }, space.el, controls.el), runCard.el,
        h('section', { class: 'plots' }, relations.el, mCard.el), plotsGrid(plots.successive, plots.augmented));
    space.view.redraw = drawSpace;

    const sub = (a, b) => a.map((v, i) => v - b[i]);
    const add = (a, b, s = 1) => a.map((v, i) => v + s * b[i]);
    const dot = (a, b) => a.reduce((s, v, i) => s + v * b[i], 0);
    const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
    const unit = (a) => { const n = Math.hypot(...a); return a.map((v) => v / n); };

    function drawSpace() {
        space.view.draw((g) => {
            const p = g.p, c = armColors(p);
            const A = 1.8;
            [[A, 0, 0], [0, A, 0], [0, 0, A]].forEach((e, i) => {
                g.arrow(e.map((v) => -v), e, { color: alpha(p.ink, 0.3), width: 1, head: 6 });
                g.label(e, `q${i + 1}`, { size: 11, color: p.muted });
            });
            // task planes J_i q = x_i*, through the point of the plane closest to q*
            S.rows.forEach((row, i) => {
                const n = unit(row);
                const centre = add(S.goal, n, S.targets[i] - dot(row, S.goal));
                const u = unit(Math.abs(n[2]) < 0.9 ? cross(n, [0, 0, 1]) : cross(n, [1, 0, 0]));
                const v = cross(n, u);
                const r = 1.25;
                const corners = [[1, 1], [-1, 1], [-1, -1], [1, -1]].map(([a, b]) => add(add(centre, u, r * a), v, r * b));
                g.polygon(corners, { fill: alpha(c.tasks[i], 0.07), color: alpha(c.tasks[i], 0.45), width: 1 });
                g.arrow(centre, add(centre, n, 0.9), { color: c.tasks[i], width: 2.2, head: 8 });
                g.label(add(centre, n, 0.95), `J${TASKS[i]}ᵀ`, { size: 12, color: c.tasks[i] });
            });
            g.point(S.goal, { r: 5, color: p.surface, ring: p.ink });
            g.point(S.q0, { r: 4, color: p.muted, ring: p.surface });
            g.label(S.q0, 'start', { size: 10, color: p.muted });
            for (const method of ['successive', 'augmented']) {
                const run = S.methods[method];
                const path = run.q.filter((q) => Math.hypot(...q) < 6);
                const i = Math.min(k, path.length - 1);
                const col = c[method];
                g.polyline(path.slice(0, i + 1), { color: col, width: 2.2 });
                g.polyline(path.slice(i), { color: alpha(col, 0.25), width: 1.2, dash: [3, 4] });
                if (k < path.length) g.point(path[k], { r: 5, color: col, ring: p.surface });     // gone if it left the view
            }
        });
    }

    function drawPlots() {
        const p = palette(), c = armColors(p);
        const now = S.times[Math.min(k, S.times.length - 1)];
        for (const method of ['successive', 'augmented']) {
            const run = S.methods[method];
            const t = S.times.slice(0, run.errors.length);
            plots[method].plot.set({
                series: TASKS.map((_, i) => ({ x: t, y: run.errors.map((e) => (e[i] < 2e-6 ? NaN : e[i])), color: c.tasks[i], width: 2 })),
                vlines: cursor(now, p),
            });
            plots[method].setLegend(TASKS.map((tk, i) => ({ label: `$|\\tilde x_${tk}|$`, color: c.tasks[i] })));
        }
    }

    const eigText = (re, im) => re.map((r, i) => (Math.abs(im[i]) < 5e-4 ? r.toFixed(2) : `${r.toFixed(2)}${im[i] > 0 ? '+' : '−'}${Math.abs(im[i]).toFixed(2)}i`)).join(', ');

    function load() {
        sAB.set(S.ab); sAz.set(S.azimuth); sEl.set(S.elevation); sOff.set(S.offset);
        gains.forEach((g, i) => g.set(S.gains[i]));
        for (const [key, rel] of Object.entries(S.pairs)) {
            const [text, tone] = KIND[rel.kind];
            relTable.set(key, `${text}, ${rel.angle.toFixed(1)}°`, tone);
        }
        relNote.replaceChildren(label('Angle between the row spaces (slide 32): $90°$ orthogonal, $0°$ dependent, in between independent. '
            + (S.same_projector ? 'Here $N_aN_b=N_{ab}$: the two methods are the same.' : 'Here $N_aN_b\\neq N_{ab}$: the methods differ.')));
        for (const method of ['successive', 'augmented']) {
            const run = S.methods[method];
            setTex(mBlocks[method].tex, matrixTex('M', run.M, 2));
            mBlocks[method].values.set('eig', eigText(run.eig_re, run.eig_im), Math.min(...run.eig_re) < -1e-9 ? 'bad' : Math.min(...run.eig_re) < 1e-9 ? 'bad' : 'good');
            const sym = Math.min(...run.sym_eig);
            mBlocks[method].values.set('sym', `${sym.toFixed(3)}${sym > 1e-9 ? ': V̇ < 0 for every x̃' : ': V̇ > 0 for some x̃'}`, sym > 1e-9 ? 'good' : '');
            const [text, tone] = STATUS[run.status];
            statusEl[method].className = `run-status ${tone}`;
            statusEl[method].textContent = `${method}: ${text}`;
        }
        const m23 = S.methods.successive.M[1][2];
        mNote.replaceChildren(label(`$M_{12}=M_{13}=0$ for both: task $a$ evolves alone. Augmented: $M_{23}=0$, lower triangular, so the eigenvalues are those of the diagonal blocks. `
            + `Successive: $M_{23}=${m23.toFixed(3)}$${Math.abs(m23) < 1e-9 ? '' : ', task $c$ acts on task $b$'}.`));
        player.load(S.times.length, S.dt * S.sample, { at: 'end' });
    }

    load();
}

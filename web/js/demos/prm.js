// Lecture 5, demo 4 - PRM: roadmap construction and queries.
import { cspaceFrame, drawBase, drawCSpace, drawCapsuleArm, drawObstacles, drawPath, drawSegments, enablePointer,
    intoTorus, planColors } from '../lib/cspace.js';
import { playback } from '../lib/servo.js';
import { alpha } from '../lib/theme.js';
import { button, card, h, label, readouts, segmented, slider } from '../lib/ui.js';
import { planeCard } from '../lib/widgets.js';

export async function mount({ workspace, session, state, options }) {
    let S = state;
    if (options.preset) S = await session.call('preset', { name: options.preset });
    if (options.seed) S = await session.call('set', { seed: Number(options.seed) });

    const main = planeCard('Roadmap', { rect: S.rect, flipY: true }, {
        note: 'drag the start or the goal: a new query',
        legendItems: (p) => [
            { label: 'nodes and edges (one colour per component)', color: p.rod, kind: 'line' },
            { label: 'start and goal connected to the roadmap', color: p.red, kind: 'line' },
            { label: 'path (A*)', color: planColors(p).path, kind: 'line' },
        ],
    });
    main.canvas.style.height = 'clamp(360px, 58vh, 560px)';

    // ---- controls
    const send = session.stream('set', (next) => { S = next; load(); });
    const nSlider = slider({ label: 'nodes $N$', min: 10, max: 500, step: 10, value: S.N, format: (v) => String(v), onInput: (v) => send({ N: v }) });
    const kSlider = slider({ label: 'closest neighbours $k$', min: 1, max: 15, step: 1, value: S.k, format: (v) => String(v), onInput: (v) => send({ k: v }) });
    const sampler = segmented({ options: [{ value: 'uniform', label: 'uniform' }, { value: 'near', label: 'near obstacles' }, { value: 'halton', label: 'deterministic' }],
        value: S.sampler, onChange: (v) => send({ sampler: v }) });
    const stage = (n) => async () => { S = await session.call('stage', { stage: n }); load(); };
    const preset = (name) => async () => { S = await session.call('preset', { name }); load(); };
    const controls = card('PRM', 'slides 31–35');
    controls.body.append(
        h('div', { class: 'toolbar', style: 'padding-top:0' },
            button('1. sample the nodes', stage(1), { title: 'lines 1-4 of Algorithm 10.4' }),
            button('2. connect them', stage(2), { primary: true, title: 'lines 5-12, then the query' }),
            button('New seed', async () => { S = await session.call('new_seed'); load(); })),
        h('div', { class: 'toolbar' },
            button('slides 32–34', preset('slides'), { small: true, title: 'N = 40, k = 3' }),
            button('more nodes', preset('dense'), { small: true }),
            button('narrow passage', preset('passage'), { small: true, title: 'uniform samples' }),
            button('… near obstacles', preset('near'), { small: true, title: 'samples near the obstacles' }),
            button('2R arm', preset('arm'), { small: true })),
        h('div', { class: 'choice-row' }, h('span', {}, 'sampling (slide 35)'), sampler.el),
        nSlider.el, kSlider.el);
    const values = readouts([
        { key: 'nodes', label: 'nodes, edges' }, { key: 'comp', label: 'components' }, { key: 'deg', label: 'degree min / mean / max' },
        { key: 'build', label: 'roadmap built in' }, { key: 'query', label: 'last query answered in' }, { key: 'result', label: 'query' },
    ]);
    const note = h('p', { class: 'equation-note' });
    controls.body.append(values.el, note);

    // ---- arm (2R scene)
    let frame = 0;
    const arm = planeCard('Workspace: the arm along the path', { rect: { x0: -2.2, x1: 2.2, y0: -2.2, y1: 2.2 }, flipY: true });
    arm.canvas.style.height = 'clamp(300px, 40vh, 420px)';
    const player = playback({ onFrame: (k) => { frame = k; drawArm(); }, format: (k, n) => `${k + 1} / ${n}` });
    arm.body.append(player.el);

    workspace.append(h('section', { class: 'views' }, main.el, controls.el), h('section', { class: 'views' }, arm.el));

    const query = session.stream('query', (next) => { S = next; load(); });
    enablePointer(main.view, {
        markers: () => [S.start, S.goal],
        onMarker: (i, w) => query({ which: i === 0 ? 'start' : 'goal', q: S.torus ? intoTorus(w) : w }),
    });
    main.view.redraw = draw;
    arm.view.redraw = drawArm;

    function draw() {
        main.view.draw((g) => {
            const p = g.p, c = planColors(p);
            const torus = S.torus;
            if (torus) { const finish = cspaceFrame(g); drawCSpace(g, S.grid, { components: false, key: 'prm' }); finish(); }
            else { g.frame({ step: 1, axes: false }); drawObstacles(g, S.obstacles, { labels: false }); }
            const colors = c.components;
            const comp = S.component;
            if (S.stage >= 2) {
                // edges grouped by component, one path per colour
                const groups = new Map();
                for (const [i, j] of S.edges) {
                    const key = comp[i] % colors.length;
                    if (!groups.has(key)) groups.set(key, []);
                    groups.get(key).push([S.nodes[i], S.nodes[j]]);
                }
                for (const [key, segs] of groups) drawSegments(g, segs, { torus, color: alpha(colors[key], 0.55), width: 1.2 });
            }
            S.nodes.forEach((q, i) => g.point(q, { r: 3.2, color: S.stage >= 2 ? colors[comp[i] % colors.length] : p.ink, ring: p.surface }));
            const Q = S.query;
            if (Q) {
                if (Q.start_link !== null) drawSegments(g, [[S.start, S.nodes[Q.start_link]]], { torus, color: p.red, width: 2 });
                if (Q.goal_link !== null) drawSegments(g, [[S.goal, S.nodes[Q.goal_link]]], { torus, color: p.red, width: 2 });
                if (Q.path) drawPath(g, Q.path, { torus, color: c.path, width: 3.2 });
            }
            g.point(S.start, { r: 6.5, color: c.start, ring: p.surface });
            g.text(S.start, 'start', { dx: 9, dy: 4, size: 11, color: c.start });
            g.point(S.goal, { r: 6.5, color: c.goal, ring: p.surface });
            g.text(S.goal, 'goal', { dx: 9, dy: 4, size: 11, color: c.goal });
        });
    }

    function drawArm() {
        if (!S.torus) return;
        arm.view.draw((g) => {
            const p = g.p, c = planColors(p);
            g.frame({ step: 0.5, axes: false });
            drawObstacles(g, S.obstacles);
            drawCapsuleArm(g, S.start_points, S.radius, { color: c.start, ghost: true });
            drawCapsuleArm(g, S.goal_points, S.radius, { color: c.goal, ghost: true });
            drawBase(g);
            if (S.path_points) {
                g.polyline(S.path_points.map((f) => f[2]), { color: alpha(c.path, 0.6), width: 1.4, dash: [4, 3] });
                drawCapsuleArm(g, S.path_points[Math.min(frame, S.path_points.length - 1)], S.radius, { color: p.accent });
            }
        });
    }

    function load() {
        nSlider.set(S.N); kSlider.set(S.k); sampler.set(S.sampler);
        main.view.rect = S.torus ? { x0: -0.45, x1: 6.5, y0: -0.5, y1: 6.45 } : { x0: -0.2, x1: 10.2, y0: -0.2, y1: 10.2 };
        arm.el.style.display = S.torus ? '' : 'none';
        values.set('nodes', S.stage >= 2 ? `${S.nodes.length}, ${S.edges.length}` : `${S.nodes.length}, —`);
        values.set('comp', S.components === null ? '—' : String(S.components), S.components === 1 ? 'good' : '');
        values.set('deg', S.degree ? `${S.degree[0]} / ${S.degree[1].toFixed(1)} / ${S.degree[2]}` : '—');
        values.set('build', S.build_ms === null ? `${S.sample_ms.toFixed(0)} ms (nodes only)` : `${S.build_ms.toFixed(0)} ms`);
        values.set('query', S.query ? `${S.query.ms.toFixed(1)} ms` : '—');
        const Q = S.query;
        values.set('result', !Q ? 'connect first' : Q.path ? `path, ${Q.length.toFixed(2)}` : 'no path', Q && Q.path ? 'good' : (Q ? 'bad' : ''));
        let text;
        if (S.stage < 2) text = `Lines 1–4: ${S.N} configurations sampled from $\\mathcal C_\\text{free}$ (${S.sampler === 'near' ? 'near the obstacles' : S.sampler === 'halton' ? 'deterministic Halton points' : 'uniform, collisions rejected'}). Press “2. connect them”.`;
        else if (Q && Q.direct) text = 'Start and goal see each other: the local planner connects them directly.';
        else if (Q && Q.path) text = `Start and goal joined the roadmap (red), and A* found a path through ${Q.path.length - 2} nodes. ${S.queries} ${S.queries === 1 ? 'query' : 'queries'} on this roadmap: each one reuses it.`;
        else text = `No path: ${Q.reason}. ${S.components > 1 ? 'The roadmap has several components: add nodes, raise $k$ or sample differently.' : ''}`;
        if (S.stage >= 2 && S.degree && S.degree[2] > S.k) text += ` Some nodes have more than $k=${S.k}$ edges: they are among the closest neighbours of other nodes.`;
        note.replaceChildren(label(text));
        if (S.torus) player.load(S.path_points ? S.path_points.length : 1, 0.04, { at: 'start' });
        draw();
        if (S.torus) drawArm();
    }

    load();
}

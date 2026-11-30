// Lecture 5, demo 3 - RRT: sampler, nearest node, local planner; bidirectional RRT.
import { cspaceFrame, drawBase, drawCSpace, drawCapsuleArm, drawNodes, drawObstacles, drawPath, drawSegments, drawTree,
    enablePointer, intoTorus, planColors, shapePoints, TWO_PI } from '../lib/cspace.js';
import { Runner } from '../lib/runner.js';
import { playback } from '../lib/servo.js';
import { alpha } from '../lib/theme.js';
import { button, card, h, label, readouts, segmented, slider, toggle } from '../lib/ui.js';
import { planeCard } from '../lib/widgets.js';

// Algorithm 10.3 of Modern Robotics (slide 24), one entry per line: [indent, text].
const LINES = [
    [0, 'initialize the search tree $T$ with $x_\\text{start}$'],
    [0, '<b>while</b> $T$ is smaller than the maximum tree size <b>do</b>'],
    [1, '$x_\\text{samp}\\leftarrow$ sample from $\\mathcal X$'],
    [1, '$x_\\text{nearest}\\leftarrow$ nearest node in $T$ to $x_\\text{samp}$'],
    [1, 'local planner: a motion from $x_\\text{nearest}$ to $x_\\text{new}$ toward $x_\\text{samp}$'],
    [1, '<b>if</b> the motion is collision-free <b>then</b>'],
    [2, 'add $x_\\text{new}$ to $T$, with an edge from $x_\\text{nearest}$'],
    [2, '<b>if</b> $x_\\text{new}$ is in $\\mathcal X_\\text{goal}$ <b>then</b>'],
    [3, '<b>return</b> SUCCESS and the motion to $x_\\text{new}$'],
    [2, '<b>end if</b>'], [1, '<b>end if</b>'], [0, '<b>end while</b>'], [0, '<b>return</b> FAILURE'],
];

export async function mount({ workspace, session, state, options }) {
    let S = state;
    if (options.preset) S = await session.call('preset', { name: options.preset });
    if (options.seed) S = await session.call('set', { seed: Number(options.seed) });

    const main = planeCard('Search tree', { rect: S.rect, flipY: true }, {
        note: 'drag the start or the goal',
        legendItems: (p) => [
            { label: 'tree from the start', color: planColors(p).tree, kind: 'line' },
            { label: 'tree from the goal', color: planColors(p).tree2, kind: 'line' },
            { label: '$x_\\text{samp}$', color: p.red, kind: 'ring' },
            { label: '$x_\\text{new}$', color: p.accent, kind: 'dot' },
            { label: 'path', color: planColors(p).path, kind: 'line' },
        ],
    });
    main.canvas.style.height = 'clamp(360px, 58vh, 560px)';

    // ---- algorithm card
    const algoList = h('ol', { class: 'algo' }, LINES.map(([indent, text]) => {
        const li = h('li');
        const body = h('span', { style: `padding-left:${indent * 1.2}em` });
        text.split(/(<b>[^<]*<\/b>)/).forEach((part) => {
            if (part.startsWith('<b>')) body.append(h('b', {}, part.slice(3, -4)));
            else if (part) body.append(label(part));
        });
        li.append(body);
        return li;
    }));
    const lastNote = h('p', { class: 'equation-note' });
    const algo = card('Algorithm 10.3: RRT', 'slide 24');
    algo.body.append(algoList, h('p', { class: 'algo-source' }, 'K. M. Lynch, F. C. Park, Modern Robotics, Algorithm 10.3.'), lastNote);

    // ---- controls
    const send = session.stream('set', (next) => { S = next; load(); });
    const runner = new Runner(session, {
        action: 'grow', rate: 12, maxBatch: 3,
        onResult: (next) => { S = next; load(false); if (S.done) runner.stop(); },
        onStop: () => { growButton.firstChild.textContent = '▶ Grow'; },
    });
    const growButton = button('▶ Grow', () => {
        if (runner.running) { runner.stop(); return; }
        if (S.done) return;
        growButton.firstChild.textContent = '❚❚ Pause';
        runner.start();
    }, { primary: true });
    const stepButton = button('1 iteration', async () => { runner.stop(); S = await session.call('step'); load(false); });
    const resetButton = button('Reset', async () => { runner.stop(); S = await session.call('reset'); load(); });
    const seedButton = button('New seed', async () => { runner.stop(); S = await session.call('new_seed'); load(); });
    const sampler = segmented({ options: [{ value: 'uniform', label: 'uniform samples' }, { value: 'random-node', label: 'random node, random motion' }],
        value: S.sampler, onChange: (v) => { runner.stop(); send({ sampler: v }); } });
    const bidir = toggle({ label: 'bidirectional (two trees)', value: S.bidirectional, onChange: (v) => { runner.stop(); send({ bidirectional: v }); } });
    const stepSlider = slider({ label: 'step $d$ of the local planner', min: 0.05, max: 1.0, step: 0.05, value: S.step,
        format: (v) => v.toFixed(2), onInput: (v) => { runner.stop(); send({ step: v }); } });
    const biasSlider = slider({ label: 'goal bias: probability of $x_\\text{samp}=x_\\text{goal}$', min: 0, max: 0.5, step: 0.01, value: S.goal_bias,
        format: (v) => v.toFixed(2), onInput: (v) => { runner.stop(); send({ goal_bias: v }); } });
    const sizeSlider = slider({ label: 'maximum tree size', min: 100, max: 5000, step: 100, value: S.max_nodes,
        format: (v) => String(v), onInput: (v) => { runner.stop(); send({ max_nodes: v }); } });
    const preset = (name) => async () => { runner.stop(); S = await session.call('preset', { name }); load(); };
    const controls = card('RRT', 'slides 25–28');
    controls.body.append(
        h('div', { class: 'toolbar', style: 'padding-top:0' }, growButton, stepButton, resetButton, seedButton),
        h('div', { class: 'toolbar' },
            button('slide 25: random node', preset('random-node'), { small: true, title: 'random motions from random nodes, 2000 nodes' }),
            button('slide 25: RRT', preset('uniform'), { small: true, title: 'uniform samples, 2000 nodes' }),
            button('obstacles', preset('forest'), { small: true }),
            button('bidirectional', preset('bidirectional'), { small: true }),
            button('bug trap', preset('bugtrap'), { small: true }),
            button('2R arm', preset('arm'), { small: true, title: 'the C-space of demo 1' })),
        h('div', { class: 'choice-row' }, h('span', {}, 'sampler (line 3)'), sampler.el), bidir.el,
        stepSlider.el, biasSlider.el, sizeSlider.el);
    const values = readouts([
        { key: 'nodes', label: 'nodes' }, { key: 'it', label: 'iterations' }, { key: 'rej', label: 'motions in collision' },
        { key: 'result', label: 'result' }, { key: 'extra', label: 'explored (slide 25)' }, { key: 'seed', label: 'seed' },
    ]);
    controls.body.append(values.el);

    // ---- arm (2R scene)
    let frame = 0;
    const arm = planeCard('Workspace: the arm along the path', { rect: { x0: -2.2, x1: 2.2, y0: -2.2, y1: 2.2 }, flipY: true });
    arm.canvas.style.height = 'clamp(300px, 40vh, 420px)';
    const player = playback({ onFrame: (k) => { frame = k; drawArm(); }, format: (k, n) => `${k + 1} / ${n}` });
    arm.body.append(player.el);

    workspace.append(h('section', { class: 'views' }, main.el, h('div', {}, controls.el, algo.el)), h('section', { class: 'views' }, arm.el));

    const setEnd = session.stream('set_endpoint', (next) => { S = next; load(); });
    enablePointer(main.view, {
        markers: () => [S.start, S.goal],
        onMarker: (i, w) => { runner.stop(); setEnd({ which: i === 0 ? 'start' : 'goal', q: S.torus ? intoTorus(w) : w }); },
    });
    main.view.redraw = draw;
    arm.view.redraw = drawArm;

    function draw() {
        main.view.draw((g) => {
            const p = g.p, c = planColors(p);
            const torus = S.torus;
            let finish = null;
            if (torus) { finish = cspaceFrame(g); drawCSpace(g, S.grid, { components: false, key: 'rrt' }); finish(); }
            else { g.frame({ step: 1, axes: false }); drawObstacles(g, S.obstacles, { labels: false }); }
            if (S.goal) {
                const r = S.goal_radius;
                g.polygon(shapePoints({ kind: 'disc', center: S.goal, radius: r }), { fill: alpha(c.goal, 0.12), color: alpha(c.goal, 0.6), width: 1, dash: [3, 3] });
            }
            S.trees.forEach((t, i) => {
                const col = i === 0 ? c.tree : c.tree2;
                drawTree(g, t.nodes, t.parents, { torus, color: alpha(col, 0.75), width: 1.1 });
                if (t.nodes.length < 1500) drawNodes(g, t.nodes, { color: alpha(col, 0.8), r: 1.5 });
            });
            if (S.path) drawPath(g, S.path, { torus, color: c.path, width: 3 });
            const L = S.last;
            if (L && !S.solved) {
                if (L.samp) {
                    drawSegments(g, [[L.nearest, L.samp]], { torus, color: alpha(p.ink, 0.45), width: 1, dash: [4, 4] });
                    g.point(L.samp, { r: 5, color: 'rgba(0,0,0,0)', ring: p.red });
                }
                drawSegments(g, [[L.nearest, L.new]], { torus, color: L.ok ? p.accent : p.red, width: 2.6 });
                g.point(L.nearest, { r: 3.5, color: p.ink, ring: null });
                g.point(L.new, { r: 4, color: L.ok ? p.accent : p.red, ring: p.surface });
                if (L.connect && L.connect.length) drawNodes(g, L.connect, { color: c.tree2, r: 2.2 });
            }
            g.point(S.start, { r: 6.5, color: c.start, ring: p.surface });
            g.text(S.start, 'start', { dx: 9, dy: 4, size: 11, color: c.start });
            if (S.goal) {
                g.point(S.goal, { r: 6.5, color: c.goal, ring: p.surface });
                g.text(S.goal, 'goal', { dx: 9, dy: 4, size: 11, color: c.goal });
            }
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

    function load(full = true) {
        if (full) {
            sampler.set(S.sampler); bidir.set(S.bidirectional); stepSlider.set(S.step); biasSlider.set(S.goal_bias); sizeSlider.set(S.max_nodes);
            const viewRect = S.torus ? { x0: -0.45, x1: 6.5, y0: -0.5, y1: 6.45 } : { x0: -0.2, x1: 10.2, y0: -0.2, y1: 10.2 };
            main.view.rect = viewRect;
            arm.el.style.display = S.torus ? '' : 'none';
            biasSlider.disable(S.bidirectional || S.sampler !== 'uniform' || !S.goal);
            bidir.el.style.opacity = S.goal ? '' : '0.45';
        }
        values.set('nodes', String(S.nodes));
        values.set('it', String(S.iterations));
        values.set('rej', String(S.rejected));
        values.set('result', S.blocked ? S.blocked : S.solved ? `path, ${S.path_length.toFixed(2)}` : (S.done ? (S.goal ? 'size limit' : 'complete') : 'growing…'),
            S.solved ? 'good' : (S.done && S.goal ? 'bad' : ''));
        values.set('extra', S.explored === null || S.explored === undefined ? '—' : `${(100 * S.explored).toFixed(0)} %`);
        values.set('seed', String(S.seed));
        const lines = S.last ? S.last.lines : [1];
        const failed = S.last && !S.last.ok;
        [...algoList.children].forEach((li, i) => {
            li.className = lines.includes(i + 1) ? (failed && i + 1 === 6 ? 'fail' : 'on') : '';
        });
        let text = '';
        const L = S.last;
        if (S.blocked) text = `Nothing to grow: ${S.blocked}. Drag it to free space.`;
        else if (!L) text = 'Press “1 iteration” to run lines 3–8 once, or “Grow”.';
        else if (S.bidirectional) text = L.ok ? `Tree ${L.tree === 0 ? 'from the start' : 'from the goal'} grew toward $x_\\text{samp}$; the other tree stepped ${L.connect.length} times toward $x_\\text{new}$${L.reached ? ' and reached it: the trees are connected.' : '.'}` : 'The motion toward $x_\\text{samp}$ hits an obstacle: nothing is added (line 6).';
        else if (!L.samp) text = L.ok ? 'A random motion of length $d$ from a random node of the tree.' : 'The random motion hits an obstacle or leaves the square: nothing is added.';
        else text = L.ok ? (L.reached ? '$x_\\text{new}$ is in the goal set: SUCCESS (line 9).' : `$x_\\text{new}$ added at distance $d$ from $x_\\text{nearest}$${L.goal_sample ? ' (this time $x_\\text{samp}=x_\\text{goal}$: goal bias)' : ''}.`)
            : 'The motion from $x_\\text{nearest}$ toward $x_\\text{samp}$ is in collision: nothing is added (line 6).';
        lastNote.replaceChildren(label(text));
        if (S.torus) player.load(S.path_points ? S.path_points.length : 1, 0.04, { at: 'start' });
        draw();
        if (S.torus) drawArm();
    }

    load();
}

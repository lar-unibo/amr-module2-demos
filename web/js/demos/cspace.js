// Lecture 5, demo 1 - Configuration space of a 2R arm.
import { CSPACE_RECT, cspaceFrame, drawBase, drawCSpace, drawCapsuleArm, drawMarker, drawObstacles, drawPath,
    enablePointer, fmtQ, intoTorus, planColors, shapeCentroid } from '../lib/cspace.js';
import { playback } from '../lib/servo.js';
import { alpha } from '../lib/theme.js';
import { button, card, h, label, readouts, toggle } from '../lib/ui.js';
import { planeCard } from '../lib/widgets.js';

export async function mount({ workspace, session, state, options }) {
    let S = state;
    if (options.preset) S = await session.call('preset', { name: options.preset });
    let showPath = false;                        // the arm follows the path playback, not q
    let frame = 0;

    const arm = planeCard('Workspace', { rect: S.workspace, flipY: true }, {
        note: 'drag an obstacle',
        legendItems: (p) => [
            { label: 'arm at $\\bq$', color: p.accent, kind: 'line' },
            { label: 'start', color: planColors(p).start, kind: 'line' },
            { label: 'goal', color: planColors(p).goal, kind: 'line' },
        ],
    });
    const cs = planeCard('Configuration space $\\mathcal C$', { rect: { x0: -0.45, x1: 6.5, y0: -0.5, y1: 6.45 }, flipY: true }, {
        note: 'drag $\\bq$, the start or the goal',
        legendItems: (p) => [
            { label: 'C-obstacles A, B, C', color: alpha(p.ink, 0.5), kind: 'dot' },
            { label: 'free components (tints)', color: p.rod, kind: 'dot' },
            { label: 'joint limits', color: p.red, kind: 'dot' },
            { label: 'path on the grid', color: planColors(p).path, kind: 'line' },
        ],
    });
    for (const c of [arm, cs]) c.canvas.style.height = 'clamp(320px, 46vh, 470px)';

    // ---- controls
    const preset = (name) => async () => { S = await session.call('preset', { name }); showPath = false; load(); };
    const send = session.stream('set', (next) => { S = next; load(); });
    const limit1 = toggle({ label: 'joint 1: $15°\\le\\theta_1\\le 345°$', value: S.limits[0], onChange: (v) => send({ limit1: v }) });
    const limit2 = toggle({ label: 'joint 2: $|\\theta_2|\\le 150°$', value: S.limits[1], onChange: (v) => send({ limit2: v }) });
    const controls = card('C-space', 'slides 13–14');
    controls.body.append(
        h('div', { class: 'toolbar', style: 'padding-top:0' },
            button('slide 14', preset('slide14'), { small: true, title: 'three obstacles, three free components' }),
            button('disconnected', preset('disconnected'), { small: true, title: 'start and goal in different components' }),
            button('joint limit', preset('limits'), { small: true, title: 'a limit on joint 1 cuts the wrap-around' }),
            button('one obstacle', preset('one'), { small: true })),
        h('div', { class: 'choice-row' }, h('span', {}, 'joint limits'), limit1.el, limit2.el));
    const values = readouts([
        { key: 'q', label: '$\\bq=(\\theta_1,\\theta_2)$' }, { key: 'state', label: 'robot at $\\bq$' },
        { key: 'free', label: 'free C-space' }, { key: 'comp', label: 'components of $\\mathcal C_\\text{free}$' },
        { key: 'path', label: 'start → goal' },
    ]);
    const note = h('p', { class: 'equation-note' });
    controls.body.append(values.el, note);

    const player = playback({ onFrame: (k) => { frame = k; showPath = true; draw(); }, format: (k, n) => `${k + 1} / ${n}` });
    const runCard = card('Follow the path', 'the arm along the path of the C-space');
    runCard.body.append(player.el);

    workspace.append(h('section', { class: 'views' }, arm.el, cs.el), h('section', { class: 'views' }, controls.el, runCard.el));

    // ---- interaction
    const moveObstacle = session.stream('move_obstacle', (next) => { S = next; load(); });
    arm.view.enableDragMany({
        getPoints: () => S.obstacles.map(shapeCentroid),
        onDrag: (i, [x, y]) => moveObstacle({ index: i, x, y }), radius: 26,
    });
    const setQ = session.stream('set_q', (next) => { Object.assign(S, next); showPath = false; draw(); status(); });
    const setEnd = session.stream('set_endpoint', (next) => { S = next; showPath = false; load(); });
    enablePointer(cs.view, {
        markers: () => [S.start, S.goal, S.q],
        onMarker: (i, w) => {
            const q = intoTorus(w);
            if (i === 2) setQ({ q }); else setEnd({ which: i === 0 ? 'start' : 'goal', q });
        },
        onFree: (w) => {
            const q = intoTorus(w);
            if (w[0] >= 0 && w[0] <= CSPACE_RECT.x1 && w[1] >= 0 && w[1] <= CSPACE_RECT.y1) setQ({ q });
        },
    });
    arm.view.redraw = draw;
    cs.view.redraw = draw;

    function draw() {
        const pathQ = showPath && S.path_q ? S.path_q[Math.min(frame, S.path_q.length - 1)] : null;
        const points = pathQ ? S.path_points[Math.min(frame, S.path_points.length - 1)] : S.points;
        arm.view.draw((g) => {
            const p = g.p, c = planColors(p);
            g.frame({ step: 0.5, axes: false });
            const R = S.lengths[0] + S.lengths[1];
            g.polyline(Array.from({ length: 97 }, (_, i) => [R * Math.cos(i * Math.PI / 48), R * Math.sin(i * Math.PI / 48)]),
                { color: alpha(p.ink, 0.2), width: 1, dash: [4, 5] });
            drawObstacles(g, S.obstacles);
            drawCapsuleArm(g, S.start_points, S.radius, { color: c.start, ghost: true });
            drawCapsuleArm(g, S.goal_points, S.radius, { color: c.goal, ghost: true });
            if (pathQ && S.path_points) {
                g.polyline(S.path_points.map((f) => f[2]), { color: alpha(c.path, 0.6), width: 1.4, dash: [4, 3] });
            }
            drawBase(g);
            const free = pathQ ? true : S.free;
            drawCapsuleArm(g, points, S.radius, { color: free ? p.accent : p.red });
        });
        cs.view.draw((g) => {
            const p = g.p, c = planColors(p);
            const finish = cspaceFrame(g);
            drawCSpace(g, S.grid, { key: 'c1' });
            finish();
            if (S.path) drawPath(g, S.path, { torus: true, color: c.path, width: 2.4 });
            drawMarker(g, S.start, { color: c.start, label: 'start' });
            drawMarker(g, S.goal, { color: c.goal, label: 'goal' });
            const q = pathQ || S.q;
            g.point(q, { r: 6.5, color: p.surface, ring: S.free || pathQ ? p.accent : p.red });
            g.point(q, { r: 3.2, color: S.free || pathQ ? p.accent : p.red, ring: null });
        });
    }

    function status() {
        values.set('q', fmtQ(S.q));
        values.set('state', S.hit.length ? `in collision: ${S.hit.join(', ')}` : (S.in_limits ? 'free' : 'outside the joint limits'),
            S.free ? 'good' : 'bad');
    }

    function load() {
        limit1.set(S.limits[0]); limit2.set(S.limits[1]);
        status();
        values.set('free', `${(100 * S.grid.free_fraction).toFixed(0)} %`);
        values.set('comp', String(S.grid.components));
        values.set('path', S.connected ? `connected, ${S.path_length.toFixed(2)} rad` : 'no path', S.connected ? 'good' : 'bad');
        let text;
        if (S.start_component < 0 || S.goal_component < 0) text = 'The start or the goal is inside a C-obstacle: move it to a free cell.';
        else if (S.connected) text = 'Start and goal are in the same component of $\\mathcal C_\\text{free}$: a continuous collision-free path exists. Press play to see the arm move along it.';
        else text = 'Start and goal are in different components: no collision-free path exists, whatever the planner.';
        note.replaceChildren(label(text));
        player.load(S.path_q ? S.path_q.length : 1, 0.04, { at: 'start' });
        runCard.el.style.opacity = S.connected ? '' : '0.45';
        runCard.el.style.pointerEvents = S.connected ? '' : 'none';
        runCard.note.textContent = S.connected ? 'the arm along the path of the C-space' : 'no path to follow';
        showPath = false;
        draw();
    }

    load();
}

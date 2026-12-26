// Gaps that close: the pull of a field follows the parts as they move. Set up, results and checks.
import { h, sw, sec } from './ui.js'; import { follows, pulls, steers, touches, yields, si, fmt } from './catalog.js'; import { clockText } from './time.js';
const size = mm => { const [v, u] = si(Math.abs(mm) * 1e-3, 'm'); return `${fmt(v, 3)} ${u}`; }, pc = v => `${fmt(v * 100, 3)}%`;
export function gapSection(ui) {
  const a = ui.app, m = a.m, ph = m.physics, on = follows(m), pull = pulls(m), flow = steers(m), name = flow ? 'As the parts move' : 'As the gap closes', what = pull && flow ? 'pull and flow' : flow ? 'flow' : 'pull', s = pull && flow ? '' : 's'; if (touches(m) || yields(m)) return sec(name, h('p.hint', {}, `With ${touches(m) ? 'contact' : 'metal that yields'} in the model, the ${what} ${pull && flow ? 'are' : 'is'} worked out once, for the shape as drawn.${pull ? ' The pull doesn\'t grow as the gap closes.' : ''}`)); return sec(name,
    sw(`The ${what} follow${s} the parts`, on, v => a.commit(() => { v ? delete ph.follow : ph.follow = false; }), [pull && 'As parts move closer, the pull between them grows and moves them further.', flow && 'Parts that the flow bends give it another way, which changes its push.', `Off keeps the ${what} of the shape as drawn.`].filter(Boolean).join(' ')),
    on && pull && !m.time.on && sw('Find where it snaps shut', ph.snap, v => a.commit(() => { ph.snap = v; }), 'Past some pull nothing can hold the parts apart any more. This looks for that point, which takes a few more solves.'),
    on && m.time.on && h('p.hint', {}, 'If a gap snaps shut, the run ends there.'),
    on && pull && m.time.on && ph.flow && h('p.hint', {}, 'Over time only the pull follows. The flow stays that of the shape as drawn.'));
}
// what the snap means in the numbers people set: volts or amperes if there is just one, else how many times what they have now
export const limitOf = s => !s ? null : s.factor === null ? null : s.U ? [s.U, 'V'] : s.I ? [s.I, 'A'] : [s.times, `× ${s.of === 'pull' ? 'this' : 'these'} ${s.of}`];
export function flowResults(ui, F) {
  const q = F.flow; if (!q) return []; if (q === 'still') return [sec('Flow and movement', h('p.hint', {}, 'The parts move too little to change the flow.'))];
  const row = (n, mm) => { const [v, u] = si(mm * 1e-3, 'm'); return h('tr', {}, h('td', {}, n), h('td', {}, fmt(v)), h('td', {}, u)); };
  return [sec('Flow and movement', h('table.bal', {}, row('Parts move, at most', q.now), q.alone !== null && row('With the flow as drawn', q.alone)), h('p.hint', {}, q.alone === null ? 'The flow round the shape as drawn would crush the parts. They give way before that.' : 'The flow was solved again round the parts where they come to rest.'))];
}
export function gapResults(ui, F) {
  if (F.closed === undefined) return flowResults(ui, F);
  const a = ui.app, m = a.m, S = F.snap, L = limitOf(S), away = F.closed < 0, tr = (n, v, u) => h('tr', {}, h('td', {}, n), h('td', {}, typeof v === 'number' ? fmt(v) : v), h('td', {}, u)), C = a.result.meta.clock, tu = m.time.unit, len = (n, mm) => { const [v, u] = si(Math.abs(mm) * 1e-3, 'm'); return tr(n, fmt(v), u); };
  const bar = (name, v, note, hot, at) => h('button.gauge' + (hot > 1 ? '.over' : hot ? '.near' : ''), { type: 'button', title: 'Show where', onclick: () => a.flashAt(at) }, h('span.t', {}, name), h('b', {}, fmt(v * 100, 3), h('u', {}, ' %')), h('i', { style: `--w:${Math.max(0, Math.min(100, v * 100))}%` }), h('small', {}, note));
  return [sec(away ? 'Opening gap' : 'Closing gap', h('div.gauges', {}, F.gap && !away && bar(C ? 'Gap closed, at most' : 'Gap closed', F.closed, `${size(F.gap * (1 - F.closed))} left of ${size(F.gap)}`, F.closed > .9 ? 2 : F.closed > .5 ? 1 : 0, F.at), F.eased > .002 && bar('Stiffness the pull takes', F.eased, 'At 100% the gap snaps shut', F.eased > .85 ? 2 : F.eased > .6 ? 1 : 0, F.at)),
    h('table.bal', {}, F.gap && away && [len('Narrowest gap, as drawn', F.gap), len('Now', F.gap * (1 - F.closed))], F.shut && tr(F.shut.touch ? 'Closes after' : 'Snaps shut after', clockText(F.shut.t, C.end, tu), tu), S && (L ? [tr(S.touch ? 'Still open at' : 'Snaps shut at', ...L), !S.touch && S.closed > 0 && tr('Gap closed by then', S.closed * 100, '%')] : tr('Snaps shut', F.eased < 0 ? 'never' : 'not found', ''))),
    S?.touch && h('p.hint', {}, 'Past that the parts meet, without snapping.'),
    F.eased < -.002 && h('p.hint', {}, 'The parts push each other away, so the force fades as they move and nothing can snap.')), ...flowResults(ui, F)];
}
export function gapChecks(app, M, add) {
  const m = app.m, F = M.follow, G = M.static || M.magnetic, go = (M.ranges?.umag?.[1] || 0) * 1e3, D = M.balance?.flow?.Dh; if (!m.physics.structure) return;
  if (F?.flow?.squeeze > .8) add({ level: 'warn', title: 'The parts squeeze the mesh of the flow', text: 'Some of its triangles are less than a fifth of the size they were drawn with, so the flow there is rough. Draw the parts closer to where they end up.' });
  if (D && !F?.flow && go > .03 * D) add({ level: 'warn', title: 'The flow is that of the shape as drawn', text: `The parts move up to ${size(go)} in a channel about ${size(D)} wide. ${m.time?.on ? 'Over time' : touches(m) ? 'With contact' : yields(m) ? 'With metal that yields' : 'As set'}, the flow doesn't change its way as they move, so its push can be well off.`, fix: !m.time?.on && !touches(m) && !yields(m) && m.physics.follow === false ? ['Let the flow follow', () => app.commit(() => { delete m.physics.follow; }, true)] : undefined });
  if (!G) return;
  if (F?.closed === undefined) {
    const own = follows(m), far = G.gap && go > .05 * G.gap; if (own) add({ level: far ? 'warn' : 'info', title: 'The pull is for the shape as drawn', text: `${M.clock ? 'Currents that build up in metal over time' : 'Solid steel followed through its real swings'} can't be combined yet with a gap that closes.${far ? ` The parts move up to ${size(go)} and the narrowest gap is ${size(G.gap)}, so the real pull and movement are larger.` : ''}` });
    else if (far) add({ level: 'warn', title: 'The parts move a good part of the gap', text: `They move up to ${size(go)}, and the narrowest gap is ${size(G.gap)}. The pull is worked out for the shape as drawn. In reality it grows as the gap closes, so the parts move further${touches(m) || yields(m) ? `. Following it can't be combined yet with ${touches(m) ? 'contact' : 'metal that yields'}, so draw the gap at the size it ends up with` : ' and can snap together'}.`, fix: touches(m) || yields(m) ? undefined : m.physics.follow === false ? ['Let the pull follow', () => app.commit(() => { delete m.physics.follow; }, true)] : undefined }); return;
  }
  const L = limitOf(F.snap); if (F.shut) add({ level: 'warn', title: `The gap ${F.shut.touch ? 'closes' : 'snaps shut'} after ${clockText(F.shut.t, M.clock.end, m.time.unit)} ${m.time.unit}`, text: 'From there on nothing holds the parts apart. What happens once they touch isn\'t part of the model, so the run ends just before.', at: F.at });
  else if (F.eased > .6) add({ level: 'warn', title: 'Close to snapping shut', text: `The pull takes away ${pc(F.eased)} of the stiffness that holds the gap open. ${L && !F.snap.touch ? `It snaps shut at ${fmt(L[0])} ${L[1]}. ` : ''}This close, small differences in size or stiffness move the parts a lot, so leave room for how real parts vary.`, at: F.at, fix: L || M.clock ? undefined : ['Find where it snaps', () => app.commit(() => { m.physics.snap = true; }, true)] });
  if (F.closed > .9 && !F.shut) add({ level: 'info', title: 'Hardly any gap is left', text: `${pc(F.closed)} of it is closed. Roughness and contact start to matter here, which the model leaves out.`, at: F.at });
}

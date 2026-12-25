// Gaps that close: the pull of a field follows the parts as they move. Set up, results and checks.
import { h, sw, sec } from './ui.js'; import { follows, touches, yields, si, fmt } from './catalog.js'; import { clockText } from './time.js';
const size = mm => { const [v, u] = si(Math.abs(mm) * 1e-3, 'm'); return `${fmt(v, 3)} ${u}`; }, pc = v => `${fmt(v * 100, 3)}%`;
export function gapSection(ui) {
  const a = ui.app, m = a.m, ph = m.physics, on = follows(m); if (touches(m) || yields(m)) return sec('As the gap closes', h('p.hint', {}, `With ${touches(m) ? 'contact' : 'metal that yields'} in the model, the pull is worked out once, for the shape as drawn. It doesn't grow as the gap closes.`)); return sec('As the gap closes',
    sw('The pull follows the parts', on, v => a.commit(() => { v ? delete ph.follow : ph.follow = false; }), 'As parts move closer, the pull between them grows and moves them further. Off keeps the pull of the shape as drawn.'),
    on && !m.time.on && sw('Find where it snaps shut', ph.snap, v => a.commit(() => { ph.snap = v; }), 'Past some pull nothing can hold the parts apart any more. This looks for that point, which takes a few more solves.'),
    on && m.time.on && h('p.hint', {}, 'If a gap snaps shut, the run ends there.'));
}
// what the snap means in the numbers people set: volts or amperes if there is just one, else how many times what they have now
export const limitOf = s => !s ? null : s.factor === null ? null : s.U ? [s.U, 'V'] : s.I ? [s.I, 'A'] : [s.times, `× ${s.of === 'pull' ? 'this' : 'these'} ${s.of}`];
export function gapResults(ui, F) {
  const a = ui.app, m = a.m, S = F.snap, L = limitOf(S), away = F.closed < 0, tr = (n, v, u) => h('tr', {}, h('td', {}, n), h('td', {}, typeof v === 'number' ? fmt(v) : v), h('td', {}, u)), C = a.result.meta.clock, tu = m.time.unit, len = (n, mm) => { const [v, u] = si(Math.abs(mm) * 1e-3, 'm'); return tr(n, fmt(v), u); };
  const bar = (name, v, note, hot, at) => h('button.gauge' + (hot > 1 ? '.over' : hot ? '.near' : ''), { type: 'button', title: 'Show where', onclick: () => a.flashAt(at) }, h('span.t', {}, name), h('b', {}, fmt(v * 100, 3), h('u', {}, ' %')), h('i', { style: `--w:${Math.max(0, Math.min(100, v * 100))}%` }), h('small', {}, note));
  return [sec(away ? 'Opening gap' : 'Closing gap', h('div.gauges', {}, F.gap && !away && bar(C ? 'Gap closed, at most' : 'Gap closed', F.closed, `${size(F.gap * (1 - F.closed))} left of ${size(F.gap)}`, F.closed > .9 ? 2 : F.closed > .5 ? 1 : 0, F.at), F.eased > .002 && bar('Stiffness the pull takes', F.eased, 'At 100% the gap snaps shut', F.eased > .85 ? 2 : F.eased > .6 ? 1 : 0, F.at)),
    h('table.bal', {}, F.gap && away && [len('Narrowest gap, as drawn', F.gap), len('Now', F.gap * (1 - F.closed))], F.shut && tr(F.shut.touch ? 'Closes after' : 'Snaps shut after', clockText(F.shut.t, C.end, tu), tu), S && (L ? [tr(S.touch ? 'Still open at' : 'Snaps shut at', ...L), !S.touch && S.closed > 0 && tr('Gap closed by then', S.closed * 100, '%')] : tr('Snaps shut', F.eased < 0 ? 'never' : 'not found', ''))),
    S?.touch && h('p.hint', {}, 'Past that the parts meet, without snapping.'),
    F.eased < -.002 && h('p.hint', {}, 'The parts push each other away, so the force fades as they move and nothing can snap.'))];
}
export function gapChecks(app, M, add) {
  const m = app.m, F = M.follow, G = M.static || M.magnetic, go = (M.ranges?.umag?.[1] || 0) * 1e3; if (!m.physics.structure || !G) return;
  if (!F) {
    const own = follows(m), far = G.gap && go > .05 * G.gap; if (own) add({ level: far ? 'warn' : 'info', title: 'The pull is for the shape as drawn', text: `${M.clock ? 'Currents that build up in metal over time' : 'Solid steel followed through its real swings'} can't be combined yet with a gap that closes.${far ? ` The parts move up to ${size(go)} and the narrowest gap is ${size(G.gap)}, so the real pull and movement are larger.` : ''}` });
    else if (far) add({ level: 'warn', title: 'The parts move a good part of the gap', text: `They move up to ${size(go)}, and the narrowest gap is ${size(G.gap)}. The pull is worked out for the shape as drawn. In reality it grows as the gap closes, so the parts move further${touches(m) || yields(m) ? `. Following it can't be combined yet with ${touches(m) ? 'contact' : 'metal that yields'}, so draw the gap at the size it ends up with` : ' and can snap together'}.`, fix: touches(m) || yields(m) ? undefined : m.physics.follow === false ? ['Let the pull follow', () => app.commit(() => { delete m.physics.follow; }, true)] : undefined }); return;
  }
  const L = limitOf(F.snap); if (F.shut) add({ level: 'warn', title: `The gap ${F.shut.touch ? 'closes' : 'snaps shut'} after ${clockText(F.shut.t, M.clock.end, m.time.unit)} ${m.time.unit}`, text: 'From there on nothing holds the parts apart. What happens once they touch isn\'t part of the model, so the run ends just before.', at: F.at });
  else if (F.eased > .6) add({ level: 'warn', title: 'Close to snapping shut', text: `The pull takes away ${pc(F.eased)} of the stiffness that holds the gap open. ${L && !F.snap.touch ? `It snaps shut at ${fmt(L[0])} ${L[1]}. ` : ''}This close, small differences in size or stiffness move the parts a lot, so leave room for how real parts vary.`, at: F.at, fix: L || M.clock ? undefined : ['Find where it snaps', () => app.commit(() => { m.physics.snap = true; }, true)] });
  if (F.closed > .9 && !F.shut) add({ level: 'info', title: 'Hardly any gap is left', text: `${pc(F.closed)} of it is closed. Roughness and contact start to matter here, which the model leaves out.`, at: F.at });
}

// Set up on a small screen. Instead of one long sheet there is a short list that says what is set, with a page behind each row.
// Whatever is picked on the drawing gets the panel to itself.
import { h, btn } from './ui.js'; import { PHYS, MODES, phyOf, follows, pulls, steers, yields, lives, fmt, si } from './catalog.js'; import { UNITS } from './time.js';
const ROWS = ['physics', 'shape', 'magnetic', 'static', 'materials', 'push', 'loads', 'measure', 'time', 'gaps', 'extra', 'mesh'];
const both = l => l.length < 2 ? l[0] || '' : `${l.slice(0, -1).join(', ')} and ${l.at(-1)}`, low = t => /^[A-Z][a-z]/.test(t) ? t[0].toLowerCase() + t.slice(1) : t, line = l => l.map((t, i) => i ? low(t) : t).join(', ');
const EXTRA = { yielding: ['Yielding', m => yields(m)], fatigue: ['Fatigue', m => lives(m)], shapes: ['Vibration', m => m.physics.freq || m.physics.buckling, m => [m.physics.freq && 'Natural frequencies', m.physics.buckling && 'Buckling']] };

// how thick or long the shape is, in words
export function shapeText(a) {
  const ph = a.m.physics, n = k => fmt(a.num(ph[k])); let t = MODES[ph.mode][0]; try { t += ph.mode === 'beam' ? `, ${n('length')} mm long` : ph.mode === 'axi' ? '' : `, ${n('thickness')} mm ${ph.mode === 'plate' ? 'thick' : 'deep'}`; } catch { } return t;
}
const say = {
  physics: a => line(Object.keys(PHYS).filter(k => a.m.physics[k]).map(k => PHYS[k])) || 'None yet',
  shape: a => { const ph = a.m.physics; return line([shapeText(a), ph.mode === 'axi' && ph.structure && a.some(ph.rpm) && 'spinning', ph.gravity && (ph.mode !== 'beam' || ph.flow) && 'gravity', ph.structure && ph.mode !== 'beam' && ph.largeDeflection && 'large movement'].filter(Boolean)); },
  magnetic: a => a.m.physics.ac ? `Alternating${hertz(a)}` : 'Steady', static: a => a.m.physics.ac ? `Alternating${hertz(a)}` : 'Steady',
  materials: a => { const L = a.m.regions, n = [...new Set(L.map(r => a.m.materials[r.mat]?.name.split(',')[0]).filter(Boolean))]; return !L.length ? 'Nothing drawn yet' : !n.length ? 'All empty' : n.length < 4 ? line(n) : `${line(n.slice(0, 2))} and ${n.length - 2} more`; },
  push: a => { const n = [['push', 'Push', 'N'], ['bendX', 'Bending', 'N·m'], ['bendY', 'Sideways bending', 'N·m']].filter(([k]) => a.some(a.m.physics[k])).map(([k, t, u]) => { try { const v = a.num(a.m.physics[k]), [n, w] = si(Math.abs(v), u); return `${k === 'push' && v < 0 ? 'Pull' : t} ${fmt(n, 3)} ${w}`; } catch { return t; } }); return line(n) || 'None yet'; },
  loads: a => { const ph = a.m.physics, L = Object.values(a.m.bcs), on = Object.keys(PHYS).filter(k => ph[k] && L.some(b => phyOf(b.kind, ph) === k)), n = L.filter(b => ph[phyOf(b.kind, ph)]).length; return n ? [String(n), h('span.sqs', { 'aria-hidden': 'true' }, on.map(k => h('i.dot', { style: `--c:var(--${k})` })))] : ph.mode === 'beam' ? 'None' : 'None yet'; },
  measure: a => { const n = Object.keys(a.m.probes).length, off = a.result && !a.stale ? Object.keys(a.m.probes).filter(k => a.read[k]?.pass === false).length : 0; return !n ? 'None yet' : off ? [`${n}, `, h('em', {}, `${off} off target`)] : String(n); },
  time: a => { const t = a.m.time; if (!t.on) return 'Steady'; try { return `Over ${fmt(a.num(t.end))} ${UNITS[t.unit][1]}`; } catch { return 'Over time'; } },
  gaps: a => { const m = a.m; return follows(m) ? `${both([pulls(m) && 'Pull', steers(m) && (pulls(m) ? 'flow' : 'Flow')].filter(Boolean))} ${pulls(m) && steers(m) ? 'follow' : 'follows'}` : 'Shape as drawn'; },
  mesh: a => { const q = a.m.mesh; return line([q.quality[0].toUpperCase() + q.quality.slice(1), +q.adapt > 0 && 'refined where needed'].filter(Boolean)); },
};
const hertz = a => { try { return `, ${fmt(a.num(a.m.physics.hz))} Hz`; } catch { return ''; } };

// the parts of Set up as they are on a large screen, laid out for a small one
export function compact(ui, parts) {
  const a = ui.app, card = parts.find(e => e.matches('.card')); if (card) return [alone(ui, card)];
  const have = {}; for (const e of parts) (have[e.dataset.row in EXTRA ? 'extra' : e.dataset.row] ??= []).push(e);
  const name = k => k !== 'extra' ? have[k][0].querySelector('h2').textContent : have.extra.length < 2 ? have.extra[0].querySelector('h2').textContent : have.extra.map((e, i) => i ? low(EXTRA[e.dataset.row][0]) : EXTRA[e.dataset.row][0]).join(', ');
  say.extra = () => line(have.extra.flatMap(e => { const [n, on, which] = EXTRA[e.dataset.row]; return on(a.m) ? which ? which(a.m).filter(Boolean) : [n] : []; })) || 'Off';
  if (!have[ui.page]) ui.page = null;
  if (ui.page) { const L = have[ui.page], t = name(ui.page); if (L.length === 1) L[0].querySelector('h2').remove(); return [h('button.back', { type: 'button', 'data-k': 'back', 'aria-label': `${t}, back to Set up`, onclick: () => ui.turn(null) }, h('i'), h('span', {}, t)), h('div.page', {}, ...L)]; }
  return [h('div.rows', {}, ROWS.filter(k => have[k]).map(k => h('button.ln', { type: 'button', 'data-k': 'row-' + k, onclick: () => ui.turn(k) }, h('b', {}, name(k)), h('span', {}, say[k](a)), h('i')))), a.m.example && ui.sample()].filter(Boolean);
}
// one thing: what it is and the way out stay in the bar, what you came to set comes first, the explanation last
function alone(ui, card) {
  const a = ui.app, top = card.querySelector('h3'), wait = a.pendingBC && !a.editBC, help = top.nextElementSibling, kind = card.querySelector('[data-k="Kind"]')?.closest('.f'), name = card.querySelector('[data-k="Name"]')?.closest('.f'), spot = card.querySelector(':scope>.edges'), out = card.querySelector('.done') || btn('Done', () => { a.clear(); ui.render(); a.view.draw(); }, { c: 'small.done' });
  if (kind && spot) spot.before(kind); if (name) card.append(name); if (!wait && help?.matches('p.hint')) card.append(help);
  if (card.dataset.on) { top.append(h('small', {}, card.dataset.on)); if (spot && !/^\d+ places$/.test(card.dataset.on)) spot.querySelector('span')?.remove(); } top.append(out); out.className = 'small done'; card.classList.add('alone'); return card;
}

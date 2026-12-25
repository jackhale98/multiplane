// The drawings of the examples on the front page, straight from the app. Run it after adding or changing an example:
//   node front/examples.mjs            writes them into index.html
//   node front/examples.mjs check      only says whether index.html is up to date
import { readFileSync, writeFileSync } from 'fs'; import '../test/systems.mjs'; import * as S from '../js/sketch.js'; import { EXAMPLES } from '../js/model.js'; import { matchRegions } from '../js/job.js';
const W = 180, H = 104, esc = s => s.replace(/[&<>"]/g, c => `&#${c.charCodeAt()};`), n1 = v => +v.toFixed(1);
function drawing(m) {
  const f = S.faces(m.sketch), R = matchRegions(m, f.faces), P = f.faces.flatMap(q => q.outer.q), xs = P.map(p => p[0]), ys = P.map(p => p[1]), x0 = Math.min(...xs), y0 = Math.min(...ys), w = Math.max(...xs) - x0, h = Math.max(...ys) - y0, k = Math.min((W - 6) / w, (H - 6) / h), ox = (W - w * k) / 2, oy = (H + h * k) / 2;
  const path = l => { let o = '', px, py; for (const [a, b] of l.q) { const x = n1((a - x0) * k + ox), y = n1(oy - (b - y0) * k); if (o && Math.hypot(x - px, y - py) < .7) continue; o += `${o ? 'L' : 'M'}${x} ${y}`; px = x; py = y; } return o + 'Z'; };
  return `<svg viewBox="0 0 ${W} ${H}" aria-hidden="true">${f.faces.map((q, i) => { const c = m.materials[R[i].mat]?.color; return `<path d="${[q.outer, ...q.holes].map(path).join('')}"${c ? ` fill="${c}"` : ''}/>`; }).join('')}</svg>`;
}
const NAMES = { structure: 'Structure', heat: 'Heat', flow: 'Flow', electric: 'Current', magnetic: 'Magnetics', static: 'Voltage' }, list = `<ul>\n${EXAMPLES.map(e => `    <li><a href="app.html#example=${e.id}">${drawing(e.make())}<b>${esc(e.title)}</b><span>${e.tags.map(t => NAMES[t]).join(', ')}</span></a></li>`).join('\n')}\n  </ul>`;
const file = new URL('../index.html', import.meta.url), t = readFileSync(file, 'utf8'), a = '<!-- examples: written by front/examples.mjs -->', b = '<!-- /examples -->', out = t.slice(0, t.indexOf(a) + a.length) + list + t.slice(t.indexOf(b));
if (process.argv[2] === 'check') { console.log(out === t ? 'up to date' : 'index.html is out of date: run node front/examples.mjs'); process.exitCode = +(out !== t); } else { writeFileSync(file, out); console.log(EXAMPLES.length, 'examples,', list.length, 'characters'); }

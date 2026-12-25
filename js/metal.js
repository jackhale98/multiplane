// Metal past its yield strength: from what a data sheet gives to the curve the solver follows. Nothing here touches the page.
import { value, ExprError } from './expr.js';
const set = v => (v ?? '') !== '';
// what a material does once it is stressed past its yield strength
export const PAST = { flat: 'keeps the same strength', pull: 'hardens up to its tensile strength', line: 'hardens along a straight line', curve: 'follows a tensile test', never: 'cracks, so it stays elastic here' };
export const pastOf = q => PAST[q?.hard] ? q.hard : 'flat';
export const canYield = q => q?.kind === 'solid' && set(q.yield) && pastOf(q) !== 'never';
// what else the choice needs: [property, label, unit, factor]
export const ASKS = { flat: [], pull: ['Rm', 'Ag'], line: ['Et'], curve: [], never: [] };

// The curve through the yield strength that necks at the tensile strength, after the stretch the data sheet gives (Swift):
// strength = K (e0 + p)^n with n = e0 + p there, which is where a bar under a pull starts to neck.
function swift(sy, su, pu) {
  const want = Math.log(su / sy); if (!(want > pu * 1.0001)) return null; let a = pu * (1 + 1e-12), b = pu * 1e6; for (let i = 0; i < 200; i++) { const n = Math.sqrt(a * b); n * Math.log(n / (n - pu)) > want ? a = n : b = n; } const n = Math.sqrt(a * b), e0 = n - pu; return p => sy * (1 + p / e0) ** n;
}
const STEPS = [0, 2e-4, 5e-4, 1e-3, 2e-3, 4e-3, 7e-3, .012, .02, .03, .045, .065, .09, .12, .16, .21, .28, .37, .5, .7, 1, 1.5, 2];
// q: the material, env: names a formula may use, with T the temperature the curve is given for.
// Gives { sy, E, rows: [[permanent stretch, times the yield strength]], shift, most: the permanent stretch at which it starts to neck }
export function hardening(q, env) {
  const get = (k, what) => { if (!set(q[k])) throw new ExprError(`${what} is missing.`); try { return value(q[k], env); } catch (e) { throw new ExprError(`${what}: ${e.message}`); } }, sy = get('yield', 'yield strength') * 1e6, E = get('E', 'stiffness') * 1e9, kind = pastOf(q), o = { sy, E, kind, rows: [[0, 1]], shift: 0, most: null, neck: null };      // neck: the same as a stretch of the whole bar
  if (!(sy > 0)) throw new ExprError('yield strength must be more than zero.'); if (!(E > sy)) throw new ExprError('its stiffness must be well above its yield strength.');
  if (set(q.shift) && kind !== 'flat') { o.shift = get('shift', 'hardening that moves with the load') / 100; if (!(o.shift >= 0 && o.shift <= 1)) throw new ExprError('the share of hardening that moves with the load must be from 0 to 100%.'); }
  if (kind === 'line') { const Et = get('Et', 'slope past yield') * 1e9; if (!(Et >= 0 && Et < .9 * E)) throw new ExprError('its slope past yield must be from 0 up to nine tenths of its stiffness.'); o.rows.push([10, 1 + 10 * E * Et / (E - Et) / sy]); if (!Et) o.rows.pop(); }
  if (kind === 'pull') {
    const Rm = get('Rm', 'tensile strength') * 1e6, Ag = get('Ag', 'stretch at the tensile strength') / 100; if (!(Rm > sy)) throw new ExprError('its tensile strength must be above its yield strength.'); if (!(Ag > 0 && Ag < 3)) throw new ExprError('its stretch at the tensile strength must be more than zero.');
    const su = Rm * (1 + Ag), pu = Math.log(1 + Ag) - su / E; if (!(pu > 0)) throw new ExprError('it can\'t reach its tensile strength after so little stretch. Give a larger stretch.'); const f = swift(sy, su, pu); if (!f) throw new ExprError('its tensile strength is too close to its yield strength for that stretch. Choose "keeps the same strength" instead.');
    o.rows = [...new Set([...STEPS, pu])].sort((a, b) => a - b).map(p => [p, f(p) / sy]); o.most = pu; o.neck = Ag;
  }
  if (kind === 'curve') {
    const L = (q.pull || []).map(([e, s]) => [+e / 100, +s * 1e6]).sort((a, b) => a[0] - b[0]); if (!L.length || L.some(p => !(p[0] > 0 && p[1] > 0))) throw new ExprError('its tensile test needs at least one point, with a stretch and a stress above zero.');
    for (const [e, s] of L) { const t = s * (1 + e), p = Math.log(1 + e) - t / E, [p0, r0] = o.rows.at(-1); if (p <= p0 + 1e-9) { if (t > sy * 1.02 && p <= 0) throw new ExprError(`at ${+(e * 100).toPrecision(3)}% its tensile test lies above what its stiffness allows.`); continue; } if (t < sy * r0 * (1 - 1e-3)) throw new ExprError(`its strength falls after ${+(100 * (Math.exp(p0) - 1)).toPrecision(3)}% in its tensile test. Leave out what comes after the highest point.`); o.rows.push([p, Math.max(r0, t / sy)]); }
    if (o.rows.length < 2) throw new ExprError('its tensile test never gets past the yield strength.'); o.most = o.rows.at(-1)[0]; o.neck = L.at(-1)[0];
  }
  return o;
}
// the strength after some permanent stretch, in Pa
export function strength(h, p) { const R = h.rows; let i = 1; while (i < R.length && R[i][0] < p) i++; if (i >= R.length) return h.sy * R.at(-1)[1]; const [a, b] = [R[i - 1], R[i]]; return h.sy * (a[1] + (b[1] - a[1]) * (p - a[0]) / (b[0] - a[0])); }

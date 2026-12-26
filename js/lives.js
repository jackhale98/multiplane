// How a material stands up to a load that comes and goes: from what a data sheet gives to the curve the solver follows. Nothing here touches the page.
import { value, ExprError } from './expr.js'; import { VARIES } from './time.js';
const set = v => (v ?? '') !== '';
// where the strength under repeated load comes from
export const WAYS = { none: 'isn\'t known, so it isn\'t judged', guess: 'is estimated from its tensile strength', sn: 'follows points from a test', en: 'follows strain-life constants', weld: 'is that of a weld' };
export const NEEDS = { none: [], guess: ['Rm'], sn: ['Rm'], en: ['Rm', 'sfat', 'bfat', 'efat', 'cfat'], weld: ['FAT'] };
export const wayOf = q => q?.kind === 'solid' && WAYS[q.fat] ? q.fat : 'none';
// Per family: medians of many tested alloys (Meggiolaro and Castro 2004), how much more a steep stress takes (a, b of the FKM guideline), what a rough
// surface costs (a, smallest strength), whether there is a stress it takes for ever, and from which temperature on it gets weaker.
// few: the medians rest on few alloys, or on those of a related metal.
export const FAMILY = {
  steel: { name: 'steel', k: [1.5, -.09, .45, -.59], notch: [.5, 2700], skin: [.22, 400], limit: true, warm: 300 },
  stainless: { name: 'stainless steel', k: [1.5, -.09, .45, -.59], notch: [.4, 2400], skin: [.22, 400], limit: true, warm: 400 },
  caststeel: { name: 'cast steel', k: [1.5, -.09, .45, -.59], notch: [.25, 2000], skin: [.2, 400], limit: true, warm: 300, few: true },
  nodular: { name: 'ductile cast iron', k: [1.2, -.08, .04, -.52], notch: [.05, 3200], skin: [.16, 400], limit: true, warm: 300, few: true },
  castiron: { name: 'grey cast iron', k: [1.2, -.08, .04, -.52], notch: [-.05, 3200], skin: [.06, 100], limit: true, warm: 300, few: true, brittle: true },
  aluminium: { name: 'aluminium', k: [1.9, -.11, .28, -.66], notch: [.05, 850], skin: [.22, 133], warm: 100 },
  castalu: { name: 'cast aluminium', k: [1.9, -.11, .28, -.66], notch: [-.05, 3200], skin: [.2, 133], warm: 100, few: true },
  titanium: { name: 'titanium', k: [1.9, -.1, .5, -.69], skin: [.22, 400], warm: 300, few: true },
  nickel: { name: 'nickel alloy', k: [1.4, -.08, .15, -.59], skin: [.22, 400], warm: 500, few: true },
  copper: { name: 'copper alloy', k: [1.9, -.11, .28, -.66], skin: [.22, 133], warm: 100, few: true },
};
export const familyOf = q => FAMILY[q?.fam] ? q.fam : 'steel';
export const SKIN = [['1', 'polished'], ['6.3', 'ground'], ['25', 'milled or turned'], ['100', 'sawn or flame-cut'], ['200', 'as rolled, forged or cast']];
// How far real parts stray from the answer: the spread of the load they take (standard deviation of its natural logarithm), the scatter of the metal and
// the error of the method together. Fitted to 351 strips with holes that NACA broke, see test/life.py. few: the rule rests on few alloys. weld: IIW.
export const SPREAD = { sn: .14, en: .14, guess: .18, few: .24, weld: .154 };
// For how many parts the answer has to hold, and how many spreads below the average that is
export const CHANCE = { 50: ['the average part', 0], 90: ['90 of 100 parts', 1.2816], 99: ['99 of 100 parts', 2.3263], 999: ['999 of 1,000 parts', 3.0902] };
export const shareOf = (o, l) => Math.exp(-CHANCE[chanceOf(l)][1] * o.spread), bandOf = o => Math.exp(1.6449 * o.spread);      // of the average strength; and how far 9 in 10 parts stray from it at most
export const chanceOf = l => CHANCE[l?.chance] ? l.chance : '99';
export const FULL = 10, KNEE = Math.log10(2e6);      // from 10¹⁰ repeats on nothing is told apart
const interp = (x, X, Y) => { if (x <= X[0]) return Y[0]; for (let i = 1; i < X.length; i++) if (x <= X[i]) return Y[i - 1] + (Y[i] - Y[i - 1]) * (x - X[i - 1]) / (X[i] - X[i - 1] || 1); return Y.at(-1); };

// q: the material, env: names a formula may use. Everything in Pa. Null where the material isn't judged.
export function endurance(q, env) {
  const way = wayOf(q); if (way === 'none') return null; const get = (k, what) => { if (!set(q[k])) throw new ExprError(`${what} is missing.`); try { return value(q[k], env); } catch (e) { throw new ExprError(`${what}: ${e.message}`); } }, over = (v, what) => { if (!(v > 0)) throw new ExprError(`${what} must be more than zero.`); return v; };
  const E = over(get('E', 'stiffness'), 'its stiffness') * 1e9, F = FAMILY[familyOf(q)];
  if (way === 'weld') { const C = over(get('FAT', 'class of the weld'), 'the class of the weld') * 1e6 * 1.36 / 2, at = N => C * (2e6 / N) ** (1 / 3); return { way, E, curve: [[4, at(1e4)], [7, at(1e7)]], by: 'weld', g: 1, limit: true, notch: null, Rm: 0, rough: 1, few: false, spread: SPREAD.weld }; }      // 1.36: from what 97.7% take to the average
  const Rm = over(get('Rm', 'tensile strength'), 'its tensile strength'), Rz = set(q.Rz) ? over(get('Rz', 'roughness'), 'its roughness') : 25;
  let [s, b, e, c] = F.k; s *= Rm * 1e6; if (way === 'en') { s = over(get('sfat', 'fatigue strength coefficient'), 'its fatigue strength coefficient') * 1e6; e = over(get('efat', 'fatigue ductility coefficient'), 'its fatigue ductility coefficient'); b = get('bfat', 'fatigue strength exponent'); c = get('cfat', 'fatigue ductility exponent'); if (!(b < 0 && b > -.5)) throw new ExprError('its fatigue strength exponent must be a little below zero, such as −0.09.'); if (!(c < b && c > -2)) throw new ExprError('its fatigue ductility exponent must be further below zero, such as −0.6.'); }
  const n = b / c, K = s / e ** n, steel = ['steel', 'stainless', 'caststeel'].includes(familyOf(q)), g = steel ? Math.max(.4, .883 - 2e-4 * Rm) : .5, end = F.limit ? KNEE : FULL, grid = (a, z) => Array.from({ length: 60 }, (_, i) => a + (z - a) * i / 59), lg = Math.log10;
  // the amplitude an elastic solution gives for the same harm: what the metal really feels, times what it really stretches
  const felt = (sa, ea) => F.brittle ? sa : Math.sqrt(sa * ea * E); let curve;
  if (way === 'sn') {
    const L = (q.sn || []).map(([N, a]) => [+N, +a * 1e6]).filter(p => p[0] > 0 && p[1] > 0).sort((x, y) => x[0] - y[0]); if (L.length < 2) throw new ExprError('its test needs at least two points, each with a number of repeats and a stress.'); if (L.some((p, i) => i && !(p[0] > L[i - 1][0] && p[1] <= L[i - 1][1]))) throw new ExprError('in its test, the stress has to fall as the number of repeats grows.');
    const f = q.snr === '0' ? .5 ** (g - 1) : 1, X = L.map(p => lg(p[0])), Y = L.map(p => lg(p[1] * f)), at = x => x < X[0] ? Y[0] + (x - X[0]) * (Y[1] - Y[0]) / (X[1] - X[0]) : interp(x, X, Y); if (!(X.at(-1) > 2)) throw new ExprError('its test has to go past 100 repeats.'); curve = grid(Math.min(2, X[0]), X.at(-1)).map(x => { const sa = Math.min(10 ** at(x), 1.05 * Rm * 1e6); return [x, felt(sa, sa / E + (sa / K) ** (1 / n))]; });
  } else curve = grid(0, end).map(x => { const N2 = 2 * 10 ** x, sa = s * N2 ** b; return [x, felt(sa, sa / E + e * N2 ** c)]; });
  for (let i = 1; i < curve.length; i++) curve[i][1] = Math.min(curve[i][1], curve[i - 1][1] * (1 - 1e-9));
  const [aR, low] = F.skin, rough = Math.min(1, Math.max(.2, 1 - aR * Math.max(0, lg(Rz)) * Math.max(0, lg(2 * Rm / low))));
  const ever = !!F.limit && (way !== 'sn' || curve.at(-1)[0] >= 6 - 1e-9);      // a test that stops early says nothing about what comes after
  return { way, E, curve, by: F.brittle ? 'pull' : 'shear', ...(!F.brittle && { K, n }), g, limit: ever, notch: F.notch || null, Rm, rough, few: !!F.few, spread: way === 'guess' && F.few ? SPREAD.few : SPREAD[way] };
}
// a stress from a test, as an elastic solution would show it
export const elastic = (o, s) => o.K ? Math.sqrt(s * (s / o.E + (s / o.K) ** (1 / o.n)) * o.E) : s;
// stress that swings back and forth, in Pa, which the material takes so many times. f: share of the strength
export function takes(o, N, f = 1) { const x = Math.log10(N), C = o.curve, X = C.map(p => p[0]), Y = C.map(p => Math.log10(p[1])), i = X.length - 1, e = (Y[i] - Y[i - 1]) / (X[i] - X[i - 1]); let y = x > X[i] ? o.limit ? Y[i] : Y[i] + e * (x - X[i]) : x < X[0] ? Y[0] + (x - X[0]) * (Y[1] - Y[0]) / (X[1] - X[0]) : interp(x, X, Y); return f * 10 ** y * o.rough ** Math.max(0, Math.min(1, (x - 3) / 3)); }

// ---- the round of loads
export const PATTERN = { onoff: ['goes on and off', [0, 1]], back: ['swings back and forth', [-1, 1]], between: ['swings between two levels', null], record: ['follows a record', null] };
export const patternOf = l => PATTERN[l?.goes] ? l.goes : 'onoff';
export function levels(l, env) {      // shares of the load, moment by moment
  const p = patternOf(l); if (PATTERN[p][1]) return PATTERN[p][1]; if (p === 'between') { const a = value(l.low, env) / 100, b = value(l.high, env) / 100; if (Math.abs(a - b) < 1e-9) throw new ExprError('The two levels are the same, so nothing comes and goes.'); return [a, b]; }
  const R = (l.rec || []).map(v => +v / 100).filter(Number.isFinite); if (R.length < 2 || Math.max(...R) - Math.min(...R) < 1e-9) throw new ExprError('The record needs at least two different levels.'); return turns(R);
}
// only the points where a record turns round count
export function turns(R) { const o = []; for (const v of R) { if (o.length && v === o.at(-1)) continue; if (o.length > 1 && (v - o.at(-1)) * (o.at(-1) - o.at(-2)) > 0) o[o.length - 1] = v; else o.push(v); } while (o.length > 2 && o[0] === o.at(-1)) o.pop(); return o; }

// Which entries of the job come and go. job: its parts, by name. m: the project.
const MOVES = { displacement: 1, pressure: 1, force: 1, traction: 1, moment: 1, face: 1, warp: 1 }, live = v => v !== undefined && v !== null && v !== 0;
export function moving(m, P) {
  const o = {}, stays = id => !!m.bcs[id]?.still, put = (list, name, keys) => { const L = {}; (list || []).forEach((b, i) => { const k = keys(b).filter(q => live(q.split('.').reduce((o, i) => o?.[i], b))); if (k.length && !stays(b.bc || b.id)) L[i] = k; }); if (Object.keys(L).length) o[name] = L; };
  put(P.bcs, 'bcs', b => MOVES[b.kind] ? VARIES[b.kind][0][2] : []); put(P.refs, 'refs', () => ['Fx', 'Fy', 'M', 'hold.x', 'hold.y', 'hold.turn']); put(P.face, 'face', () => ['p']); put(P.warps, 'warps', () => ['dT']);
  if (!P.ac) { put(P.coils, 'magnetics.coils', () => ['I', 'U']); put(P.tabs, 'electrostatics.electrodes', () => ['U', 'Q']); put(P.charges, 'electrostatics.charges', () => ['Q', 'rho']); put(P.films, 'electrostatics.films', () => ['Q', 's']); }
  return o;
}
const FIELDISH = /^(magnetics|electrostatics)\./;
// Everything that can come and go, for the list in Set up: [key, does it, kind]
export const extras = (m, job) => { const ph = m.physics, l = m.life || {}, own = Object.keys(job ? moving({ ...m, bcs: {} }, parts(job, m)) : {}).some(k => !FIELDISH.test(k)); return [...(ph.heat ? [['warm', l.warm ?? !(own || job?.omega || ph.flow)]] : []), ...(ph.flow ? [['flow', l.flow ?? true]] : []), ...(job?.omega ? [['spin', l.spin ?? true]] : [])]; };
export const parts = (job, m) => ({ bcs: job.bcs, refs: job.refs, face: job.face, warps: job.warps, coils: job.magnetics?.coils, tabs: job.electrostatics?.electrodes, charges: job.electrostatics?.charges, films: job.electrostatics?.films, ac: !!(job.magnetics?.swing || job.electrostatics?.f) });
// The part of a job that asks for a life. used: [{ id, key }] solid regions; bad(message, place)
export function lifeJob(m, job, used, probes, env, unit, bad) {
  const l = m.life, over = !!job.time, metals = {}, know = {}, num = (v, what) => { try { return value(v, env); } catch (e) { bad(`${what}: ${e.message}`, { life: 1 }); return NaN; } };
  for (const { id, key } of used) { try { const o = know[key] ??= endurance(m.materials[key], env); if (o) { const { way, few, spread, ...q } = o; metals[id] = { ...q, share: shareOf(o, l), band: bandOf(o) }; } } catch (e) { bad(`${m.materials[key].name}: ${e.message}`, { mat: key }); } }
  const want = set(l.want) ? num(l.want, 'Repeats it has to last') : 0; if (set(l.want) && !(want >= 1)) bad('The number of repeats it has to last must be 1 or more.', { life: 1 });
  const o = { metals, want, probes }; if (over) { o.since = Math.max(0, set(l.since) ? num(l.since, 'Where the round starts') * unit : 0); if (!(o.since < job.time.end)) bad('The round has to start before the time to follow ends.', { life: 1 }); return { life: Object.keys(metals).length ? o : null, metals }; }
  let P = [0, 1]; try { P = levels(l, env); } catch (e) { bad(e.message, { life: 1 }); } o.levels = P; o.moves = moving(m, parts(job, m)); for (const [k, on] of extras(m, job)) if (on) o[k] = true; if (Object.keys(o.moves).some(k => FIELDISH.test(k))) o.field = true;
  const moves = Object.keys(o.moves).length > 0 || o.warm || o.flow || o.spin; return { life: moves && Object.keys(metals).length ? o : null, metals, idle: !moves };
}

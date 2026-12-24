// Formula fields. Text -> small tree -> number (here) or solver coefficient (py/engine.py). No eval in either place.
export const FUNCS = { sin: Math.sin, cos: Math.cos, tan: Math.tan, exp: Math.exp, log: Math.log, sqrt: Math.sqrt, atan: Math.atan, abs: Math.abs, step: a => +(a > 0), min: Math.min, max: Math.max, mod: (a, b) => a - b * Math.floor(a / b), if: (c, a, b) => c > 0 ? a : b };
const ARITY = { min: 2, max: 2, mod: 2, if: 3 };
const has = Object.hasOwn;
export class ExprError extends Error {}
export function parse(src) {
  if (typeof src === 'number') return src;
  const s = String(src ?? '').trim(); if (!s) throw new ExprError('Enter a value.');
  const tk = s.match(/\d+\.?\d*(?:[eE][+-]?\d+)?|\.\d+(?:[eE][+-]?\d+)?|[A-Za-z_]\w*|[-+*/^(),]|\S/g); let i = 0;
  const eat = t => tk[i] === t && (i++, true), need = t => { if (!eat(t)) throw new ExprError(tk[i] ? `Expected ${t} before "${tk[i]}".` : `Missing ${t} at the end.`); };
  const sum = () => { let a = prod(); for (;;) if (eat('+')) a = ['+', a, prod()]; else if (eat('-')) a = ['-', a, prod()]; else return a; };
  const prod = () => { let a = unary(); for (;;) if (eat('*')) a = ['*', a, unary()]; else if (eat('/')) a = ['/', a, unary()]; else return a; };
  const unary = () => eat('-') ? ['neg', unary()] : eat('+') ? unary() : pow();
  const pow = () => { const a = atom(); return eat('^') ? ['^', a, unary()] : a; };
  const atom = () => {
    const t = tk[i++]; if (t === undefined) throw new ExprError('The formula is incomplete.');
    if (/^[\d.]/.test(t)) return +t;
    if (t === '(') { const a = sum(); need(')'); return a; }
    if (/^[A-Za-z_]/.test(t)) {
      if (tk[i] !== '(') return ['var', t];
      if (!has(FUNCS, t)) throw new ExprError(`There is no function "${t}".`);
      i++; const a = [sum()]; while (eat(',')) a.push(sum()); need(')');
      if (a.length !== (ARITY[t] || 1)) throw new ExprError(`${t}() takes ${ARITY[t] || 1} value${ARITY[t] ? 's' : ''}.`);
      return ['call', t, ...a];
    }
    throw new ExprError(`"${t}" isn't expected here.`);
  };
  const a = sum(); if (i < tk.length) throw new ExprError(`"${tk[i]}" isn't expected here.`); return a;
}
const OP = { '+': (a, b) => a + b, '-': (a, b) => a - b, '*': (a, b) => a * b, '/': (a, b) => a / b, '^': (a, b) => a ** b };
// Replace known names by numbers and fold constants; `free` lists names that stay symbolic (x, y, T ...).
export function bind(a, env, free = []) {
  if (typeof a === 'number') return a;
  if (a[0] === 'var') { if (has(env, a[1])) return env[a[1]]; if (a[1] === 'pi') return Math.PI; if (free.includes(a[1])) return a; throw new ExprError(`"${a[1]}" isn't a parameter${free.length ? ` or one of ${free.join(', ')}` : a[1] === 't' ? '. A value can use the time t once the project follows changes over time, and not everywhere' : ''}.`); }
  if (a[0] === 'call') { const q = a.slice(2).map(b => bind(b, env, free)); return q.every(v => typeof v === 'number') ? FUNCS[a[1]](...q) : ['call', a[1], ...q]; }
  if (a[0] === 'neg') { const q = bind(a[1], env, free); return typeof q === 'number' ? -q : ['neg', q]; }
  if (a[0] === 'table') { const q = bind(a[1], env, free), R = a[2]; if (typeof q !== 'number') return ['table', q, R]; const j = R.findIndex(p => p[0] > q); return j < 0 ? R.at(-1)[1] : !j ? R[0][1] : R[j - 1][1] + (R[j][1] - R[j - 1][1]) * (q - R[j - 1][0]) / (R[j][0] - R[j - 1][0]); }      // straight lines between rows, held at the ends
  const l = bind(a[1], env, free), r = bind(a[2], env, free); return typeof l === 'number' && typeof r === 'number' ? OP[a[0]](l, r) : [a[0], l, r];
}
export const names = (a, o = new Set()) => { if (Array.isArray(a)) { if (a[0] === 'var') o.add(a[1]); a.slice(1).forEach(b => names(b, o)); } return o; };
export function value(src, env = {}) { const v = bind(parse(src), env); if (typeof v !== 'number' || !Number.isFinite(v)) throw new ExprError('This does not work out to a finite number.'); return v; }
export function field(src, env, free, scale = 1) { const v = bind(parse(src), env, free); if (typeof v === 'number') { if (!Number.isFinite(v)) throw new ExprError('This does not work out to a finite number.'); return v * scale; } return scale === 1 ? v : ['*', scale, v]; }
export function params(list, override = {}) {     // evaluates parameters in dependency order
  const env = {}, err = {}, tree = {}; for (const p of list) try { tree[p.name] = parse(has(override, p.name) ? override[p.name] : p.expr); } catch (e) { err[p.name] = e.message; }
  let left = Object.keys(tree); for (let go = true; go && left.length;) { go = false; left = left.filter(n => { if (![...names(tree[n])].every(q => has(env, q) || q === 'pi')) return true; try { const v = bind(tree[n], env); if (!Number.isFinite(v)) throw new ExprError('This does not work out to a finite number.'); env[n] = v; } catch (e) { err[n] = e.message; } go = true; return false; }); }
  for (const n of left) err[n] = [...names(tree[n])].filter(q => !has(env, q) && !left.includes(q)).map(q => `"${q}" isn't a parameter.`)[0] || 'This refers back to itself.';
  return { env, err };
}

// The compiled linear solver (native/mf.c), on several cores when the page is allowed shared memory.
// Python calls pattern() once per system of equations and solve() for every step. Without it the engine uses SuperLU.
const load = async f => { const r = await fetch(new URL('../solver/' + f, import.meta.url)); if (!r.ok) throw Error(f + ' ' + r.status); return WebAssembly.compile(await r.arrayBuffer()); };
const STACK = 262144;
export async function linear() {
  let mem, mod, shared = self.crossOriginIsolated === true && typeof SharedArrayBuffer !== 'undefined';
  if (shared) for (const maximum of self.name === 'light' ? [16384, 8192] : [65536, 32768, 16384]) { try { mem = new WebAssembly.Memory({ initial: 256, maximum, shared: true }); break; } catch { /* less address space on phones */ } }
  if (mem) try { mod = await load('mf-threads.wasm'); } catch { mem = null; }
  if (!mem) { shared = false; mod = await load('mf.wasm'); mem = new WebAssembly.Memory({ initial: 256, maximum: 65536 }); }
  const x = (await WebAssembly.instantiate(mod, { env: { memory: mem } })).exports, helpers = []; x.threads(1, 1);
  const view = (T, p, n) => new T(mem.buffer, p >>> 0, n), take = b => { const p = x.room(b); if (!p) throw Error('memory'); return p; };
  const read = (a, f) => { const b = a.getBuffer(); try { return f(b.data); } finally { b.release(); } };
  const put = a => read(a, d => { const p = take(d.byteLength); view(d.constructor, p, d.length).set(d); return p; });
  let n = 0, val = 0, rhs = 0, sol = 0, used = 1;
  return {
    shared,
    // helpers start on first use and stay; a busy study asks for fewer
    async threads(want) {
      if (!shared) return 1; used = Math.max(1, Math.min(want | 0, 16));
      while (helpers.length < used - 1) { const w = new Worker(new URL('./thread.js', import.meta.url), { type: 'module' }), tid = helpers.length + 1, up = new Promise((ok, no) => { w.onmessage = ok; w.onerror = no; }); w.postMessage({ mod, mem, tid, sp: this.stacks[tid - 1], turn: x.turn() }); try { await up; } catch { used = helpers.length + 1; break; } helpers.push(w); }
      x.threads(helpers.length + 1, used); return used;
    },
    stacks: shared ? Array.from({ length: 15 }, () => x.stack(STACK)) : [],
    mirror(size, ptr, ind, twin) {
      try { x.reset(); const p = put(ptr), i = put(ind), nz = view(Int32Array, p, size + 1)[size], t = take(4 * nz); if (x.mirror(size, p, i, t) < 0) return -1; read(twin, d => d.set(view(Int32Array, t, nz))); return 0; } catch { return -1; }
    },
    pattern(size, ptr, ind, px, py, late) {
      try {
        x.reset(); n = size;
        const p = put(ptr), i = put(ind), X = put(px), Y = put(py), L = put(late), nz = view(Int32Array, p, n + 1)[n], perm = take(4 * n); val = take(8 * nz); rhs = take(8 * n); sol = take(8 * n);
        if (x.order(n, p, i, X, Y, L, perm) < 0) return -1; return x.analyse(n, p, i, perm);
      } catch { return -1; }
    },
    solve(v, b, out) {
      try {
        read(v, d => view(Float64Array, val, d.length).set(d)); read(b, d => view(Float64Array, rhs, n).set(d));
        if (x.factor(val) < 0) return -1; const k = x.solve(val, rhs, sol, 1e-13, 30); x.unscale(sol); read(out, d => d.set(view(Float64Array, sol, n))); return k < 0 ? -1 : x.info(2);      // the caller may know better what is good enough
      } catch { return -1; }
    },
    again(b, out) {      // another right-hand side, same matrix
      try { read(b, d => view(Float64Array, rhs, n).set(d)); if (x.solve(val, rhs, sol, 1e-10, 30) < 0) return -1; x.unscale(sol); read(out, d => d.set(view(Float64Array, sol, n))); return x.info(2); } catch { return -1; }
    },
    fill: () => x.info(0),
    size: () => mem.buffer.byteLength
  };
}

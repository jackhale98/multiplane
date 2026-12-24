// Solver workers. The first one starts at load; more are added only when a study needs them.
// Phones and tablets close a page that uses much memory. There: one solver only, and a limit on how fine its mesh gets
// (a solver takes about 270 MB, plus 4.5 MB for every thousand unknowns).
export class Pool {
  constructor(onstate = () => {}) { this.w = []; this.q = []; this.id = 0; this.onstate = onstate; this.cores = Math.max(1, (navigator.hardwareConcurrency || 2) - 1); this.max = Math.min(8, this.cores); const touch = matchMedia('(pointer:coarse)').matches; if (touch || navigator.deviceMemory < 8) this.max = Math.min(this.max, 2); this.light = touch && !(navigator.deviceMemory >= 8); if (this.light) { this.max = 1; this.cores = Math.min(this.cores, 4); this.cap = 45000; } }
  // one solve gets up to eight cores; when several run side by side they share them
  share() { return Math.max(1, Math.min(8, Math.floor(this.cores / Math.max(1, Math.min(this.max, this.w.filter(s => s.busy).length + this.q.length))))); }
  spawn() { const s = { busy: null, ready: false, w: new Worker(new URL('./worker.js', import.meta.url), { type: 'module', name: this.light ? 'light' : 'full' }) }; this.w.push(s);
    s.w.onerror = e => this.lost(s, e.message || 'The solver could not start.');
    s.w.onmessage = ({ data: d }) => { if (d.type === 'boot') this.onstate('boot', d.text); else if (d.type === 'ready') { s.ready = true; this.onstate('ready'); this.pump(); } else if (d.type === 'dead') this.lost(s, d.text); else if (d.type === 'log') s.busy?.log?.(d.text); else if (d.type === 'done' && s.busy) { const j = s.busy; s.busy = null; if (d.fatal) this.drop(s); j.ok(d); this.pump(); } }; return s; }
  lost(s, msg) { const j = s.busy; this.drop(s); this.onstate('dead', msg); j?.ok({ meta: { error: 'The solver stopped: ' + msg, code: 'crash', where: {} }, arrays: {} }); if (!this.w.length) { this.q.splice(0).forEach(j => j.ok({ meta: { error: s.ready ? 'The solver stopped: ' + msg : 'The solver files could not be loaded', detail: msg, code: s.ready ? 'crash' : 'start', where: {} }, arrays: {} })); } }
  drop(s) { s.w.terminate(); this.w = this.w.filter(q => q !== s); }
  warm(n) { while (this.w.length < Math.min(n, this.max)) this.spawn(); }
  run(job, { log, front, signal } = {}) { return new Promise(ok => { const j = { id: ++this.id, job, ok, log }; signal?.addEventListener('abort', () => { if (this.q.includes(j)) { this.q = this.q.filter(q => q !== j); ok({ aborted: true }); } else { const s = this.w.find(q => q.busy === j); if (s) { this.drop(s); ok({ aborted: true }); this.warm(1); this.pump(); } } }, { once: true }); front ? this.q.unshift(j) : this.q.push(j); if (!this.w.length) this.warm(1); this.pump(); }); }
  pump() { for (const s of this.w) if (s.ready && !s.busy && this.q.length) { const cores = this.share(), j = this.q.shift(); s.busy = j; s.w.postMessage({ id: j.id, job: this.cap ? { ...j.job, mesh: { ...j.job.mesh, cap: this.cap } } : j.job, cores }); } }
}

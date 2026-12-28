// A pen and the hand that holds it. Once a pen has been used it draws and fingers only move the view, so a resting palm does nothing.
// While the tip is down, every touch is the hand: on the drawing it is left out, and on a panel it presses nothing.
const KEY = 'multiplane-pen';
export class Pen {
  constructor(cv, met) {
    this.cv = cv; this.met = met; this.used = this.fingers = false; this.tip = null; this.last = this.beat = -1e9; this.here = new Set(); this.palms = new Set(); this.own = new Set();
    try { const k = localStorage.getItem(KEY); this.used = !!k; this.fingers = k === 'fingers'; } catch { }
    const on = (t, f) => addEventListener(t, f, true), up = e => { if (e.pointerType === 'pen') this.lifts(); };
    on('pointerdown', e => { if (e.pointerType === 'pen') this.lands(e); else if (e.pointerType === 'touch' && this.down && e.target !== cv) e.stopPropagation(); });
    on('pointermove', e => { if (e.pointerType !== 'pen') return; this.beat = performance.now(); if (!this.used) this.meet(); if (this.tip && !e.buttons) this.lifts(); }); on('pointerup', up); on('pointercancel', up); on('blur', e => e.target === window && this.tip && this.lifts()); if (this.used) this.guard();
  }
  get alone() { return this.used && !this.fingers; }      // only the pen draws
  get down() { return !!this.tip && performance.now() - this.beat < 5000; }      // a tip on the glass never keeps quite still, so after a silence it has gone without a word
  get near() { return this.down || performance.now() - this.last < 250; }      // a touch now is the hand settling
  lands(e) { this.tip = [e.clientX, e.clientY]; this.beat = performance.now(); if (!this.used) this.meet(); for (const i of this.here) this.palms.add(i); }
  lifts() { this.tip = null; this.last = performance.now(); }
  meet() { this.used = true; this.keep(); this.guard(); if (navigator.maxTouchPoints) this.met?.(); }
  let(fingers) { this.fingers = fingers; this.keep(); }
  keep() { try { localStorage.setItem(KEY, this.fingers ? 'fingers' : 'pen'); } catch { } }
  guard() {      // touches as the page sees them. Those of the hand must not press, scroll or zoom anything
    const on = (t, f) => addEventListener(t, e => { let stop = false; for (const q of e.changedTouches) if (f(q, q.identifier)) stop = true; if (stop && e.cancelable) e.preventDefault(); }, { capture: true, passive: false });
    on('touchstart', (q, i) => { if (q.touchType === 'stylus' || this.down && Math.hypot(q.clientX - this.tip[0], q.clientY - this.tip[1]) < 2) { this.own.add(i); return false; } this.here.add(i); const palm = this.down || this.near && q.target === this.cv; if (palm) this.palms.add(i); return palm; });
    on('touchmove', (q, i) => this.palms.has(i)); const end = (q, i) => { if (this.own.delete(i)) return false; const palm = this.palms.delete(i); return !this.here.delete(i) || palm; }; on('touchend', end); on('touchcancel', end);
  }
}

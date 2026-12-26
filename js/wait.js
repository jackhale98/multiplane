// What shows while a solve runs: the plates of the logo lift apart and settle again, beside what is being done and for how long.
import { h } from './ui.js';
const PLATE = 'M37 1.6L100 15.8L63 56L0 41.8ZM67 32.6L65.6 34L63.9 35.3L61.9 36.5L59.8 37.5L57.4 38.4L55 39.2L52.4 39.7L49.9 40.1L47.3 40.3L44.8 40.3L42.3 40.1L40 39.7L37.9 39.1L36 38.3L34.3 37.4L32.8 36.3L31.7 35.1L30.9 33.8L30.4 32.4L30.3 30.9L30.5 29.4L31 27.9L31.8 26.4L33 25L34.4 23.6L36.1 22.3L38.1 21.1L40.2 20.1L42.6 19.2L45 18.4L47.6 17.9L50.1 17.5L52.7 17.3L55.2 17.3L57.7 17.5L60 17.9L62.1 18.5L64 19.3L65.7 20.2L67.2 21.3L68.3 22.5L69.1 23.8L69.6 25.2L69.7 26.7L69.5 28.2L69 29.7L68.2 31.2Z', STEP = 14.13;      // one plate and how far apart they lie, from front/logo.py
export function plates(cls) {
  const t = document.createElement('template'); t.innerHTML = `<svg class="${cls}" viewBox="-3 -20 106 140" aria-hidden="true">${[3, 2, 1, 0].map(i => `<g transform="translate(0 ${(i * STEP).toFixed(2)})"><path class="p${i} w${i}" fill-rule="evenodd" d="${PLATE}"/></g>`).join('')}</svg>`; return t.content.firstChild;
}
export class Wait {
  constructor(chips, card) {      // chips: small ones, of which each kind of screen shows its own
    const make = (box, cls, ...more) => { const say = h('span'), time = h('b', { 'aria-hidden': 'true' }), pic = plates(cls); box.replaceChildren(pic, say, time, ...more); return { box, say, time, pic }; };
    this.note = h('small'); this.chips = chips.map(q => make(q, 'plates mini')); this.card = make(card, 'plates', this.note);
  }
  // text: what is being done; secs: for how long. big: there is nothing else to look at yet, so it goes in the middle
  show(text, secs, big, note = '') {
    const put = (e, t) => { if (e.textContent !== t) e.textContent = t; };
    for (const q of [this.card, ...this.chips]) { const on = (q === this.card) === !!big; q.box.hidden = !on; if (!on) continue; q.pic.toggleAttribute('hidden', secs === null); put(q.say, text); put(q.time, secs === null ? '' : `${secs} s`); } put(this.note, note); this.note.hidden = !note;
  }
  hide() { for (const q of [this.card, ...this.chips]) q.box.hidden = true; }
}

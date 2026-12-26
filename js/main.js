import * as S from './sketch.js'; import { UI } from './ui.js'; import { EXAMPLES } from './model.js'; import { accuracyPage } from './accuracy.js';
const say = t => { const e = document.querySelector('#toast'); e.textContent = t; e.hidden = false; };
try { const t = localStorage.getItem('multiplane-theme'); if (t && !document.documentElement.dataset.theme) document.documentElement.dataset.theme = t; } catch { }
const broken = e => { console.error(e); say('Multiplane couldn\'t start in this browser. Reload the page once. If it stays like this, try another browser and tell us at github.com/jackhale98/multiplane/issues.'); };
(async () => {
  try { await S.init(new URL('../vendor/planegcs/planegcs_dist/planegcs.wasm', import.meta.url).href); } catch (e) { console.error(e); return say('The drawing engine could not start. This browser may not support WebAssembly.'); }
  const ui = new UI(); ui.start(); const a = ui.app; globalThis.app = a; let old = null; try { old = JSON.parse(localStorage.getItem('multiplane')); } catch { }
  const kept = !!old?.sketch && Object.keys(old.sketch.curves || {}).length > 0, asks = /^#(new$|example=)/.test(location.hash) && (!kept || old.example);      // a link to something else: go straight there, or the solver works on what nobody asked for first
  if (!asks) try { if (!kept) throw 0; a.open(old); if (old.example) a.setMode('results'); } catch { a.example('busbar'); }
  document.fonts?.ready.then(() => a.view.draw());
  // links from the front page: app.html#new, #example=crank, #example=bracket&radius=4&life=on, #accuracy. Someone's own drawing is never replaced without asking
  const go = asked => { const [[k, id] = [], ...more] = [...new URLSearchParams(location.hash.slice(1))], e = k === 'example' && EXAMPLES.find(q => q.id === id); if (!asked && k) history.replaceState(null, '', location.pathname + location.search); if (k === 'accuracy') return accuracyPage(ui); if (k !== 'new' && !e) { if (asked && asks) a.example('busbar'); return; } const open = () => { ui.close(); e ? a.example(e.id, more) : ui.fresh(); }, mine = !a.m.example && Object.keys(a.m.sketch.curves).length; mine ? ui.swap(e?.title, open) : open(); };
  const linked = !!location.hash; go(true); addEventListener('hashchange', () => go());
  // offline use, and leave to use several cores for one solve: that takes one quick reload on the very first visit
  if ('serviceWorker' in navigator && window === top && location.protocol !== 'file:') {
    let touched = false; for (const k of ['pointerdown', 'keydown', 'wheel']) addEventListener(k, () => { touched = true; }, { once: true, capture: true, passive: true });
    const sw = navigator.serviceWorker, took = new Promise(ok => { if (sw.controller) ok(); else sw.addEventListener('controllerchange', ok, { once: true }); });
    const reg = sw.register('sw.js').catch(() => null); let once = true; try { once = !sessionStorage.getItem('mp-isolated'); } catch { once = false; }
    if (!self.crossOriginIsolated && once && await reg && await Promise.race([took.then(() => true), new Promise(ok => setTimeout(ok, 4000))]) && !touched) { try { sessionStorage.setItem('mp-isolated', '1'); } catch { } return location.reload(); }
  }
  if (linked) history.replaceState(null, '', location.pathname + location.search);
  a.pool.warm(1);
})().catch(broken);

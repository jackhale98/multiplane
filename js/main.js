import * as S from './sketch.js'; import { UI } from './ui.js';
const say = t => { const e = document.querySelector('#toast'); e.textContent = t; e.hidden = false; };
try { const t = localStorage.getItem('multiplane-theme'); if (t && !document.documentElement.dataset.theme) document.documentElement.dataset.theme = t; } catch { }
(async () => {
  try { await S.init(new URL('../vendor/planegcs/planegcs_dist/planegcs.wasm', import.meta.url).href); } catch (e) { console.error(e); return say('The drawing engine could not start. This browser may not support WebAssembly.'); }
  const ui = new UI(); ui.start(); const a = ui.app; globalThis.app = a; let old = null; try { old = JSON.parse(localStorage.getItem('multiplane')); } catch { }
  if (old?.sketch && Object.keys(old.sketch.curves || {}).length) { try { a.open(old); } catch { a.example('busbar'); } } else a.example('busbar');
  a.pool.warm(1); document.fonts?.ready.then(() => a.view.draw());
  if ('serviceWorker' in navigator && window === top && location.protocol !== 'file:') navigator.serviceWorker.register('sw.js').catch(() => { });      // offline use once the solver has been fetched
})();

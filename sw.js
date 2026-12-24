// Offline support, and shared memory. The app shell is fetched fresh when online; the solver runtime is kept once downloaded.
// Browsers only let one solve use several cores on a page that is isolated from other sites. The two headers below ask
// for that, since GitHub Pages can't send them itself.
const V = 'mp-7', SOLVER = 'mp-solver-1', SHELL = ['./', 'index.html', 'css/app.css', 'js/main.js', 'js/ui.js', 'js/app.js', 'js/view.js', 'js/field.js', 'js/sheet.js', 'js/tilt.js', 'js/plot.js', 'js/checks.js', 'js/studies.js', 'js/pool.js', 'js/job.js', 'js/model.js', 'js/catalog.js', 'js/expr.js', 'js/sketch.js', 'js/icons.js', 'js/shapes.js', 'js/time.js', 'js/clock.js', 'js/worker.js', 'js/linear.js', 'js/thread.js', 'py/engine.py', 'py/modes.py', 'py/magnetics.py', 'py/march.py', 'py/plates.py', 'licences.html', 'manifest.webmanifest', 'assets/icon.svg', 'assets/national-park-latin-wght-normal.woff2'];
self.addEventListener('install', e => e.waitUntil(caches.open(V).then(c => c.addAll(SHELL).then(() => Promise.allSettled(['solver/mf.wasm', 'solver/mf-threads.wasm'].map(f => c.add(f))))).then(() => self.skipWaiting())));
self.addEventListener('activate', e => e.waitUntil(caches.keys().then(k => Promise.all(k.filter(q => q.startsWith('mp-') && q !== V && q !== SOLVER).map(q => caches.delete(q)))).then(() => self.clients.claim())));
const isolate = r => { if (!r || r.status === 0 || r.type === 'opaqueredirect') return r; const h = new Headers(r.headers); h.set('Cross-Origin-Opener-Policy', 'same-origin'); h.set('Cross-Origin-Embedder-Policy', 'require-corp'); h.set('Cross-Origin-Resource-Policy', 'same-origin'); return new Response([204, 304].includes(r.status) ? null : r.body, { status: r.status, statusText: r.statusText, headers: h }); };
self.addEventListener('fetch', e => {
  const u = new URL(e.request.url); if (e.request.method !== 'GET' || u.origin !== location.origin) return;
  const solver = u.pathname.includes('/vendor/'), name = solver ? SOLVER : V, keep = async r => { if (r.ok) (await caches.open(name)).put(e.request, r.clone()); return r; };
  e.respondWith((solver ? caches.match(e.request).then(r => r || fetch(e.request).then(keep)) : fetch(e.request).then(keep).catch(async () => await caches.match(e.request, { ignoreSearch: true }) || (e.request.mode === 'navigate' ? caches.match('index.html') : Response.error()))).then(isolate));
});

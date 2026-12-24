// Offline support. The app shell is fetched fresh when online; the solver runtime is kept once downloaded.
const V = 'mp-1', SOLVER = 'mp-solver-1', SHELL = ['./', 'index.html', 'css/app.css', 'js/main.js', 'js/ui.js', 'js/app.js', 'js/view.js', 'js/field.js', 'js/plot.js', 'js/checks.js', 'js/studies.js', 'js/pool.js', 'js/job.js', 'js/model.js', 'js/catalog.js', 'js/expr.js', 'js/sketch.js', 'js/icons.js', 'js/worker.js', 'py/engine.py', 'licences.html', 'manifest.webmanifest', 'assets/icon.svg', 'assets/national-park-latin-wght-normal.woff2'];
self.addEventListener('install', e => e.waitUntil(caches.open(V).then(c => c.addAll(SHELL)).then(() => self.skipWaiting())));
self.addEventListener('activate', e => e.waitUntil(caches.keys().then(k => Promise.all(k.filter(q => q.startsWith('mp-') && q !== V && q !== SOLVER).map(q => caches.delete(q)))).then(() => self.clients.claim())));
self.addEventListener('fetch', e => {
  const u = new URL(e.request.url); if (e.request.method !== 'GET' || u.origin !== location.origin) return;
  const solver = u.pathname.includes('/vendor/'), name = solver ? SOLVER : V, keep = async r => { if (r.ok) (await caches.open(name)).put(e.request, r.clone()); return r; };
  e.respondWith(solver ? caches.match(e.request).then(r => r || fetch(e.request).then(keep)) : fetch(e.request).then(keep).catch(async () => await caches.match(e.request, { ignoreSearch: true }) || (e.request.mode === 'navigate' ? caches.match('index.html') : Response.error())));
});

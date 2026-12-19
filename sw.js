// Offline support: keep the app and the free reader on the phone so it opens at the pump with no signal.
const CACHE = 'fuellog-v26';
const SHELL = ['./', 'index.html', 'style.css', 'formlock.js', 'digitmodel.js', 'findernet.js', 'finder.js', 'pumpreader.js', 'readerworker.js', 'app.js', 'manifest.webmanifest', 'icon-180.png', 'icon-512.png'];

self.addEventListener('install', e => e.waitUntil(caches.open(CACHE).then(c => c.addAll(SHELL)).then(() => self.skipWaiting())));
self.addEventListener('activate', e => e.waitUntil(
  caches.keys().then(ks => Promise.all(ks.filter(k => k !== CACHE).map(k => caches.delete(k)))).then(() => self.clients.claim())));

self.addEventListener('fetch', e => {
  const req = e.request;
  if (req.method !== 'GET') return;                       // form posts and station lookups go straight out
  const url = new URL(req.url);
  if (url.origin === location.origin) {                    // app files: use fresh copy when online, saved copy when not
    // no-cache: always ask GitHub whether the file changed, instead of using the phone's 10-minute web cache
    e.respondWith(fetch(req, { cache: 'no-cache' }).then(r => { const c = r.clone(); caches.open(CACHE).then(k => k.put(req, c)); return r; })
      .catch(() => caches.match(req, { ignoreSearch: true })));
  } else if (url.hostname === 'cdn.jsdelivr.net') {        // reader files never change: saved copy first
    e.respondWith(caches.match(req).then(hit => hit || fetch(req).then(r => {
      const c = r.clone(); caches.open(CACHE).then(k => k.put(req, c)); return r; })));
  }
});

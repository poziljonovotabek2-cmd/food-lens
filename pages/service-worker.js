// build.py fills in the versions from file contents.
const SHELL = 'food-lens-pages-shell-__SHELL_VERSION__';
const MODEL = 'food-lens-pages-model-__MODEL_VERSION__';
const SHELL_FILES = __SHELL_FILES__;

self.addEventListener('install', event => {
  event.waitUntil(caches.open(SHELL).then(cache => cache.addAll(SHELL_FILES.map(file => new Request(file, {cache: 'no-cache'})))));
  self.skipWaiting();
});

self.addEventListener('activate', event => {
  event.waitUntil(caches.keys().then(keys => Promise.all(keys
    .filter(key => key.startsWith('food-lens-pages-') && key !== SHELL && key !== MODEL)
    .map(key => caches.delete(key)))).then(() => self.clients.claim()));
});

self.addEventListener('fetch', event => {
  const {request} = event, url = new URL(request.url);
  if (request.method !== 'GET' || !url.href.startsWith(self.registration.scope)) return;
  if (request.mode === 'navigate') {
    event.respondWith(fetch(request).catch(async () => (await caches.open(SHELL)).match('./')));
    return;
  }
  // The model and its engine are large, so they are cached on first use.
  const name = /\/static\/(ort\/|food101\.onnx)/.test(url.pathname) ? MODEL : SHELL;
  event.respondWith(caches.open(name).then(async cache => {
    const cached = await cache.match(request);
    if (cached) return cached;
    const response = await fetch(request, {cache: 'no-cache'});
    if (response.ok) await cache.put(request, response.clone());
    return response;
  }));
});

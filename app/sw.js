/*
 * BOOKS offline: the service worker that lets the served web app open and read books with no network.
 * src/offline.ts registers it (http(s) only; never under the iOS shell's file://).
 *
 * - install: precache the app shell ("./" and "./index.html") and the hashed bundle index.html names (vite.config.ts
 *   builds one script and one stylesheet under assets/). Everything else is cached the first time the page fetches it.
 * - navigations: network first, the cached shell when offline.
 * - same-origin GETs under assets/, senses/, books/, models/, icons/, fonts/ (and the manifest): cache first.
 * - never cached: non-GET, cross-origin, Range requests (passed through untouched) and partial (206) or failed responses.
 *   Large model files are cached only as full 200 responses.
 * Bump VERSION when the caching rules change; activate deletes every other "eureka-" cache.
 */
const VERSION = "v1";
const SHELL = `eureka-shell-${VERSION}`;
const RUNTIME = `eureka-runtime-${VERSION}`;
const PRECACHE = ["./", "./index.html"];
const CACHED_DIRS = ["assets/", "senses/", "books/", "models/", "icons/", "fonts/"];

const scope = new URL(self.registration.scope);

self.addEventListener("install", event => {
  event.waitUntil((async () => {
    const cache = await caches.open(SHELL);
    // One missing file must not fail the install: cache what answers.
    await Promise.all(PRECACHE.map(async path => {
      try {
        const res = await fetch(new Request(new URL(path, scope), { cache: "reload" }));
        if (res.ok && res.status === 200) await cache.put(new URL(path, scope), res);
      } catch { /* offline at install: the runtime rules fill the cache later */ }
    }));
    // The hashed bundle the shell names (index.html's script and stylesheet), so the first visit is enough to go offline.
    try {
      const html = await (await cache.match(new URL("./index.html", scope)))?.text();
      const assets = [...new Set([...(html ?? "").matchAll(/(?:src|href)="(?:\.\/)?(assets\/[^"]+)"/g)].map(m => m[1]))];
      const runtime = await caches.open(RUNTIME);
      await Promise.all(assets.map(async path => {
        try { const res = await fetch(new URL(path, scope)); if (cacheable(res)) await runtime.put(new URL(path, scope), res); } catch { /* later */ }
      }));
    } catch { /* the runtime rules cache them on first use */ }
    await self.skipWaiting();
  })());
});

self.addEventListener("activate", event => {
  event.waitUntil((async () => {
    const keep = new Set([SHELL, RUNTIME]);
    for (const name of await caches.keys()) if (name.startsWith("eureka-") && !keep.has(name)) await caches.delete(name);
    await self.clients.claim();
  })());
});

/** The path relative to the worker's scope ("assets/index-abc.js"), or null when the URL is outside it. */
function relative(url) {
  if (url.origin !== scope.origin || !url.pathname.startsWith(scope.pathname)) return null;
  return url.pathname.slice(scope.pathname.length);
}

const cacheable = res => res && res.ok && res.status === 200 && res.type === "basic";

async function networkFirst(request) {
  try {
    const res = await fetch(request);
    if (cacheable(res)) {
      const copy = res.clone();
      caches.open(SHELL).then(c => c.put(new URL("./index.html", scope), copy)).catch(() => {});
    }
    return res;
  } catch (err) {
    const cache = await caches.open(SHELL);
    return (await cache.match(request, { ignoreSearch: true }))
      ?? (await cache.match(new URL("./index.html", scope)))
      ?? (await cache.match(new URL("./", scope)))
      ?? Response.error();
  }
}

async function cacheFirst(request) {
  const cache = await caches.open(RUNTIME);
  const hit = await cache.match(request);
  if (hit) return hit;
  const res = await fetch(request);
  if (cacheable(res)) cache.put(request, res.clone()).catch(() => {});
  return res;
}

self.addEventListener("fetch", event => {
  const req = event.request;
  if (req.method !== "GET") return;
  // A ranged read (media seeking, a resumable model download) goes straight to the network: a 206 is never cached.
  if (req.headers.has("range")) return;
  const url = new URL(req.url);
  const path = relative(url);
  if (path === null) return; // cross-origin or outside the app
  if (req.mode === "navigate") { event.respondWith(networkFirst(req)); return; }
  if (path === "manifest.webmanifest" || CACHED_DIRS.some(dir => path.startsWith(dir))) event.respondWith(cacheFirst(req));
});

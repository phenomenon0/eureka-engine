// phonon-worker.js (BOOKS, iOS shell): phonon-tts's own worker, with file-fetch.js first, so that under file:// its
// downloads (the weights, the voices) and its wasm load see ordinary 200 responses. ES modules run their imports in order:
// the fetch wrapper is installed before the worker's code runs. phonon-core.js passes this as `workerUrl` under file:// only.
import "./file-fetch.js";
import "./vendor/phonon/worker.js";

// decide-lite-files.js (DECIDE-LITE): the light decision model's files, checked, and served to decision.js from memory or
// from the device's kept copy. decision.js reads weights.bin with HTTP Range requests (gpu.ts loadWeights); here those
// ranges are slices of a Blob whose size and SHA-256 matched the pins (src/decide/core.ts LITE_FILES) before any byte
// reached the GPU. Pure: node --test imports it (test/decide-lite.test.ts).

/** Lowercase hex SHA-256 of a Blob. */
export async function sha256(blob) {
  const digest = await crypto.subtle.digest("SHA-256", await blob.arrayBuffer());
  return [...new Uint8Array(digest)].map((b) => b.toString(16).padStart(2, "0")).join("");
}

/** Throws unless `blob` is the pinned file: its size always, its SHA-256 unless `known` says this exact copy was checked. */
export async function verify(name, blob, pin, known = false) {
  if (blob.size !== pin.bytes) throw new Error(`${name}: ${blob.size} bytes, the pin says ${pin.bytes}`);
  if (known) return null;
  const got = await sha256(blob);
  if (got !== pin.sha256) throw new Error(`${name}: SHA-256 ${got} is not the pinned ${pin.sha256}`);
  return got;
}

/** The whole file at `url`, as a Blob, with byte progress. `bytes`: the pinned size (a short or long body is an error). */
export async function fetchWhole(url, bytes, onProgress = () => {}, get = fetch) {
  const res = await get(url);
  if (!res.ok) throw new Error(`${url.split("/").pop()}: HTTP ${res.status}`);
  if (!res.body) { const b = await res.blob(); onProgress(b.size); return b; }
  const reader = res.body.getReader(), parts = [];
  let n = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    parts.push(value);
    n += value.byteLength;
    if (n > bytes) { await reader.cancel(); throw new Error(`${url.split("/").pop()}: more than the pinned ${bytes} bytes`); }
    onProgress(n);
  }
  return new Blob(parts);
}

/** A fetch for decision.js over checked Blobs: `${base}${name}` answers from its Blob, a Range header with a slice of it
 * (206), anything else is a 404. Nothing goes to the network from here. */
export function blobFetch(base, blobs) {
  return async (input, init = {}) => {
    const url = String(input instanceof Request ? input.url : input);
    const name = url.startsWith(base) ? url.slice(base.length) : null;
    const blob = name != null ? blobs.get(name) : undefined;
    if (!blob) return new Response(`not a light-model file: ${url}`, { status: 404 });
    const headers = new Headers(init.headers ?? (input instanceof Request ? input.headers : undefined));
    const range = /^bytes=(\d+)-(\d*)$/.exec(headers.get("Range") ?? "");
    if (!range) return new Response(blob, { status: 200, headers: { "Content-Length": String(blob.size) } });
    const start = Number(range[1]), end = range[2] ? Number(range[2]) : blob.size - 1;
    if (start > end || end >= blob.size) return new Response(null, { status: 416, headers: { "Content-Range": `bytes */${blob.size}` } });
    return new Response(blob.slice(start, end + 1), { status: 206, headers: { "Content-Range": `bytes ${start}-${end}/${blob.size}`, "Content-Length": String(end - start + 1) } });
  };
}

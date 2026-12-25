// file-fetch.js (BOOKS, iOS shell): WebKit answers a file:// page's (or worker's) fetch of a file next to it with status 0
// and no Content-Type. Code that checks `response.ok` (phonon-tts's fetchBytes) or streams wasm (wasm-bindgen's
// instantiateStreaming, which wants `application/wasm`) then fails. Under file:// only, this makes such a response an
// ordinary 200 with the type its extension names. Anywhere else (http(s), the desk shell's tauri://) it does nothing.
// Pure: `fileResponse` is what test/books-file-fetch.test.ts checks; importing the module installs it on `globalThis`.
export const MIME = { wasm: "application/wasm", json: "application/json", js: "text/javascript", mjs: "text/javascript", gguf: "application/octet-stream", safetensors: "application/octet-stream", onnx: "application/octet-stream", bin: "application/octet-stream" };

/** The type a file URL's extension names, or "" when it names none we know. */
export function mimeOf(url) {
  const path = String(url).split(/[?#]/)[0];
  const dot = path.lastIndexOf("."), slash = path.lastIndexOf("/");
  return dot > slash ? MIME[path.slice(dot + 1).toLowerCase()] ?? "" : "";
}

/** A file:// fetch's status-0 answer as a 200 with its type and length; any other response as it is. */
export async function fileResponse(response, url) {
  if (response.status !== 0 || response.type === "opaque" || !/^file:/i.test(response.url || url)) return response;
  const body = await response.arrayBuffer();
  const headers = new Headers(response.headers);
  const type = mimeOf(response.url || url);
  if (type) headers.set("content-type", type);
  headers.set("content-length", String(body.byteLength));
  return new Response(body, { status: 200, statusText: "OK", headers });
}

/** Wraps `scope.fetch` when the scope itself was loaded from file:// (idempotent). */
export function install(scope = globalThis) {
  if (scope.location?.protocol !== "file:" || typeof scope.fetch !== "function" || scope.fetch.__fileFetch) return false;
  const native = scope.fetch.bind(scope);
  const wrapped = async (input, init) => {
    const url = typeof input === "string" ? input : input instanceof URL ? input.href : input?.url ?? "";
    return fileResponse(await native(input, init), new URL(url, scope.location.href).href);
  };
  wrapped.__fileFetch = true;
  scope.fetch = wrapped;
  return true;
}

install();

// DECIDE-LITE: types for decide-lite-files.js (the tests import it; the worker is plain JS).
export interface Pin { bytes: number; sha256: string }
export function sha256(blob: Blob): Promise<string>;
export function verify(name: string, blob: Blob, pin: Pin, known?: boolean): Promise<string | null>;
export function fetchWhole(url: string, bytes: number, onProgress?: (n: number) => void, get?: (url: string) => Promise<Response>): Promise<Blob>;
export function blobFetch(base: string, blobs: Map<string, Blob>): (input: string | URL | Request, init?: RequestInit) => Promise<Response>;

# Eureka Platform — Formal TLA+ / TLC State-Machine Verification

This directory houses executable TLA+ specifications verified exhaustively with
[TLC](https://lamport.azurewebsites.net/tla/tla.html) (`tla2tools.jar`, TLC2 v2.19).

## Specifications

| Module | Config | Scope | Safety Invariants | Liveness Properties |
| :--- | :--- | :--- | :---: | :---: |
| `UnifiedServeEngineFSM.tla` | `UnifiedServeEngineFSM.cfg` | Unified `llb-serve` + `engine_gpu` (`inkling`/`gemma4`/`qwen4`) + `eureka-creative-serve` + `ec_vision_http.h` (SM-1..SM-5) | 13 | 5 |

### Five Verified Sub-Machines in `UnifiedServeEngineFSM.tla`

1. **SM-1 — `dec_graph[4]` Exact/Fast CUDA Graph Cache Isolation (`#212`)**
   - Source: `host/llb_inkling.h` (`dec_graph[4]`, `gidx = (want_taps ? 1 : 0) | (rt->exact_mode ? 2 : 0)`), `host/llb_gemma4.h` (`dec_graph[2]`).
   - Invariant: `GraphCacheNeverCrossPoisons`.
2. **SM-2 — DSpark Speculative Staged KV/ShortConv4 Rollback (`#165`/`#208`)**
   - Source: `host/llb_inkling.h` (`d_stage_k/v/sconv`, `use_ds`, `ink_gpu_cancelled`), `host/llb_inkling_dspark.h` (`ink_dspark_verify`).
   - Invariants: `ExactForcesDsparkOff`, `CommittedPosMonotonic`, `NoStagedMutationOnRejectOrCancel`.
3. **SM-3 — Gemma-4 1-Byte Split-Tag `<|channel>thought` Holdback Parser (`#224`)**
   - Source: `tools/sys1dual/serve.c` (`gemma4_tail_prefix_len`, `gemma4_feed_token`, `gemma4_flush`, `run_generate` cancel path).
   - Invariants: `NoRawTagLeak`, `NoSwallowedFinalAnswer`, `BoundedHoldback`.
4. **SM-4 — Single-GPU (`<48 GB`) VRAM Lease & OOM Teardown (`#160`/`#179`)**
   - Source: `creative/ec_studio.cu` (`ec_studio_unload_all_vram`), `host/llb_inkling_dspark.h` (`req_ptrs[]` OOM teardown), `host/llb_gemma4.h` (`g4_rt_free`).
   - Invariants: `VramNeverExceedsCap`, `NoDoubleResidentOOM`, `ZeroVramLeakOnOOM`.
5. **SM-5 — Dual-Server Hardened CORS + ByteTrack+SAM3 Session Lifecycle (`#206`/`#224`/`#233`)**
   - Source: `tools/sys1dual/serve.c`, `creative/ec_serve.c`, `vision/ec_vision_http.h` (`EC_VISION_MAX_SESSIONS`, LRU eviction, `bt.frame_id`).
   - Invariants: `NoCorsBypass`, `ByteTrackFrameParity`.

## Running TLC (OOM-Safe Invocation)

Always bound Java heap and worker threads and clean `-metadir` after each run:

```bash
META=/var/tmp/tla_states_UnifiedServeEngineFSM
rm -rf "$META"
(cd docs/tla && java -Xmx1536m -cp /var/tmp/tla2tools.jar tlc2.TLC \
  -workers 2 -cleanup -metadir "$META" \
  -config UnifiedServeEngineFSM.cfg UnifiedServeEngineFSM.tla)
rm -rf "$META"
```

Do **not** pass `-deadlock`; TLC must verify zero deadlocks alongside all safety
invariants and weak-fairness temporal liveness properties.

## Companion `eureka-app-v2` Suite (Specs #1–#8)

`eureka-app-v2/docs/tla/` maintains 7 frontend/supervisor specs (`ChatPhotoTurn`,
`CowrieStatePageLifecycle`, `CreativeStudioPipeline`, `CronSchedulerLifecycle`,
`ModelLoaderRuntime`, `WorkspaceBindingNav`, `WorkspaceShellNav`) plus Spec #8
(`MultimodalVisionStage.{tla,cfg}`) covering Vision handoffs, ByteTrack temporary
probe sessions, typed acyclic multimodal DAG wiring, abort isolation, and the
native `.eukc` `quant.mjs` / `supervisor.mjs` bridge. Full exhaustive TLC
receipts and adversarial mutant counterexample proofs live in
`receipts/TLA_VERIFICATION_REPORT.md`.

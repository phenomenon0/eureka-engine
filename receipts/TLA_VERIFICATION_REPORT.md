# Formal TLA+ / TLC State-Machine Verification Report (Phase E)

- **Date:** 2026-12-06
- **Verifier:** `@tla-verifier`
- **Model Checker:** TLC2 Version 2.19 (rev `5a47802`), OpenJDK `25.0.1` (`/usr/bin/java`), `/var/tmp/tla2tools.jar`
- **OOM-Safe Execution Profile:** `-Xmx1536m -workers 2 -cleanup -metadir /var/tmp/eureka-swarm-build/phaseE/tla/states_<name>` (every metadir deleted immediately post-run; zero `-deadlock` suppression)
- **Target Branches / Baselines:**
  - `eureka-platform`: `swarm/tla-verifier` (base `0c598d0`)
  - `eureka-app-v2`: `swarm/app-production-ui` (`bbb5450a` -> `2fc0eb30`, read-only inspection + staged Spec #8 in `/var/tmp/eureka-swarm-build/phaseE/tla/app_v2_spec8/`)

---

## 1. Exhaustive TLC Verification Matrix (9 / 9 Specs PASS — 0 Violations, 0 Deadlocks)

Every specification below completed exhaustive BFS state-space exploration and full
temporal-liveness checking with **exit code 0**, **0 invariant violations**,
**0 temporal violations**, and **0 deadlocks**:

| # | Repo | Specification | States Generated | Distinct States | Diameter (Depth) | Invariants | Temporal Props | Elapsed | Receipt Log |
| :---: | :--- | :--- | ---: | ---: | ---: | :---: | :---: | ---: | :--- |
| 1 | `eureka-platform` | **`UnifiedServeEngineFSM`** *(new)* | 76,451 | 34,139 | 23 | 13 | 5 | 05s | `/var/tmp/eureka-swarm-build/phaseE/tla/UnifiedServeEngineFSM.log` |
| 2 | `eureka-app-v2` | **`MultimodalVisionStage`** *(new Spec #8)* | 24,454 | 4,795 | 16 | 7 | 3 | 01s | `/var/tmp/eureka-swarm-build/phaseE/tla/MultimodalVisionStage.log` |
| 3 | `eureka-app-v2` | `CreativeStudioPipeline` *(updated `bbb5450a`)* | 437,547 | 21,362 | 14 | 12 | 3 | 03s | `/var/tmp/eureka-swarm-build/phaseE/tla/existing_CreativeStudioPipeline.log` |
| 4 | `eureka-app-v2` | `ChatPhotoTurn` | 677,665 | 101,384 | 25 | 6 | 1 | 04s | `/var/tmp/eureka-swarm-build/phaseE/tla/existing_ChatPhotoTurn.log` |
| 5 | `eureka-app-v2` | `CowrieStatePageLifecycle` | 25,281 | 10,000 | 21 | 6 | 1 | 00s | `/var/tmp/eureka-swarm-build/phaseE/tla/existing_CowrieStatePageLifecycle.log` |
| 6 | `eureka-app-v2` | `CronSchedulerLifecycle` | 159,478 | 27,436 | 17 | 8 | 2 | 10s | `/var/tmp/eureka-swarm-build/phaseE/tla/existing_CronSchedulerLifecycle.log` |
| 7 | `eureka-app-v2` | `ModelLoaderRuntime` | 7,219 | 1,248 | 11 | 6 | 2 | 00s | `/var/tmp/eureka-swarm-build/phaseE/tla/existing_ModelLoaderRuntime.log` |
| 8 | `eureka-app-v2` | `WorkspaceBindingNav` | 1,332,520 | 38,231 | 9 | 9 | 2 | 09s | `/var/tmp/eureka-swarm-build/phaseE/tla/existing_WorkspaceBindingNav.log` |
| 9 | `eureka-app-v2` | `WorkspaceShellNav` | 56,043 | 3,706 | 7 | 6 | 1 | 00s | `/var/tmp/eureka-swarm-build/phaseE/tla/existing_WorkspaceShellNav.log` |
| **Total** | **Both Repos** | **9 Formal TLA+ Models** | **2,796,658** | **242,301** | **7–25** | **73** | **20** | **32s** | **0 errors / 0 deadlocks** |

Action-coverage verification (`-coverage 1`) confirmed **100% action hit rate**
with **0 dead actions** on both newly authored specifications:
- `UnifiedServeEngineFSM`: **31 / 31 actions exercised** (incl. `OomRollbackLlm` 18×, `OomRollbackCreative` 2×, `DsparkAccept` 160×, `DsparkRejectRollback` 240×, `DsparkCancelAbort` 320×, `Gemma4FeedChunk` 312×, `Gemma4FlushEOF` 8×, `Gemma4CancelAbort` 208×, `HttpCorsCheck` 31,512×, `VisionTrackStart` 2,572×, `VisionTrackStartOOM` 1,286×, `VisionTrackStep` 1,672×, `VisionTrackList` 1,286×, `VisionTrackClose` 2,508×).
- `MultimodalVisionStage`: **27 / 27 actions exercised** (incl. `HandoffMaskToEdit` 6×, `ClearMaskInEdit` 9×, `HandoffDepthToVideo` 6×, `StartTempTrackProbe` 6×, `ProbeFinallyClose` 6×, `ConnectWire` 464×, `HotSwapNode` 1,160×, `ExecuteGraphNode` 1,752×, `AbortGraphRun` 1,478×, `DropLateAbortedResponse` 1,014×, `QuantSubmit` 12×, `QuantChildFinish` 12×, `SupervisorExit` 8×).

---

## 2. Production Code Traceability

### 2.1 `docs/tla/UnifiedServeEngineFSM.{tla,cfg}` (`eureka-platform`)

| Sub-Machine | Production Source | Invariants & Liveness Verified |
| :--- | :--- | :--- |
| **SM-1 (`dec_graph[4]`)** | `host/llb_inkling.h:2052-2054, 3723-3742, 4355-4376`; `host/llb_gemma4.h:218, 1295-1325` | `GraphCacheNeverCrossPoisons` (key `(want_taps ? 1 : 0) \| (exact_mode ? 2 : 0)` across alternating `FAST` / `tier:"exact"` requests, incl. DSpark `rem_gen == 1` tail) |
| **SM-2 (DSpark Rollback)** | `host/llb_inkling.h:2039-2050, 2720-2771, 3783-3934`; `host/llb_inkling_dspark.h:1314-1386` | `ExactForcesDsparkOff`, `CommittedPosMonotonic`, `NoStagedMutationOnRejectOrCancel`, `SpeculationEventuallySettles`, `CancelEventuallyDrains` |
| **SM-3 (Gemma-4 Parser)** | `tools/sys1dual/serve.c:1867-2043, 2058-2093` | `NoRawTagLeak`, `NoSwallowedFinalAnswer`, `BoundedHoldback`, `GemmaStreamEventuallyCompletes` (exhaustive 1-/2-/3-byte chunk partitions of `<\|channel>thought\n...<channel\|>answer` + false prefixes `<x`/`<r` + trailing `<` EOF flush + `SIGUSR1` abort) |
| **SM-4 (VRAM Lease & OOM)** | `creative/ec_studio.cu:78-96`; `creative/ec_serve.c:990-996`; `host/llb_inkling_dspark.h:846-889`; `host/llb_gemma4.h:627-673, 734-944` | `VramNeverExceedsCap`, `NoDoubleResidentOOM`, `ZeroVramLeakOnOOM`, `AllocEventuallySettles` (2-phase alloc + atomic OOM rollback on `<48 GB` single-GPU cap) |
| **SM-5 (CORS + ByteTrack)** | `tools/sys1dual/serve.c:3202-3250, 3305-3348`; `creative/ec_serve.c:143-170, 878-911`; `vision/ec_vision_http.h:41-60, 298-328, 546-850` | `NoCorsBypass`, `ByteTrackFrameParity`, `CorsResponseEventuallyDrains` (all 4 CORS policies × 6 origin classes on both servers; LRU eviction, OOM zeroing, `bt.frame_id` parity on `list`) |

### 2.2 `MultimodalVisionStage.{tla,cfg}` (Staged for `eureka-app-v2/docs/tla/`)

Staged clean at `/var/tmp/eureka-swarm-build/phaseE/tla/app_v2_spec8/MultimodalVisionStage.{tla,cfg}`:

| Invariant / Property | Production Source (`eureka-app-v2` @ `2fc0eb30`) | Verification Summary |
| :--- | :--- | :--- |
| `NoLeakedTrackSession` + `TempTrackSessionEventuallyCloses` | `src/next/creativeClient.ts:1510-1529`; `src/next/studio/VisionDetectStage.tsx:780-862` | Temporary ByteTrack probe sessions always close in `finally` across normal return, error, abort, tab switch, and unmount (`openTempSessions = 0`) |
| `MaskToEditAlwaysVisible` | `src/next/studio/useStudioEngine.ts:980-994`; `src/next/creativeStudio.tsx:378-425` | `Mask -> Edit` sets `initImg`, `maskImg`, and `imgPipeMode = "inpaint"`; Edit stage renders even when gallery `activeItem` is empty or mask is later cleared |
| `DepthToVideoNeverPinsRawDepth` | `src/next/studio/useStudioEngine.ts:996-1007` | `Depth -> Video` pins `source_photo` as `vidStartFrame`, explicitly clears `vidEndFrame = "none"` and `vidLoop = FALSE`, never pins raw depth map |
| `TypedAcyclicWireSafety` | `src/next/studio/multimodalGraph.ts:70-79, 393-446`; `src/next/creativeNodeCanvas.tsx:361-375` | Every edge satisfies `PortsCompatible(emits, accepts)`, zero 1/2/3-node cycles exist, and node hot-swaps atomically prune incompatible edges |
| `AbortIsolatesGraphExecution` + `GraphRunEventuallySettles` | `src/next/studio/multimodalGraph.ts:487-825`; `src/next/creativeNodeCanvas.tsx:512-560, 648-656` | Topological causality preserved; late responses arriving after `AbortSignal` are dropped with zero stale commits |
| `QuantBridgeBoundedAndSafe` + `QuantResponseEventuallyDrains` | `desktop/engine/quant.mjs:18-393`; `desktop/engine/supervisor.mjs:2014-2044, 2190-2195` | `quantInFlight <= 2` (`429` on full), leading-`-` paths return `400` without spawning, `422` preserves `ok: false` despite conflicting `out.data`, supervisor exit kills all children (`quantInFlight = 0`) |

---

## 3. Adversarial Mutant Validation (Non-Vacuity Proofs — 7 / 7 Real Bugs Caught)

All 7 temporary mutants injected **real historical defects** discovered during this
campaign into isolated copies under `/var/tmp/eureka-swarm-build/phaseE/tla/mutants_tmp/`
(subsequently deleted). Every mutant failed TLC immediately with **exit code 12**
and an exact minimal counterexample trace:

| Mutant | Real Bug Injected | Spec | Violated Invariant | Trace Depth | States Gen / Dist | Counterexample Witness | Receipt Log |
| :--- | :--- | :--- | :--- | :---: | :---: | :--- | :--- |
| **M1** | `#212`: `dec_graph[2]` ignores `exact_mode` (`GraphIdx` drops `ex` bit) | `UnifiedServeEngineFSM` | `GraphCacheNeverCrossPoisons` | 4 | 58 / 56 | `Init -> BeginAcquireLlm("qwen4") -> CompleteAcquireLlm -> StartQwen4Req(exact=TRUE)` writes `"exact_notaps"` into `decGraph[0]` (fast slot) | `mutant_M1_212_dec_graph2.log` |
| **M2** | `#224`: Overlong `Origin` silently truncated to `localhost` | `UnifiedServeEngineFSM` | `NoCorsBypass` | 2 | 46 / 42 | `Init -> HttpCorsCheck("llm","default_local","overlong")` yields `status=200, acao="star"` instead of `403, acao="none"` | `mutant_M2_224_cors_overlong.log` |
| **M3** | `#224`: Gemma-4 parser drops partial-tag holdback (`TailPrefixLen == 0`) | `UnifiedServeEngineFSM` | `NoRawTagLeak` | 5 | 345 / 234 | `Init -> AcquireLlm("gemma4") -> StartGemma4Req -> Gemma4FeedChunk(1)` emits raw `"<"` from split `<\|channel>` -> `g4LeakedRawTag = TRUE` | `mutant_M3_224_gemma4_no_holdback.log` |
| **M4** | `#206`: ByteTrack `list` reads `tracker.frame_index` (`0`) vs `bt.frame_id` | `UnifiedServeEngineFSM` | `ByteTrackFrameParity` | 5 | 495 / 326 | `Init -> AcquireCreative -> VisionTrackStart("bytetrack")` (`btFrameId=1`) `-> VisionTrackList` reports `btListReport = <<0, 0>>` (`0 # 1`) | `mutant_M4_206_bytetrack_list_zero.log` |
| **M5** | `#249`: `visionProbe` omits `finally` close on temp ByteTrack session | `MultimodalVisionStage` | `NoLeakedTrackSession` | 4 | 297 / 125 | `Init -> StartTempTrackProbe -> ProbeFinishOrAbort -> ProbeFinallyClose` returns `tempTrackPhase = "idle"` with `openTempSessions = 1` | `mutant_M5_249_leaked_track_probe.log` |
| **M6** | `#249` P0-5: Edit stage renders only `activeItem`, ignoring `initImg+maskImg` | `MultimodalVisionStage` | `MaskToEditAlwaysVisible` | 2 | 33 / 21 | `Init (hasGalleryItem=FALSE) -> HandoffMaskToEdit` lands on `imageView="edit", hasInitImg=TRUE, hasMaskImg=TRUE` with blank stage (`EditStageVisible=FALSE`) | `mutant_M6_249_blank_mask_edit.log` |
| **M7** | `#249` P0-4: `supervisor.mjs` spreads `...(out.data\|\|{})` after `ok: false` | `MultimodalVisionStage` | `QuantBridgeBoundedAndSafe` | 5 | 334 / 141 | `Init -> SwitchTab("quant") -> QuantSubmit(TRUE) -> QuantClearResp -> QuantChildFinish("fail_with_ok_payload")` returns `status=422, respOk=TRUE` | `mutant_M7_249_quant_ok_overwrite.log` |

All mutant receipt logs reside under `/var/tmp/eureka-swarm-build/phaseE/tla/mutant_*.log`.
Zero temporary mutant `.tla`/`.cfg` files or TLC `states_*` directories remain.

---

## 4. Live Code-to-Model Audit Findings & Closure (`eureka-app-v2` `bbb5450a` -> `2fc0eb30`)

While cross-checking `MultimodalVisionStage.tla` directly against `swarm/app-production-ui`
(`bbb5450a`), two subtle code-level state-machine gaps were identified and reported
immediately to `@prod-qa-critic @app-production-ui` (`#256`), and **both were closed**
in Round 3 commit `2fc0eb30` (`#258`, verified **10.0 / 10 `[APPROVE]`** in `#259`):

1. **CLOSED — `ByteTrackSAM3` node execution session leak (`src/next/studio/multimodalGraph.ts:585-614`):**
   `executeMultimodalGraph`'s `ByteTrackSAM3` branch previously dropped `res.session_id`
   without closing it (leaking 1 of 8 `EC_VISION_MAX_SESSIONS` slots per run). Commit
   `2fc0eb30` closes `res.session_id` in `finally` (matching `creativeClient.ts:1525-1529`).
2. **CLOSED — Post-`await` abort race, unmount cleanup & interactive cycle guard (`src/next/studio/multimodalGraph.ts`, `src/next/creativeNodeCanvas.tsx`):**
   Commit `2fc0eb30` guards `if (signal?.aborted)` after every `await`, guards `onEvent`
   and post-`await` updates with `ac.signal.aborted`, adds an unmount `useEffect` calling
   `abortRunRef.current?.abort()`, and enforces interactive multi-node cycle rejection
   via `topologicalSortGraph` in `onInPortPointerUp`.

---

## SUMMARY

- **9 / 9 formal TLA+ specifications** across `eureka-platform` and `eureka-app-v2`
  passed exhaustive TLC2 v2.19 model checking (`2,796,658` states generated,
  `242,301` distinct states, **73 safety invariants**, **20 temporal liveness properties**,
  **0 violations**, **0 deadlocks**, **0 dead actions** on both new specs).
- **7 / 7 adversarial real-bug mutants** (`#206`, `#212`, `#224` ×2, `#249` ×3) were
  caught immediately by TLC (`EXIT=12`) with exact minimal counterexample traces,
  proving non-vacuity of every critical invariant.
- **2 / 2 live code-to-model state-machine gaps** detected in `eureka-app-v2` (`bbb5450a`,
  `#256`) were closed in `2fc0eb30` (`#258`, **10.0 / 10 `[APPROVE]`** `#259`), achieving
  1:1 code-to-spec parity across all 8 `eureka-app-v2` TLA+ specs.
- **Deliverables:** `docs/tla/UnifiedServeEngineFSM.{tla,cfg}`, `docs/tla/README.md`,
  and `receipts/TLA_VERIFICATION_REPORT.md` verified (`CC=gcc make verify` PASS,
  `git diff --check = 0`) and committed on `swarm/tla-verifier`; verified
  `MultimodalVisionStage.{tla,cfg}` staged cleanly in
  `/var/tmp/eureka-swarm-build/phaseE/tla/app_v2_spec8/` for zero-conflict merge into
  `eureka-app-v2/docs/tla/`.

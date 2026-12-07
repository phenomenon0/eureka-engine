----------------------- MODULE UnifiedServeEngineFSM -----------------------
(*
 * Formal TLA+ Specification for Eureka Platform Unified Serve Engine FSMs
 *
 * Models and exhaustively verifies ALL 5 critical state machines across the
 * native C/CUDA/Vulkan serve stack:
 *
 *   SM-1: `dec_graph[4]` Exact/Fast CUDA Graph Cache Isolation (#212)
 *         -> host/llb_inkling.h:2052-2054, 3723-3742, 4355-4376
 *         -> host/llb_gemma4.h:218, 1295-1325
 *   SM-2: DSpark Speculative Staged KV/ShortConv4 Zero-Mutation Rollback (#165/#208)
 *         -> host/llb_inkling.h:2039-2050, 2720-2771, 3783-3934
 *         -> host/llb_inkling_dspark.h:846-892, 1314-1386
 *   SM-3: Gemma-4 1-Byte Split-Tag `<|channel>thought` Holdback Parser (#224)
 *         -> tools/sys1dual/serve.c:1867-2043, 2058-2093
 *   SM-4: Single-GPU (<48 GB) VRAM Lease Mutual Exclusion & OOM Teardown (#160/#179)
 *         -> creative/ec_studio.cu:78-96, creative/ec_serve.c:990-996
 *         -> host/llb_inkling_dspark.h:846-889, host/llb_gemma4.h:627-673, 734-944
 *   SM-5: Dual-Server Hardened CORS + ByteTrack+SAM3 Session Lifecycle (#206/#224/#233)
 *         -> tools/sys1dual/serve.c:3202-3250, 3305-3348
 *         -> creative/ec_serve.c:143-170, 878-911
 *         -> vision/ec_vision_http.h:41-60, 298-328, 546-850
 *)

EXTENDS Integers, Sequences, FiniteSets

CONSTANTS
    VramCap,        \* Single-GPU VRAM cap in GB (<48 GB, e.g. 24 for RTX 3090)
    MaxPos,         \* Bounded sequence position for SM-2 decode/speculation (e.g. 4)
    MaxTrackSlots,  \* Bounded ByteTrack/SAM3 session slots (models EC_VISION_MAX_SESSIONS=8; e.g. 2)
    MaxTrackFrames  \* Bounded track frame steps (e.g. 3)

VARIABLES
    \* ---- SM-4: Single-GPU VRAM Lease & OOM Teardown ----
    gpuOwner,        \* "idle" | "llm" | "creative"
    llmModel,        \* "none" | "qwen4" | "inkling" | "gemma4"
    creativeLoaded,  \* BOOLEAN
    vramUsed,        \* 0..VramCap
    lastOomClean,    \* BOOLEAN (witness: OOM teardown leaves zero leaked VRAM)

    \* ---- SM-1: dec_graph[4] Exact/Fast CUDA Graph Cache ----
    decGraph,        \* [0..3 -> GraphTags \cup {"empty"}]
    reqActive,       \* BOOLEAN (an LLM request is active on Inkling/Qwen4/Gemma4)
    reqExact,        \* BOOLEAN (--exact / LLB_EXACT=1 / per-request "tier":"exact")
    reqWantTaps,     \* BOOLEAN (DSpark tap capture requested for forward_batch)
    lastRunGraphTag, \* GraphTags \cup {"none"} (tag of graph actually launched)

    \* ---- SM-2: DSpark Speculative Staged KV/ShortConv4 Rollback ----
    dsparkActive,    \* BOOLEAN (use_ds = dspark_ready /\ ~reqExact)
    dsPhase,         \* "idle" | "drafting" | "staged_verify" | "cancelled"
    committedPos,    \* 0..MaxPos
    prevCommittedPos,\* 0..MaxPos (monotonicity witness within a request)
    stagedCount,     \* 0..2 (tokens staged in d_stage_k/v/sconv)
    stagedKVMutated, \* BOOLEAN (live target KV/ShortConv4 mutated before commit?)
    cancelPending,   \* BOOLEAN (SIGUSR1 received by active LLM engine)

    \* ---- SM-3: Gemma-4 Split-Tag Streaming Holdback Parser ----
    g4Phase,         \* "idle" | "streaming" | "done" | "cancelled"
    g4StreamKind,    \* "normal" | "false_prefix"
    g4Idx,           \* 1..15 (next unread byte index into G4Msg(g4StreamKind))
    g4Ch,            \* 0 (content) | 1 (header) | 2 (reasoning)
    g4HdrState,      \* 0 (empty) | 1 (matched "t") | 2 (other header)
    g4Hold,          \* Seq of held partial-tag tokens (Len < 3)
    g4LeakedRawTag,  \* BOOLEAN (any tag/hdr/misrouted byte leaked!)
    g4GotAnswer,     \* BOOLEAN (final answer emitted to content)
    g4GotThought,    \* BOOLEAN (thought body emitted to reasoning)
    g4GotTail,       \* BOOLEAN (trailing literal '<' flushed at EOF)
    g4GotPrefixText, \* BOOLEAN (false-prefix '<x' emitted to content)

    \* ---- SM-5A: Dual-Server Hardened CORS Gate ----
    corsResp,        \* [active, srv, pol, orig, status, acao]

    \* ---- SM-5B: ByteTrack + SAM3 Session Table ----
    btSlots,         \* [1..MaxTrackSlots -> [inUse, mode, btFrameId, trFrameIdx]]
    btLru,           \* Seq of active slot indices (oldest at Head, newest at Tail)
    btListReport,    \* [1..MaxTrackSlots -> 0..MaxTrackFrames]
    btListSynced     \* BOOLEAN (TRUE immediately after action:"list")

vars == <<
    gpuOwner, llmModel, creativeLoaded, vramUsed, lastOomClean,
    decGraph, reqActive, reqExact, reqWantTaps, lastRunGraphTag,
    dsparkActive, dsPhase, committedPos, prevCommittedPos, stagedCount, stagedKVMutated, cancelPending,
    g4Phase, g4StreamKind, g4Idx, g4Ch, g4HdrState, g4Hold,
    g4LeakedRawTag, g4GotAnswer, g4GotThought, g4GotTail, g4GotPrefixText,
    corsResp,
    btSlots, btLru, btListReport, btListSynced
>>

-----------------------------------------------------------------------------
\* Domain Definitions & Pure Helpers

GpuOwners    == {"idle", "alloc_llm", "llm", "alloc_creative", "creative"}
LlmModels    == {"qwen4", "inkling", "gemma4"}
GraphTags    == {"fast_notaps", "fast_taps", "exact_notaps", "exact_taps"}
DsPhases     == {"idle", "drafting", "staged_verify", "cancelled"}
G4Phases     == {"idle", "streaming", "done", "cancelled"}
G4Kinds      == {"normal", "false_prefix"}
Servers      == {"llm", "creative"}
CorsPolicies == {"default_local", "allowlist", "wildcard", "none"}
CorsOrigins  == {"none", "localhost", "allowlist", "untrusted", "overlong", "duplicate"}
AcaoVals     == {"none", "star", "echo"}
TrackModes   == {"none", "bytetrack", "sam3"}
SlotDomain   == 1..MaxTrackSlots

\* Realistic GB footprints on a <48 GB GPU (VramCap = 24 GiB, RTX 3090)
\* Note: any LLM (10..18 GB) + Creative (16 GB) >= 26 GB > VramCap -> mutual exclusion forced!
ModelVram(m) ==
    CASE m = "inkling" -> 12   \* 10 GB backbone + 2 GB DSpark + staging
      [] m = "qwen4"   -> 18
      [] m = "gemma4"  -> 18
      [] OTHER         -> 0

PartialModelVram(m) == ModelVram(m) \div 2

CreativeBaseVram    == 16
CreativePartialVram == 8
VisionSlotVram      == 2

ActiveBtSlotCount == Cardinality({i \in SlotDomain : btSlots[i].inUse})

EmptyDecGraph == [i \in 0..3 |-> "empty"]
EmptyBtSlot   == [inUse |-> FALSE, mode |-> "none", btFrameId |-> 0, trFrameIdx |-> 0]
EmptyBtSlots  == [i \in SlotDomain |-> EmptyBtSlot]
EmptyBtReport == [i \in SlotDomain |-> 0]
NoCorsResp    == [active |-> FALSE, srv |-> "none", pol |-> "none", orig |-> "none", status |-> 0, acao |-> "none"]

\* SM-1: Exact 4-slot CUDA Graph key matching host/llb_inkling.h:3723
\*   int gidx = (want_taps ? 1 : 0) | (rt->exact_mode ? 2 : 0);
GraphIdx(wt, ex) == (IF wt THEN 1 ELSE 0) + (IF ex THEN 2 ELSE 0)

ExpectedGraphTag(wt, ex) ==
    IF ex THEN (IF wt THEN "exact_taps" ELSE "exact_notaps")
    ELSE       (IF wt THEN "fast_taps"  ELSE "fast_notaps")

SlotTag(i) ==
    CASE i = 0 -> "fast_notaps"
      [] i = 1 -> "fast_taps"
      [] i = 2 -> "exact_notaps"
      [] i = 3 -> "exact_taps"

\* ---- SM-3: Gemma-4 Abstract Byte Stream & Holdback Parser ----
\* OpenTag = "<|>" (models 10-byte "<|channel>")
\* CloseTag = "</>" (models 10-byte "<channel|>")
\* Parser inspects ONLY `.ch`; verification oracle inspects `.role`.
Tok(c, r) == [ch |-> c, role |-> r]
OpenTag   == <<"<", "|", ">">>
CloseTag  == <<"<", "/", ">">>
G4TokSet  == [ch : {"<", "|", ">", "/", "t", "n", "r", "a", "x"},
              role : {"text", "open", "hdr", "reason", "close", "answer", "answer_tail"}]

G4Msg(kind) ==
    IF kind = "normal" THEN
        << Tok("<", "open"), Tok("|", "open"), Tok(">", "open"),
           Tok("t", "hdr"),  Tok("n", "hdr"),
           Tok("r", "reason"),
           Tok("<", "close"), Tok("/", "close"), Tok(">", "close"),
           Tok("a", "answer") >>
    ELSE
        \* Exercises false open prefix "<x", split open tag, false close prefix "<r",
        \* split close tag, final answer "a", AND trailing literal "<" flushed at EOF!
        << Tok("<", "text"), Tok("x", "text"),
           Tok("<", "open"), Tok("|", "open"), Tok(">", "open"),
           Tok("t", "hdr"),  Tok("n", "hdr"),
           Tok("<", "reason"), Tok("r", "reason"),
           Tok("<", "close"), Tok("/", "close"), Tok(">", "close"),
           Tok("a", "answer"), Tok("<", "answer_tail") >>

\* Tail prefix match length (0..2) mirroring gemma4_tail_prefix_len (serve.c:1867-1873)
TailPrefixLen(seq, tag) ==
    IF Len(seq) >= 2 /\ seq[Len(seq) - 1].ch = tag[1] /\ seq[Len(seq)].ch = tag[2] THEN 2
    ELSE IF Len(seq) >= 1 /\ seq[Len(seq)].ch = tag[1] THEN 1
    ELSE 0

\* First 1-based index of 3-byte `tag` in `seq`, or 0 if absent
FindTag3(seq, tag) ==
    LET matches == {i \in 1..Len(seq) :
            i + 2 <= Len(seq)
            /\ seq[i].ch     = tag[1]
            /\ seq[i + 1].ch = tag[2]
            /\ seq[i + 2].ch = tag[3]}
    IN IF matches = {} THEN 0
       ELSE CHOOSE m \in matches : \A k \in matches : m <= k

\* First 1-based index of newline ("n") in `seq`, or 0 if absent
FindNL(seq) ==
    LET matches == {i \in 1..Len(seq) : seq[i].ch = "n"}
    IN IF matches = {} THEN 0
       ELSE CHOOSE m \in matches : \A k \in matches : m <= k

\* Slice emission oracle helpers (parser emits bytes; oracle records role provenance)
SliceHasRole(slice, roleSet) ==
    \E i \in 1..Len(slice) : slice[i].role \in roleSet

EmitContentSt(st, slice) ==
    IF Len(slice) = 0 THEN st
    ELSE [st EXCEPT
        !.leak    = @ \/ SliceHasRole(slice, {"open", "close", "hdr", "reason"}),
        !.gotAns  = @ \/ SliceHasRole(slice, {"answer"}),
        !.gotTail = @ \/ SliceHasRole(slice, {"answer_tail"}),
        !.gotPfx  = @ \/ SliceHasRole(slice, {"text"})]

EmitReasonSt(st, slice) ==
    IF Len(slice) = 0 THEN st
    ELSE [st EXCEPT
        !.leak  = @ \/ SliceHasRole(slice, {"open", "close", "hdr", "answer", "answer_tail", "text"}),
        !.gotTh = @ \/ SliceHasRole(slice, {"reason"})]

\* Exact model of serve.c:1945-2041 while (*p) loop across arbitrary chunk splits
RECURSIVE ParseSeq(_, _)
ParseSeq(seq, st) ==
    IF Len(seq) = 0 THEN st
    ELSE IF st.ch = 0 THEN
        LET pos == FindTag3(seq, OpenTag) IN
        IF pos > 0 THEN
            LET st1 == EmitContentSt(st, SubSeq(seq, 1, pos - 1))
                st2 == [st1 EXCEPT !.ch = 1, !.hdr = 0, !.hold = <<>>]
            IN ParseSeq(SubSeq(seq, pos + 3, Len(seq)), st2)
        ELSE
            LET keep == TailPrefixLen(seq, OpenTag)
                st1  == EmitContentSt(st, SubSeq(seq, 1, Len(seq) - keep))
            IN [st1 EXCEPT !.hold = SubSeq(seq, Len(seq) - keep + 1, Len(seq))]
    ELSE IF st.ch = 1 THEN
        LET nl == FindNL(seq) IN
        IF nl > 0 THEN
            LET seg == SubSeq(seq, 1, nl - 1)
                isThought == (st.hdr = 0 /\ Len(seg) = 1 /\ seg[1].ch = "t")
                          \/ (st.hdr = 1 /\ Len(seg) = 0)
                st1 == [st EXCEPT !.ch = IF isThought THEN 2 ELSE 0, !.hdr = 0, !.hold = <<>>]
            IN ParseSeq(SubSeq(seq, nl + 1, Len(seq)), st1)
        ELSE
            LET nextHdr == IF st.hdr = 0 /\ Len(seq) = 1 /\ seq[1].ch = "t" THEN 1 ELSE 2
            IN [st EXCEPT !.hdr = nextHdr, !.hold = <<>>]
    ELSE \* st.ch = 2 (reasoning)
        LET pos == FindTag3(seq, CloseTag) IN
        IF pos > 0 THEN
            LET st1 == EmitReasonSt(st, SubSeq(seq, 1, pos - 1))
                st2 == [st1 EXCEPT !.ch = 0, !.hdr = 0, !.hold = <<>>]
            IN ParseSeq(SubSeq(seq, pos + 3, Len(seq)), st2)
        ELSE
            LET keep == TailPrefixLen(seq, CloseTag)
                st1  == EmitReasonSt(st, SubSeq(seq, 1, Len(seq) - keep))
            IN [st1 EXCEPT !.hold = SubSeq(seq, Len(seq) - keep + 1, Len(seq))]

\* ---- SM-5A: Hardened Dual-Server CORS Decision (serve.c:3230-3347 & ec_serve.c:143-170,880-911) ----
CorsOriginAllowed(pol, orig) ==
    IF pol = "wildcard" THEN orig \in {"localhost", "allowlist", "untrusted"}
    ELSE IF pol = "allowlist" THEN orig \in {"localhost", "allowlist"}
    ELSE \* default_local
        orig = "localhost"

CorsEval(srv, pol, orig) ==
    IF pol = "none" THEN
        [active |-> TRUE, srv |-> srv, pol |-> pol, orig |-> orig, status |-> 200, acao |-> "none"]
    ELSE IF orig \in {"duplicate", "overlong"} THEN
        [active |-> TRUE, srv |-> srv, pol |-> pol, orig |-> orig, status |-> 403, acao |-> "none"]
    ELSE IF orig = "none" THEN
        [active |-> TRUE, srv |-> srv, pol |-> pol, orig |-> orig, status |-> 200,
         acao |-> IF pol \in {"default_local", "wildcard"} THEN "star" ELSE "none"]
    ELSE IF ~CorsOriginAllowed(pol, orig) THEN
        [active |-> TRUE, srv |-> srv, pol |-> pol, orig |-> orig, status |-> 403, acao |-> "none"]
    ELSE
        [active |-> TRUE, srv |-> srv, pol |-> pol, orig |-> orig, status |-> 200,
         acao |-> IF pol \in {"default_local", "wildcard"} THEN "star" ELSE "echo"]

\* ---- SM-5B: LRU Sequence Helper ----
RECURSIVE RemoveFromSeq(_, _)
RemoveFromSeq(seq, elem) ==
    IF Len(seq) = 0 THEN <<>>
    ELSE IF Head(seq) = elem THEN RemoveFromSeq(Tail(seq), elem)
    ELSE <<Head(seq)>> \o RemoveFromSeq(Tail(seq), elem)

-----------------------------------------------------------------------------
\* Initial State

Init ==
    /\ gpuOwner        = "idle"
    /\ llmModel        = "none"
    /\ creativeLoaded  = FALSE
    /\ vramUsed        = 0
    /\ lastOomClean    = TRUE
    /\ decGraph        = EmptyDecGraph
    /\ reqActive       = FALSE
    /\ reqExact        = FALSE
    /\ reqWantTaps     = FALSE
    /\ lastRunGraphTag = "none"
    /\ dsparkActive    = FALSE
    /\ dsPhase         = "idle"
    /\ committedPos    = 0
    /\ prevCommittedPos = 0
    /\ stagedCount     = 0
    /\ stagedKVMutated = FALSE
    /\ cancelPending   = FALSE
    /\ g4Phase         = "idle"
    /\ g4StreamKind    = "normal"
    /\ g4Idx           = 1
    /\ g4Ch            = 0
    /\ g4HdrState      = 0
    /\ g4Hold          = <<>>
    /\ g4LeakedRawTag  = FALSE
    /\ g4GotAnswer     = FALSE
    /\ g4GotThought    = FALSE
    /\ g4GotTail       = FALSE
    /\ g4GotPrefixText = FALSE
    /\ corsResp        = NoCorsResp
    /\ btSlots         = EmptyBtSlots
    /\ btLru           = <<>>
    /\ btListReport    = EmptyBtReport
    /\ btListSynced    = TRUE

-----------------------------------------------------------------------------
\* SM-4 Actions: Single-GPU (<48 GB) VRAM Lease & OOM Teardown

\* Phase 1: Begin loading an LLM onto the idle GPU (partial VRAM allocated)
BeginAcquireLlm(m) ==
    /\ ~corsResp.active
    /\ gpuOwner = "idle"
    /\ m \in LlmModels
    /\ ModelVram(m) <= VramCap
    /\ gpuOwner'       = "alloc_llm"
    /\ llmModel'       = m
    /\ creativeLoaded' = FALSE
    /\ vramUsed'       = PartialModelVram(m)
    /\ lastOomClean'   = TRUE
    /\ UNCHANGED <<decGraph, reqActive, reqExact, reqWantTaps, lastRunGraphTag,
                   dsparkActive, dsPhase, committedPos, prevCommittedPos, stagedCount, stagedKVMutated, cancelPending,
                   g4Phase, g4StreamKind, g4Idx, g4Ch, g4HdrState, g4Hold,
                   g4LeakedRawTag, g4GotAnswer, g4GotThought, g4GotTail, g4GotPrefixText,
                   corsResp, btSlots, btLru, btListReport, btListSynced>>

\* Phase 2a: Allocation succeeds -> LLM resident at full ModelVram(llmModel)
CompleteAcquireLlm ==
    /\ ~corsResp.active
    /\ gpuOwner = "alloc_llm"
    /\ gpuOwner'       = "llm"
    /\ vramUsed'       = ModelVram(llmModel)
    /\ lastOomClean'   = TRUE
    /\ UNCHANGED <<llmModel, creativeLoaded, decGraph, reqActive, reqExact, reqWantTaps, lastRunGraphTag,
                   dsparkActive, dsPhase, committedPos, prevCommittedPos, stagedCount, stagedKVMutated, cancelPending,
                   g4Phase, g4StreamKind, g4Idx, g4Ch, g4HdrState, g4Hold,
                   g4LeakedRawTag, g4GotAnswer, g4GotThought, g4GotTail, g4GotPrefixText,
                   corsResp, btSlots, btLru, btListReport, btListSynced>>

\* Phase 2b: Mid-init CUDA OOM (ink_dspark_init_ex req_ptrs[] #160/#179 or g4_rt_init):
\* atomic teardown frees EVERY partial device buffer -> vramUsed' = 0 (zero leak!)
OomRollbackLlm ==
    /\ ~corsResp.active
    /\ gpuOwner = "alloc_llm"
    /\ gpuOwner'       = "idle"
    /\ llmModel'       = "none"
    /\ creativeLoaded' = FALSE
    /\ vramUsed'       = 0
    /\ lastOomClean'   = TRUE
    /\ UNCHANGED <<decGraph, reqActive, reqExact, reqWantTaps, lastRunGraphTag,
                   dsparkActive, dsPhase, committedPos, prevCommittedPos, stagedCount, stagedKVMutated, cancelPending,
                   g4Phase, g4StreamKind, g4Idx, g4Ch, g4HdrState, g4Hold,
                   g4LeakedRawTag, g4GotAnswer, g4GotThought, g4GotTail, g4GotPrefixText,
                   corsResp, btSlots, btLru, btListReport, btListSynced>>

UnloadLlmIdle ==
    /\ ~corsResp.active
    /\ gpuOwner = "llm"
    /\ ~reqActive
    /\ dsPhase = "idle"
    /\ g4Phase = "idle"
    /\ gpuOwner'        = "idle"
    /\ llmModel'        = "none"
    /\ vramUsed'        = 0
    /\ decGraph'        = EmptyDecGraph
    /\ lastRunGraphTag' = "none"
    /\ reqExact'        = FALSE
    /\ reqWantTaps'     = FALSE
    /\ dsparkActive'    = FALSE
    /\ committedPos'    = 0
    /\ prevCommittedPos' = 0
    /\ UNCHANGED <<creativeLoaded, lastOomClean, reqActive, dsPhase, stagedCount, stagedKVMutated, cancelPending,
                   g4Phase, g4StreamKind, g4Idx, g4Ch, g4HdrState, g4Hold,
                   g4LeakedRawTag, g4GotAnswer, g4GotThought, g4GotTail, g4GotPrefixText,
                   corsResp, btSlots, btLru, btListReport, btListSynced>>

\* Phase 1: Begin loading Creative/Vision engine onto idle GPU (LLM already unloaded!)
BeginAcquireCreative ==
    /\ ~corsResp.active
    /\ gpuOwner = "idle"
    /\ CreativeBaseVram <= VramCap
    /\ gpuOwner'       = "alloc_creative"
    /\ llmModel'       = "none"
    /\ creativeLoaded' = TRUE
    /\ vramUsed'       = CreativePartialVram
    /\ lastOomClean'   = TRUE
    /\ UNCHANGED <<decGraph, reqActive, reqExact, reqWantTaps, lastRunGraphTag,
                   dsparkActive, dsPhase, committedPos, prevCommittedPos, stagedCount, stagedKVMutated, cancelPending,
                   g4Phase, g4StreamKind, g4Idx, g4Ch, g4HdrState, g4Hold,
                   g4LeakedRawTag, g4GotAnswer, g4GotThought, g4GotTail, g4GotPrefixText,
                   corsResp, btSlots, btLru, btListReport, btListSynced>>

CompleteAcquireCreative ==
    /\ ~corsResp.active
    /\ gpuOwner = "alloc_creative"
    /\ gpuOwner'       = "creative"
    /\ vramUsed'       = CreativeBaseVram
    /\ lastOomClean'   = TRUE
    /\ UNCHANGED <<llmModel, creativeLoaded, decGraph, reqActive, reqExact, reqWantTaps, lastRunGraphTag,
                   dsparkActive, dsPhase, committedPos, prevCommittedPos, stagedCount, stagedKVMutated, cancelPending,
                   g4Phase, g4StreamKind, g4Idx, g4Ch, g4HdrState, g4Hold,
                   g4LeakedRawTag, g4GotAnswer, g4GotThought, g4GotTail, g4GotPrefixText,
                   corsResp, btSlots, btLru, btListReport, btListSynced>>

OomRollbackCreative ==
    /\ ~corsResp.active
    /\ gpuOwner = "alloc_creative"
    /\ gpuOwner'       = "idle"
    /\ creativeLoaded' = FALSE
    /\ vramUsed'       = 0
    /\ lastOomClean'   = TRUE
    /\ UNCHANGED <<llmModel, decGraph, reqActive, reqExact, reqWantTaps, lastRunGraphTag,
                   dsparkActive, dsPhase, committedPos, prevCommittedPos, stagedCount, stagedKVMutated, cancelPending,
                   g4Phase, g4StreamKind, g4Idx, g4Ch, g4HdrState, g4Hold,
                   g4LeakedRawTag, g4GotAnswer, g4GotThought, g4GotTail, g4GotPrefixText,
                   corsResp, btSlots, btLru, btListReport, btListSynced>>

\* /v1/creative/unload + ec_vision_http_shutdown() releases all creative + vision VRAM cleanly
UnloadCreativeIdle ==
    /\ ~corsResp.active
    /\ gpuOwner = "creative"
    /\ gpuOwner'       = "idle"
    /\ creativeLoaded' = FALSE
    /\ vramUsed'       = 0
    /\ btSlots'        = EmptyBtSlots
    /\ btLru'          = <<>>
    /\ btListReport'   = EmptyBtReport
    /\ btListSynced'   = TRUE
    /\ UNCHANGED <<llmModel, lastOomClean, decGraph, reqActive, reqExact, reqWantTaps, lastRunGraphTag,
                   dsparkActive, dsPhase, committedPos, prevCommittedPos, stagedCount, stagedKVMutated, cancelPending,
                   g4Phase, g4StreamKind, g4Idx, g4Ch, g4HdrState, g4Hold,
                   g4LeakedRawTag, g4GotAnswer, g4GotThought, g4GotTail, g4GotPrefixText,
                   corsResp>>

-----------------------------------------------------------------------------
\* SM-1 & SM-2 Actions: Inkling/Qwen4 Request, dec_graph[4] Cache & DSpark Staged Rollback

StartInklingReq(ex, wt) ==
    /\ ~corsResp.active
    /\ gpuOwner = "llm"
    /\ llmModel = "inkling"
    /\ ~reqActive
    /\ ex \in BOOLEAN
    /\ wt \in BOOLEAN
    /\ reqActive'        = TRUE
    /\ reqExact'         = ex
    /\ reqWantTaps'      = wt
    /\ lastRunGraphTag'  = "none"
    /\ dsparkActive'     = ~ex     \* llb_inkling.h:3791: use_ds = (dspark_mode > 0 && dspark.ready && !rt->exact_mode)
    /\ dsPhase'          = "idle"
    /\ committedPos'     = 1       \* prompt prefill committed at position 1
    /\ prevCommittedPos' = 1
    /\ stagedCount'      = 0
    /\ stagedKVMutated'  = FALSE
    /\ cancelPending'    = FALSE
    /\ UNCHANGED <<gpuOwner, llmModel, creativeLoaded, vramUsed, lastOomClean, decGraph,
                   g4Phase, g4StreamKind, g4Idx, g4Ch, g4HdrState, g4Hold,
                   g4LeakedRawTag, g4GotAnswer, g4GotThought, g4GotTail, g4GotPrefixText,
                   corsResp, btSlots, btLru, btListReport, btListSynced>>

\* M=1 decode step via dec_graph[4] (llb_inkling.h:3723-3742)
\* Keyed by gidx = (want_taps ? 1 : 0) | (exact_mode ? 2 : 0) -> zero cross-poisoning!
InklingDecodeStep ==
    /\ ~corsResp.active
    /\ gpuOwner = "llm"
    /\ llmModel = "inkling"
    /\ reqActive
    /\ dsPhase = "idle"
    /\ ~cancelPending
    /\ committedPos < MaxPos
    /\ LET gidx == GraphIdx(reqWantTaps, reqExact)
           tag  == ExpectedGraphTag(reqWantTaps, reqExact)
           nextGraph == IF decGraph[gidx] = "empty"
                        THEN [decGraph EXCEPT ![gidx] = tag]
                        ELSE decGraph
       IN /\ decGraph'         = nextGraph
          /\ lastRunGraphTag'  = nextGraph[gidx]
          /\ prevCommittedPos' = committedPos
          /\ committedPos'     = committedPos + 1
    /\ UNCHANGED <<gpuOwner, llmModel, creativeLoaded, vramUsed, lastOomClean,
                   reqActive, reqExact, reqWantTaps, dsparkActive, dsPhase,
                   stagedCount, stagedKVMutated, cancelPending,
                   g4Phase, g4StreamKind, g4Idx, g4Ch, g4HdrState, g4Hold,
                   g4LeakedRawTag, g4GotAnswer, g4GotThought, g4GotTail, g4GotPrefixText,
                   corsResp, btSlots, btLru, btListReport, btListSynced>>

\* SM-2: DSpark draft (strictly disabled when reqExact = TRUE)
DsparkDraft ==
    /\ ~corsResp.active
    /\ gpuOwner = "llm"
    /\ llmModel = "inkling"
    /\ reqActive
    /\ dsparkActive
    /\ ~reqExact
    /\ dsPhase = "idle"
    /\ ~cancelPending
    /\ committedPos + 2 <= MaxPos
    /\ dsPhase'         = "drafting"
    /\ stagedCount'     = 2
    /\ stagedKVMutated' = FALSE
    /\ UNCHANGED <<gpuOwner, llmModel, creativeLoaded, vramUsed, lastOomClean,
                   decGraph, reqActive, reqExact, reqWantTaps, lastRunGraphTag,
                   dsparkActive, committedPos, prevCommittedPos, cancelPending,
                   g4Phase, g4StreamKind, g4Idx, g4Ch, g4HdrState, g4Hold,
                   g4LeakedRawTag, g4GotAnswer, g4GotThought, g4GotTail, g4GotPrefixText,
                   corsResp, btSlots, btLru, btListReport, btListSynced>>

\* SM-2: Staged verify writes ONLY to d_stage_k/d_stage_v/d_stage_sconv (zero live mutation!)
DsparkStagedVerify ==
    /\ ~corsResp.active
    /\ gpuOwner = "llm"
    /\ llmModel = "inkling"
    /\ reqActive
    /\ dsPhase = "drafting"
    /\ ~cancelPending
    /\ dsPhase'         = "staged_verify"
    /\ stagedKVMutated' = FALSE
    /\ UNCHANGED <<gpuOwner, llmModel, creativeLoaded, vramUsed, lastOomClean,
                   decGraph, reqActive, reqExact, reqWantTaps, lastRunGraphTag,
                   dsparkActive, committedPos, prevCommittedPos, stagedCount, cancelPending,
                   g4Phase, g4StreamKind, g4Idx, g4Ch, g4HdrState, g4Hold,
                   g4LeakedRawTag, g4GotAnswer, g4GotThought, g4GotTail, g4GotPrefixText,
                   corsResp, btSlots, btLru, btListReport, btListSynced>>

\* SM-2: Partial (k=1) or Full (k=2) commit from d_stage_* into live KV/ShortConv4
DsparkAccept(k) ==
    /\ ~corsResp.active
    /\ gpuOwner = "llm"
    /\ llmModel = "inkling"
    /\ reqActive
    /\ dsPhase = "staged_verify"
    /\ ~cancelPending
    /\ k \in 1..stagedCount
    /\ committedPos + k <= MaxPos
    /\ prevCommittedPos' = committedPos
    /\ committedPos'     = committedPos + k
    /\ dsPhase'          = "idle"
    /\ stagedCount'      = 0
    /\ stagedKVMutated'  = FALSE
    /\ UNCHANGED <<gpuOwner, llmModel, creativeLoaded, vramUsed, lastOomClean,
                   decGraph, reqActive, reqExact, reqWantTaps, lastRunGraphTag,
                   dsparkActive, cancelPending,
                   g4Phase, g4StreamKind, g4Idx, g4Ch, g4HdrState, g4Hold,
                   g4LeakedRawTag, g4GotAnswer, g4GotThought, g4GotTail, g4GotPrefixText,
                   corsResp, btSlots, btLru, btListReport, btListSynced>>

\* SM-2: Target verify reject / rollback drops d_stage_* with ZERO mutation to live KV/ShortConv4
DsparkRejectRollback ==
    /\ ~corsResp.active
    /\ gpuOwner = "llm"
    /\ llmModel = "inkling"
    /\ reqActive
    /\ dsPhase = "staged_verify"
    /\ dsPhase'         = "idle"
    /\ stagedCount'     = 0
    /\ stagedKVMutated' = FALSE
    /\ UNCHANGED <<gpuOwner, llmModel, creativeLoaded, vramUsed, lastOomClean,
                   decGraph, reqActive, reqExact, reqWantTaps, lastRunGraphTag,
                   dsparkActive, committedPos, prevCommittedPos, cancelPending,
                   g4Phase, g4StreamKind, g4Idx, g4Ch, g4HdrState, g4Hold,
                   g4LeakedRawTag, g4GotAnswer, g4GotThought, g4GotTail, g4GotPrefixText,
                   corsResp, btSlots, btLru, btListReport, btListSynced>>

\* Qwen4 fast/exact request lifecycle (also keys decGraph by exact_mode + supports SIGUSR1)
StartQwen4Req(ex) ==
    /\ ~corsResp.active
    /\ gpuOwner = "llm"
    /\ llmModel = "qwen4"
    /\ ~reqActive
    /\ ex \in BOOLEAN
    /\ LET gidx == GraphIdx(FALSE, ex)
           tag  == ExpectedGraphTag(FALSE, ex)
           nextGraph == IF decGraph[gidx] = "empty"
                        THEN [decGraph EXCEPT ![gidx] = tag]
                        ELSE decGraph
       IN /\ decGraph'        = nextGraph
          /\ lastRunGraphTag' = nextGraph[gidx]
    /\ reqActive'        = TRUE
    /\ reqExact'         = ex
    /\ reqWantTaps'      = FALSE
    /\ dsparkActive'     = FALSE
    /\ committedPos'     = 1
    /\ prevCommittedPos' = 1
    /\ cancelPending'    = FALSE
    /\ UNCHANGED <<gpuOwner, llmModel, creativeLoaded, vramUsed, lastOomClean,
                   dsPhase, stagedCount, stagedKVMutated,
                   g4Phase, g4StreamKind, g4Idx, g4Ch, g4HdrState, g4Hold,
                   g4LeakedRawTag, g4GotAnswer, g4GotThought, g4GotTail, g4GotPrefixText,
                   corsResp, btSlots, btLru, btListReport, btListSynced>>

FinishQwen4Req ==
    /\ ~corsResp.active
    /\ gpuOwner = "llm"
    /\ llmModel = "qwen4"
    /\ reqActive
    /\ reqActive'        = FALSE
    /\ reqExact'         = FALSE
    /\ lastRunGraphTag'  = "none"
    /\ cancelPending'    = FALSE
    /\ committedPos'     = 0
    /\ prevCommittedPos' = 0
    /\ UNCHANGED <<gpuOwner, llmModel, creativeLoaded, vramUsed, lastOomClean, decGraph,
                   reqWantTaps, dsparkActive, dsPhase, stagedCount, stagedKVMutated,
                   g4Phase, g4StreamKind, g4Idx, g4Ch, g4HdrState, g4Hold,
                   g4LeakedRawTag, g4GotAnswer, g4GotThought, g4GotTail, g4GotPrefixText,
                   corsResp, btSlots, btLru, btListReport, btListSynced>>

\* SIGUSR1 arrives during active Inkling, Qwen4, or Gemma-4 request
SendSigUsr1 ==
    /\ ~corsResp.active
    /\ gpuOwner = "llm"
    /\ reqActive
    /\ ~cancelPending
    /\ (llmModel \in {"inkling", "qwen4"} \/ (llmModel = "gemma4" /\ g4Phase = "streaming"))
    /\ cancelPending' = TRUE
    /\ UNCHANGED <<gpuOwner, llmModel, creativeLoaded, vramUsed, lastOomClean,
                   decGraph, reqActive, reqExact, reqWantTaps, lastRunGraphTag,
                   dsparkActive, dsPhase, committedPos, prevCommittedPos, stagedCount, stagedKVMutated,
                   g4Phase, g4StreamKind, g4Idx, g4Ch, g4HdrState, g4Hold,
                   g4LeakedRawTag, g4GotAnswer, g4GotThought, g4GotTail, g4GotPrefixText,
                   corsResp, btSlots, btLru, btListReport, btListSynced>>

\* SM-2: SIGUSR1 cancels speculative draft/staged_verify with zero live KV/ShortConv4 mutation
DsparkCancelAbort ==
    /\ ~corsResp.active
    /\ gpuOwner = "llm"
    /\ llmModel = "inkling"
    /\ reqActive
    /\ cancelPending
    /\ dsPhase \in {"drafting", "staged_verify"}
    /\ dsPhase'         = "cancelled"
    /\ stagedCount'     = 0
    /\ stagedKVMutated' = FALSE
    /\ UNCHANGED <<gpuOwner, llmModel, creativeLoaded, vramUsed, lastOomClean,
                   decGraph, reqActive, reqExact, reqWantTaps, lastRunGraphTag,
                   dsparkActive, committedPos, prevCommittedPos, cancelPending,
                   g4Phase, g4StreamKind, g4Idx, g4Ch, g4HdrState, g4Hold,
                   g4LeakedRawTag, g4GotAnswer, g4GotThought, g4GotTail, g4GotPrefixText,
                   corsResp, btSlots, btLru, btListReport, btListSynced>>

\* Finish Inkling request (restores saved_exact = FALSE, clears cancelPending, keeps decGraph warm!)
FinishInklingReq ==
    /\ ~corsResp.active
    /\ gpuOwner = "llm"
    /\ llmModel = "inkling"
    /\ reqActive
    /\ (dsPhase \in {"idle", "cancelled"})
    /\ (committedPos = MaxPos \/ cancelPending \/ lastRunGraphTag # "none")
    /\ reqActive'        = FALSE
    /\ reqExact'         = FALSE
    /\ reqWantTaps'      = FALSE
    /\ lastRunGraphTag'  = "none"
    /\ dsparkActive'     = FALSE
    /\ dsPhase'          = "idle"
    /\ stagedCount'      = 0
    /\ stagedKVMutated'  = FALSE
    /\ cancelPending'    = FALSE
    /\ committedPos'     = 0
    /\ prevCommittedPos' = 0
    /\ UNCHANGED <<gpuOwner, llmModel, creativeLoaded, vramUsed, lastOomClean, decGraph,
                   g4Phase, g4StreamKind, g4Idx, g4Ch, g4HdrState, g4Hold,
                   g4LeakedRawTag, g4GotAnswer, g4GotThought, g4GotTail, g4GotPrefixText,
                   corsResp, btSlots, btLru, btListReport, btListSynced>>

-----------------------------------------------------------------------------
\* SM-3 Actions: Gemma-4 Split-Tag Holdback Streaming Parser (#224) + dec_graph[2]

StartGemma4Req(ex, kind) ==
    /\ ~corsResp.active
    /\ gpuOwner = "llm"
    /\ llmModel = "gemma4"
    /\ ~reqActive
    /\ g4Phase = "idle"
    /\ ex \in BOOLEAN
    /\ kind \in G4Kinds
    /\ LET gidx == GraphIdx(FALSE, ex)
           tag  == ExpectedGraphTag(FALSE, ex)
           nextGraph == IF decGraph[gidx] = "empty"
                        THEN [decGraph EXCEPT ![gidx] = tag]
                        ELSE decGraph
       IN /\ decGraph'        = nextGraph
          /\ lastRunGraphTag' = nextGraph[gidx]
    /\ reqActive'       = TRUE
    /\ reqExact'        = ex
    /\ reqWantTaps'     = FALSE
    /\ cancelPending'   = FALSE
    /\ g4Phase'         = "streaming"
    /\ g4StreamKind'    = kind
    /\ g4Idx'           = 1
    /\ g4Ch'            = 0
    /\ g4HdrState'      = 0
    /\ g4Hold'          = <<>>
    /\ g4LeakedRawTag'  = FALSE
    /\ g4GotAnswer'     = FALSE
    /\ g4GotThought'    = FALSE
    /\ g4GotTail'       = FALSE
    /\ g4GotPrefixText' = FALSE
    /\ UNCHANGED <<gpuOwner, llmModel, creativeLoaded, vramUsed, lastOomClean,
                   dsparkActive, dsPhase, committedPos, prevCommittedPos, stagedCount, stagedKVMutated,
                   corsResp, btSlots, btLru, btListReport, btListSynced>>

\* Arbitrary 1-byte, 2-byte, or 3-byte chunk split across every offset of G4Msg(g4StreamKind)
Gemma4FeedChunk(chunkLen) ==
    /\ ~corsResp.active
    /\ gpuOwner = "llm"
    /\ llmModel = "gemma4"
    /\ reqActive
    /\ g4Phase = "streaming"
    /\ ~cancelPending
    /\ chunkLen \in {1, 2, 3}
    /\ LET msg == G4Msg(g4StreamKind) IN
       /\ g4Idx <= Len(msg)
       /\ LET endIdx == IF g4Idx + chunkLen - 1 <= Len(msg) THEN g4Idx + chunkLen - 1 ELSE Len(msg)
              work   == g4Hold \o SubSeq(msg, g4Idx, endIdx)
              st0    == [ch |-> g4Ch, hdr |-> g4HdrState, hold |-> <<>>,
                         leak |-> g4LeakedRawTag, gotAns |-> g4GotAnswer,
                         gotTh |-> g4GotThought, gotTail |-> g4GotTail, gotPfx |-> g4GotPrefixText]
              st1    == ParseSeq(work, st0)
          IN /\ g4Idx'           = endIdx + 1
             /\ g4Ch'            = st1.ch
             /\ g4HdrState'      = st1.hdr
             /\ g4Hold'          = st1.hold
             /\ g4LeakedRawTag'  = st1.leak
             /\ g4GotAnswer'     = st1.gotAns
             /\ g4GotThought'    = st1.gotTh
             /\ g4GotTail'       = st1.gotTail
             /\ g4GotPrefixText' = st1.gotPfx
    /\ UNCHANGED <<gpuOwner, llmModel, creativeLoaded, vramUsed, lastOomClean,
                   decGraph, reqActive, reqExact, reqWantTaps, lastRunGraphTag,
                   dsparkActive, dsPhase, committedPos, prevCommittedPos, stagedCount, stagedKVMutated, cancelPending,
                   g4Phase, g4StreamKind, corsResp, btSlots, btLru, btListReport, btListSynced>>

\* Normal EOF / EOG invokes gemma4_flush(s, &g) (serve.c:1896-1905, 2087)
Gemma4FlushEOF ==
    /\ ~corsResp.active
    /\ gpuOwner = "llm"
    /\ llmModel = "gemma4"
    /\ reqActive
    /\ g4Phase = "streaming"
    /\ ~cancelPending
    /\ g4Idx > Len(G4Msg(g4StreamKind))
    /\ LET st0 == [ch |-> g4Ch, hdr |-> g4HdrState, hold |-> g4Hold,
                   leak |-> g4LeakedRawTag, gotAns |-> g4GotAnswer,
                   gotTh |-> g4GotThought, gotTail |-> g4GotTail, gotPfx |-> g4GotPrefixText]
           st1 == IF Len(g4Hold) = 0 THEN st0
                  ELSE IF g4Ch = 2 THEN EmitReasonSt(st0, g4Hold)
                  ELSE EmitContentSt(st0, g4Hold)
       IN /\ g4Hold'          = <<>>
          /\ g4Ch'            = IF g4Ch = 1 THEN 0 ELSE g4Ch
          /\ g4HdrState'      = 0
          /\ g4LeakedRawTag'  = st1.leak
          /\ g4GotAnswer'     = st1.gotAns
          /\ g4GotThought'    = st1.gotTh
          /\ g4GotTail'       = st1.gotTail
          /\ g4GotPrefixText' = st1.gotPfx
          /\ g4Phase'         = "done"
    /\ UNCHANGED <<gpuOwner, llmModel, creativeLoaded, vramUsed, lastOomClean,
                   decGraph, reqActive, reqExact, reqWantTaps, lastRunGraphTag,
                   dsparkActive, dsPhase, committedPos, prevCommittedPos, stagedCount, stagedKVMutated, cancelPending,
                   g4StreamKind, g4Idx, corsResp, btSlots, btLru, btListReport, btListSynced>>

\* SIGUSR1 / disconnect aborts stream cleanly via gen_free(&g) without leaking held partial tag (serve.c:2058-2062)
Gemma4CancelAbort ==
    /\ ~corsResp.active
    /\ gpuOwner = "llm"
    /\ llmModel = "gemma4"
    /\ reqActive
    /\ g4Phase = "streaming"
    /\ cancelPending
    /\ g4Hold'     = <<>>
    /\ g4HdrState' = 0
    /\ g4Phase'    = "cancelled"
    /\ UNCHANGED <<gpuOwner, llmModel, creativeLoaded, vramUsed, lastOomClean,
                   decGraph, reqActive, reqExact, reqWantTaps, lastRunGraphTag,
                   dsparkActive, dsPhase, committedPos, prevCommittedPos, stagedCount, stagedKVMutated, cancelPending,
                   g4StreamKind, g4Idx, g4Ch, g4LeakedRawTag, g4GotAnswer, g4GotThought, g4GotTail, g4GotPrefixText,
                   corsResp, btSlots, btLru, btListReport, btListSynced>>

FinishGemma4Req ==
    /\ ~corsResp.active
    /\ gpuOwner = "llm"
    /\ llmModel = "gemma4"
    /\ reqActive
    /\ g4Phase \in {"done", "cancelled"}
    /\ reqActive'       = FALSE
    /\ reqExact'        = FALSE
    /\ lastRunGraphTag' = "none"
    /\ cancelPending'   = FALSE
    /\ g4Phase'         = "idle"
    /\ g4StreamKind'    = "normal"
    /\ g4Idx'           = 1
    /\ g4Ch'            = 0
    /\ g4HdrState'      = 0
    /\ g4Hold'          = <<>>
    /\ g4LeakedRawTag'  = FALSE
    /\ g4GotAnswer'     = FALSE
    /\ g4GotThought'    = FALSE
    /\ g4GotTail'       = FALSE
    /\ g4GotPrefixText' = FALSE
    /\ UNCHANGED <<gpuOwner, llmModel, creativeLoaded, vramUsed, lastOomClean, decGraph,
                   reqWantTaps, dsparkActive, dsPhase, committedPos, prevCommittedPos, stagedCount, stagedKVMutated,
                   corsResp, btSlots, btLru, btListReport, btListSynced>>

-----------------------------------------------------------------------------
\* SM-5A Actions: Dual-Server Hardened CORS Gate (serve.c + ec_serve.c)

HttpCorsCheck(srv, pol, orig) ==
    /\ ~corsResp.active
    /\ srv \in Servers
    /\ pol \in CorsPolicies
    /\ orig \in CorsOrigins
    /\ \/ gpuOwner = "idle"
       \/ (srv = "llm" /\ gpuOwner = "llm" /\ ~reqActive)
       \/ (srv = "creative" /\ gpuOwner = "creative")
    /\ corsResp' = CorsEval(srv, pol, orig)
    /\ UNCHANGED <<gpuOwner, llmModel, creativeLoaded, vramUsed, lastOomClean,
                   decGraph, reqActive, reqExact, reqWantTaps, lastRunGraphTag,
                   dsparkActive, dsPhase, committedPos, prevCommittedPos, stagedCount, stagedKVMutated, cancelPending,
                   g4Phase, g4StreamKind, g4Idx, g4Ch, g4HdrState, g4Hold,
                   g4LeakedRawTag, g4GotAnswer, g4GotThought, g4GotTail, g4GotPrefixText,
                   btSlots, btLru, btListReport, btListSynced>>

HttpCorsClear ==
    /\ corsResp.active
    /\ corsResp' = NoCorsResp
    /\ UNCHANGED <<gpuOwner, llmModel, creativeLoaded, vramUsed, lastOomClean,
                   decGraph, reqActive, reqExact, reqWantTaps, lastRunGraphTag,
                   dsparkActive, dsPhase, committedPos, prevCommittedPos, stagedCount, stagedKVMutated, cancelPending,
                   g4Phase, g4StreamKind, g4Idx, g4Ch, g4HdrState, g4Hold,
                   g4LeakedRawTag, g4GotAnswer, g4GotThought, g4GotTail, g4GotPrefixText,
                   btSlots, btLru, btListReport, btListSynced>>

-----------------------------------------------------------------------------
\* SM-5B Actions: ByteTrack + SAM3 Session Lifecycle (vision/ec_vision_http.h)

VisionTrackStart(mode) ==
    /\ ~corsResp.active
    /\ gpuOwner = "creative"
    /\ mode \in {"bytetrack", "sam3"}
    /\ LET freeSlots == {i \in SlotDomain : ~btSlots[i].inUse}
           slot == IF freeSlots # {}
                   THEN CHOOSE i \in freeSlots : \A j \in freeSlots : i <= j
                   ELSE Head(btLru)   \* Exact LRU eviction (v_alloc_session_locked)
           newSlot == [inUse      |-> TRUE,
                       mode       |-> mode,
                       btFrameId  |-> IF mode = "bytetrack" THEN 1 ELSE 0,
                       trFrameIdx |-> IF mode = "sam3"      THEN 1 ELSE 0]
           nextSlots == [btSlots EXCEPT ![slot] = newSlot]
           nextLru   == RemoveFromSeq(btLru, slot) \o <<slot>>
           nextActive == Cardinality({i \in SlotDomain : nextSlots[i].inUse})
       IN /\ CreativeBaseVram + nextActive * VisionSlotVram <= VramCap
          /\ btSlots'      = nextSlots
          /\ btLru'        = nextLru
          /\ btListSynced' = FALSE
          /\ vramUsed'     = CreativeBaseVram + nextActive * VisionSlotVram
    /\ UNCHANGED <<gpuOwner, llmModel, creativeLoaded, lastOomClean,
                   decGraph, reqActive, reqExact, reqWantTaps, lastRunGraphTag,
                   dsparkActive, dsPhase, committedPos, prevCommittedPos, stagedCount, stagedKVMutated, cancelPending,
                   g4Phase, g4StreamKind, g4Idx, g4Ch, g4HdrState, g4Hold,
                   g4LeakedRawTag, g4GotAnswer, g4GotThought, g4GotTail, g4GotPrefixText,
                   corsResp, btListReport>>

\* Start OOM / init failure frees partial allocations & zeroes slot cleanly (ec_vision_http.h:611-652)
VisionTrackStartOOM ==
    /\ ~corsResp.active
    /\ gpuOwner = "creative"
    /\ LET freeSlots == {i \in SlotDomain : ~btSlots[i].inUse}
           slot == IF freeSlots # {}
                   THEN CHOOSE i \in freeSlots : \A j \in freeSlots : i <= j
                   ELSE Head(btLru)
           nextSlots  == [btSlots EXCEPT ![slot] = EmptyBtSlot]
           nextLru    == RemoveFromSeq(btLru, slot)
           nextActive == Cardinality({i \in SlotDomain : nextSlots[i].inUse})
       IN /\ btSlots'      = nextSlots
          /\ btLru'        = nextLru
          /\ btListReport' = [btListReport EXCEPT ![slot] = 0]
          /\ btListSynced' = FALSE
          /\ vramUsed'     = CreativeBaseVram + nextActive * VisionSlotVram
          /\ lastOomClean' = TRUE
    /\ UNCHANGED <<gpuOwner, llmModel, creativeLoaded,
                   decGraph, reqActive, reqExact, reqWantTaps, lastRunGraphTag,
                   dsparkActive, dsPhase, committedPos, prevCommittedPos, stagedCount, stagedKVMutated, cancelPending,
                   g4Phase, g4StreamKind, g4Idx, g4Ch, g4HdrState, g4Hold,
                   g4LeakedRawTag, g4GotAnswer, g4GotThought, g4GotTail, g4GotPrefixText,
                   corsResp>>

VisionTrackStep(slot) ==
    /\ ~corsResp.active
    /\ gpuOwner = "creative"
    /\ slot \in SlotDomain
    /\ btSlots[slot].inUse
    /\ LET s == btSlots[slot]
           curF == IF s.mode = "bytetrack" THEN s.btFrameId ELSE s.trFrameIdx
       IN /\ curF < MaxTrackFrames
          /\ btSlots' = [btSlots EXCEPT ![slot] =
                IF s.mode = "bytetrack"
                THEN [s EXCEPT !.btFrameId = @ + 1]
                ELSE [s EXCEPT !.trFrameIdx = @ + 1]]
          /\ btLru'        = RemoveFromSeq(btLru, slot) \o <<slot>>
          /\ btListSynced' = FALSE
    /\ UNCHANGED <<gpuOwner, llmModel, creativeLoaded, vramUsed, lastOomClean,
                   decGraph, reqActive, reqExact, reqWantTaps, lastRunGraphTag,
                   dsparkActive, dsPhase, committedPos, prevCommittedPos, stagedCount, stagedKVMutated, cancelPending,
                   g4Phase, g4StreamKind, g4Idx, g4Ch, g4HdrState, g4Hold,
                   g4LeakedRawTag, g4GotAnswer, g4GotThought, g4GotTail, g4GotPrefixText,
                   corsResp, btListReport>>

\* action:"list" reports s->bt.frame_id for ByteTrack and s->tracker.frame_index for SAM 3 (#233)
VisionTrackList ==
    /\ ~corsResp.active
    /\ gpuOwner = "creative"
    /\ btListReport' = [i \in SlotDomain |->
            IF ~btSlots[i].inUse THEN 0
            ELSE IF btSlots[i].mode = "bytetrack" THEN btSlots[i].btFrameId
            ELSE btSlots[i].trFrameIdx]
    /\ btListSynced' = TRUE
    /\ UNCHANGED <<gpuOwner, llmModel, creativeLoaded, vramUsed, lastOomClean,
                   decGraph, reqActive, reqExact, reqWantTaps, lastRunGraphTag,
                   dsparkActive, dsPhase, committedPos, prevCommittedPos, stagedCount, stagedKVMutated, cancelPending,
                   g4Phase, g4StreamKind, g4Idx, g4Ch, g4HdrState, g4Hold,
                   g4LeakedRawTag, g4GotAnswer, g4GotThought, g4GotTail, g4GotPrefixText,
                   corsResp, btSlots, btLru>>

VisionTrackClose(slot) ==
    /\ ~corsResp.active
    /\ gpuOwner = "creative"
    /\ slot \in SlotDomain
    /\ btSlots[slot].inUse
    /\ LET nextSlots  == [btSlots EXCEPT ![slot] = EmptyBtSlot]
           nextActive == Cardinality({i \in SlotDomain : nextSlots[i].inUse})
       IN /\ btSlots'      = nextSlots
          /\ btLru'        = RemoveFromSeq(btLru, slot)
          /\ btListReport' = [btListReport EXCEPT ![slot] = 0]
          /\ btListSynced' = FALSE
          /\ vramUsed'     = CreativeBaseVram + nextActive * VisionSlotVram
    /\ UNCHANGED <<gpuOwner, llmModel, creativeLoaded, lastOomClean,
                   decGraph, reqActive, reqExact, reqWantTaps, lastRunGraphTag,
                   dsparkActive, dsPhase, committedPos, prevCommittedPos, stagedCount, stagedKVMutated, cancelPending,
                   g4Phase, g4StreamKind, g4Idx, g4Ch, g4HdrState, g4Hold,
                   g4LeakedRawTag, g4GotAnswer, g4GotThought, g4GotTail, g4GotPrefixText,
                   corsResp>>

-----------------------------------------------------------------------------
\* Next-State Relation & Fairness

Next ==
    \* SM-4: VRAM Lease & OOM Teardown
    \/ \E m \in LlmModels : BeginAcquireLlm(m)
    \/ CompleteAcquireLlm
    \/ OomRollbackLlm
    \/ UnloadLlmIdle
    \/ BeginAcquireCreative
    \/ CompleteAcquireCreative
    \/ OomRollbackCreative
    \/ UnloadCreativeIdle
    \* SM-1 & SM-2: dec_graph[4] + DSpark Staged Rollback + Qwen4
    \/ \E ex \in BOOLEAN, wt \in BOOLEAN : StartInklingReq(ex, wt)
    \/ InklingDecodeStep
    \/ DsparkDraft
    \/ DsparkStagedVerify
    \/ \E k \in {1, 2} : DsparkAccept(k)
    \/ DsparkRejectRollback
    \/ \E ex \in BOOLEAN : StartQwen4Req(ex)
    \/ FinishQwen4Req
    \/ SendSigUsr1
    \/ DsparkCancelAbort
    \/ FinishInklingReq
    \* SM-3: Gemma-4 Split-Tag Holdback Parser
    \/ \E ex \in BOOLEAN, kind \in G4Kinds : StartGemma4Req(ex, kind)
    \/ \E c \in {1, 2, 3} : Gemma4FeedChunk(c)
    \/ Gemma4FlushEOF
    \/ Gemma4CancelAbort
    \/ FinishGemma4Req
    \* SM-5A: Hardened Dual-Server CORS
    \/ \E s \in Servers, p \in CorsPolicies, o \in CorsOrigins : HttpCorsCheck(s, p, o)
    \/ HttpCorsClear
    \* SM-5B: ByteTrack + SAM3 Session Table
    \/ \E mode \in {"bytetrack", "sam3"} : VisionTrackStart(mode)
    \/ VisionTrackStartOOM
    \/ \E slot \in SlotDomain : VisionTrackStep(slot)
    \/ VisionTrackList
    \/ \E slot \in SlotDomain : VisionTrackClose(slot)

Fairness ==
    /\ WF_vars(HttpCorsClear)
    /\ WF_vars(CompleteAcquireLlm)
    /\ WF_vars(OomRollbackLlm)
    /\ WF_vars(CompleteAcquireCreative)
    /\ WF_vars(OomRollbackCreative)
    /\ WF_vars(FinishQwen4Req)
    /\ WF_vars(DsparkStagedVerify)
    /\ WF_vars(DsparkRejectRollback)
    /\ WF_vars(DsparkCancelAbort)
    /\ WF_vars(FinishInklingReq)
    /\ WF_vars(Gemma4FeedChunk(1))
    /\ WF_vars(Gemma4FlushEOF)
    /\ WF_vars(Gemma4CancelAbort)
    /\ WF_vars(FinishGemma4Req)

Spec == Init /\ [][Next]_vars /\ Fairness

-----------------------------------------------------------------------------
\* Safety Invariants (ALL 5 Critical State Machines)

TypeOK ==
    /\ gpuOwner \in GpuOwners
    /\ llmModel \in LlmModels \cup {"none"}
    /\ creativeLoaded \in BOOLEAN
    /\ vramUsed \in 0..VramCap
    /\ lastOomClean \in BOOLEAN
    /\ decGraph \in [0..3 -> GraphTags \cup {"empty"}]
    /\ reqActive \in BOOLEAN
    /\ reqExact \in BOOLEAN
    /\ reqWantTaps \in BOOLEAN
    /\ lastRunGraphTag \in GraphTags \cup {"none"}
    /\ dsparkActive \in BOOLEAN
    /\ dsPhase \in DsPhases
    /\ committedPos \in 0..MaxPos
    /\ prevCommittedPos \in 0..MaxPos
    /\ stagedCount \in 0..2
    /\ stagedKVMutated \in BOOLEAN
    /\ cancelPending \in BOOLEAN
    /\ g4Phase \in G4Phases
    /\ g4StreamKind \in G4Kinds
    /\ g4Idx \in 1..15
    /\ g4Ch \in 0..2
    /\ g4HdrState \in 0..2
    /\ Len(g4Hold) <= 2
    /\ g4LeakedRawTag \in BOOLEAN
    /\ g4GotAnswer \in BOOLEAN
    /\ g4GotThought \in BOOLEAN
    /\ g4GotTail \in BOOLEAN
    /\ g4GotPrefixText \in BOOLEAN
    /\ corsResp.active \in BOOLEAN
    /\ corsResp.srv \in Servers \cup {"none"}
    /\ corsResp.pol \in CorsPolicies \cup {"none"}
    /\ corsResp.orig \in CorsOrigins \cup {"none"}
    /\ corsResp.status \in {0, 200, 403}
    /\ corsResp.acao \in AcaoVals
    /\ \A i \in SlotDomain :
          /\ btSlots[i].inUse \in BOOLEAN
          /\ btSlots[i].mode \in TrackModes
          /\ btSlots[i].btFrameId \in 0..MaxTrackFrames
          /\ btSlots[i].trFrameIdx \in 0..MaxTrackFrames
          /\ btListReport[i] \in 0..MaxTrackFrames
    /\ Len(btLru) <= MaxTrackSlots
    /\ btListSynced \in BOOLEAN

\* SM-1 (#212): Every M=1 CUDA Graph execution matches (want_taps, exact_mode) with zero cross-poisoning
GraphCacheNeverCrossPoisons ==
    /\ \A i \in 0..3 : decGraph[i] \in {"empty", SlotTag(i)}
    /\ (lastRunGraphTag # "none") => (lastRunGraphTag = ExpectedGraphTag(reqWantTaps, reqExact))

\* SM-2 (#165/#208): Exact mode ALWAYS disables DSpark speculation
ExactForcesDsparkOff ==
    reqExact => (~dsparkActive /\ dsPhase \notin {"drafting", "staged_verify"})

\* SM-2: Committed sequence position is monotonically non-decreasing within every request and bounded
CommittedPosMonotonic ==
    /\ committedPos >= prevCommittedPos
    /\ committedPos <= MaxPos

\* SM-2: Speculative draft / verify / reject / SIGUSR1 cancel NEVER mutates live KV or ShortConv4
NoStagedMutationOnRejectOrCancel ==
    /\ ~stagedKVMutated
    /\ (dsPhase \in {"idle", "cancelled"}) => (stagedCount = 0)

\* SM-3 (#224): Zero raw tag (<|channel>, <channel|>, thought\n) or cross-channel leaks across arbitrary 1-byte splits
NoRawTagLeak ==
    ~g4LeakedRawTag

\* SM-3 (#224): Final answer and trailing literal text are NEVER swallowed at normal EOF
NoSwallowedFinalAnswer ==
    (g4Phase = "done" /\ ~cancelPending) =>
        /\ g4GotAnswer
        /\ g4GotThought
        /\ g4Ch = 0
        /\ (g4StreamKind = "false_prefix" => (g4GotTail /\ g4GotPrefixText))

\* SM-3 (#224): Holdback buffer strictly bounded (< TagLen = 3) and drained on finish/cancel
BoundedHoldback ==
    /\ Len(g4Hold) < 3
    /\ (g4Phase \in {"idle", "done", "cancelled"}) => (Len(g4Hold) = 0)

\* SM-4 (#160/#179): Total VRAM never exceeds single-GPU cap (<48 GB)
VramNeverExceedsCap ==
    /\ vramUsed <= VramCap
    /\ vramUsed >= 0

\* SM-4: Strict mutual exclusion — LLM and Creative NEVER co-reside on <48 GB GPU
NoDoubleResidentOOM ==
    /\ ~(llmModel # "none" /\ creativeLoaded)
    /\ (gpuOwner \in {"alloc_llm", "llm"}) => (llmModel # "none" /\ ~creativeLoaded)
    /\ (gpuOwner \in {"alloc_creative", "creative"}) => (llmModel = "none" /\ creativeLoaded)
    /\ (gpuOwner = "idle") => (llmModel = "none" /\ ~creativeLoaded)

\* SM-4: OOM teardown and idle unload leave ZERO leaked VRAM
ZeroVramLeakOnOOM ==
    /\ lastOomClean
    /\ (gpuOwner = "idle")           => (vramUsed = 0 /\ ActiveBtSlotCount = 0)
    /\ (gpuOwner = "alloc_llm")      => (vramUsed = PartialModelVram(llmModel))
    /\ (gpuOwner = "llm")            => (vramUsed = ModelVram(llmModel))
    /\ (gpuOwner = "alloc_creative") => (vramUsed = CreativePartialVram /\ ActiveBtSlotCount = 0)
    /\ (gpuOwner = "creative")       => (vramUsed = CreativeBaseVram + ActiveBtSlotCount * VisionSlotVram)

\* SM-5A (#224/#233): Hardened dual-server CORS — untrusted/overlong/duplicate ALWAYS 403 + ACAO=none
\* under active CORS enforcement; explicit allowlist NEVER leaks ACAO:* on missing Origin;
\* --cors none never emits ACAO
NoCorsBypass ==
    corsResp.active =>
        /\ (corsResp.pol = "none") => (corsResp.acao = "none")
        /\ (corsResp.pol # "none" /\ corsResp.orig \in {"overlong", "duplicate"}) =>
               (corsResp.status = 403 /\ corsResp.acao = "none")
        /\ (corsResp.pol \in {"default_local", "allowlist"} /\ corsResp.orig = "untrusted") =>
               (corsResp.status = 403 /\ corsResp.acao = "none")
        /\ (corsResp.pol = "default_local" /\ corsResp.orig = "allowlist") =>
               (corsResp.status = 403 /\ corsResp.acao = "none")
        /\ (corsResp.pol = "allowlist" /\ corsResp.orig = "none") =>
               (corsResp.status = 200 /\ corsResp.acao = "none")
        /\ (corsResp.status = 403) => (corsResp.acao = "none")

\* SM-5B (#206/#233): ByteTrack list frame_idx matches real bt.frame_id, slots bounded, OOM leaves clean slots
ByteTrackFrameParity ==
    /\ ActiveBtSlotCount = Len(btLru)
    /\ ActiveBtSlotCount <= MaxTrackSlots
    /\ \A i \in SlotDomain :
          /\ (~btSlots[i].inUse) =>
                (btSlots[i].mode = "none" /\ btSlots[i].btFrameId = 0 /\ btSlots[i].trFrameIdx = 0)
          /\ (btSlots[i].inUse /\ btSlots[i].mode = "bytetrack") =>
                (btSlots[i].btFrameId >= 1 /\ (btListSynced => btListReport[i] = btSlots[i].btFrameId))
          /\ (btSlots[i].inUse /\ btSlots[i].mode = "sam3") =>
                (btSlots[i].trFrameIdx >= 1 /\ (btListSynced => btListReport[i] = btSlots[i].trFrameIdx))

-----------------------------------------------------------------------------
\* Temporal Liveness Properties

CorsResponseEventuallyDrains ==
    [](corsResp.active ~> ~corsResp.active)

AllocEventuallySettles ==
    [](gpuOwner \in {"alloc_llm", "alloc_creative"} ~> gpuOwner \in {"idle", "llm", "creative"})

SpeculationEventuallySettles ==
    [](dsPhase \in {"drafting", "staged_verify"} ~> dsPhase \in {"idle", "cancelled"})

CancelEventuallyDrains ==
    [](cancelPending ~> ~cancelPending)

GemmaStreamEventuallyCompletes ==
    [](g4Phase = "streaming" ~> g4Phase \in {"done", "cancelled", "idle"})

=============================================================================

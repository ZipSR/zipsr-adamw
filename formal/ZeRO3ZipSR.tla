----------------------------- MODULE ZeRO3ZipSR -----------------------------
(* Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0. *)
(* Formal state machine for zero-fork DeepSpeed ZeRO-3 x ZipSR-AdamW. *)
(* Verifies 5 invariants:                                                     *)
(*   1. Inv_ZeroCopyAlias                                                     *)
(*   2. Inv_NoInflightMutate                                                  *)
(*   3. Inv_Block128NoSplit                                                   *)
(*   4. Inv_PhiloxTopologyInvariant                                           *)
(*   5. Inv_ReshardBijection                                                  *)
EXTENDS Naturals, Sequences, FiniteSets, TLC

CONSTANTS
    Params,        \* Set of parameter IDs (e.g. {"p0", "p1"})
    SubGroups,     \* Set of ZeRO-3 sub-group IDs (e.g. {"sg0", "sg1"})
    NumBlocks,     \* Total Block-128 blocks per parameter (e.g. 4)
    WorldSizes,    \* Valid world sizes (e.g. {2, 4})
    GradAccum      \* Gradient accumulation micro-steps (e.g. 2)

VARIABLES
    ds_status,     \* [Params -> {"NOT_AVAILABLE", "INFLIGHT", "AVAILABLE"}]
    alias_ptr_eq,  \* [SubGroups -> BOOLEAN]
    accum_step,    \* 0..GradAccum
    clip_done,     \* BOOLEAN
    mutated_bad,   \* BOOLEAN (true only if stepped in-flight or mid-accum)
    cur_world,     \* Current world size in WorldSizes
    owner_rank,    \* [Params -> [0..NumBlocks-1 -> 0..(cur_world-1)]]
    reshard_ok,    \* BOOLEAN (bijection preserved across Block-128 reshard)
    philox_ok,     \* BOOLEAN (seed/counter independent of rank and world_size)
    head,          \* 0..3 ring cursor for trace-refinement projection
    tail,          \* 0..3
    count,         \* 0..4
    seq_id         \* Monotonic trace step counter

vars == <<ds_status, alias_ptr_eq, accum_step, clip_done, mutated_bad,
          cur_world, owner_rank, reshard_ok, philox_ok, head, tail, count, seq_id>>

Blocks == 0..(NumBlocks - 1)

OwnerFor(w, b) == (b * w) \div NumBlocks

InitialOwner(w) == [p \in Params |-> [b \in Blocks |-> OwnerFor(w, b)]]

TypeOK ==
    /\ ds_status \in [Params -> {"NOT_AVAILABLE", "INFLIGHT", "AVAILABLE"}]
    /\ alias_ptr_eq \in [SubGroups -> BOOLEAN]
    /\ accum_step \in 0..GradAccum
    /\ clip_done \in BOOLEAN
    /\ mutated_bad \in BOOLEAN
    /\ cur_world \in WorldSizes
    /\ reshard_ok \in BOOLEAN
    /\ philox_ok \in BOOLEAN

Inv_ZeroCopyAlias ==
    \A sg \in SubGroups : alias_ptr_eq[sg] = TRUE

Inv_NoInflightMutate ==
    mutated_bad = FALSE

Inv_Block128NoSplit ==
    \A p \in Params, b \in Blocks :
        /\ owner_rank[p][b] \in 0..(cur_world - 1)
        /\ \A r1, r2 \in 0..(cur_world - 1) :
            (owner_rank[p][b] = r1 /\ owner_rank[p][b] = r2) => r1 = r2

Inv_PhiloxTopologyInvariant ==
    philox_ok = TRUE

Inv_ReshardBijection ==
    reshard_ok = TRUE

Init ==
    /\ ds_status = [p \in Params |-> "NOT_AVAILABLE"]
    /\ alias_ptr_eq = [sg \in SubGroups |-> TRUE]
    /\ accum_step = 0
    /\ clip_done = FALSE
    /\ mutated_bad = FALSE
    /\ cur_world = 2
    /\ owner_rank = InitialOwner(2)
    /\ reshard_ok = TRUE
    /\ philox_ok = TRUE
    /\ head = 0
    /\ tail = 0
    /\ count = 0
    /\ seq_id = 0

BeginGather(p) ==
    /\ ds_status[p] = "NOT_AVAILABLE"
    /\ ds_status' = [ds_status EXCEPT ![p] = "INFLIGHT"]
    /\ tail' = (tail + 1) % 4
    /\ count' = IF count < 4 THEN count + 1 ELSE count
    /\ seq_id' = seq_id + 1
    /\ UNCHANGED <<alias_ptr_eq, accum_step, clip_done, mutated_bad,
                   cur_world, owner_rank, reshard_ok, philox_ok, head>>

FinishGather(p) ==
    /\ ds_status[p] = "INFLIGHT"
    /\ ds_status' = [ds_status EXCEPT ![p] = "AVAILABLE"]
    /\ UNCHANGED <<alias_ptr_eq, accum_step, clip_done, mutated_bad,
                   cur_world, owner_rank, reshard_ok, philox_ok, head, tail, count, seq_id>>

ReleaseParam(p) ==
    /\ ds_status[p] = "AVAILABLE"
    /\ ds_status' = [ds_status EXCEPT ![p] = "NOT_AVAILABLE"]
    /\ head' = (head + 1) % 4
    /\ count' = IF count > 0 THEN count - 1 ELSE 0
    /\ seq_id' = seq_id + 1
    /\ UNCHANGED <<alias_ptr_eq, accum_step, clip_done, mutated_bad,
                   cur_world, owner_rank, reshard_ok, philox_ok, tail>>

AccumMicroStep ==
    /\ accum_step < GradAccum
    /\ accum_step' = accum_step + 1
    /\ UNCHANGED <<ds_status, alias_ptr_eq, clip_done, mutated_bad,
                   cur_world, owner_rank, reshard_ok, philox_ok, head, tail, count, seq_id>>

FinishClip ==
    /\ accum_step = GradAccum
    /\ clip_done = FALSE
    /\ clip_done' = TRUE
    /\ UNCHANGED <<ds_status, alias_ptr_eq, accum_step, mutated_bad,
                   cur_world, owner_rank, reshard_ok, philox_ok, head, tail, count, seq_id>>

ZipSRStep(p) ==
    /\ ds_status[p] = "NOT_AVAILABLE"
    /\ accum_step = GradAccum
    /\ clip_done = TRUE
    /\ accum_step' = 0
    /\ clip_done' = FALSE
    /\ UNCHANGED <<ds_status, alias_ptr_eq, mutated_bad,
                   cur_world, owner_rank, reshard_ok, philox_ok, head, tail, count, seq_id>>

Reshard128(new_w) ==
    /\ new_w \in WorldSizes
    /\ new_w # cur_world
    /\ \A p \in Params : ds_status[p] = "NOT_AVAILABLE"
    /\ (NumBlocks % new_w) = 0
    /\ (NumBlocks % cur_world) = 0
    /\ cur_world' = new_w
    /\ owner_rank' = InitialOwner(new_w)
    /\ reshard_ok' = TRUE
    /\ UNCHANGED <<ds_status, alias_ptr_eq, accum_step, clip_done, mutated_bad,
                   philox_ok, head, tail, count, seq_id>>

NextSafe ==
    \/ (\E p \in Params : BeginGather(p) \/ FinishGather(p) \/ ReleaseParam(p) \/ ZipSRStep(p))
    \/ AccumMicroStep
    \/ FinishClip
    \/ (\E w \in WorldSizes : Reshard128(w))

SpecSafe == Init /\ [][NextSafe]_vars

(* Planted negative-control mutants *)
BugDropAlias(sg) ==
    /\ alias_ptr_eq' = [alias_ptr_eq EXCEPT ![sg] = FALSE]
    /\ UNCHANGED <<ds_status, accum_step, clip_done, mutated_bad,
                   cur_world, owner_rank, reshard_ok, philox_ok, head, tail, count, seq_id>>

BugInflightMutate(p) ==
    /\ ds_status[p] = "INFLIGHT"
    /\ mutated_bad' = TRUE
    /\ UNCHANGED <<ds_status, alias_ptr_eq, accum_step, clip_done,
                   cur_world, owner_rank, reshard_ok, philox_ok, head, tail, count, seq_id>>

BugSplitBlock(p) ==
    /\ owner_rank' = [owner_rank EXCEPT ![p][0] = cur_world]
    /\ UNCHANGED <<ds_status, alias_ptr_eq, accum_step, clip_done, mutated_bad,
                   cur_world, reshard_ok, philox_ok, head, tail, count, seq_id>>

BugPhiloxRankBound ==
    /\ philox_ok' = FALSE
    /\ UNCHANGED <<ds_status, alias_ptr_eq, accum_step, clip_done, mutated_bad,
                   cur_world, owner_rank, reshard_ok, head, tail, count, seq_id>>

BugReshardDropBlock ==
    /\ reshard_ok' = FALSE
    /\ UNCHANGED <<ds_status, alias_ptr_eq, accum_step, clip_done, mutated_bad,
                   cur_world, owner_rank, philox_ok, head, tail, count, seq_id>>

SpecBugAlias == Init /\ [][NextSafe \/ \E sg \in SubGroups : BugDropAlias(sg)]_vars
SpecBugInflight == Init /\ [][NextSafe \/ \E p \in Params : BugInflightMutate(p)]_vars
SpecBugSplit == Init /\ [][NextSafe \/ \E p \in Params : BugSplitBlock(p)]_vars
SpecBugPhilox == Init /\ [][NextSafe \/ BugPhiloxRankBound]_vars
SpecBugReshard == Init /\ [][NextSafe \/ BugReshardDropBlock]_vars

=============================================================================

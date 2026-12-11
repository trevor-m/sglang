"""DSpark static greedy verify: the accept and its bookkeeping in one launch
(SGLANG_DSPARK_FUSED_ACCEPT_TAIL), one program per request row.

Per row, from the target's argmax ids: the leading draft matches and the bonus
(AcceptGreedy; ``bonus_parts`` replaces the bonus with the in-graph simulated
bonus's per-split maxima reduced here),
the simulated correct length override (build_block_accept), accept / new seq lens and
a zero cap trim (FinalizeAcceptLens), the output tokens (BuildOutTokens), and the
gated commit lengths the static epilogue's draft-KV commit reads. Every output equals
the separate ops' bit for bit. With a simulated length and ``bonus_parts`` the argmax
ids are not read.

The static epilogue's per-row bookkeeping after the accept can ride in the same launch
(``fold``, :class:`TailFold`), each part bit for bit the op it replaces: the FutureMap
slot scatters and block accept lengths (DSpark post fold), the engram history commit
(``engram_commit_history`` gated on live rows), and the deferred draft-KV store's
staging (``stage_commit``: write locations, positions, state slots and the gated commit
lengths with zeros past the batch). Each separate op is a launch and a programmatic
edge on the verify graph's critical path between the accept and the graph's end.

A sampled static step (``sampled``, :class:`SampledAccept`) takes its lengths, cap
trims and bonus from block-wise rejection's state before its insert kernel instead of
the argmax ids: the tail does the insert (the capped length's bonus, else the
resample's argmax over its per-block maxima) and advances the noise counter, bit for
bit ``blockwise_rejection``'s ``_insert_kernel``, then the same bookkeeping; the block
accept lengths are commit + cap trim (build_accept_outs).
"""

from __future__ import annotations

from typing import Optional

import msgspec
import torch
import triton
import triton.language as tl

from sglang.kernels.ops.speculative.dspark.dispatch import inputs_on_cuda
from sglang.kernels.ops.speculative.dspark.simulated_bonus import (
    simulated_bonus_select_partials,
)


class SampledAccept(msgspec.Struct, frozen=True):
    """Block-wise rejection's state before its insert kernel, per request [bs]: the
    capped and raw accepted lengths and the cap trim, the resample's per-block Gumbel
    maxima and arguments [bs, blocks], and the draw counter the insert advances."""

    raw_len: torch.Tensor
    correct_len: torch.Tensor
    cap_trim_lens: torch.Tensor
    res_max: torch.Tensor
    res_arg: torch.Tensor
    counter: torch.Tensor


class TailFold(msgspec.Struct, frozen=True):
    """What the accept launch also writes (each part optional, None: not folded).

    ``relay_*``: FutureMap slot scatters at ``req_pool_indices`` (new seq lens, bonus).
    ``block_accept_lens_out``: commit + cap trim lengths (0 trim but for a sampled
    accept).
    ``history``: the engram history [slots, width] committed at ``req_pool_indices``,
    skipped for rows with verify length 0 or a zero gate.
    ``stage_*`` (needs the gated lengths): the deferred draft-KV staging; ``stage_loc`` /
    ``stage_pos`` [rows] copy the verify rows' ``cache_loc`` / ``positions``,
    ``stage_slot`` (optional) the request's ``req_pool_indices`` per verify row, and
    ``stage_lens`` [max_bs] the gated commit lengths, zero past the batch."""

    req_pool_indices: torch.Tensor
    relay_new_seq_lens: Optional[torch.Tensor] = None
    relay_output_tokens: Optional[torch.Tensor] = None
    block_accept_lens_out: Optional[torch.Tensor] = None
    history: Optional[torch.Tensor] = None
    cache_loc: Optional[torch.Tensor] = None
    positions: Optional[torch.Tensor] = None
    stage_loc: Optional[torch.Tensor] = None
    stage_pos: Optional[torch.Tensor] = None
    stage_slot: Optional[torch.Tensor] = None
    stage_lens: Optional[torch.Tensor] = None

    @property
    def relay(self) -> bool:
        return self.relay_new_seq_lens is not None

    @property
    def stage(self) -> bool:
        return self.stage_lens is not None


@triton.jit
def _static_accept_tail_kernel(
    candidates_ptr,
    target_ptr,
    seq_lens_ptr,
    verify_lens_ptr,
    gate_ptr,
    sim_ptr,
    part_val_ptr,
    part_idx_ptr,
    correct_out_ptr,
    bonus_out_ptr,
    cap_trim_out_ptr,
    commit_out_ptr,
    new_seq_out_ptr,
    out_tokens_ptr,
    gated_out_ptr,
    rpi_ptr,
    relay_seq_ptr,
    relay_tok_ptr,
    block_accept_ptr,
    history_ptr,
    loc_ptr,
    pos_ptr,
    stage_loc_ptr,
    stage_pos_ptr,
    stage_slot_ptr,
    stage_lens_ptr,
    raw_len_ptr,
    capped_ptr,
    trim_ptr,
    res_max_ptr,
    res_arg_ptr,
    counter_ptr,
    bs,
    max_bs,
    cand_stride,
    out_tokens_stride,
    vocab,
    history_stride,
    T: tl.constexpr,
    BLOCK_T: tl.constexpr,
    NSPLIT: tl.constexpr,
    HAS_SIM: tl.constexpr,
    HAS_PARTS: tl.constexpr,
    NEED_TARGET: tl.constexpr,
    HAS_GATED: tl.constexpr,
    HAS_RELAY: tl.constexpr,
    HAS_BLOCK: tl.constexpr,
    HISTORY_WIDTH: tl.constexpr,
    BLOCK_H: tl.constexpr,
    HAS_STAGE: tl.constexpr,
    HAS_SLOT: tl.constexpr,
    NEED_SLOT: tl.constexpr,
    NEED_GATE: tl.constexpr,
    HAS_SAMPLED: tl.constexpr,
    NUM_BLOCKS: tl.constexpr,
    PADDED_BLOCKS: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    if row >= bs:
        # The launch covers the staging's max_bs rows: zero lengths past the batch.
        if HAS_STAGE:
            if row < max_bs:
                tl.store(stage_lens_ptr + row, 0)
        return
    offs = tl.arange(0, BLOCK_T)
    in_t = offs < T
    gamma = T - 1
    in_draft = offs < gamma
    drafts = tl.load(
        candidates_ptr + row * cand_stride + 1 + offs, mask=in_draft, other=-1
    )
    if HAS_SAMPLED:
        # blockwise_rejection's _insert_kernel: the capped length's bonus.
        num_correct = tl.load(capped_ptr + row)
        raw = tl.load(raw_len_ptr + row)
        if num_correct < raw:
            # Capped by the verify budget: the bonus is the accepted draft after the cap.
            sampled_bonus = tl.load(
                candidates_ptr + row * cand_stride + num_correct + 1
            ).to(tl.int64)
        else:
            blocks = tl.arange(0, PADDED_BLOCKS)
            local_max = tl.load(
                res_max_ptr + row * NUM_BLOCKS + blocks,
                mask=blocks < NUM_BLOCKS,
                other=float("-inf"),
            )
            # NaN would make argmax land in the padded tail.
            local_max = tl.where(local_max != local_max, float("-inf"), local_max)
            best = tl.argmax(local_max, axis=0)
            sampled_bonus = tl.load(res_arg_ptr + row * NUM_BLOCKS + best)
        if row == 0:
            # The rejection's other kernels have read the counter (stream order).
            tl.store(counter_ptr, tl.load(counter_ptr) + 1)
    elif NEED_TARGET:
        targets = tl.load(target_ptr + row * T + offs, mask=in_draft, other=-2)
        eq = (drafts == targets) & in_draft
        num_correct = tl.min(tl.where(eq, BLOCK_T, offs), 0)
    if HAS_SIM:
        correct = tl.load(sim_ptr).to(tl.int32)
    else:
        correct = num_correct.to(tl.int32)
    if HAS_PARTS:
        # _simulated_bonus_row_select_kernel's reduction.
        s = tl.arange(0, NSPLIT)
        val = tl.load(part_val_ptr + row * NSPLIT + s)
        idx = tl.load(part_idx_ptr + row * NSPLIT + s)
        top = tl.max(val, axis=0)
        bonus = tl.min(tl.where(val == top, idx, vocab), axis=0).to(tl.int64)
    elif HAS_SAMPLED:
        bonus = sampled_bonus
    else:
        bonus = tl.load(target_ptr + row * T + correct).to(tl.int64)
    commit = correct + 1
    new_seq = tl.load(seq_lens_ptr + row) + commit
    cap_trim = 0
    if HAS_SAMPLED:
        cap_trim = tl.load(trim_ptr + row).to(tl.int32)
    tl.store(correct_out_ptr + row, correct)
    tl.store(bonus_out_ptr + row, bonus)
    tl.store(cap_trim_out_ptr + row, cap_trim)
    tl.store(commit_out_ptr + row, commit)
    tl.store(new_seq_out_ptr + row, new_seq)
    token = tl.where(
        offs == correct, bonus, tl.where(offs < correct, drafts.to(tl.int64), 0)
    )
    tl.store(out_tokens_ptr + row * out_tokens_stride + offs, token, mask=in_t)
    if NEED_SLOT:
        slot = tl.load(rpi_ptr + row).to(tl.int64)
    if HAS_RELAY:
        tl.store(relay_seq_ptr + slot, new_seq.to(relay_seq_ptr.dtype.element_ty))
        tl.store(relay_tok_ptr + slot, bonus.to(relay_tok_ptr.dtype.element_ty))
    if HAS_BLOCK:
        tl.store(
            block_accept_ptr + row,
            (commit + cap_trim).to(block_accept_ptr.dtype.element_ty),
        )
    if NEED_GATE:
        verify_len = tl.load(verify_lens_ptr + row)
        gate = tl.load(gate_ptr)
    if HISTORY_WIDTH > 0:
        # engram_commit_history (gated on live rows): shift the row's history left by
        # the commit length and append the verify ids.
        if (verify_len != 0) & (gate != 0):
            col = tl.arange(0, BLOCK_H)
            source_col = commit + col
            valid = col < HISTORY_WIDTH
            old = tl.load(
                history_ptr + slot * history_stride + source_col,
                mask=valid & (source_col < HISTORY_WIDTH),
                other=0,
            )
            new = tl.load(
                candidates_ptr + row * cand_stride + source_col - HISTORY_WIDTH,
                mask=valid & (source_col >= HISTORY_WIDTH),
                other=0,
            )
            values = tl.where(source_col < HISTORY_WIDTH, old, new)
            # Every lane reads the old row before any lane overwrites it.
            tl.debug_barrier()
            tl.store(
                history_ptr + slot * history_stride + col,
                values.to(history_ptr.dtype.element_ty),
                mask=valid,
            )
    if HAS_GATED:
        gated = tl.minimum(commit, verify_len.to(tl.int32)) * gate
        tl.store(gated_out_ptr + row, gated)
        if HAS_STAGE:
            # stage_commit: the verify rows' write locations, positions, state slots.
            flat = row * T + offs
            loc = tl.load(loc_ptr + flat, mask=in_t)
            tl.store(stage_loc_ptr + flat, loc.to(stage_loc_ptr.dtype.element_ty), in_t)
            pos = tl.load(pos_ptr + flat, mask=in_t)
            tl.store(stage_pos_ptr + flat, pos.to(stage_pos_ptr.dtype.element_ty), in_t)
            if HAS_SLOT:
                tl.store(
                    stage_slot_ptr + flat,
                    tl.full([BLOCK_T], 0, tl.int64) + slot,
                    in_t,
                )
            tl.store(stage_lens_ptr + row, gated.to(stage_lens_ptr.dtype.element_ty))


def static_accept_tail(
    *,
    candidates: torch.Tensor,
    target_predict: torch.Tensor,
    seq_lens: torch.Tensor,
    verify_lens: torch.Tensor,
    gate: torch.Tensor,
    num_correct_drafts_out: torch.Tensor,
    bonus_out: torch.Tensor,
    cap_trim_lens_out: torch.Tensor,
    accept_lens_out: torch.Tensor,
    new_seq_lens_out: torch.Tensor,
    out_tokens_out: torch.Tensor,
    simulated_num_correct_drafts: Optional[torch.Tensor] = None,
    bonus_parts: Optional[tuple[torch.Tensor, torch.Tensor, int]] = None,
    gated_commit_lens_out: Optional[torch.Tensor] = None,
    fold: Optional[TailFold] = None,
    sampled: Optional[SampledAccept] = None,
) -> None:
    """``candidates`` [bs, T] (anchor + drafts), ``target_predict`` [bs * T] argmax ids
    (unread with ``sampled``), ``bonus_parts`` (part_val [bs, NSPLIT], part_idx, vocab);
    outputs go to rows [:bs]; ``fold``: the bookkeeping the same launch writes (the
    staging needs the gated lengths); ``sampled``: block-wise rejection's state before
    its insert, which this launch does."""
    fn = (
        _static_accept_tail_triton
        if inputs_on_cuda(candidates)
        else static_accept_tail_torch
    )
    fn(
        candidates=candidates,
        target_predict=target_predict,
        seq_lens=seq_lens,
        verify_lens=verify_lens,
        gate=gate,
        num_correct_drafts_out=num_correct_drafts_out,
        bonus_out=bonus_out,
        cap_trim_lens_out=cap_trim_lens_out,
        accept_lens_out=accept_lens_out,
        new_seq_lens_out=new_seq_lens_out,
        out_tokens_out=out_tokens_out,
        simulated_num_correct_drafts=simulated_num_correct_drafts,
        bonus_parts=bonus_parts,
        gated_commit_lens_out=gated_commit_lens_out,
        fold=fold,
        sampled=sampled,
    )


def _static_accept_tail_triton(**kw) -> None:
    candidates = kw["candidates"]
    bs, T = candidates.shape
    assert candidates.stride(1) == 1 and kw["out_tokens_out"].stride(1) == 1
    dummy = kw["seq_lens"]
    sim, parts, gated = (
        kw["simulated_num_correct_drafts"],
        kw["bonus_parts"],
        kw["gated_commit_lens_out"],
    )
    fold = kw["fold"]
    relay = fold is not None and fold.relay
    block = fold is not None and fold.block_accept_lens_out is not None
    history = fold.history if fold is not None else None
    stage = fold is not None and fold.stage
    assert not stage or gated is not None, "the staging needs the gated lengths"
    if history is not None:
        assert history.stride(1) == 1
    width = history.shape[1] if history is not None else 0
    max_bs = fold.stage_lens.shape[0] if stage else bs
    has_slot = stage and fold.stage_slot is not None
    sampled = kw["sampled"]
    res_blocks = sampled.res_max.shape[1] if sampled is not None else 1
    _static_accept_tail_kernel[(max(bs, max_bs),)](
        candidates,
        kw["target_predict"],
        kw["seq_lens"],
        kw["verify_lens"],
        kw["gate"],
        sim if sim is not None else dummy,
        parts[0] if parts is not None else dummy,
        parts[1] if parts is not None else dummy,
        kw["num_correct_drafts_out"],
        kw["bonus_out"],
        kw["cap_trim_lens_out"],
        kw["accept_lens_out"],
        kw["new_seq_lens_out"],
        kw["out_tokens_out"],
        gated if gated is not None else dummy,
        fold.req_pool_indices if fold is not None else dummy,
        fold.relay_new_seq_lens if relay else dummy,
        fold.relay_output_tokens if relay else dummy,
        fold.block_accept_lens_out if block else dummy,
        history if history is not None else dummy,
        fold.cache_loc if stage else dummy,
        fold.positions if stage else dummy,
        fold.stage_loc if stage else dummy,
        fold.stage_pos if stage else dummy,
        fold.stage_slot if has_slot else dummy,
        fold.stage_lens if stage else dummy,
        sampled.raw_len if sampled is not None else dummy,
        sampled.correct_len if sampled is not None else dummy,
        sampled.cap_trim_lens if sampled is not None else dummy,
        sampled.res_max if sampled is not None else dummy,
        sampled.res_arg if sampled is not None else dummy,
        sampled.counter if sampled is not None else dummy,
        bs,
        max_bs,
        candidates.stride(0),
        kw["out_tokens_out"].stride(0),
        parts[2] if parts is not None else 0,
        history.stride(0) if history is not None else 0,
        T=T,
        BLOCK_T=triton.next_power_of_2(T),
        NSPLIT=parts[0].shape[1] if parts is not None else 1,
        HAS_SIM=sim is not None,
        HAS_PARTS=parts is not None,
        # The argmax ids only decide a length or bonus nothing else supplies.
        NEED_TARGET=sampled is None and (sim is None or parts is None),
        HAS_GATED=gated is not None,
        HAS_RELAY=relay,
        HAS_BLOCK=block,
        HISTORY_WIDTH=width,
        BLOCK_H=triton.next_power_of_2(max(width, 1)),
        HAS_STAGE=stage,
        HAS_SLOT=has_slot,
        NEED_SLOT=relay or width > 0 or has_slot,
        NEED_GATE=gated is not None or width > 0,
        HAS_SAMPLED=sampled is not None,
        NUM_BLOCKS=res_blocks,
        PADDED_BLOCKS=triton.next_power_of_2(res_blocks),
        num_warps=4,
    )


def static_accept_tail_torch(
    *,
    candidates: torch.Tensor,
    target_predict: torch.Tensor,
    seq_lens: torch.Tensor,
    verify_lens: torch.Tensor,
    gate: torch.Tensor,
    num_correct_drafts_out: torch.Tensor,
    bonus_out: torch.Tensor,
    cap_trim_lens_out: torch.Tensor,
    accept_lens_out: torch.Tensor,
    new_seq_lens_out: torch.Tensor,
    out_tokens_out: torch.Tensor,
    simulated_num_correct_drafts: Optional[torch.Tensor] = None,
    bonus_parts: Optional[tuple[torch.Tensor, torch.Tensor, int]] = None,
    gated_commit_lens_out: Optional[torch.Tensor] = None,
    fold: Optional[TailFold] = None,
    sampled: Optional[SampledAccept] = None,
) -> None:
    """Reference: the same outputs from per-row torch ops (CPU or GPU), the folded
    bookkeeping as the separate ops it replaces."""
    bs, T = candidates.shape
    gamma = T - 1
    rows = torch.arange(bs, device=candidates.device)
    if sampled is not None:
        num_correct = sampled.correct_len[:bs].to(torch.int32)
        capped_bonus = candidates.gather(
            1, (num_correct.long() + 1).clamp_max(gamma).unsqueeze(-1)
        ).squeeze(-1)
        res_max = torch.nan_to_num(sampled.res_max[:bs], nan=float("-inf"))
        resampled = (
            sampled.res_arg[:bs]
            .gather(1, res_max.argmax(dim=1, keepdim=True))
            .squeeze(-1)
        )
        sampled_bonus = torch.where(
            num_correct < sampled.raw_len[:bs], capped_bonus.to(torch.int64), resampled
        )
        sampled.counter.add_(1)
    else:
        target = target_predict.view(bs, T)
        matches = (candidates[:, 1:] == target[:, :gamma]).to(torch.int32)
        num_correct = matches.cumprod(dim=1).sum(dim=1).to(torch.int32)
    if simulated_num_correct_drafts is not None:
        correct = simulated_num_correct_drafts.repeat(bs).to(torch.int32)
    else:
        correct = num_correct
    if bonus_parts is not None:
        part_val, part_idx, vocab = bonus_parts
        bonus = simulated_bonus_select_partials(
            part_val=part_val[:bs], part_idx=part_idx[:bs], vocab=vocab
        )
    elif sampled is not None:
        bonus = sampled_bonus
    else:
        bonus = target[rows, correct.long()].to(torch.int64)
    accept = correct + 1
    new_seq = seq_lens[:bs] + accept.to(seq_lens.dtype)
    num_correct_drafts_out[:bs].copy_(correct)
    bonus_out[:bs].copy_(bonus)
    if sampled is not None:
        cap_trim_lens_out[:bs].copy_(sampled.cap_trim_lens[:bs])
    else:
        cap_trim_lens_out[:bs].zero_()
    accept_lens_out[:bs].copy_(accept)
    new_seq_lens_out[:bs].copy_(new_seq)
    tokens = torch.zeros((bs, T), dtype=torch.int64, device=candidates.device)
    keep = torch.arange(gamma, device=candidates.device)[None, :] < correct[:, None]
    tokens[:, :gamma] = torch.where(keep, candidates[:, 1:].to(torch.int64), 0)
    tokens.scatter_(1, correct.long()[:, None], bonus[:, None])
    out_tokens_out[:bs].copy_(tokens)
    gated = None
    if gated_commit_lens_out is not None:
        gated = torch.minimum(accept, verify_lens[:bs].to(torch.int32)) * gate
        gated_commit_lens_out[:bs].copy_(gated)
    if fold is None:
        return
    rpi = fold.req_pool_indices[:bs]
    if fold.relay:
        slots = rpi.to(torch.int64)
        fold.relay_new_seq_lens[slots] = new_seq_lens_out[:bs].to(
            fold.relay_new_seq_lens.dtype
        )
        fold.relay_output_tokens[slots] = bonus_out[:bs].to(
            fold.relay_output_tokens.dtype
        )
    if fold.block_accept_lens_out is not None:
        fold.block_accept_lens_out[:bs].copy_(
            accept_lens_out[:bs] + cap_trim_lens_out[:bs]
        )
    if fold.history is not None and fold.history.shape[1] > 0:
        from sglang.kernels.ops.embeddings.engram_hash import engram_commit_history

        engram_commit_history(
            fold.history,
            candidates,
            rpi,
            accept_lens_out[:bs],
            live_rows=verify_lens[:bs],
            gate=gate,
        )
    if fold.stage:
        assert gated is not None, "the staging needs the gated lengths"
        n = bs * T
        fold.stage_loc[:n].copy_(fold.cache_loc[:n])
        fold.stage_pos[:n].copy_(fold.positions[:n])
        if fold.stage_slot is not None:
            fold.stage_slot[:n].copy_(rpi.view(-1, 1).expand(bs, T).reshape(-1))
        fold.stage_lens[:bs].copy_(gated)
        fold.stage_lens[bs:].zero_()

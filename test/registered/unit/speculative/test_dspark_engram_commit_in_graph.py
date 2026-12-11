"""SGLANG_OPT_DSV41_POST_FORWARD_CUDA_GRAPH: the static verify epilogue records the
engram history commit, gated per row, and reports it only when it was captured."""

import sys
from types import SimpleNamespace

import msgspec
import pytest
import torch

from sglang.kernels.ops.embeddings import engram_hash
from sglang.srt.speculative.dspark_components import dspark_verify
from sglang.srt.speculative.dspark_components.dspark_deferred_draft_kv import (
    DeferredDraftKVStore,
)
from sglang.test.ci.ci_register import (
    register_amd_ci,
    register_cpu_ci,
    register_cuda_ci,
)

register_cpu_ci(est_time=3, suite="base-a-test-cpu")
register_cuda_ci(est_time=10, stage="base-b", runner_config="1-gpu-small")
register_amd_ci(est_time=15, stage="base-b", runner_config="1-gpu-small-amd")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_gated_kernel_skips_dead_rows_and_closed_gate():
    from sglang.kernels.ops.embeddings.engram_hash import engram_commit_history

    dev = "cuda"
    history = torch.arange(4 * 3, dtype=torch.int32, device=dev).view(4, 3)
    tokens = torch.arange(100, 112, dtype=torch.int64, device=dev).view(2, 6)
    slots = torch.tensor([1, 3], device=dev)
    commit = torch.tensor([2, 4], dtype=torch.int32, device=dev)
    ungated = history.clone()
    engram_commit_history(ungated, tokens, slots, commit)

    gated = history.clone()
    live = torch.tensor([6, 0], device=dev)  # row 1 is a padded capture row
    gate = torch.ones(1, dtype=torch.int32, device=dev)
    engram_commit_history(gated, tokens, slots, commit, live_rows=live, gate=gate)
    assert torch.equal(gated[1], ungated[1])
    assert torch.equal(gated[3], history[3])

    closed = history.clone()
    engram_commit_history(
        closed, tokens, slots, commit, live_rows=torch.full_like(live, 6), gate=gate * 0
    )
    assert torch.equal(closed, history)


def _commit_reference(history, tokens, slots, commit, live_rows, gate):
    """Anchor + accepted drafts into each live row's history (gate open)."""
    if int(gate[0]) == 0:
        return
    n = history.shape[1]
    for r in range(slots.numel()):
        if int(live_rows[r]) == 0:
            continue
        s = int(slots[r])
        window = torch.cat([history[s], tokens[r].to(history.dtype)])
        c = int(commit[r])
        history[s] = window[c : c + n]


def _epilogue_for_accept(*, fused, bs, stride, history):
    epi = dspark_verify.DsparkVerifyEpilogue.__new__(dspark_verify.DsparkVerifyEpilogue)
    epi._draft_folds_static_commit_cache = False
    epi._folds_static_commit_cache = None
    z = lambda *shape, dtype: torch.zeros(*shape, dtype=dtype)
    epi.stride, epi.gamma, epi.max_bs = stride, stride - 1, bs
    epi.verify_lens_buf = torch.full((bs,), stride, dtype=torch.int64)
    epi.verify_lens_buf[-1] = 0  # a padded capture row
    epi.inject_gate_buf = torch.ones(1, dtype=torch.int32)
    epi.num_correct_drafts_buf = z(bs, dtype=torch.int64)
    epi.bonus_buf = z(bs, dtype=torch.int64)
    epi.cap_trim_lens_buf = z(bs, dtype=torch.int32)
    epi.accept_lens_buf = z(bs, dtype=torch.int32)
    epi.new_seq_lens_buf = z(bs, dtype=torch.int64)
    epi.out_tokens_buf = z(bs, stride, dtype=torch.int64)
    epi.gated_commit_lens_buf = z(bs, dtype=torch.int32)
    epi.block_accept_lens_buf = torch.full((bs,), -1, dtype=torch.int32)
    epi.simulated_num_correct_drafts = None
    epi.simulate_fold = False
    epi._fused_accept_tail = fused
    epi._accept_tail_bs = (1, 0)
    epi._accept_tail_logged = set()
    epi._tp_sync = SimpleNamespace(sync=lambda site, t: None, enabled=lambda s: False)
    epi.folds_engram_commit = False
    epi.static_io = {}
    epi._post_fold = False
    epi.future_relay = None
    epi.deferred_draft_kv = None  # as __init__ leaves it without a deferred draft KV
    # No fused-norm pool: the epilogue returns right after the engram commit.
    epi.commit_ctx = SimpleNamespace(
        resolve_engram_hasher=lambda: SimpleNamespace(history=history),
        resolve_pool=lambda: object(),
    )
    return epi


def test_engram_history_fused_accept_tail_matches_unfused(monkeypatch):
    """SGLANG_DSPARK_FUSED_ACCEPT_TAIL returns only gated lengths; the in-graph engram
    commit must still see the ungated ones, so both accepts leave the same history."""
    monkeypatch.setattr(dspark_verify, "engram_commit_history", _commit_reference)
    # The fused accept tail commits the history itself, through engram_hash's kernel.
    monkeypatch.setattr(engram_hash, "engram_commit_history", _commit_reference)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    bs, stride, vocab = 5, 6, 64
    g = torch.Generator().manual_seed(7)
    target = torch.randint(0, vocab, (bs, stride), generator=g)
    logits = torch.randn(bs * stride, vocab, generator=g)
    logits[torch.arange(bs * stride), target.reshape(-1)] += 100.0
    candidates = torch.empty(bs, stride, dtype=torch.int64)
    candidates[:, 0] = torch.randint(0, vocab, (bs,), generator=g)
    candidates[:, 1:] = target[:, :-1]
    for b, stop in enumerate([0, 2, 5, 3, 1]):  # first mismatch column per row
        if stop < stride - 1:
            candidates[b, 1 + stop] = (target[b, stop] + 1) % vocab
    fb = SimpleNamespace(
        batch_size=bs,
        input_ids=candidates.reshape(-1),
        seq_lens=torch.randint(10, 100, (bs,), generator=g),
        req_pool_indices=torch.tensor([4, 0, 6, 2, 1]),
        out_cache_loc=torch.zeros(bs * stride, dtype=torch.int64),
        positions=torch.zeros(bs * stride, dtype=torch.int64),
    )
    out = SimpleNamespace(next_token_logits=logits, hidden_states=None)
    base = torch.randint(0, vocab, (8, 3), generator=g, dtype=torch.int64)
    results = {}
    for fused in (False, True):
        history = base.clone()
        epi = _epilogue_for_accept(fused=fused, bs=bs, stride=stride, history=history)
        epi._static_epilogue(out, fb)
        results[fused] = (history, epi.block_accept_lens_buf.clone())
    assert torch.equal(results[True][0], results[False][0])
    assert not torch.equal(results[False][0], base)
    assert torch.equal(results[True][1], results[False][1])
    assert bool((results[True][1] > 0).all())


def _greedy_batch(bs, stride, vocab, seed):
    g = torch.Generator().manual_seed(seed)
    target = torch.randint(0, vocab, (bs, stride), generator=g)
    logits = torch.randn(bs * stride, vocab, generator=g)
    logits[torch.arange(bs * stride), target.reshape(-1)] += 100.0
    candidates = torch.empty(bs, stride, dtype=torch.int64)
    candidates[:, 0] = torch.randint(0, vocab, (bs,), generator=g)
    candidates[:, 1:] = target[:, :-1]
    for b, stop in enumerate([0, 2, 5, 3, 1][:bs]):  # first mismatch column per row
        if stop < stride - 1:
            candidates[b, 1 + stop] = (target[b, stop] + 1) % vocab
    rows = bs * stride
    return dspark_verify.StaticVerifyIO(
        candidates=candidates,
        logits=logits,
        hidden=torch.zeros(rows, 4),
        seq_lens=torch.randint(10, 100, (bs,), generator=g),
        req_pool_indices=torch.tensor([4, 0, 6, 2, 1][:bs]),
        out_cache_loc=torch.arange(rows, dtype=torch.int64) + 300,
        positions=torch.arange(rows, dtype=torch.int64) + 50,
    )


class _Counted:
    def __init__(self, fn):
        self.fn, self.calls = fn, 0

    def __call__(self, *args, **kwargs):
        self.calls += 1
        return self.fn(*args, **kwargs)


@pytest.mark.parametrize("post_fold", [False, True])
@pytest.mark.parametrize("ring", [None, 8])
def test_fused_accept_tail_folds_the_epilogue_bookkeeping(monkeypatch, ring, post_fold):
    """With the tail's fold, the FutureMap scatters, block accept lengths, engram
    history and deferred draft-KV staging equal what the separate ops write, and
    those ops do not run. Without the post fold neither path touches the relay."""
    monkeypatch.setattr(dspark_verify, "engram_commit_history", _commit_reference)
    monkeypatch.setattr(engram_hash, "engram_commit_history", _commit_reference)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    bs, stride, vocab, max_bs, pool = 5, 6, 64, 7, 9
    io = _greedy_batch(bs, stride, vocab, seed=11)
    base = torch.randint(0, vocab, (pool, 3), dtype=torch.int64)
    got = {}
    for fused in (False, True):
        history = base.clone()
        epi = _epilogue_for_accept(fused=fused, bs=bs, stride=stride, history=history)
        epi._folds_static_commit_cache = True
        epi._post_fold = post_fold
        epi.future_relay = SimpleNamespace(
            new_seq_lens=torch.full((pool,), -1, dtype=torch.int64),
            output_tokens=torch.full((pool,), -1, dtype=torch.int64),
        )
        injector = SimpleNamespace(swa_ring_size=ring)
        epi.commit_ctx.kv_injector = injector
        store = DeferredDraftKVStore(
            max_bs=max_bs, stride=stride, device="cpu", kv_injector=injector
        )
        store.commit_lens.fill_(9)  # stale lengths past the batch must be zeroed
        epi.deferred_draft_kv = store
        stage = store.stage = _Counted(store.stage)
        scatter = epi._scatter_future_relay = _Counted(epi._scatter_future_relay)
        epi.run_static(
            io,
            accept=epi._accept_static_greedy,
            gate=epi.inject_gate_buf,
            kv_projected=True,
        )
        separate_scatters = 1 if post_fold else 0
        assert (stage.calls, scatter.calls) == (
            (0, 0) if fused else (1, separate_scatters)
        )
        got[fused] = dict(
            history=history,
            relay_seq=epi.future_relay.new_seq_lens,
            relay_tok=epi.future_relay.output_tokens,
            block=epi.block_accept_lens_buf.clone(),
            loc=store.cache_loc,
            pos=store.positions,
            slot=store.state_slot,
            lens=store.commit_lens,
            with_slot=torch.tensor(store._with_state_slot),
            **msgspec.structs.asdict(epi.read_accept(bs)),
        )
    for name, ref in got[False].items():
        assert torch.equal(got[True][name], ref), name
    assert not torch.equal(got[True]["history"], base)
    assert bool((got[True]["lens"][bs:] == 0).all())
    assert bool(got[True]["with_slot"]) == (ring is not None)
    assert bool((got[True]["relay_seq"] >= 0).any()) == post_fold


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))

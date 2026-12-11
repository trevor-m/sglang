"""SGLANG_OPT_DSV41_SAMPLING_ACCEPT_GRAPH: the captured sampling accept must equal the
eager one at the same generator state, and greedy / ineligible steps never route to it."""

import contextlib
import sys
from functools import partial
from types import SimpleNamespace

import msgspec
import pytest
import torch

from sglang.srt.speculative.dspark_components import dspark_sampling_accept_graph as sag
from sglang.srt.speculative.dspark_components import (
    dspark_verify,
)
from sglang.srt.speculative.dspark_components.dspark_draft import DraftBlockResult
from sglang.srt.speculative.spec_tp_sync import SpecTpSync
from sglang.test.ci.ci_register import (
    register_amd_ci,
    register_cpu_ci,
    register_cuda_ci,
)

register_cpu_ci(est_time=10, suite="base-a-test-cpu")
register_cuda_ci(est_time=30, stage="base-b", runner_config="1-gpu-small")
register_amd_ci(est_time=20, stage="base-b", runner_config="1-gpu-small-amd")

STRIDE = 6
GAMMA = STRIDE - 1


def _tp_sync():
    sync = SpecTpSync.__new__(SpecTpSync)
    sync._sites = frozenset()
    return sync


# ---------------------------------------------------------------- GPU parity


def _gpu_case(
    *,
    bs,
    graph_bs,
    vocab,
    seed,
    fused_accept_tail=False,
    simulated_num_correct_drafts=None,
):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    dev = "cuda"
    target = torch.randn(graph_bs * STRIDE, vocab, device=dev, generator=gen) * 3
    step_logits = torch.randn(8, GAMMA, vocab, device=dev, generator=gen) * 3
    candidates = torch.randint(0, vocab, (graph_bs, STRIDE), device=dev, generator=gen)
    temps = torch.rand(8, device=dev, generator=gen) * 1.5 + 0.25
    io = dspark_verify.StaticVerifyIO(
        candidates=candidates,
        logits=target,
        hidden=torch.zeros(graph_bs * STRIDE, 8, device=dev),
        seq_lens=torch.randint(
            100, 200, (graph_bs,), device=dev, dtype=torch.int64, generator=gen
        ),
        req_pool_indices=torch.arange(graph_bs, device=dev),
        out_cache_loc=torch.zeros(graph_bs * STRIDE, dtype=torch.int64, device=dev),
        positions=torch.zeros(graph_bs * STRIDE, dtype=torch.int64, device=dev),
    )
    sampler = SimpleNamespace(
        greedy_draft=False,
        step_logits=step_logits,
        params=SimpleNamespace(
            temperatures=temps, greedy_mask=torch.zeros(8, dtype=torch.bool, device=dev)
        ),
    )
    epi = dspark_verify.DsparkVerifyEpilogue(
        max_bs=8,
        verify_num_draft_tokens=STRIDE,
        device=dev,
        tp_sync=_tp_sync(),
        fused_accept_tail=fused_accept_tail,
        simulated_num_correct_drafts=simulated_num_correct_drafts,
        vocab_size=vocab,
    )
    epi.static_io[graph_bs] = io
    epi.begin_static_step(bs, armed=False)
    return io, sampler, epi


def _eager_reference(io, sampler, bs, rejection_noise=None):
    """The worker's eager sampling accept on the live rows only."""
    cand = io.candidates[:bs]
    params = sampler.params
    block = DraftBlockResult(
        draft_tokens=cand[:, 1:],
        corrected_logits=sampler.step_logits[:bs],
        greedy_mask=params.greedy_mask[:bs],
        temperatures=params.temperatures[:bs],
        greedy_draft=False,
    )
    info = sag.GraphSamplingInfo(temperatures=params.temperatures[:bs].view(bs, 1))
    correct_len, bonus, trim = dspark_verify.accept_draft_tokens(
        candidates=cand,
        target_logits=io.logits[: bs * STRIDE],
        draft_block=block,
        sampling_info=info,
        draft_input=None,
        gamma=GAMMA,
        verify_num_draft_tokens=STRIDE,
        rejection_noise=rejection_noise,
    )
    return dspark_verify.build_block_accept(
        correct_len=correct_len,
        bonus=bonus,
        cap_trim_lens=trim,
        prefix_lens=io.seq_lens[:bs],
        draft_tokens=cand[:, 1:].contiguous(),
        gamma=GAMMA,
        verify_num_draft_tokens=STRIDE,
        tp_sync=_tp_sync(),
        sync_site=dspark_verify.SpecTpSyncSite.DSPARK_ACCEPT_SAMPLE,
    )


@contextlib.contextmanager
def _single_rank_capture():
    yield SimpleNamespace(stream=torch.cuda.Stream())


def _graph(epi, sampler, monkeypatch, rejection_noise=None):
    monkeypatch.setattr(sag, "graph_capture", _single_rank_capture)
    return sag.DsparkSamplingAcceptGraph(
        epilogue=epi,
        resolve_draft_sampler=lambda: sampler,
        tp_sync=_tp_sync(),
        block_verification=False,
        device="cuda",
        rejection_noise=rejection_noise,
    )


_FIELDS = (
    "num_correct_drafts",
    "bonus_tokens",
    "accept_lens",
    "new_seq_lens",
    "tokens",
)


def test_sim_bonus_partials_fork_after_the_stats_launch(monkeypatch):
    """Under SGLANG_SIMULATE_ACC_LEN the sampled tail launches the simulated-row bonus
    partials on a side stream right after the stats kernel's launch, ahead of the
    rejection and resample kernels, from a fork point recorded after the stats
    kernel, into buffers built with the epilogue; the forward stream joins it before
    the tail. Real acceptance builds and forks nothing."""
    bs, max_bs, vocab = 2, 4, 10000
    log = []

    class Stream:
        def __init__(self, name="side", device=None):
            self.name = name

        def wait_event(self, event):
            log.append((self.name, "wait", event.name))

        def wait_stream(self, other):
            log.append((self.name, "wait", other.name))

    current = [Stream("main")]

    class Event:
        name = "fork"

        def record(self):
            log.append((current[-1].name, "record", self.name))

    @contextlib.contextmanager
    def on_stream(stream):
        current.append(stream)
        yield
        current.pop()

    def launch(name):
        log.append((current[-1].name, name))

    def before_insert(*, after_stats=None, **_):
        launch("stats")
        if after_stats is not None:
            after_stats()
        launch("rejection")
        launch("resample")
        return "state"

    def partials(*, bs, out=None, **_):
        launch("partials")
        return out[0][:bs], out[1][:bs]

    tails = []

    def tail(*, bonus_parts, sampled, **_):
        assert sampled == "state"
        launch("tail")
        tails.append(bonus_parts)

    monkeypatch.setattr(torch.cuda, "Stream", Stream)
    monkeypatch.setattr(torch.cuda, "Event", Event)
    monkeypatch.setattr(torch.cuda, "stream", on_stream)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: current[-1])
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(
        dspark_verify, "blockwise_rejection_before_insert", before_insert
    )
    monkeypatch.setattr(dspark_verify, "simulated_bonus_partials_graph", partials)
    monkeypatch.setattr(dspark_verify, "static_accept_tail", tail)
    io = dspark_verify.StaticVerifyIO(
        candidates=torch.zeros((bs, STRIDE), dtype=torch.int64),
        logits=torch.zeros(bs * STRIDE, vocab),
        hidden=torch.zeros(bs * STRIDE, 4),
        seq_lens=torch.tensor([10, 20]),
        req_pool_indices=torch.arange(bs),
        out_cache_loc=None,
        positions=None,
    )
    sampler = SimpleNamespace(
        greedy_draft=True,
        step_logits=None,
        params=SimpleNamespace(temperatures=torch.ones(max_bs)),
    )

    def accept(simulated):
        epi = dspark_verify.DsparkVerifyEpilogue(
            max_bs=max_bs,
            verify_num_draft_tokens=STRIDE,
            device="cpu",
            tp_sync=_tp_sync(),
            simulated_num_correct_drafts=(
                torch.zeros((1,), dtype=torch.int32) if simulated else None
            ),
            fused_accept_tail=True,
            vocab_size=vocab,
        )
        for _ in range(2):
            log.clear()
            epi._accept_static_sampled(
                io,
                verify_lens=epi.verify_lens_buf[:bs],
                gate=torch.ones((1,), dtype=torch.int32),
                gated=False,
                draft_sampler=sampler,
                rejection_noise=None,
            )
            yield epi, list(log)

    for epi, steps in accept(simulated=True):
        assert steps == [
            ("main", "stats"),
            ("main", "record", "fork"),
            ("side", "wait", "fork"),
            ("side", "partials"),
            ("main", "rejection"),
            ("main", "resample"),
            ("main", "wait", "side"),
            ("main", "tail"),
        ]
    part_val, part_idx = epi._sim_parts
    assert part_val.shape == (
        max_bs,
        dspark_verify.simulated_bonus_partials_width(vocab),
    )
    assert part_val.dtype == torch.float32 and part_idx.dtype == torch.int32
    assert len(tails) == 2
    for got_val, got_idx, got_vocab in tails:
        assert got_val.data_ptr() == part_val.data_ptr() and got_val.shape[0] == bs
        assert got_idx.data_ptr() == part_idx.data_ptr() and got_vocab == vocab
    tails.clear()
    for epi, steps in accept(simulated=False):
        assert steps == [
            ("main", "stats"),
            ("main", "rejection"),
            ("main", "resample"),
            ("main", "tail"),
        ]
        assert epi._sim_parts_stream is None
    assert tails == [None, None]
    # Logits of another width than the buffers': the partials run in line.
    epi = dspark_verify.DsparkVerifyEpilogue(
        max_bs=max_bs,
        verify_num_draft_tokens=STRIDE,
        device="cpu",
        tp_sync=_tp_sync(),
        simulated_num_correct_drafts=torch.zeros((1,), dtype=torch.int32),
        vocab_size=vocab * 4,
    )
    assert not epi._sim_parts_fit(io.logits)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("bs", [1, 3, 8])
def test_replay_equals_eager_at_same_seed(monkeypatch, bs):
    # Same batch size as the graph, so the generator draws have the same shapes.
    io, sampler, epi = _gpu_case(bs=bs, graph_bs=bs, vocab=2048, seed=bs)
    graph = _graph(epi, sampler, monkeypatch)
    for step in range(4):  # eager warm-up, capture + replay, then replays
        torch.cuda.manual_seed(1234 + step)
        ref = _eager_reference(io, sampler, bs)
        torch.cuda.manual_seed(1234 + step)
        out = graph.run(bs=bs, target_logits=io.logits)
        torch.cuda.synchronize()
        got, want = msgspec.structs.asdict(out), msgspec.structs.asdict(ref)
        for name in _FIELDS:
            assert torch.equal(got[name], want[name]), (step, name)
    assert graph.num_replays == 3


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_replay_survives_the_chain_buffers_growing(monkeypatch):
    """A region captured at batch 1 keeps writing the chain verify buffers it captured.
    A later eager accept at batch 8 grows the cache; the replay must still equal the
    eager accept and must not write into the memory that growth gave back."""
    from sglang.srt.speculative import dflash_utils

    monkeypatch.setattr(dflash_utils, "_DFLASH_CHAIN_VERIFY_BUFFERS", {})
    monkeypatch.setattr(dflash_utils, "_DFLASH_CHAIN_VERIFY_RETIRED", [])
    io, sampler, epi = _gpu_case(bs=1, graph_bs=1, vocab=2048, seed=21)
    graph = _graph(epi, sampler, monkeypatch)
    for step in range(2):  # eager warm-up, then capture + replay at capacity 1
        torch.cuda.manual_seed(4321 + step)
        graph.run(bs=1, target_logits=io.logits)
    dflash_utils._get_or_create_chain_verify_buffers(
        bs=8, draft_token_num=STRIDE, device=io.logits.device
    )
    # Small blocks that would take over whatever the growth gave back.
    sentinels = [
        torch.full((64,), -7, dtype=torch.int64, device="cuda") for _ in range(256)
    ]
    for step in range(2, 4):
        torch.cuda.manual_seed(4321 + step)
        ref = _eager_reference(io, sampler, 1)
        torch.cuda.manual_seed(4321 + step)
        out = graph.run(bs=1, target_logits=io.logits)
        torch.cuda.synchronize()
        got, want = msgspec.structs.asdict(out), msgspec.structs.asdict(ref)
        for name in _FIELDS:
            assert torch.equal(got[name], want[name]), (step, name)
    assert graph.num_replays == 3
    assert all(bool((s == -7).all()) for s in sentinels)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("bs", [3])
def test_blockwise_replay_equals_eager_at_same_counter(monkeypatch, bs):
    """SGLANG_OPT_DSV41_BLOCKWISE_REJECTION in the region: its draws depend only on (seed,
    device step counter, row, token), so a region replay equals the eager block-wise accept
    at the same counter; two noise objects from one seed advance once per step each."""
    from sglang.kernels.ops.speculative.dspark.blockwise_rejection import (
        make_rejection_noise,
    )

    io, sampler, epi = _gpu_case(bs=bs, graph_bs=bs, vocab=2048, seed=100 + bs)
    graph = _graph(epi, sampler, monkeypatch, make_rejection_noise(1234, "cuda"))
    assert not graph._sampled_tail(bs)
    ref_noise = make_rejection_noise(1234, "cuda")
    for step in range(4):  # eager warm-up, capture + replay, then replays
        ref = _eager_reference(io, sampler, bs, rejection_noise=ref_noise)
        out = graph.run(bs=bs, target_logits=io.logits)
        torch.cuda.synchronize()
        got, want = msgspec.structs.asdict(out), msgspec.structs.asdict(ref)
        for name in _FIELDS:
            assert torch.equal(got[name], want[name]), (step, name)
    assert graph.num_replays == 3


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("bs", [1, 3, 8])
def test_fused_sampled_tail_equals_eager_blockwise(monkeypatch, bs):
    """With the fused accept tail the region runs block-wise rejection's stats /
    rejection / resample kernels and one tail launch (the insert, the accept buffers,
    the counter advance): equal to the eager block-wise accept at the same counter,
    warm-up and replays alike, and the two noise counters stay in step."""
    from sglang.kernels.ops.speculative.dspark.blockwise_rejection import (
        make_rejection_noise,
    )

    io, sampler, epi = _gpu_case(
        bs=bs, graph_bs=bs, vocab=2048, seed=200 + bs, fused_accept_tail=True
    )
    noise = make_rejection_noise(1234, "cuda")
    graph = _graph(epi, sampler, monkeypatch, noise)
    assert graph._sampled_tail(bs)
    ref_noise = make_rejection_noise(1234, "cuda")
    for step in range(4):  # eager warm-up, capture + replay, then replays
        ref = _eager_reference(io, sampler, bs, rejection_noise=ref_noise)
        out = graph.run(bs=bs, target_logits=io.logits)
        torch.cuda.synchronize()
        got, want = msgspec.structs.asdict(out), msgspec.structs.asdict(ref)
        for name in (*_FIELDS, "cap_trim_lens"):
            assert torch.equal(got[name], want[name]), (step, name)
        assert torch.equal(noise.counter, ref_noise.counter), step
    assert graph.num_replays == 3


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("bs", [1, 3, 8])
def test_simulated_sampled_tail_equals_the_separate_ops(monkeypatch, bs):
    """Under SGLANG_SIMULATE_ACC_LEN the fused sampled accept tail, whose bonus partials
    at the simulated row run on a side stream beside the rejection's kernels, equals
    the region's separate ops (rejection, then the simulated-row bonus sample, then
    build_block_accept) bit for bit, the noise counters in step, every step: the
    eager warm-up, the capture (the side stream forked and joined inside it) and the
    replays."""
    from sglang.kernels.ops.speculative.dspark.blockwise_rejection import (
        make_rejection_noise,
    )

    def case(fused):
        sim = torch.zeros((1,), dtype=torch.int32, device="cuda")
        io, sampler, epi = _gpu_case(
            bs=bs,
            graph_bs=bs,
            vocab=50000,
            seed=600 + bs,
            fused_accept_tail=fused,
            simulated_num_correct_drafts=sim,
        )
        return sim, io, sampler, epi, make_rejection_noise(2468, "cuda")

    sim_f, io_f, sampler_f, epi_f, noise_f = case(True)
    sim_r, io_r, sampler_r, epi_r, noise_r = case(False)
    graph = _graph(epi_f, sampler_f, monkeypatch, noise_f)
    assert graph._sampled_tail(bs)
    gate = torch.ones((1,), dtype=torch.int32, device="cuda")
    for step in range(5):  # eager warm-up, capture + replay, then replays
        for sim, epi, sampler in ((sim_f, epi_f, sampler_f), (sim_r, epi_r, sampler_r)):
            sim.fill_((step * 3) % STRIDE)
            epi.sim_seed_buf.fill_(1000 + 17 * step)
            epi.begin_sim_bonus(bs, sampler.params.temperatures[:bs] * (1 + step % 2))
        out = graph.run(bs=bs, target_logits=io_f.logits)
        epi_r.run_static(
            io_r,
            accept=partial(
                sag.sampling_accept_commit_lens,
                draft_sampler=sampler_r,
                epilogue=epi_r,
                tp_sync=_tp_sync(),
                block_verification=False,
                rejection_noise=noise_r,
            ),
            gate=gate,
            kv_projected=True,
        )
        ref = epi_r.read_accept(bs)
        torch.cuda.synchronize()
        got, want = msgspec.structs.asdict(out), msgspec.structs.asdict(ref)
        for name in (*_FIELDS, "cap_trim_lens"):
            assert torch.equal(got[name], want[name]), (step, name)
        assert bool((out.num_correct_drafts == sim_f).all()), step
        assert torch.equal(noise_f.counter, noise_r.counter), step
    assert not graph.disabled
    assert graph.num_replays == 4
    assert epi_f._sim_parts_stream is not None


def test_sampled_tail_routing():
    """The region takes the fused sampled tail only with block-wise rejection's noise,
    without block verification or the accept-site TP broadcast, and with the
    epilogue's fused accept tail serving the batch size."""
    from sglang.srt.speculative.spec_tp_sync import SpecTpSyncSite

    def region(*, noise=True, block_verification=False, sites=(), fused=True):
        epi = SimpleNamespace(serves_sampled_tail=lambda bs: fused)
        sync = _tp_sync()
        sync._sites = frozenset(sites)
        return sag.DsparkSamplingAcceptGraph(
            epilogue=epi,
            resolve_draft_sampler=lambda: None,
            tp_sync=sync,
            block_verification=block_verification,
            device="cpu",
            rejection_noise=object() if noise else None,
        )

    assert region()._sampled_tail(4)
    assert not region(noise=False)._sampled_tail(4)
    assert not region(block_verification=True)._sampled_tail(4)
    assert not region(fused=False)._sampled_tail(4)
    assert not region(sites=(SpecTpSyncSite.DSPARK_ACCEPT_SAMPLE,))._sampled_tail(4)


@pytest.mark.parametrize("sampled_tail", [True, False])
def test_the_rejection_mode_is_logged_on_the_fused_sampled_tail(
    monkeypatch, caplog, sampled_tail
):
    """The fused sampled tail runs block-wise rejection without accept_draft_tokens,
    so the region logs the rejection mode itself (once); the separate accept leaves
    it to accept_draft_tokens."""
    import logging

    bs = 2
    logits = torch.zeros(bs * STRIDE, 4)
    io = SimpleNamespace(logits=logits)
    epi = SimpleNamespace(
        static_io={bs: io},
        serves_sampled_tail=lambda b: sampled_tail,
        _accept_static_sampled=lambda *a, **kw: None,
        run_static=lambda *a, **kw: None,
        engram_history=lambda: None,
        read_accept=lambda b: "accept",
    )
    sampler = SimpleNamespace(
        greedy_draft=True,
        step_logits=None,
        params=SimpleNamespace(temperatures=torch.ones(bs)),
    )
    graph = sag.DsparkSamplingAcceptGraph(
        epilogue=epi,
        resolve_draft_sampler=lambda: sampler,
        tp_sync=_tp_sync(),
        block_verification=False,
        device="cpu",
        rejection_noise=object(),
    )
    monkeypatch.setattr(graph, "_run", lambda key, region: None)
    monkeypatch.setattr(dspark_verify, "_blockwise_rejection_noted", False)
    with caplog.at_level(logging.INFO, logger=dspark_verify.logger.name):
        for _ in range(2):
            assert graph.run(bs=bs, target_logits=logits) == "accept"
    lines = [
        r
        for r in caplog.records
        if "sampled verify accepts use block-wise rejection" in r.getMessage()
    ]
    assert len(lines) == (1 if sampled_tail else 0)


def test_serves_sampled_tail_follows_the_accept_tail_batch_range():
    epi = dspark_verify.DsparkVerifyEpilogue.__new__(dspark_verify.DsparkVerifyEpilogue)
    epi._fused_accept_tail = True
    epi._accept_tail_bs = (2, 4)
    assert [epi.serves_sampled_tail(bs) for bs in (1, 2, 4, 5)] == [
        False,
        True,
        True,
        False,
    ]
    epi._fused_accept_tail = False
    assert not epi.serves_sampled_tail(3)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))

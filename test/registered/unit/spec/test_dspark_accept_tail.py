import unittest
from types import SimpleNamespace

import msgspec
import torch

from sglang.kernels.ops.speculative.dspark import static_accept_tail as sat
from sglang.kernels.ops.speculative.dspark.static_accept_tail import (
    SampledAccept,
    TailFold,
    static_accept_tail_torch,
)
from sglang.srt.sampling.sampling_batch_info import SamplingBatchInfo
from sglang.srt.speculative.dspark_components.dspark_draft import DraftBlockResult
from sglang.srt.speculative.dspark_components.dspark_verify import (
    DsparkVerifyEpilogue,
    TargetVerifyExecutor,
)
from sglang.srt.speculative.spec_tp_sync import SpecTpSyncSite
from sglang.test.ci.ci_register import (
    register_amd_ci,
    register_cpu_ci,
    register_cuda_ci,
)
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")
register_cuda_ci(est_time=10, stage="base-b", runner_config="1-gpu-small")
register_amd_ci(est_time=15, stage="base-b", runner_config="1-gpu-small-amd")

BS, STRIDE, VOCAB = 3, 5, 50


class _RecordingTpSync:
    def __init__(self):
        self.calls = []

    def sync(self, site, values):
        self.calls.append((site, values.clone()))
        return values


def _greedy_inputs():
    torch.manual_seed(0)
    candidates = torch.randint(0, VOCAB, (BS, STRIDE))
    target_predict = torch.randint(0, VOCAB, (BS, STRIDE))
    # Rows match the drafts for 0, 2 and all positions.
    target_predict[1, :2] = candidates[1, 1:3]
    target_predict[2, :-1] = candidates[2, 1:]
    logits = torch.randn(BS * STRIDE, VOCAB)
    logits.scatter_(1, target_predict.view(-1, 1), 100.0)
    prefix_lens = torch.tensor([7, 11, 13], dtype=torch.int64)
    return candidates, logits, prefix_lens


class TestAcceptTailParity(CustomTestCase):
    def _run(self, simulated_num_correct_drafts, verify_lens):
        candidates, logits, prefix_lens = _greedy_inputs()
        draft_tokens = candidates[:, 1:].contiguous()

        graph_sync = _RecordingTpSync()
        epilogue = DsparkVerifyEpilogue(
            max_bs=BS + 1,
            verify_num_draft_tokens=STRIDE,
            device="cpu",
            tp_sync=graph_sync,
            simulated_num_correct_drafts=simulated_num_correct_drafts,
        )
        epilogue._accept(
            candidates=candidates,
            logits=logits,
            draft_tokens=draft_tokens,
            seq_lens=prefix_lens,
            cutoff_verify_lens=verify_lens,
        )
        graph = epilogue.read_accept(BS)

        eager_sync = _RecordingTpSync()
        target_worker = SimpleNamespace(
            model_runner=SimpleNamespace(
                model_config=SimpleNamespace(
                    hf_text_config=SimpleNamespace(model_type="test")
                )
            ),
            random_seed=0,
        )
        executor = TargetVerifyExecutor(
            target_worker=target_worker,
            gamma=STRIDE - 1,
            verify_num_draft_tokens=STRIDE,
            model_runner=None,
            kv_injector=None,
            tp_sync=eager_sync,
            simulated_num_correct_drafts=simulated_num_correct_drafts,
        )
        eager = executor.accept_and_finalize(
            folded_accept=False,
            bs=BS,
            verify_ids_2d=candidates,
            target_logits=logits,
            draft_block=DraftBlockResult(
                draft_tokens=draft_tokens,
                corrected_logits=None,
                greedy_mask=torch.ones(BS, dtype=torch.bool),
                temperatures=torch.ones(BS),
                greedy_draft=True,
            ),
            sampling_info=SamplingBatchInfo.greedy(BS, vocab_size=VOCAB, device="cpu"),
            draft_input=None,
            layout=None
            if verify_lens is None
            else SimpleNamespace(verify_lens=verify_lens),
            prefix_lens=prefix_lens,
            draft_tokens=draft_tokens,
        )

        got, want = msgspec.structs.asdict(graph), msgspec.structs.asdict(eager)
        for field, value in want.items():
            self.assertTrue(
                torch.equal(got[field].cpu().long(), value.cpu().long()), field
            )
        self.assertEqual(
            [site for site, _ in graph_sync.calls],
            [SpecTpSyncSite.DSPARK_ACCEPT_GRAPH] * 3,
        )
        self.assertEqual(
            [site for site, _ in eager_sync.calls],
            [SpecTpSyncSite.DSPARK_ACCEPT_GREEDY] * 3,
        )
        for (_, graph_values), (_, eager_values) in zip(
            graph_sync.calls, eager_sync.calls
        ):
            self.assertTrue(torch.equal(graph_values, eager_values))

    def test_graph_accept_matches_eager_greedy(self):
        # Row 1 has a 2-token budget, so its 2 correct drafts are capped to 1.
        ragged = torch.tensor([STRIDE, 2, 3], dtype=torch.int64)
        for simulated in (None, 1):
            for verify_lens in (None, ragged):
                with self.subTest(simulated=simulated, ragged=verify_lens is not None):
                    simulated_num_correct_drafts = (
                        None if simulated is None else torch.tensor([simulated])
                    )
                    self._run(simulated_num_correct_drafts, verify_lens)


class _NoSiteTpSync(_RecordingTpSync):
    def enabled(self, site):
        return False


def _verify_out(logits):
    # A static verify graph's output always carries the target hidden states.
    return SimpleNamespace(
        next_token_logits=logits,
        hidden_states=logits.new_zeros(logits.shape[0], 4),
    )


def _verify_batch(candidates, prefix_lens):
    rows = candidates.numel()
    return SimpleNamespace(
        batch_size=BS,
        input_ids=candidates.view(-1),
        seq_lens=prefix_lens,
        req_pool_indices=torch.arange(BS, device=candidates.device),
        out_cache_loc=candidates.new_zeros(rows),
        positions=candidates.new_zeros(rows),
    )


class TestFusedStaticAcceptTail(CustomTestCase):
    """SGLANG_DSPARK_FUSED_ACCEPT_TAIL: the one-launch accept tail (the Triton kernel on
    CUDA) writes what the static epilogue's separate ops write."""

    def _static_accept(self, *, fused, simulated, tp_sync, device="cpu"):
        candidates, logits, prefix_lens = (t.to(device) for t in _greedy_inputs())
        epilogue = DsparkVerifyEpilogue(
            max_bs=BS + 1,
            verify_num_draft_tokens=STRIDE,
            device=device,
            tp_sync=tp_sync,
            simulated_num_correct_drafts=simulated,
            fused_accept_tail=fused,
        )
        epilogue._static_epilogue(
            _verify_out(logits), _verify_batch(candidates, prefix_lens)
        )
        return epilogue

    def test_fused_matches_separate_ops(self):
        devices = ("cpu", "cuda") if torch.cuda.is_available() else ("cpu",)
        for device in devices:
            for simulated in (None, torch.tensor([1], device=device)):
                with self.subTest(device=device, simulated=simulated is not None):
                    kw = dict(simulated=simulated, device=device)
                    fused = self._static_accept(
                        fused=True, tp_sync=_NoSiteTpSync(), **kw
                    )
                    self.assertTrue(fused._serves_accept_tail(BS))
                    separate = self._static_accept(
                        fused=False, tp_sync=_NoSiteTpSync(), **kw
                    )
                    got = msgspec.structs.asdict(fused.read_accept(BS))
                    ref = msgspec.structs.asdict(separate.read_accept(BS))
                    for field, value in ref.items():
                        self.assertTrue(torch.equal(got[field], value), field)


@unittest.skipUnless(torch.cuda.is_available(), "needs CUDA")
class TestTailFoldKernel(CustomTestCase):
    """The fused accept tail's fold (FutureMap scatters, block accept lengths, engram
    history, deferred draft-KV staging with zeros past the batch) equals the separate
    ops (static_accept_tail_torch's fold reference) bit for bit."""

    T, VOCAB, POOL, HISTORY = 6, 4096, 16, 5

    def _case(self, bs, max_bs, seed, *, slot):
        dev, T = "cuda", self.T
        gen = torch.Generator(device=dev).manual_seed(seed)
        candidates = torch.randint(0, self.VOCAB, (bs, T), device=dev, generator=gen)
        target = candidates.clone()
        target[:, :-1] = candidates[:, 1:]
        # Mismatch at a per-row column so the accept lengths differ.
        for row in range(bs):
            col = row % T
            if col < T - 1:
                target[row, col] = (target[row, col] + 1) % self.VOCAB
        verify_lens = torch.full((bs,), T, dtype=torch.int64, device=dev)
        verify_lens[-1] = 0  # a padded row: no history commit
        kw = dict(
            candidates=candidates,
            target_predict=target.view(-1),
            seq_lens=torch.randint(100, 200, (bs,), device=dev, generator=gen),
            verify_lens=verify_lens,
            gate=torch.ones((1,), dtype=torch.int32, device=dev),
        )
        rpi = torch.randperm(self.POOL, device=dev, generator=gen)[:bs]
        rows = max_bs * T

        def outs():
            fold = TailFold(
                req_pool_indices=rpi,
                relay_new_seq_lens=torch.zeros(
                    self.POOL, dtype=torch.int64, device=dev
                ),
                relay_output_tokens=torch.zeros(
                    self.POOL, dtype=torch.int64, device=dev
                ),
                block_accept_lens_out=torch.zeros(bs, dtype=torch.int32, device=dev),
                history=torch.arange(
                    self.POOL * self.HISTORY, dtype=torch.int64, device=dev
                ).view(self.POOL, self.HISTORY),
                cache_loc=torch.arange(bs * T, device=dev) + 1000,
                positions=torch.arange(bs * T, device=dev) + 70,
                stage_loc=torch.full((rows,), -1, dtype=torch.int64, device=dev),
                stage_pos=torch.full((rows,), -1, dtype=torch.int64, device=dev),
                stage_slot=(
                    torch.full((rows,), -1, dtype=torch.int64, device=dev)
                    if slot
                    else None
                ),
                stage_lens=torch.full((max_bs,), 7, dtype=torch.int32, device=dev),
            )
            return fold, dict(
                num_correct_drafts_out=torch.zeros(bs, dtype=torch.int64, device=dev),
                bonus_out=torch.zeros(bs, dtype=torch.int64, device=dev),
                cap_trim_lens_out=torch.zeros(bs, dtype=torch.int32, device=dev),
                accept_lens_out=torch.zeros(bs, dtype=torch.int32, device=dev),
                new_seq_lens_out=torch.zeros(bs, dtype=torch.int64, device=dev),
                out_tokens_out=torch.zeros(bs, T, dtype=torch.int64, device=dev),
                gated_commit_lens_out=torch.zeros(bs, dtype=torch.int32, device=dev),
            )

        return kw, outs

    def test_fold_matches_the_separate_ops(self):
        for bs, max_bs in ((1, 4), (3, 3), (5, 8)):
            for slot in (False, True):
                with self.subTest(bs=bs, max_bs=max_bs, slot=slot):
                    kw, outs = self._case(bs, max_bs, 13 * bs + slot, slot=slot)
                    fold_ref, ref = outs()
                    fold_got, got = outs()
                    static_accept_tail_torch(**kw, **ref, fold=fold_ref)
                    sat._static_accept_tail_triton(
                        **kw,
                        **got,
                        simulated_num_correct_drafts=None,
                        bonus_parts=None,
                        fold=fold_got,
                        sampled=None,
                    )
                    torch.cuda.synchronize()
                    for name in ref:
                        self.assertTrue(torch.equal(got[name], ref[name]), name)
                    for name in TailFold.__struct_fields__:
                        want = getattr(fold_ref, name)
                        if want is not None:
                            self.assertTrue(
                                torch.equal(getattr(fold_got, name), want), name
                            )
                    self.assertTrue(bool((fold_got.stage_lens[bs:] == 0).all()))


@unittest.skipUnless(torch.cuda.is_available(), "needs CUDA")
class TestSampledAcceptTail(CustomTestCase):
    """The fused accept tail with a sampled accept: the Triton kernel's insert (the
    capped length's bonus, else the resample's argmax over its per-block maxima, NaN
    maxima skipped), cap trims, block accept lengths and counter advance equal the
    torch reference, with and without the simulated length and bonus partials."""

    T, BLOCKS, NSPLIT, VOCAB = 6, 5, 4, 4096

    def _case(self, bs, seed, *, sim, parts):
        T, dev = self.T, "cuda"
        gen = torch.Generator(device=dev).manual_seed(seed)
        candidates = torch.randint(0, self.VOCAB, (bs, T), device=dev, generator=gen)
        raw = torch.randint(0, T, (bs,), device=dev, generator=gen).to(torch.int32)
        capped = torch.minimum(
            raw, torch.randint(0, T, (bs,), device=dev, generator=gen).to(torch.int32)
        )
        res_max = torch.randn(bs, self.BLOCKS, device=dev, generator=gen)
        res_max[0, 1] = float("nan")
        res_max[-1, -1] = res_max[-1].max()  # a tie: the lowest block wins
        state = SampledAccept(
            raw_len=raw,
            correct_len=capped,
            cap_trim_lens=raw - capped,
            res_max=res_max,
            res_arg=torch.randint(
                0, self.VOCAB, (bs, self.BLOCKS), device=dev, generator=gen
            ),
            counter=torch.zeros(1, dtype=torch.int64, device=dev),
        )
        kw = dict(
            candidates=candidates,
            target_predict=candidates,
            seq_lens=torch.randint(100, 200, (bs,), device=dev, generator=gen),
            verify_lens=torch.full((bs,), T, dtype=torch.int64, device=dev),
            gate=torch.ones((1,), dtype=torch.int32, device=dev),
            simulated_num_correct_drafts=(
                torch.full((1,), 2, dtype=torch.int64, device=dev) if sim else None
            ),
            bonus_parts=(
                (
                    torch.randn(bs, self.NSPLIT, device=dev, generator=gen),
                    torch.randint(
                        0, self.VOCAB, (bs, self.NSPLIT), device=dev, generator=gen
                    ),
                    self.VOCAB,
                )
                if parts
                else None
            ),
        )
        return state, kw

    def _outs(self, bs, dev="cuda"):
        pool = bs + 3
        fold = TailFold(
            req_pool_indices=torch.arange(bs, device=dev) + 2,
            relay_new_seq_lens=torch.zeros(pool, dtype=torch.int64, device=dev),
            relay_output_tokens=torch.zeros(pool, dtype=torch.int64, device=dev),
            block_accept_lens_out=torch.zeros(bs, dtype=torch.int32, device=dev),
        )
        return fold, dict(
            num_correct_drafts_out=torch.zeros(bs, dtype=torch.int64, device=dev),
            bonus_out=torch.zeros(bs, dtype=torch.int64, device=dev),
            cap_trim_lens_out=torch.zeros(bs, dtype=torch.int32, device=dev),
            accept_lens_out=torch.zeros(bs, dtype=torch.int32, device=dev),
            new_seq_lens_out=torch.zeros(bs, dtype=torch.int64, device=dev),
            out_tokens_out=torch.zeros(bs, self.T, dtype=torch.int64, device=dev),
            gated_commit_lens_out=torch.zeros(bs, dtype=torch.int32, device=dev),
        )

    def test_sampled_tail_matches_reference(self):
        for bs in (1, 3, 8):
            for sim, parts in ((False, False), (True, True), (True, False)):
                with self.subTest(bs=bs, sim=sim, parts=parts):
                    state, kw = self._case(
                        bs, 7 * bs + sim + 2 * parts, sim=sim, parts=parts
                    )
                    ref_state = SampledAccept(
                        **{
                            k: getattr(state, k).clone()
                            for k in SampledAccept.__struct_fields__
                        }
                    )
                    fold_ref, ref = self._outs(bs)
                    fold_got, got = self._outs(bs)
                    static_accept_tail_torch(
                        **kw, **ref, fold=fold_ref, sampled=ref_state
                    )
                    sat._static_accept_tail_triton(
                        **kw, **got, fold=fold_got, sampled=state
                    )
                    torch.cuda.synchronize()
                    for name in ref:
                        self.assertTrue(torch.equal(got[name], ref[name]), name)
                    for name in (
                        "relay_new_seq_lens",
                        "relay_output_tokens",
                        "block_accept_lens_out",
                    ):
                        self.assertTrue(
                            torch.equal(
                                getattr(fold_got, name), getattr(fold_ref, name)
                            ),
                            name,
                        )
                    self.assertEqual(int(state.counter), 1)
                    self.assertEqual(int(ref_state.counter), 1)
                    # Block accept lengths are commit + cap trim; the trim is the
                    # rejection's.
                    self.assertTrue(
                        torch.equal(got["cap_trim_lens_out"], state.cap_trim_lens)
                    )


@unittest.skipUnless(torch.cuda.is_available(), "needs CUDA")
class TestSimBonusSharedLength(CustomTestCase):
    def test_a_stride_0_view_of_the_shared_length_reads_like_a_full_tensor(self):
        """The simulated bonus takes the one shared length as expand(bs) of its [1]
        buffer (no copy in the graph); the partials equal those of a [bs] tensor."""
        from sglang.kernels.ops.speculative.dspark.simulated_bonus import (
            simulated_bonus_partials_graph,
        )

        bs, rows = 8, 6
        shared = torch.tensor([2], dtype=torch.int64, device="cuda")
        args = dict(
            target_logits=torch.randn(bs * rows, 9000, device="cuda"),
            temperatures=torch.ones(bs, device="cuda"),
            seed=torch.tensor([77], dtype=torch.int32, device="cuda"),
            bs=bs,
            rows_per_request=rows,
        )
        view = simulated_bonus_partials_graph(correct_len=shared.expand(bs), **args)
        full = simulated_bonus_partials_graph(correct_len=shared.repeat(bs), **args)
        self.assertTrue(torch.equal(view[0], full[0]))
        self.assertTrue(torch.equal(view[1], full[1]))


if __name__ == "__main__":
    unittest.main()

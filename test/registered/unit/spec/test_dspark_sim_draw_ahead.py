"""SGLANG_OPT_DSV41_DSPARK_SIM_DRAW_AHEAD: the simulated acceptance draw and the sim
bonus seed move before the draft launch. They read only the server-seeded generator,
the batch size and the request temperatures, so the ahead order writes exactly what
the after-draft order wrote; with real acceptance the switch is inert."""

import sys
from types import SimpleNamespace

import pytest
import torch

from sglang.srt.speculative.dspark_components import dspark_worker_v2 as worker_mod
from sglang.srt.speculative.dspark_components.dspark_verify import (
    DsparkVerifyEpilogue,
    TargetVerifyExecutor,
)
from sglang.srt.speculative.spec_utils import simulated_acc_len_generator
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=3, suite="base-a-test-cpu")

GAMMA, BS = 5, 3


def _worker():
    correct_len = torch.zeros((1,), dtype=torch.int64)
    epilogue = DsparkVerifyEpilogue(
        max_bs=BS + 1,
        verify_num_draft_tokens=GAMMA + 1,
        device="cpu",
        tp_sync=SimpleNamespace(sync=lambda site, t: None, enabled=lambda s: False),
        simulated_num_correct_drafts=correct_len,
        simulate_fold=True,
    )
    executor = TargetVerifyExecutor.__new__(TargetVerifyExecutor)
    executor.gamma = GAMMA
    executor._simulate_acc_len = 3.51
    executor._simulated_num_correct_drafts = correct_len
    executor._simulated_acc_len_rng = simulated_acc_len_generator(1234)
    executor._simulated_bonus_seed = None
    executor.verify_epilogue = epilogue
    w = worker_mod.DSparkWorkerV2.__new__(worker_mod.DSparkWorkerV2)
    w._verify_executor = executor
    w.num_sim_draws_ahead = 0
    return w


def _draft_stand_in():
    # The draft's host path draws no host randomness; device work is order-free here.
    torch.ones(4, 4) @ torch.ones(4, 4)


def _snapshot(w):
    e = w._verify_executor.verify_epilogue
    return (
        int(w._verify_executor._simulated_num_correct_drafts.item()),
        int(e.sim_seed_buf.item()),
        e.sim_temperatures_buf[:BS].tolist(),
    )


def _temps(step):
    # Greedy (no bonus temperature) and sampled steps interleaved.
    return None if step % 3 == 0 else torch.tensor([0.7, 1.0, 0.3]) + step / 100


def test_ahead_matches_after_draft():
    steps = 40
    after, w = [], _worker()
    for step in range(steps):
        _draft_stand_in()
        w._verify_executor.begin_simulated_step()
        temps = _temps(step)
        w._verify_executor.verify_epilogue.begin_sim_bonus(BS, temps)
        after.append(_snapshot(w))

    ahead, w = [], _worker()
    for step in range(steps):
        temps = _temps(step)
        info = None if temps is None else SimpleNamespace(temperatures=temps)
        w._begin_simulated_step_ahead(bs=BS, simulate_bonus_sampling_info=info)
        _draft_stand_in()
        ahead.append(_snapshot(w))

    assert ahead == after
    assert len({s[0] for s in after}) > 1  # the draw really varies across steps
    assert w.num_sim_draws_ahead == steps


def test_sim_bonus_temperatures_staged_once_while_the_requests_repeat(monkeypatch):
    """Keyed by the requests' host temperatures, begin_sim_bonus copies the device
    temperatures only when they change; greedy clears the key and an unkeyed call
    always copies."""
    e = _worker()._verify_executor.verify_epilogue
    copies = []
    buf = e.sim_temperatures_buf

    class _Buf:
        def __getitem__(self, idx):
            view = buf[idx]
            return SimpleNamespace(copy_=lambda t: copies.append(t) or view.copy_(t))

        def zero_(self):
            return buf.zero_()

    monkeypatch.setattr(e, "sim_temperatures_buf", _Buf())
    reqs = [
        SimpleNamespace(sampling_params=SimpleNamespace(temperature=t))
        for t in (0.7, 1.0, 0.3)
    ]
    key = worker_mod._host_temperatures(reqs, BS)
    assert key == (0.7, 1.0, 0.3)
    assert worker_mod._host_temperatures(reqs, BS + 1) is None
    assert worker_mod._host_temperatures(None, BS) is None
    temps = torch.tensor(key)
    e.begin_sim_bonus(BS, temps, key=key)
    e.begin_sim_bonus(BS, temps, key=key)
    assert len(copies) == 1
    e.begin_sim_bonus(BS, None)  # greedy
    assert buf[:BS].tolist() == [0.0] * BS
    e.begin_sim_bonus(BS, temps, key=key)
    e.begin_sim_bonus(BS, temps)  # unkeyed: always staged
    e.begin_sim_bonus(BS, temps, key=(0.7, 1.0, 0.5))
    assert len(copies) == 4
    assert buf[:BS].tolist() == pytest.approx([0.7, 1.0, 0.3])


def test_draw_ahead_passes_the_requests_key():
    w = _worker()
    seen = []
    w._verify_executor.verify_epilogue.begin_sim_bonus = lambda bs, temps, key=None: (
        seen.append(key)
    )
    reqs = [SimpleNamespace(sampling_params=SimpleNamespace(temperature=0.5))] * BS
    info = SimpleNamespace(temperatures=torch.full((BS,), 0.5))
    w._begin_simulated_step_ahead(bs=BS, simulate_bonus_sampling_info=info, reqs=reqs)
    w._begin_simulated_step_ahead(bs=BS, simulate_bonus_sampling_info=info)
    assert seen == [(0.5,) * BS, None]


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))

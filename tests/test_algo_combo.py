"""Nested schedules of algo models (quant.live.algo_combo)."""
import itertools

import numpy as np

from quant.live import algo_combo as ac
from quant.live import algo_models as am

DAY = "2026-12-14"


def setup():
    b = am.synthetic_day(DAY)
    models = [am.Model("swing", side="both", short_vwap=False, lens=lens, tf=tf) for lens in [(3, 8, 21), (9, 21, 50)]
              for tf in (1, 5)] + [am.Model("stack_vwap", exit="fast_mid")]
    res, tr = am.sweep(b, DAY, models=models)
    tfs = {r.model_id: int(r.timeframe[:-1]) for r in res.itertuples()}
    return res, ac.model_paths(b, DAY, tr, tfs)


def test_a_single_model_path_reproduces_its_own_pnl():
    res, paths = setup()
    for r in res.itertuples():
        if r.trades:
            assert abs(ac.schedule_pnl(paths, [(0, 390, r.model_id)])["net_usd"] - r.net_usd) < 0.01


def test_best_schedule_matches_brute_force():
    _, paths = setup()
    ids = list(paths)
    bounds = list(range(0, 390, 60)) + [390]
    best = {}
    for seq in itertools.product(ids, repeat=len(bounds) - 1):
        plan = []
        for w, m in enumerate(seq):
            a, z = bounds[w], bounds[w + 1]
            if plan and plan[-1][2] == m:
                plan[-1] = (plan[-1][0], z, m)
            else:
                plan.append((a, z, m))
        h = len(plan) - 1
        v = ac.schedule_pnl(paths, plan)["net_usd"]
        for cap in range(h, 4):
            best[cap] = max(best.get(cap, -1e9), v)
    bs = ac.best_schedules(paths, grids=(60,), max_switches=3)
    for r in bs.itertuples():
        assert abs(r.net_usd - best[r.max_handovers]) < 0.01
    assert bs.net_usd.is_monotonic_increasing


def test_handover_costs_only_the_net_change():
    _, paths = setup()
    p = {"S": ac.Path(np.full(390, -1.0), np.zeros(390), np.r_[1.0, np.zeros(389), 1.0]),
         "L": ac.Path(np.full(390, 1.0), np.zeros(390), np.r_[1.0, np.zeros(389), 1.0])}
    c = am.Costs()
    unit = c.slip_pts * am.POINT + c.commission
    assert np.isclose(ac.schedule_pnl(p, [(0, 100, "S"), (100, 390, "S")])["net_usd"], -2 * unit)
    assert np.isclose(ac.schedule_pnl(p, [(0, 100, "S"), (100, 390, "L")])["net_usd"], -4 * unit)


def test_plan_text_round_trip_and_matrix_diagonal():
    _, paths = setup()
    plan = [(0, 60, "FLAT"), (60, 390, list(paths)[1])]
    assert ac.plan_from_text(ac.plan_text(plan)) == plan
    ids = list(paths)[1:4]
    pnl, when = ac.handoff_matrix(paths, ids, grid=60)
    for m in ids:
        assert when.loc[m, m] == "alone" and abs(pnl.loc[m, m] - ac.schedule_pnl(paths, [(0, 390, m)])["net_usd"]) < 1e-6

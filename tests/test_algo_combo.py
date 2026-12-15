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


def setup_greeks():
    res, paths = setup()
    b = am.synthetic_day(DAY)
    return res, paths, am.synthetic_greeks(b, DAY)


def test_greek_signals_fire_once_per_crossing_and_only_use_the_past():
    _, _, g = setup_greeks()
    s = ac.greek_signals(g, DAY, z=2.0)
    assert len(s) and set(s.dir) <= {-1, 1} and (s.z.abs() >= 2.0).all()
    # cutting the greeks after a time does not change the earlier signals
    cut = g[g.index <= g.index[150]]
    s2 = ac.greek_signals(cut, DAY, z=2.0)
    early = s[s.k <= s2.k.max()] if len(s2) else s.iloc[0:0]
    assert early.reset_index(drop=True).equals(s2.reset_index(drop=True))


def test_swap_table_keep_matches_the_rest_of_the_trade():
    res, paths, g = setup_greeks()
    s = ac.greek_signals(g, DAY, z=1.5)
    base = res.model_id.iloc[0]
    t = ac.swap_table(paths, [base], s)
    assert len(t)
    c = am.Costs()
    unit = c.slip_pts * am.POINT + c.commission
    p = paths[base]
    for r in t.head(5).itertuples():
        a, z, d = ac._trades_of(p)[r.trade_no - 1]
        k = s[s.time == r.signal_time].k.iloc[0]
        assert abs(r.keep_usd - (p.inc[k:z].sum() * am.POINT - unit)) < 0.01
        assert r.best_swap_usd >= r.flat_usd - 1e-9            # flat is one of the swaps
    assert {"mean_gain_flat_usd", "mean_gain_leader_usd"} <= set(ac.swap_summary(t).columns)


def test_policies_keep_equals_base_and_plans_cover_the_day():
    res, paths, g = setup_greeks()
    s = ac.greek_signals(g, DAY, z=2.0)
    base = res.model_id.iloc[0]
    pool = [m for m in paths if m != ac.FLAT]
    assert ac.run_policy(paths, base, s, "keep", pool) == [(0, 390, base)]
    for rule in ("flat", "leader", "majority"):
        plan = ac.run_policy(paths, base, s, rule, pool)
        assert plan[0][0] == 0 and plan[-1][1] == 390
        assert all(plan[i][1] == plan[i + 1][0] for i in range(len(plan) - 1))
        assert all(m in paths for _, _, m in plan)

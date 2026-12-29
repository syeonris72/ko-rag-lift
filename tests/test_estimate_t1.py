import importlib.util
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("estimate_t1", ROOT / "scripts" / "estimate_t1.py")
t1 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(t1)
CFG = yaml.safe_load((ROOT / "configs" / "t1_cost.yaml").read_text(encoding="utf-8"))
ALL = ["S0", "S1", "S2", "S3", "S3-R"]


def test_hours_by_hand():
    cfg = {"items": 3600, "tokens": {"a": {"S1": [100, 10]}}, "run_factor": [1.5, 2],
           "setup_hours": [0.1, 0.2], "measure_hours": [0, 0]}
    m = {"tokens": "a", "tps": [[100, 10], [100, 10]]}
    assert t1.hours(cfg, m, side=0, structures=["S1"], reuse=False) == pytest.approx(3.1)
    assert t1.hours(cfg, m, side=1, structures=["S1"], reuse=False) == pytest.approx(4.2)


def test_low_not_above_high_and_reuse_is_cheaper():
    full, reuse = t1.estimate(CFG, ALL), t1.estimate(CFG, ALL, reuse=True)
    base = t1.estimate(CFG, ALL[:4])
    assert len(full) == 8
    for f, r, b in zip(full, reuse, base):
        for k in (0, 1):
            assert b[4][k] < r[4][k] < f[4][k]
        assert f[4][0] <= f[4][1]

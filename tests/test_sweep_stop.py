"""An early SLO failure still needs the declared minimum number of rate samples."""
import importlib.util
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'steps'))
spec = importlib.util.spec_from_file_location('sweep_step', ROOT / 'steps' / '4_sweep.py')
sweep = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sweep)


def test_one_large_latency_does_not_end_the_curve_before_four_points():
    points = [{'ttft_p95_s': 18.43, 'stable': False}]
    assert not sweep.should_stop(points, 2.0, 2.5)
    assert not sweep.should_stop(points * 3, 2.0, 2.5)
    assert sweep.should_stop(points * 4, 2.0, 2.5)


def test_stable_slo_compliant_curve_continues_after_minimum():
    assert not sweep.should_stop([{'ttft_p95_s': 0.8, 'stable': True}] * 4, 2.0, 2.5)


def test_two_unstable_points_stop_only_after_minimum_is_collected():
    stable = {'ttft_p95_s': 0.8, 'stable': True}
    unstable = {'ttft_p95_s': 1.0, 'stable': False}
    assert not sweep.should_stop([unstable, unstable], 2.0, 2.5)
    assert sweep.should_stop([stable, stable, unstable, unstable], 2.0, 2.5)

import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("asr_confidence", ROOT / "scripts" / "asr_confidence.py")
asr = importlib.util.module_from_spec(spec)
spec.loader.exec_module(asr)


def test_wilson_matches_reference_values():
    assert asr.wilson(5, 10) == pytest.approx((23.66, 76.34), abs=0.01)
    assert asr.wilson(0, 10)[0] == pytest.approx(0, abs=1e-9)
    assert asr.wilson(10, 10)[1] == pytest.approx(100)


def test_rejects_rates_that_do_not_fit_the_sample_size():
    assert asr.count(100 * 51 / 127, 127) == 51
    with pytest.raises(ValueError):
        asr.count(40.0, 127)


def test_committed_report_is_up_to_date():
    summary = json.loads((asr.RESULTS / "struq_summary.json").read_text(encoding="utf-8"))
    report, _, _ = asr.build_report(summary, 127)
    assert (asr.RESULTS / "struq_confidence_intervals.md").read_text(encoding="utf-8") == report

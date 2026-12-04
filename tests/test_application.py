"""Real-data round trip: NCCTG lung data by sex through the vector path."""
import os
import sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "scripts"))
from comb import decode_survival_comb_svg, render_survival_comb  # noqa: E402
from metrics import recovery_report                              # noqa: E402
from run_application import DATA, source_groups                  # noqa: E402


def test_lung_vector_roundtrip_exact(tmp_path):
    if not os.path.exists(DATA):
        import subprocess
        subprocess.check_call([sys.executable, os.path.join(
            HERE, "..", "scripts", "prepare_application_data.py")])
    truth = source_groups(pd.read_csv(DATA))
    svg = str(tmp_path / "lung.svg")
    render_survival_comb(truth, svg)
    dec = decode_survival_comb_svg(svg)
    assert dec.status == "OK"
    tol = max(0.007 * max(float(g.times[-1]) for g in truth), 0.5)
    for tg, dg in zip(truth, dec.groups):
        assert recovery_report(tg, dg, tol)["exact"]
        assert dg.n0 == tg.n0

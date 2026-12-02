"""Header-field robustness: t_max and N0 recovered across dpi/degradations."""
import os, sys, itertools
import numpy as np, pandas as pd
from PIL import Image
sys.path.insert(0, os.path.dirname(__file__))
from comb import render_survival_comb, decode_survival_comb, _encode_tmax
from scenarios import simulate
from run_degradation import degrade
OUT = os.path.join(os.path.dirname(__file__), "..", "analysis")
TMP = os.path.join(OUT, "_hdr"); os.makedirs(TMP, exist_ok=True)
REPS = int(os.environ.get("HDR_REPS", "10"))
rows = []
for dpi, kind, rep in itertools.product([150, 300, 600], ["none", "grayscale", "jpeg_q90", "jpeg_q70"], range(REPS)):
    rng = np.random.default_rng(9000 + rep)
    G = 1 + rep % 2
    groups = simulate(rng, n=int(rng.integers(30, 400)), censor_rate=0.3, n_groups=G)
    p = os.path.join(TMP, f"h{dpi}_{kind}_{rep}.png")
    render_survival_comb(groups, p, dpi=dpi)
    degrade(Image.open(p), kind).save(p)
    dec = decode_survival_comb(p, n_groups=G)
    t_true = max(float(g.times[-1]) for g in groups)
    sig, e = _encode_tmax(t_true)
    t_enc = (sig[0]*1000+sig[1]*100+sig[2]*10+sig[3]) * 10.0 ** e
    ok = bool(dec.groups) and len(dec.groups) == G and all(
        dg.n0 == tg.n0 for dg, tg in zip(dec.groups, groups)) and abs(
        getattr(dec, "t_max", t_enc) - t_enc) < 1e-9
    rows.append(dict(dpi=dpi, kind=kind, rep=rep, G=G, header_ok=ok,
                     warn=";".join(dec.warnings)))
df = pd.DataFrame(rows)
df.to_csv(os.path.join(OUT, "header_robustness.csv"), index=False)
import shutil; shutil.rmtree(TMP, ignore_errors=True)
print(df.groupby(["dpi", "kind"]).header_ok.mean().to_string())
print(df[~df.header_ok][["dpi","kind","rep","warn"]].head(20).to_string())

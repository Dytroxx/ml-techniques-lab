"""
Monitoring / Drift
- Was: KS-Test zwischen Referenz- und Live-Verteilung.
- Wo anwenden: Datendrift-Erkennung, Frühwarnung für Modellverschlechterung.
"""

import numpy as np
from scipy.stats import ks_2samp


def run() -> None:
    rng = np.random.default_rng(0)
    reference = rng.normal(loc=0.0, scale=1.0, size=500)
    live = rng.normal(loc=0.3, scale=1.1, size=200)

    stat, pvalue = ks_2samp(reference, live)
    print(f"KS statistic={stat:.3f}, p-value={pvalue:.3f}")
    if pvalue < 0.05:
        print("Drift detected (p < 0.05)")
    else:
        print("No significant drift detected")

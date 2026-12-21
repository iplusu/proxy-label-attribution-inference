#!/usr/bin/env python3
"""Panel 7 T5 SST-2 smoke arm (eval_PREREG §8; no gate). Frozen outputs only: no LLM calls, no new data.

Uses e6_v3/pilot/pilot.py text() (frozen SST-2 items, frozen LLM labels P2, reference attribution fitted on the
disjoint remainder of SST-2) and its ppi() / mle(). For n in {100, 400, 1600} and gold draws s = 0..49
(rng = default_rng(s), the pilot's convention): PPI++ (single proxy P2) and gold-only logistic fits.
Reports per method and n: declared-sign count, wrong-sign rate among declared features whose reference sign is
nonzero, coverage of the reference coefficient, median interval width. Output: sst2_smoke_results.json.
--check runs one draw at n=100 only (wiring test; no results written).
Interpreter: /usr/bin/python3 (system; has pandas/scipy/sklearn used by pilot.py)."""
import json, pathlib, sys
import numpy as np

PILOT = pathlib.Path('/home/ubuntu/.hermes/shared/bot_debates/future-core-bhati-topic-20261209/e6_v3/pilot')
sys.path.insert(0, str(PILOT))
import pilot as P  # noqa: E402

NS, DRAWS, Z = [100, 400, 1600], 50, 1.96


def summarize(rows, bt, ref_sign):
    nz = ref_sign[1:] != 0
    dec = dec_nz = wrong = cov = 0; widths = []
    for th, se in rows:
        s = P.signs(th, se)[1:]; d = s != 0
        dec += int(d.sum()); dec_nz += int((d & nz).sum())
        wrong += int(((s != ref_sign[1:]) & d & nz).sum())
        cov += int((np.abs(th[1:] - bt[1:]) <= Z * se[1:]).sum()); widths += list(2 * Z * se[1:])
    k = len(rows) * len(bt[1:])
    return dict(declared=dec, declared_rate=dec / k, declared_nonzero_ref=dec_nz,
                wrong_among_declared_nonzero_ref=(wrong / dec_nz) if dec_nz else None,
                ref_coverage=cov / k, median_width=float(np.median(widths)))


if __name__ == '__main__':
    X, y, labels, bt, ref_sign, pol, words, n_ref, n_bad = P.text()
    f = labels['P2']
    if '--check' in sys.argv:
        G = np.random.default_rng(0).choice(len(X), 100, replace=False)
        th, se, lam, *_ = P.ppi(X, f, G, y[G]); tg, sg = P.mle(X[G], y[G])
        print('wiring OK', X.shape, round(float(lam), 3), int((P.signs(th, se) != 0).sum()), int((P.signs(tg, sg) != 0).sum()))
        sys.exit(0)
    out = dict(features=len(words), pool=len(X), reference_items=n_ref, unparsed=n_bad, policy_features=[words[j - 1] for j in pol], by_n={})
    for n in NS:
        R = {'ppi': [], 'gold_only': []}
        for s in range(DRAWS):
            G = np.random.default_rng(s).choice(len(X), n, replace=False)
            th, se, *_ = P.ppi(X, f, G, y[G]); R['ppi'].append((th, se))
            R['gold_only'].append(P.mle(X[G], y[G]))
        out['by_n'][str(n)] = {k: summarize(v, bt, ref_sign) for k, v in R.items()}
        print('done', n, flush=True)
    json.dump(out, open(pathlib.Path(__file__).parent / 'sst2_smoke_results.json', 'w'), indent=1)

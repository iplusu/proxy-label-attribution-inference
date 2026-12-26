"""Numerical checks for theory/override_note.md. Usage: python override_check.py ../external/pilot"""
import sys, numpy as np
sys.path.insert(0, sys.argv[1]); import pilot as P
N = 4_000_000; rng = np.random.default_rng(20261226); B = np.asarray(P.THETA, float)
X = rng.multivariate_normal(np.zeros(8), 0.3 * np.ones((8, 8)) + 0.7 * np.eye(8), N); eta = B[0] + X @ B[1:]; p = 1 / (1 + np.exp(-eta))
y = (rng.random(N) < p).astype(float); S = [1, 5]; O = [0, 2, 3, 4, 6, 7]
t = np.where(rng.random(N) < .10, 1 - y, y); t = np.where((X[:, 1] > .3) & (rng.random(N) < .7), 1, t); t = np.where((X[:, 5] > .8) & (rng.random(N) < .6), 1, t)
def ols(Z, u):
    A = np.c_[np.ones(len(Z)), Z]; G = np.linalg.inv(A.T @ A); b = G @ (A.T @ u); r = u - A @ b; return b[1:], np.sqrt(np.diag(G @ ((A * (r**2)[:, None]).T @ A) @ G))[1:]
(bg, sg), (bt, st) = ols(X, y), ols(X, t)
w = (1 - .7 * (X[:, 1] > .3)) * (1 - .6 * (X[:, 5] > .8)); g1 = p * (1 - p); k = .8 * (w * g1).mean() / g1.mean()
print("corollary 2 common factor (predicted) %.4f" % k)
for j in O: print("x%d gold %+.5f annotator %+.5f predicted %+.5f z %.2f" % (j + 1, bg[j], bt[j], k * g1.mean() * B[j + 1], (bt[j] - k * g1.mean() * B[j + 1]) / st[j]))
print("policy features (no guarantee):", {f"x{j+1}": (round(bg[j], 4), round(bt[j], 4)) for j in S})
n = 400_000; lg, _ = P.mle(np.c_[np.ones(n), X[:n]], y[:n]); lt, _ = P.mle(np.c_[np.ones(n), X[:n]], t[:n])
print("logistic refit ratios annotator/gold, nonzero off-policy:", np.round([lt[j + 1] / lg[j + 1] for j in O if B[j + 1]], 3))
# counterexample: the effect of x2 changes sign with the policy feature s, so g changes sign and the override reverses it
s = rng.choice([-1., 1.], N); u = rng.choice([-1., 1.], N); m = .5 + u * np.where(s > 0, .3, -.1); yy = (rng.random(N) < m).astype(float); tt = np.where((s > 0) & (rng.random(N) < .9), 1., yy)
print("counterexample gold %+.4f annotator %+.4f (theory +0.1000, %+.4f)" % (ols(np.c_[s, u], yy)[0][1], ols(np.c_[s, u], tt)[0][1], .5 * (.1 * .3) - .5 * .1))
# nonaffine: exact decomposition with delta != 0
s = rng.choice([-1., 0., 1.], N); u = s**2 - 2/3 + rng.choice([-1., 1.], N); m = .5 + .05 * u; yy = (rng.random(N) < m).astype(float); tt = np.where((s != 0) & (rng.random(N) < .5), 0., yy)
d = s**2 - 2/3; Om = 1 + (d**2).mean(); wS = np.where(s != 0, .5, 1.); mS = .5 + .05 * d; pred = ((wS * .05).mean() + (d * wS * mS).mean()) / Om
print("nonaffine gold %+.4f annotator %+.4f decomposition %+.4f (sign reversed through delta)" % (ols(np.c_[s, u], yy)[0][1], ols(np.c_[s, u], tt)[0][1], pred))

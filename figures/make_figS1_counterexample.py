"""Figure S1: counterexample showing that the ASAME population target need not lie
between the mean and the tau-quantile. Y ~ 0.55 N(0,1) + 0.45 N(7, 0.5^2),
thresholds c+ = 2.5 t, c- = 3 t (ratio fixed, tau = 3/5.5 = 6/11)."""
import math, numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
Phi = lambda z: 0.5 * (1 + math.erf(z / math.sqrt(2)))
phi = lambda z: math.exp(-z * z / 2) / math.sqrt(2 * math.pi)
W, MU, S = [0.55, 0.45], [0.0, 7.0], [1.0, 0.5]
def g(m, cp, cm):  # E[clip(m - Y, -cm, cp)], closed form for a Gaussian mixture
    t = 0.0
    for w, mu, s in zip(W, MU, S):
        a = m - mu; lo, hi = (-cm - a) / s, (cp - a) / s
        t += w * (-cm * Phi(lo) + cp * (1 - Phi(hi)) + a * (Phi(hi) - Phi(lo)) + s * (phi(lo) - phi(hi)))
    return t
def root(f, a=-20.0, b=30.0):
    fa = f(a)
    for _ in range(200):
        c = (a + b) / 2; fc = f(c)
        if (fc > 0) == (fa > 0): a, fa = c, fc
        else: b = c
    return (a + b) / 2
cdf = lambda x: sum(w * Phi((x - mu) / s) for w, mu, s in zip(W, MU, S))
tau = 3 / 5.5; mean = sum(w * mu for w, mu in zip(W, MU)); q = root(lambda x: cdf(x) - tau)
ts = np.logspace(-2, 1.3, 300); M = np.array([root(lambda m: g(m, 2.5 * t, 3 * t)) for t in ts])
print(f'tau={tau:.4f} mean={mean:.4f} q_tau={q:.4f} M(s=1)={root(lambda m: g(m, 2.5, 3)):.4f} max M={M.max():.4f} at s={ts[M.argmax()]:.2f}')
plt.rcParams.update({'font.size': 9, 'pdf.fonttype': 42, 'savefig.bbox': 'tight'})
fig, ax = plt.subplots(figsize=(4.6, 2.9))
ax.axhline(mean, color='0.45', ls='--', lw=1); ax.axhline(q, color='0.45', ls=':', lw=1)
ax.plot(ts, M, color='#1f5fa8', lw=2)
ax.text(ts[0], mean + 0.05, 'mean $\\mu$ = %.2f' % mean, va='bottom', fontsize=8, color='0.25')
ax.text(ts[-1], q + 0.04, '$\\tau$-quantile = %.2f ($\\tau$ = 6/11)' % q, va='bottom', ha='right', fontsize=8, color='0.25')
ax.set_xscale('log'); ax.set_xlabel('threshold scale $s$  ($c_+ = 2.5s$, $c_- = 3s$)')
ax.set_ylabel('population target $M(c_+, c_-)$')
for sp in ('top', 'right'): ax.spines[sp].set_visible(False)
ax.grid(axis='y', color='0.9', lw=0.6)
fig.savefig('FigS1_counterexample.pdf'); fig.savefig('FigS1_counterexample.png', dpi=300)

# Frequency of the phenomenon over random two-component mixtures (reported in Section S1)
rng = np.random.default_rng(2026); N, k = 4000, 0
for _ in range(N):
    w1 = rng.uniform(0.1, 0.9); m2 = rng.uniform(1, 8); s1, s2 = rng.uniform(0.2, 1.5, 2); cp, cm = rng.uniform(0.1, 5, 2)
    W, MU, S = [w1, 1 - w1], [0.0, m2], [s1, s2]
    mu_ = (1 - w1) * m2; q_ = root(lambda x: cdf(x) - cm / (cp + cm)); M_ = root(lambda m: g(m, cp, cm))
    lo, hi = sorted([mu_, q_])
    k += (M_ < lo - 1e-3) or (M_ > hi + 1e-3)
print(f'outside [mean, quantile] by > 0.001: {k} of {N} ({100 * k / N:.1f}%)')

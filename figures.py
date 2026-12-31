"""Figures for the paper on harmonic perturbations of reversible quadratic centers."""
from fractions import Fraction as Fr
from math import comb, pi, sqrt
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
plt.rcParams.update({"font.family": "serif", "font.size": 9, "mathtext.fontset": "cm", "pdf.fonttype": 42})


def kernel(n, b):
    b = Fr(b)
    C = 1 - b / 3
    A = C + b
    out = Fr(1)
    for i in range(2, n + 2):
        out *= (n + 2) * C - i * A
    for i in range(1, n + 1):
        out /= i
    return out


def fig_signs():
    fig, ax = plt.subplots(figsize=(5.6, 3.0))
    ax.axvspan(-1, 0, color="0.85", lw=0)
    ax.axvspan(3, 4, color="0.85", lw=0)
    for k in range(1, 13):
        roots = []
        for i in range(2, 2 * k + 2):
            c = Fr(i, 2 * k + 2)
            roots.append(3 * (1 - c) / (1 + 2 * c))
        pts = [Fr(-1)] + sorted(roots) + [Fr(4)]
        for lo, hi in zip(pts, pts[1:]):
            neg = kernel(2 * k, (lo + hi) / 2) < 0
            ax.barh(k, float(hi - lo), left=float(lo), height=0.5, linewidth=0.4,
                    color="black" if neg else "white", edgecolor="black")
    ax.set_xlim(-1, 4)
    ax.set_ylim(0.4, 12.6)
    ax.set_yticks(range(1, 13))
    ax.set_xlabel(r"$b$")
    ax.set_ylabel(r"$k$")
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, "fig_signs.pdf"))


def fig_zeros():
    fig, (a, c) = plt.subplots(1, 2, figsize=(6.2, 2.5))
    s = np.linspace(0, 0.999, 500)
    w = np.sqrt(1 - s)
    a.plot(s, pi * (w - 0.5) ** 2 / (1 + w), "k-")
    a.axhline(0, color="0.5", lw=0.6)
    a.set_xlabel(r"$\sigma$")
    a.set_ylabel(r"$\delta T$")
    b = Fr(29, 100)
    mu = [pi / 2 * comb(2 * k, k) / 4 ** k / (k + 1) for k in range(60)]
    K = [float(kernel(2 * k, b)) for k in range(50)]

    def H(j, x):
        return sum(K[k] * mu[k + j] * x ** (k + 1) for k in range(48))
    S = -K[1] * (mu[2] - mu[1] ** 2 / mu[0]) / (K[2] * (mu[3] - mu[1] * mu[2] / mu[0]))
    s1, s2 = S / 6, S / 3
    c1 = -(H(1, s2) - H(1, s1)) / (H(0, s2) - H(0, s1))
    c0 = -H(1, s1) - c1 * H(0, s1)
    x = np.linspace(0, 0.19, 400)
    c.plot(x, 1e6 * (c0 + c1 * H(0, x) + H(1, x)), "k-")
    c.axhline(0, color="0.5", lw=0.6)
    c.set_xlabel(r"$\sigma$")
    c.set_ylim(-3, 5)
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, "fig_zeros.pdf"))


def fig_orbits():
    fig, axs = plt.subplots(1, 3, figsize=(6.4, 2.5))
    for ax, b, Rb in zip(axs, (-3.0, 0.0, 3.0), (4 / 27, 1.0, 1 / 3)):
        C = 1 - b / 3
        A = C + b
        th = np.linspace(0, 2 * pi, 721)
        for f in (0.25, 0.5, 0.75, 0.95):
            rho = f * Rb
            r = []
            for x in np.cos(th):
                # continuation in x from r(0)=rho by solving r (1+A r x)^(-C/A) = rho
                v = rho
                for y in np.linspace(0, x, 60)[1:]:
                    for _ in range(8):
                        e = 1 + A * v * y
                        g = np.log(v) - C / A * np.log(e) - np.log(rho)
                        v -= g / ((1 + b * v * y) / (v * e))
                r.append(v)
            r = np.array(r)
            ax.plot(r * np.cos(th), r * np.sin(th), "k-", lw=0.9)
        ax.plot([0], [0], "ko", ms=2.5)
        ax.plot([0, 0], [0, 0.95 * Rb], "k--", lw=0.8)
        if b == 3:
            ax.axvline(-1 / 3, color="k", ls=":", lw=1)
        ax.set_aspect("equal", adjustable="datalim")
        ax.set_title(r"$b=%d$" % int(b), fontsize=9)
        ax.set_xlabel(r"$X$")
    axs[0].set_ylabel(r"$Z$")
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, "fig_orbits.pdf"))


if __name__ == "__main__":
    fig_signs()
    fig_zeros()
    fig_orbits()
    print("figures written")

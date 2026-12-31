"""Small check of the complementary range for A05-8 (under a minute).

(1) K_2k vanishes / changes sign at the claimed b, exact arithmetic.
(2) b slightly below 3/10, d=1: a combination of 1,H0,H1 has three positive zeros,
    first by the series, then by quadrature of the defining integral.
(3) the return map of the perturbed quadratic field has three positive fixed points.
"""
from fractions import Fraction as Fr
from math import comb
import mpmath as mp

mp.mp.dps = 40


def K(n, b):
    C = 1 - Fr(b) / 3
    A = C + Fr(b)
    out = Fr(1)
    for i in range(2, n + 2):
        out *= (n + 2) * C - i * A
    f = 1
    for i in range(1, n + 1):
        f *= i
    return out / f


for q in range(2, 8):
    for p in range(1, q):
        if mp.gcd(p, q) != 1 if hasattr(mp, "gcd") else __import__("math").gcd(p, q) != 1:
            continue
        c = Fr(p, q)
        b = 3 * (1 - c) / (1 + 2 * c)
        N = next(k for k in range(1, 40) if K(2 * k, b) == 0)
        e = Fr(1, 10**6)
        print("c=%s b=%s first k=%d signs %d %d" % (
            c, b, N, 1 if K(2 * N, b - e) > 0 else -1, 1 if K(2 * N, b + e) > 0 else -1))

b = Fr(29, 100)
mu = [mp.pi / 2 * comb(2 * k, k) / mp.mpf(4)**k / (k + 1) for k in range(60)]
Kf = [mp.mpf(K(2 * k, b).numerator) / K(2 * k, b).denominator for k in range(58)]


def H(j, s):
    return mp.fsum(Kf[k] * mu[k + j] * s**(k + 1) for k in range(50))


def Hq(j, s):
    bb = mp.mpf(b.numerator) / b.denominator
    C = 1 - bb / 3
    A = C + bb
    rho = mp.sqrt(s)

    def f(x):
        r = mp.findroot(lambda r: r - rho * (1 + A * r * x)**(C / A), rho)
        return r**2 * mp.sqrt(1 - x * x) * x**(2 * j) / ((1 + bb * r * x) * (1 + A * r * x))
    return mp.quad(f, [-1, 0, 1])


print("K2, K4 at 0.29:", mp.nstr(Kf[1], 8), mp.nstr(Kf[2], 8))
# choose zeros s1,s2,s3 and solve for the first two; look for the third
g2 = Kf[1] * (mu[2] - mu[1]**2 / mu[0])
g3 = Kf[2] * (mu[3] - mu[1] * mu[2] / mu[0])
S = -g2 / g3
print("scale S =", mp.nstr(S, 8))
s1, s2 = S / 6, S / 3
M = mp.matrix([[1, H(0, s1)], [1, H(0, s2)]])
sol = mp.lu_solve(M, mp.matrix([-H(1, s1), -H(1, s2)]))
c0, c1 = sol[0], sol[1]


def Phi(s):
    return c0 + c1 * H(0, s) + H(1, s)


s3 = mp.findroot(Phi, S / 2)
print("zeros sigma:", [mp.nstr(v, 10) for v in (s1, s2, s3)])
print("Phi between:", [mp.nstr(Phi(v), 5) for v in (s1 / 2, (s1 + s2) / 2, (s2 + s3) / 2, s3 * 1.3)])
print("series vs quadrature:", mp.nstr(H(0, s3) - Hq(0, s3), 5), mp.nstr(H(1, s3) - Hq(1, s3), 5))

# return map: T/eps -> Phi.  Taylor-series integration of dr/dt.
mp.mp.dps = 30
eps = mp.mpf(10)**(-9)
bb = mp.mpf(29) / 100
A = 1 + 2 * bb / 3
a = eps * c0 / mp.pi
u1 = eps
u0 = eps * c1 - A * bb * a


def F(t, r):
    c, s = mp.cos(t), mp.sin(t)
    g = bb * c + s * (u0 + u1 * c * c)
    gp = -bb * s + u0 * c + u1 * (c**3 - 2 * s * s * c)
    f = -s - gp / 3
    return (a * r + f * r * r) / (1 + g * r)


def ret(rho, n=400):
    """Gauss-Legendre of order 8 would be better; use extrapolated midpoint (GBS)."""
    import itertools
    tab = []
    seq = [n // 8 * k for k in (2, 4, 6, 8, 10, 12, 14, 16)]
    for m in seq:
        h = 2 * mp.pi / m
        t = mp.pi / 2
        y0 = rho
        y1 = y0 + h * F(t, y0)
        for i in range(1, m):
            y0, y1 = y1, y0 + 2 * h * F(t + i * h, y1)
        tab.append((y0 + y1 + h * F(t + 2 * mp.pi, y1)) / 2)
    T = tab[:]
    for j in range(1, len(seq)):
        for i in range(len(seq) - 1, j - 1, -1):
            T[i] = T[i] + (T[i] - T[i - 1]) / ((mp.mpf(seq[i]) / seq[i - j])**2 - 1)
    return T[-1]


for s in (s1 / 2, (s1 + s2) / 2, (s2 + s3) / 2, s3 * 1.3):
    rho = mp.sqrt(s)
    print("sigma", mp.nstr(s, 6), "T/eps", mp.nstr((ret(rho) - rho) / (2 * rho * eps), 8), "Phi", mp.nstr(Phi(s), 8))

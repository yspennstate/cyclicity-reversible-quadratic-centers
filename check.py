from fractions import Fraction as F
from itertools import combinations
from math import comb, prod

def rising(x, n):
    return prod((x + i for i in range(n)), start=F(1))

def moment(k):
    return F(comb(2*k, k), 2*(k+1)*4**k)

def determinant(rows):
    a = [row[:] for row in rows]
    result = F(1)
    for j in range(len(a)):
        i = next((i for i in range(j, len(a)) if a[i][j]), None)
        if i is None:
            return F(0)
        if i != j:
            a[i], a[j] = a[j], a[i]
            result = -result
        pivot = a[j][j]
        result *= pivot
        for i in range(j+1, len(a)):
            ratio = a[i][j] / pivot
            for k in range(j, len(a)):
                a[i][k] -= ratio * a[j][k]
    return result

minor_count = 0
for p in range(1, 6):
    for indices in combinations(range(8), p):
        rows = [[moment(k+j) for j in range(p)] for k in indices]
        expected = prod(
            (moment(k) / rising(F(k+2), p-1) for k in indices),
            start=F(1)
        )
        expected *= prod(y-x for x, y in combinations(indices, 2))
        expected *= prod(
            (rising(F(3, 2), j) for j in range(p)),
            start=F(1)
        )
        assert determinant(rows) == expected > 0
        minor_count += 1

assert minor_count == 218
assert determinant([[moment(0), moment(1)],
                    [moment(2), moment(3)]]) == F(3, 256)

# At b=-3, substitute z=q(1-q)^2 in the claimed kernel series.
# The product with (1-q)^5(1-3q) must be 1.
degree = 24
pullback = [0] * (degree+1)
for n in range(degree+1):
    coefficient = comb(3*n+5, n)
    for j in range(min(2*n+5, degree-n)+1):
        term = coefficient * (-1)**j * comb(2*n+5, j)
        pullback[n+j] += term
        if n+j < degree:
            pullback[n+j+1] -= 3*term

assert pullback == [1] + [0]*degree
q = F(1, 4)
assert q*(1-q)**2 == F(9, 64)
assert 1 / ((1-q)**5 * (1-3*q)) == F(4096, 243)
assert [comb(3*n+5, n) for n in (0, 1, 2, 4)] == [1, 8, 55, 2380]

# Formal polynomials modulo r^(N+1).
N = 9
zero = [F(0)] * (N+1)
variable = zero[:]
variable[1] = F(1)

def multiply(a, b):
    return [
        sum((a[j]*b[i-j] for j in range(i+1)), F(0))
        for i in range(N+1)
    ]

def compose(a, b):
    result = zero[:]
    for coefficient in reversed(a):
        result = multiply(result, b)
        result[0] += coefficient
    return result

def add(a, b, scale=F(1)):
    return [x + scale*y for x, y in zip(a, b)]

def first_nonzero(a):
    return next((i for i, value in enumerate(a) if value), None)

germs = cancelled = 0
for c in (F(-2), F(-1), F(-1, 2), F(1, 2), F(1), F(2)):
    for e in (-c*c, F(0), c*c):
        S = zero[:]
        S[1], S[2], S[3] = F(-1), c, e
        Pminus = add(compose(S, S), variable, F(-1))

        # h=(id-S)/2 and k=h^(-1), by triangular reversion.
        h = [(x-y)/2 for x, y in zip(variable, S)]
        k = variable[:]
        for n in range(2, N+1):
            k[n] = -compose(h, k)[n]
        assert compose(h, k) == variable
        assert compose(k, h) == variable

        # Numerator of the exact even displacement.
        numerator = zero[:]
        for n in range(N+1):
            numerator[n] = 2*variable[n] + ((-1)**n-1)*k[n]
        assert all(numerator[n] == 0 for n in range(0, N+1, 2))

        # Physical displacement and inverse-coordinate numerator
        # have the same leading order and a factor of two.
        order = first_nonzero(Pminus)
        assert order == first_nonzero(numerator)
        assert Pminus[order] == 2*numerator[order]

        # Independent full truncated composition identity.
        reflected = [(-1)**n*k[n] for n in range(N+1)]
        Sk = add(k, variable, F(-2))
        rhs = add(compose(h, reflected), compose(h, Sk), F(-1))
        assert compose(Pminus, k) == [2*x for x in rhs]

        if e == -c*c:
            assert order == 5
            assert Pminus[5] == 4*c**4
            cancelled += 1
        else:
            assert order == 3
            assert Pminus[3] == -2*(e+c*c)
        germs += 1

assert germs == 18 and cancelled == 6

print("moment determinant identities", minor_count)
print("kernel pullback coefficients", degree+1)
print("kernel value", F(4096, 243))
print("signed half-turn germs", germs)
print("order-five cancellations", cancelled)
print("OK")

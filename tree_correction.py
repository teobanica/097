"""Adapted from Claude's independent checks. Exact walk counts and crossings."""
from fractions import Fraction
from math import comb, gcd, pi, sqrt
from functools import lru_cache


def b_word(w):
    while len(w) > 1 and w[0] == w[-1]:
        w = w[1:-1]
    if not w:
        return 0
    if len(w) == 1:
        return -1
    return sum(w[j:]+w[:j] == w for j in range(1, len(w)))


def sphere_brute(r, n):
    def rec(w):
        if len(w) == n:
            return b_word(w)
        return sum(rec(w+[x]) for x in range(r) if not w or w[-1] != x)
    return rec([])


def spheres(r, limit):
    """Cyclic cores, then conjugating tails. Index j denotes reduced length."""
    a = r-1
    colors = [a**l + a*(-1)**l for l in range(limit+1)]
    core = [sum(colors[gcd(m, j)] for j in range(1, m)) for m in range(limit+1)]
    total = [0, -r]
    for j in range(2, limit+1):
        total.append(a*total[j-2]+core[j]-core[j-2])
    return total


def walks(r, times):
    """Count walks to a specified vertex in each sphere. Keep only the last row."""
    a = r-1
    S = spheres(r, max(times))
    row = [1]
    out = {}
    for n in range(max(times)+1):
        if n in times:
            out[n] = sum(S[j]*row[j] for j in range(n % 2, n+1, 2))
        prev = row + [0, 0]
        row = [r*prev[1]] + [prev[j-1]+a*prev[j+1] for j in range(1, n+2)]
    return out


@lru_cache(None)
def phi(d):
    return sum(gcd(j, d) == 1 for j in range(1, d+1))


def generating_function(r, last):
    """Ordinary generating function in the variable t/r, truncated exactly.
    z = t/r (1 + a z^2), 1/Delta = sum binom(2j,j) a^j (t/r)^(2j).
    Powers z^k have the Catalan convolution coefficients.
    """
    a = r-1
    powers = [[0]*(last+1) for _ in range(last+1)]
    powers[0][0] = 1
    for k in range(1, last+1):
        for j in range((last-k)//2 + 1):
            powers[k][k+2*j] = k*comb(k+2*j, j)*a**j//(k+2*j)
    bracket = [0]*(last+1)
    for k in range(1, last+1):
        weight = -r if k % 2 else 0
        for d in range(2, k+1):
            if k % d == 0:
                l = k//d
                weight += phi(d)*(a**l+a*(-1)**l)
        for n in range(k, last+1, 2):
            bracket[n] += weight*powers[k][n]
    return [sum(comb(2*j, j)*a**j*bracket[n-2*j] for j in range(n//2+1))
            for n in range(last+1)]


def scaled_even(r, n):
    """b(P^(2n))/gamma^(2n) from the binomial formula in the paper."""
    a = r-1
    numerator = (4*a)**n - comb(2*n, n)*a**n
    for j in range(1, n+1):
        h = a*(-1)**j
        for d in range(3, 2*j+1):
            if (2*j) % d == 0:
                l = 2*j//d
                h += phi(d)*(a**l+a*(-1)**l)
        numerator += 2*h*comb(2*n, n-j)*a**(n-j)
    return Fraction(numerator, 2*(4*a)**n)


def constants(r):
    a = r-1
    def H(z):
        s = -r*z/(1-z*z) - a*z*z/(1+z*z) - 0.5
        for d in range(3, 200):
            t = z**d
            s += phi(d)*(a*t/(1-a*t) - a*t/(1+t))
        return s
    h, k = H(a**-0.5), H(-a**-0.5)
    return (h+k)/sqrt(2*pi), (h-k)/sqrt(2*pi)


if __name__ == '__main__':
    for r, last in [(3, 10), (4, 7), (5, 6)]:
        assert spheres(r, last) == [sphere_brute(r, n) for n in range(last+1)]
        times = set(range(101)) | {300, 500, 600, 700, 1000, 1500, 1999, 2000}
        values = walks(r, times)
        assert generating_function(r, 100) == [values[n] for n in range(101)]
        print(f'r={r}: sphere counts agree through {last}, generating function through 100')
        for n in range(51):
            y = Fraction(values[2*n], (4*(r-1))**n)
            assert y == scaled_even(r, n)
            assert (y > Fraction(1, 2)) == (r == 3 and n >= 13 or r == 4 and n >= 46)
            assert y != Fraction(1, 2)
        for n, value in values.items():
            if n % 2:
                assert value < 0
        if r in (3, 4):
            for m, lower in ([(24, 48767), (26, 50257)] if r == 3 else [(90, 49933), (92, 50015)]):
                ratio = scaled_even(r, m//2)
                assert lower < 100000*ratio < lower+1
                print(f'  length {m}: {ratio} = {float(ratio):.8f}')
        even, odd = constants(r)
        print(f'  sqrt(m) coefficients: even {even:.6f}, odd {odd:.6f}')
        for m in (50, 100, 300, 500, 600, 700, 1000, 1500, 2000):
            y = values[m]/(4*(r-1))**(m//2)
            print(f'  length {m:4d}: ratio {y:.6f}, sqrt(m)(ratio-1/2) {sqrt(m)*(y-0.5):.5f}')
        odd_scaled = values[1999]/(4*(r-1))**999/(2*sqrt(r-1))
        print(f'  length 1999: sqrt(m) times ratio {sqrt(1999)*odd_scaled:.5f}')

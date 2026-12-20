"""Exact checks for the free product of three groups of order two."""

from collections import Counter
from functools import lru_cache
from math import gcd


def append(w, x):
    return w[:-1] if w.endswith(x) else w + x


def cyclic(w):
    # Return the least rotation of the cyclic reduction, including the identity.
    v = ''
    for x in w:
        v = append(v, x)
    while len(v) > 1 and v[0] == v[-1]:
        v = v[1:-1]
    return min((v[j:] + v[:j] for j in range(len(v))), default='')


def b(w):
    v = cyclic(w)
    if not v:
        return 0
    if len(v) == 1:
        return -1
    # Count the nonidentity rotations fixing v.
    return sum(v[j:] + v[:j] == v for j in range(1, len(v)))


def coeff(h, *words):
    """Coefficient of N^(-2h) in the expectation of a product of traces."""
    reduced = [cyclic(w) for w in words]
    return solve(h, *sorted(w for w in reduced if w))


@lru_cache(maxsize=None)
def solve(h, *words):
    if not words:
        return int(h == 0)
    if len(words) > 2*h or any(len(w) == 1 for w in words):
        return 0

    w, rest = words[0], words[1:]
    total = 0

    # Conjugate the color w[0]. Insertions before and after a letter
    # have opposite signs. The insertion at position 0 is on the left.
    # A split increases the number of nonempty traces by one.
    if len(words) < 2*h:
        for j, x in enumerate(w):
            if x == w[0]:
                if j:
                    total -= coeff(h, w[:j], w[j:], *rest)
                total += coeff(h, w[:j+1], w[j+1:], *rest)

    # A join costs N^(-2). Concatenate first and reduce afterwards.
    for i, v in enumerate(rest):
        others = rest[:i] + rest[i+1:]
        for j, x in enumerate(v):
            if x == w[0]:
                total -= coeff(h-1, w + v[j:] + v[:j], *others)
                total += coeff(h-1, w + v[j+1:] + v[:j+1], *others)
    return total


def examples():
    # For distinct letters the tensor flip formula gives the coefficients
    # of E tr(w^2). Two letters give -1/(N^2-1), three give
    # (N^2+1)/(N^2-1)^2. The second moment of tr(ab) is 1/(N^2-1).
    for h in range(1, 5):
        assert coeff(h, 'abab') == -1
        assert coeff(h, 'abcabc') == 2*h-1
        assert coeff(h, 'ab', 'ba') == 1

    # Independent Jacobi integral for the square of tr(abab).
    # In t = N^(-2) the answer is t (2-15t) / ((1-t)(1-9t)).
    for h in range(1, 11):
        assert coeff(h, 'abab', 'baba') == 2 + 3*(9**(h-1)-1)//8

    print('Coefficients of E |tr(w)|^2')
    print('         w    N^0   N^-2   N^-4   N^-6   N^-8')
    for w in ['', 'a', 'aba', 'ab', 'abc', 'abab', 'abcabc', 'ababab', 'abcabacb']:
        values = [coeff(h, w, w[::-1]) for h in range(5)]
        print(f'{w or "1":>10}', *(f'{x:6d}' for x in values))


def sphere(n):
    """Sum b over the sphere of radius n by counting cyclic colorings."""
    total = -3*2**(n//2) if n % 2 else 0
    for tails in range(n//2):
        m = n - 2*tails
        # A nonidentity shift by j leaves a cycle with gcd(m,j) vertices.
        for j in range(1, m):
            k = gcd(m, j)
            fixed = 2**k + 2*(-1)**k
            choices = 1 if tails == 0 else 2**(tails-1)
            total += choices * fixed
    return total


def walk(limit=12):
    print()
    print('P = (a+b+c)/3. Numerators of tau(P^p), b(P^p) and c(P^p)')
    print('  p       3^p       tau         b         c')
    # paths[k] counts walks to a *specified* vertex at distance k.
    paths = [1]
    dist = Counter({'': 1})
    seen = set()
    for p in range(limit+1):
        assert sum(dist.values()) == 3**p
        tau, correction, next_term = 0, 0, 0
        for w, count in dist.items():
            seen.add(w)
            v = w[::-1]
            assert coeff(0, w, v) == int(w == '')
            assert coeff(1, w, v) - 1 + int(w == '') == b(w)
            tau += count * int(w == '')
            correction += count * b(w)
            next_term += count * coeff(2, w, v)
        assert tau == paths[0]
        assert correction == sum(c * sphere(k) for k, c in enumerate(paths))
        paths += [0, 0]
        paths = [3*paths[1]] + [paths[k-1] + 2*paths[k+1] for k in range(1, p+2)]
        print(f'{p:3d}', *(f'{t:9d}' for t in (3**p, tau, correction, next_term)))
        if p < limit:
            new = Counter()
            for w, count in dist.items():
                for x in 'abc':
                    new[append(w, x)] += count
            dist = new
    assert len(seen) == 1 + 3*(2**limit-1)
    print(f'Checked {len(seen)} reduced words, including the identity.')


if __name__ == '__main__':
    examples()
    walk()

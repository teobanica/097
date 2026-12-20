"""Claude's independent word experiments, batched to limit memory use."""
from copy import deepcopy
from itertools import permutations
import numpy as np

rng = np.random.default_rng(2612)
batch = 500


def regular_rep(elements, mul, N):
    """N / |G| copies of the left regular representation, omitting identity."""
    n = len(elements)
    assert N % n == 0
    idx = {g: i for i, g in enumerate(elements)}
    reps = {}
    for g in elements[1:]:
        P = np.zeros((n, n))
        for h in elements:
            P[idx[mul(g, h)], idx[h]] = 1
        reps[g] = np.kron(np.eye(N // n), P)
    return reps


Z2 = ([0, 1], lambda x, y: (x+y) % 2)
Z3 = ([0, 1, 2], lambda x, y: (x+y) % 3)
S3 = (list(permutations(range(3))), lambda p, q: tuple(p[q[i]] for i in range(3)))


def model(groups, N, samples):
    # Reproduce the original order of draws: real parts for the whole
    # sample, then imaginary parts, successively for each factor.
    assert samples % batch == 0
    shape = batch, N, N
    streams = []
    for _ in range(2*len(groups)):
        streams.append(deepcopy(rng))
        for _ in range(samples // batch):
            rng.standard_normal(shape)
    reps = [regular_rep(els, mul, N) for els, mul in groups]
    for _ in range(samples // batch):
        mats = []
        for i, rep in enumerate(reps):
            Z = (streams[2*i].standard_normal(shape)
                 + 1j*streams[2*i+1].standard_normal(shape))/np.sqrt(2)
            Q, R = np.linalg.qr(Z)
            d = np.diagonal(R, axis1=1, axis2=2)
            W = Q * (d/abs(d))[:, None, :]
            Wi = W.conj().transpose(0, 2, 1)
            mats.append({g: W @ D @ Wi for g, D in rep.items()})
        yield mats


def tr(X):
    return np.trace(X, axis1=1, axis2=2)/X.shape[-1]


def se(y):
    return y.std()/np.sqrt(len(y))


def words():
    N, samples = 24, 20000
    values = []
    for x, y, z in model([Z3, Z2, S3], N, samples):
        a, b = x[1], y[1]
        c, h = z[1, 2, 0], z[1, 0, 2]  # 3-cycle, transposition
        ab, ac, bh = a @ b, a @ c, b @ h
        first = tr(ab @ x[2] @ b)
        rotated = tr(x[2] @ b @ ab)
        torsion = tr(b @ a @ b)
        assert np.allclose(first, rotated, atol=1e-12)
        assert np.max(abs(torsion)) < 1e-12
        values.append(N*np.array([first, tr(ab @ ab), tr(ac @ ac @ ac),
                                  tr(ac @ a @ h), tr(bh @ bh), tr(ab @ h), rotated]))
    v = np.concatenate(values, axis=1)
    names = ['a b a^2 b', '(a b)^2', '(a c)^3', 'a c a h', '(b h)^2', 'a b h']
    print(f'N={N}, {samples} samples. c is a 3-cycle, h a transposition.')
    print('word         matches   mean |Tr|^2    standard error')
    for name, nu, row in zip(names, [1, 2, 3, 1, 2, 1], v):
        sq = abs(row)**2
        print(f'{name:12s}  {nu:4d}       {sq.mean():7.3f}        {se(sq):.3f}')
    print(f'Rotation, mean real cross moment: {(v[0]*v[6].conj()).mean().real:.4f}')
    print(f'Non-rotation, mean cross moment: {(v[1]*v[0].conj()).mean():.4f}')
    print('All conjugates b a b passed the torsion trace check.')


def involutions():
    M = 8
    xs, ys = [], []
    for _ in range(5):
        for x, y in model([Z2, Z2], M, 200000):
            ab = x[1] @ y[1]
            xs.append(tr(ab).real)
            ys.append(tr(ab @ ab).real)
    tab, tabab = np.concatenate(xs), np.concatenate(ys)
    print(f'N=8: E Z_abab = {tabab.mean():.5f} +- {se(tabab):.5f} (exact {-1/63:.5f});'
          f' E Z_ab^2 = {(tab**2).mean():.5f} (exact {1/63:.5f})')


def fixed_matrix():
    N, r = 6, 3
    T = np.diag([1., -1, 1, -1, 2, -2])
    T = T/np.sqrt(np.trace(T@T)/N)
    vals = []
    for mats in model([Z2]*r, N, 100000):
        phi = sum(m[1] @ T @ m[1] for m in mats)/r
        vals.append((abs(phi)**2).sum(axis=(1, 2))/N)
    val = np.concatenate(vals)
    print(f'N=6: E||Phi(T)||^2 = {val.mean():.5f} +- {se(val):.5f};'
          f' formula {1/r + (r-1)/(r*(N*N-1)**2):.5f}')


if __name__ == '__main__':
    words()
    involutions()
    fixed_matrix()

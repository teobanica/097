"""One reproducible sample at each even matrix size listed below."""

import numpy as np


def reflection(n, rng):
    shape = n, n//2
    z = rng.standard_normal(shape) + 1j*rng.standard_normal(shape)
    q = np.linalg.qr(z, mode='reduced')[0]
    return 2*q @ q.conj().T - np.eye(n)


def ad(w):
    # Row-major coordinates on M_n.  Ad(w)(x) = w x w*.
    return np.kron(w, w.conj())


def extremes(channel, scalar):
    assert np.allclose(channel, channel.conj().T, atol=1e-12)
    assert np.allclose(channel @ scalar, scalar, atol=1e-12)
    # Subtract the projection onto multiples of I, replacing 1 by 0.
    spec = np.linalg.eigvalsh(channel - np.outer(scalar, scalar))
    return spec[0], spec[-1]


def sample(n, rng):
    s, t, r = [reflection(n, rng) for _ in range(3)]
    for w in (s, t, r):
        assert abs(np.trace(w)) < 1e-12
        assert np.allclose(w @ w, np.eye(n), atol=1e-12)
    scalar = np.eye(n).ravel() / np.sqrt(n)
    phi = (ad(s) + ad(t) + ad(r))/3
    # Phi composed with Ad(s) equals (I + Ad(ts) + Ad(rs))/3.
    a = ad(t @ s)
    b = ad(r @ s)
    assert np.allclose(phi @ ad(s), (np.eye(n*n) + a + b)/3, atol=1e-12)
    psi = (a + a.conj().T + b + b.conj().T)/4
    return (*extremes(phi, scalar), *extremes(psi, scalar))


if __name__ == '__main__':
    rng = np.random.default_rng(20261220)
    print('  N     Phi min     Phi max     Psi min     Psi max')
    for n in (4, 8, 12, 16, 24, 32):
        print(f'{n:3d}', *(f'{x:11.7f}' for x in sample(n, rng)))

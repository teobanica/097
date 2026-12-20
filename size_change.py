"""Theorem 11.3 in M = M_N: d_2(U,B)^2 + d_2(V,B)^2 against
max{3(1-alpha), 2(1-beta)}(1 - d^2/N^2), for random B = W(M_d x 1)W*
and for B improved by a crude hill climb over W."""
import numpy as np
rng = np.random.default_rng(7)
def haar(N):
    Z = (rng.standard_normal((N, N))+1j*rng.standard_normal((N, N)))/np.sqrt(2)
    Q, R = np.linalg.qr(Z); d = np.diag(R); return Q*(d/abs(d))
def refl(N):
    W = haar(N); return W@np.diag(np.r_[np.ones(N//2), -np.ones(N//2)])@W.conj().T
def dist2(X, W, d, N):
    Y = W.conj().T@X@W; m = N//d
    Yb = Y.reshape(d, m, d, m)
    E = np.einsum('iaja->ij', Yb)/m          # partial trace average -> M_d
    return 1 - np.sum(abs(E)**2)/d            # ||X||_2^2 - ||E_B X||_2^2
def norms(U, V, N):
    def ad(X): return np.kron(X, X.conj())
    one = np.eye(N).ravel()/np.sqrt(N); Pr = np.eye(N*N) - np.outer(one, one)
    P = (np.eye(N*N)+ad(U)+ad(V))/3; Q = (ad(U)+ad(U.conj().T)+ad(V)+ad(V.conj().T))/4
    return np.linalg.norm(Pr@P@Pr, 2), np.linalg.norm(Pr@Q@Pr, 2)
N = 16
S1, S2, S3 = refl(N), refl(N), refl(N); U, V = S2@S1, S3@S1
al, be = norms(U, V, N)
print(f"N={N}: alpha={al:.4f}, beta={be:.4f}")
for d in (2, 4, 8):
    bound = max(3*(1-al), 2*(1-be))*(1-d*d/N**2)
    W = haar(N); best = dist2(U, W, d, N)+dist2(V, W, d, N); rand = best
    for it in range(4000):
        H = rng.standard_normal((N, N))+1j*rng.standard_normal((N, N)); H = (H-H.conj().T)*0.05
        Wn = W@np.linalg.qr(np.eye(N)+H)[0]
        val = dist2(U, Wn, d, N)+dist2(V, Wn, d, N)
        if val < best: best, W = val, Wn
    assert bound <= best + 1e-12 and best <= rand + 1e-12
    print(f"  d={d}: random B {rand:.4f}, hill-climbed B {best:.4f}, lower bound {bound:.4f}")

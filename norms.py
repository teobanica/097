"""Norms on traceless matrices for the reflection averages (Theorem 10.2),
the alternating block projections (Theorem 10.5) and Q (Theorem 11.1)."""
import numpy as np
from scipy.sparse.linalg import LinearOperator, eigsh, svds
rng = np.random.default_rng(1220)
solver = np.random.default_rng(784)

def start(n):
    return solver.standard_normal(n) + 1j*solver.standard_normal(n)

def haar(N):
    Z = (rng.standard_normal((N, N)) + 1j*rng.standard_normal((N, N)))/np.sqrt(2)
    Q, R = np.linalg.qr(Z); d = np.diag(R); return Q*(d/abs(d))

def reflection(N):
    W = haar(N); return W @ np.diag(np.r_[np.ones(N//2), -np.ones(N//2)]) @ W.conj().T

def traceless_op(N, f, hermitian=True):
    def mv(v):
        T = v.reshape(N, N); T = T - np.trace(T)/N*np.eye(N)
        Y = f(T); Y = Y - np.trace(Y)/N*np.eye(N); return Y.ravel()
    def rmv(v):
        return mv(v) if hermitian else None
    return LinearOperator((N*N, N*N), matvec=mv, rmatvec=rmv, dtype=complex)

def block_proj(N, p):
    W = haar(N); m = N//p
    def E(T):
        X = W.conj().T @ T @ W; Y = np.zeros_like(X)
        for k in range(p):
            s = slice(k*m, (k+1)*m); Y[s, s] = X[s, s]
        return W @ Y @ W.conj().T
    return E

def opnorm_herm(A):
    vals = eigsh(A, k=2, which='LM', return_eigenvectors=False, tol=1e-8, v0=start(A.shape[0]))
    return max(abs(vals))

def opnorm_general(N, f, fadj):
    def mv(v):
        T = v.reshape(N, N); T = T - np.trace(T)/N*np.eye(N)
        Y = f(T); return (Y - np.trace(Y)/N*np.eye(N)).ravel()
    def rmv(v):
        T = v.reshape(N, N); T = T - np.trace(T)/N*np.eye(N)
        Y = fadj(T); return (Y - np.trace(Y)/N*np.eye(N)).ravel()
    A = LinearOperator((N*N, N*N), matvec=mv, rmatvec=rmv, dtype=complex)
    return svds(A, k=1, return_singular_vectors=False, tol=1e-8, v0=start(A.shape[0]))[0]

print("N   Phi(r=3)  Phi(r=4)   E1E2(2,3)  E1E2(3,3)   Q")
for N in (24, 48, 72):
    S3 = [reflection(N) for _ in range(3)]; S4 = [reflection(N) for _ in range(4)]
    phi3 = opnorm_herm(traceless_op(N, lambda T: sum(S@T@S for S in S3)/3))
    phi4 = opnorm_herm(traceless_op(N, lambda T: sum(S@T@S for S in S4)/4))
    E2, E3 = block_proj(N, 2), block_proj(N, 3)
    e23 = opnorm_general(N, lambda T: E2(E3(T)), lambda T: E3(E2(T)))
    E3b = block_proj(N, 3)
    e33 = opnorm_general(N, lambda T: E3(E3b(T)), lambda T: E3b(E3(T)))
    U, V = S3[1]@S3[0], S3[2]@S3[0]
    q = opnorm_herm(traceless_op(N, lambda T: (U@T@U.conj().T + U.conj().T@T@U + V@T@V.conj().T + V.conj().T@T@V)/4))
    print(f"{N:3d}  {phi3:.4f}    {phi4:.4f}     {e23:.4f}     {e33:.4f}     {q:.4f}")
print(f"lim  {2*np.sqrt(2)/3:.4f}    {np.sqrt(3)/2:.4f}     {(1+np.sqrt(2))/np.sqrt(6):.4f}     {2*np.sqrt(2)/3:.4f}     {np.sqrt(3)/2:.4f}")

"""Independent check of the statements of Section 4 and Appendix A on small matrices.
Random trunks and branches; prints the largest violation of each statement."""
import numpy as np
rng = np.random.default_rng(0); inv, mp = np.linalg.inv, np.linalg.matrix_power

def problem(n, kappa, wn=1.0, diag_var=0.0):
    h = 1/(n+1); k2 = kappa**2*(1+diag_var*np.sin(2*np.pi*h*np.arange(1, n+1)))
    A = (2*np.eye(n)-np.eye(n, k=1)-np.eye(n, k=-1))/h**2-np.diag(k2)
    B = np.diag(2/3/np.diag(A)); return A, B, np.eye(n)-B@A

def nrm(Y, R): return np.linalg.norm(R@Y@inv(R), 2)        # R'R = M

out = {}
def rec(name, x): out[name] = max(out.get(name, -np.inf), x)
for kappa, var in ((0, 0), (16, 0), (16, .5)):
    n, nu = 31, 4; A, B, S = problem(n, kappa, diag_var=var); X = mp(S, nu)
    M = A if kappa == 0 else inv(B); R = np.linalg.cholesky(M).T
    s, Q = np.linalg.eigh(R@S@inv(R)); P = inv(R)@Q              # M-orthonormal modes
    order = np.argsort(-abs(s)); s, P = s[order], P[:, order]
    nm = (np.linalg.eigvalsh(A) < 0).sum(); rec('Lemma 11: count', abs((s > 1).sum()-nm))
    vn = lambda V: np.sqrt(np.einsum('ij,ik,kj->j', V, M, V))
    for p in (2, 5, 9, 14):
        for t in range(20):
            T = rng.standard_normal((n, p)); G = rng.standard_normal((p, n))*1e-3
            Pi = T@np.linalg.solve(T.T@M@T, T.T@M); U = (np.eye(n)-T@G@A)@X
            E = (np.eye(n)-T@G@A)@P; gam = abs(s)**nu*vn(E)
            sin2 = vn(P-Pi@P)**2; d2 = vn((Pi-T@G@A)@P)**2
            rec('Prop 6: identity', abs(U@P-E*s**nu).max())
            rec('Prop 8/(15): splitting, relative', abs(gam**2/(s**(2*nu)*(sin2+d2))-1).max())
            rec('(10): max gamma - norm', gam.max()-nrm(U, R))
            rec('Thm 9/(16): bound - norm', abs(s[p])**nu-nrm(U, R))
            rec('floor - norm', nrm((np.eye(n)-Pi)@X, R)-nrm(U, R))
            L = (s**(2*nu)*sin2).sum()/(s**(2*nu)).sum(); J = (s**(2*nu)*d2).sum()/(s**(2*nu)).sum()
            Ltr = 1-np.trace(np.linalg.solve(T.T@M@T, T.T@M@mp(S, 2*nu)@T))/np.trace(mp(S, 2*nu))
            rec('(22): trace formula', abs(L-Ltr)); rec('min L - L', (s[p:]**(2*nu)).sum()/(s**(2*nu)).sum()-L)
            rec('L + J = |U|_F^2/|X|_F^2, relative', abs((L+J)/((gam**2).sum()/(s**(2*nu)).sum())-1))
            Go = np.linalg.solve(T.T@M@T, T.T@M)@inv(A)
            rec('(19): optimal branch', abs(T@Go@A-Pi).max())
        T = P[:, :p]; G = np.linalg.solve(T.T@A@T, T.T); U = (np.eye(n)-T@G@A)@X
        rec('Prop 13: norm = bound', abs(nrm(U, R)-abs(s[p])**nu))
        rec('Prop 13: rho = bound', abs(max(abs(np.linalg.eigvals(U)))-abs(s[p])**nu))
for k, v in out.items(): print(f'{k:40s} {v: .1e}')

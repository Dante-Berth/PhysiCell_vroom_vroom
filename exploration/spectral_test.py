"""Spectral/exponential diffusion step vs BioFVM-style implicit LOD (2D, zero-flux walls).

Grid, D, lambda come from config/PhysiCell_settings.xml (63x63, dx=1 um).
Sources: one-sided wall influx on x=0 column + secretion blob; uptake blob (cells).
Ground truth: expm_multiply on the sparse semi-discrete operator (exact in time).
"""
import time
import numpy as np
import scipy.sparse as sp
from scipy.fft import dct, idct
from scipy.sparse.linalg import expm_multiply

n, dx = 63, 1.0
rng = np.random.default_rng(0)

# --- discrete 1D Neumann Laplacian (finite volume, same as BioFVM) -------------
def lap1d(n):
    L = sp.diags([np.ones(n - 1), -2 * np.ones(n), np.ones(n - 1)], [-1, 0, 1]).tolil()
    L[0, 0] = -1
    L[-1, -1] = -1
    return L.tocsr() / dx**2

L1 = lap1d(n)
I = sp.identity(n, format="csr")
LAP = sp.kron(I, L1) + sp.kron(L1, I)  # acts on row-major flattened (y, x)

# DCT-II eigenvalues of the Neumann FV Laplacian: -(2-2cos(pi k/n))/dx^2
k = np.arange(n)
lam1 = -(2 - 2 * np.cos(np.pi * k / n)) / dx**2
LAMK = lam1[:, None] + lam1[None, :]  # (ky, kx)


def dct2(a):
    return dct(dct(a, type=2, norm="ortho", axis=0), type=2, norm="ortho", axis=1)


def idct2(a):
    return idct(idct(a, type=2, norm="ortho", axis=0), type=2, norm="ortho", axis=1)


# --- scenario -------------------------------------------------------------------
yy, xx = np.mgrid[0:n, 0:n]
S = np.zeros((n, n))
S[:, 0] += 2.0  # wall influx: conc/min in boundary column
S += 0.5 * np.exp(-((xx - 40) ** 2 + (yy - 30) ** 2) / (2 * 4.0**2))  # secretion blob
U = 0.05 * np.exp(-((xx - 25) ** 2 + (yy - 35) ** 2) / (2 * 6.0**2))  # uptake rate 1/min
rho0 = 1.0 + 5 * np.exp(-((xx - 15) ** 2 + (yy - 15) ** 2) / (2 * 5.0**2))

SUBSTRATES = {  # name: (D, decay)  -- from config
    "anti_tumoral_factor": (3.0, 0.001),
    "tumor_molecule": (2.0, 0.1),
    "cytokine": (0.003, 0.01),
}


# --- BioFVM-style LOD (2D: decay/2 per direction, sources first, implicit) -------
def lod_matrices(D, lam, dt):
    c1 = D * dt / dx**2
    c2 = lam * dt / 2
    M = sp.diags([-c1 * np.ones(n - 1), (1 + 2 * c1 + c2) * np.ones(n), -c1 * np.ones(n - 1)], [-1, 0, 1]).tolil()
    M[0, 0] = 1 + c1 + c2
    M[-1, -1] = 1 + c1 + c2
    return np.linalg.inv(M.toarray())


def run_lod(rho, D, lam, T, dt=0.01, source=True, uptake=True):
    Minv = lod_matrices(D, lam, dt)  # dense inverse == Thomas result up to rounding
    s = S if source else 0 * S
    u = U if uptake else 0 * U
    r = rho.copy()
    for _ in range(int(round(T / dt))):
        r = (r + dt * s) / (1 + dt * u)  # BioFVM bulk source/sink, implicit
        r = Minv @ r @ Minv.T  # x then y solve
    return r


# --- spectral, with optional Strang splitting for uptake --------------------------
def run_spectral(rho, D, lam, T, nsteps, source=True, uptake=True):
    h = T / nsteps
    mu = -(D * LAMK) + lam  # >= lam
    e = np.exp(-mu * h)
    phi = np.where(mu > 0, (1 - e) / np.where(mu > 0, mu, 1), h)
    s = S if source else 0 * S
    u = U if uptake else 0 * U
    half = np.exp(-u * h / 2)
    r = rho.copy()
    shat = dct2(s)
    for _ in range(nsteps):
        r = r * half
        r = idct2(e * dct2(r) + phi * shat)
        r = r * half
    return r


# --- ground truth: exact exponential of the sparse semi-discrete operator --------
def truth(rho, D, lam, T, source=True, uptake=True):
    A = D * LAP - lam * sp.identity(n * n)
    if uptake:
        A = A - sp.diags(U.ravel())
    N = n * n
    s = (S if source else 0 * S).ravel()
    big = sp.bmat([[A, sp.csr_matrix(s[:, None])], [None, sp.csr_matrix((1, 1))]], format="csr")
    v = np.concatenate([rho.ravel(), [1.0]])
    out = expm_multiply(big * T, v)
    return out[:N].reshape(n, n)


def rel(a, b):
    return np.max(np.abs(a - b)) / np.max(np.abs(b))


print(f"grid {n}x{n}, dx={dx} um; T = simulated minutes per comparison")
print(f"{'substrate':22s} {'T':>4s} {'uptake':>6s} | {'LOD(0.01) err':>13s} | spectral err by #steps: 1 / 3 / 15")
for name, (D, lam) in SUBSTRATES.items():
    for T in (6.0, 15.0):
        for up in (False, True):
            ref = truth(rho0, D, lam, T, uptake=up)
            lod = run_lod(rho0, D, lam, T, uptake=up)
            sp_err = [rel(run_spectral(rho0, D, lam, T, ns, uptake=up), ref) for ns in (1, 3, 15)]
            print(f"{name:22s} {T:4.0f} {str(up):>6s} | {rel(lod, ref):13.2e} | " + " / ".join(f"{e:.2e}" for e in sp_err))

# --- mass check (no uptake, no source, zero flux => sum*exp(-lam T)) ------------
D, lam = SUBSTRATES["anti_tumoral_factor"]
r = run_spectral(rho0, D, lam, 15.0, 1, source=False, uptake=False)
print("\nmass check (no source/uptake): spectral", r.sum(), "expected", rho0.sum() * np.exp(-lam * 15.0))
r = run_lod(rho0, D, lam, 15.0, source=False, uptake=False)
print("                               LOD     ", r.sum())

# --- timing (numpy, 1 substrate, 15 min) ----------------------------------------
def tm(f, reps=3):
    t = time.perf_counter()
    for _ in range(reps):
        f()
    return (time.perf_counter() - t) / reps

D, lam = SUBSTRATES["anti_tumoral_factor"]
t_lod = tm(lambda: run_lod(rho0, D, lam, 15.0))
t_sp1 = tm(lambda: run_spectral(rho0, D, lam, 15.0, 1))
t_sp3 = tm(lambda: run_spectral(rho0, D, lam, 15.0, 3))
print(f"\nnumpy timing for 15 min, 1 substrate: LOD 1500 substeps {t_lod*1e3:.1f} ms | spectral 1 step {t_sp1*1e3:.2f} ms | 3 steps {t_sp3*1e3:.2f} ms")
print("(LOD here uses dense-inverse matmuls, not O(N) Thomas; compare operation counts, not these absolute times)")

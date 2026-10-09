

import os
import sys
import json
import time
import argparse
import warnings

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import scipy.linalg as sla
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm

#Parametros 
NX, NY = 100, 10                  
nx, ny = NX + 1, NY + 1           
n = nx * ny                       
N = 2 * n                        
H, NU = 1.0, 1.0                 
C = H / (8.0 * NU)               
TOL_DEF = 1e-14                   
MAXIT = 100

#Orden intercalado, se usa solo para el metodo B
PERM = np.empty(N, dtype=int)
PERM[0::2] = np.arange(n)
PERM[1::2] = n + np.arange(n)


class Frontera:
    """Valores conocidos del vecino exterior (fuera del dominio)."""
    def __init__(self, uin, vyin):
        self.uin = uin      #Velocidad en x del vecino exterior izquierdo, es la entrada
        self.vyin = vyin    #Velocidad en y del vecino exterior izquierdo, es la entrada
        #Los vecinoes exteriores derecho, superior e inferior son 0, son las paredes y la salida
        

#Residuo y Jacobiano 
def desempaquetar(z):
    return z[:n].reshape(nx, ny), z[n:].reshape(nx, ny)


def empaquetar(Vx, Vy):
    return np.concatenate([Vx.ravel(), Vy.ravel()])


def vecinos(V, izq):
    """Devuelve E, W, N, S de cada nodo; los exteriores valen 'izq' (izquierda) o 0 (resto)."""
    P = np.zeros((nx + 2, ny + 2))
    P[1:-1, 1:-1] = V
    P[0, 1:-1] = izq
    return P[2:, 1:-1], P[:-2, 1:-1], P[1:-1, 2:], P[1:-1, :-2]


def residuo(z, bc):
    Vx, Vy = desempaquetar(z)
    Ex, Wx, Nx_, Sx = vecinos(Vx, bc.uin)
    Ey, Wy, Ny_, Sy = vecinos(Vy, bc.vyin)
    Fx = Vx - 0.25 * (Ex + Wx + Nx_ + Sx) + C * (Vx * (Ex - Wx) + Vy * (Nx_ - Sx))
    Fy = Vy - 0.25 * (Ey + Wy + Ny_ + Sy) + C * (Vx * (Ey - Wy) + Vy * (Ny_ - Sy))
    return empaquetar(Fx, Fy)


def jacobiano(z, bc):
    """Jacobiano analitico (2222 x 2222, disperso). Las columnas de los vecinos que no existen no aparecen."""
    Vx, Vy = desempaquetar(z)
    Ex, Wx, Nx_, Sx = vecinos(Vx, bc.uin)
    Ey, Wy, Ny_, Sy = vecinos(Vy, bc.vyin)
    I, Jj = np.meshgrid(np.arange(nx), np.arange(ny), indexing="ij")
    k = I * ny + Jj
    hayE, hayW, hayN, hayS = I < nx - 1, I > 0, Jj < ny - 1, Jj > 0
    rows, cols, vals = [], [], []

    def add(r, c, v, mask=None):
        if mask is None:
            rows.append(r.ravel()); cols.append(c.ravel()); vals.append(v.ravel())
        else:
            rows.append(r[mask]); cols.append(c[mask]); vals.append(v[mask])
    
    #Filas de F^x (indice k)
    add(k, k,     1.0 + C * (Ex - Wx))              
    add(k, n + k, C * (Nx_ - Sx))                   
    add(k, k + ny, -0.25 + C * Vx, hayE)            
    add(k, k - ny, -0.25 - C * Vx, hayW)            
    add(k, k + 1,  -0.25 + C * Vy, hayN)            
    add(k, k - 1,  -0.25 - C * Vy, hayS)
    #Filas de F^y (indice n + k)            
    add(n + k, n + k, 1.0 + C * (Ny_ - Sy))         
    add(n + k, k,     C * (Ey - Wy))                
    add(n + k, n + k + ny, -0.25 + C * Vx, hayE)    
    add(n + k, n + k - ny, -0.25 - C * Vx, hayW)    
    add(n + k, n + k + 1,  -0.25 + C * Vy, hayN)    
    add(n + k, n + k - 1,  -0.25 - C * Vy, hayS)    
    return sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(N, N))


def divergencia(Vx, Vy, bc):
    Ex, Wx, _, _ = vecinos(Vx, bc.uin)
    _, _, Ny_, Sy = vecinos(Vy, bc.vyin)
    return 0.5 * (Ex - Wx) + 0.5 * (Ny_ - Sy)

#Los 9 casos escritos, para verificar que el residuo es el mismo que el del sistema
def rhs_9_casos(A, Vx, Vy, i, j):

    vx, vy = Vx[i, j], Vy[i, j]
    E = A[i + 1, j] if i < NX else 0.0
    W = A[i - 1, j] if i > 0 else 0.0
    Nn = A[i, j + 1] if j < NY else 0.0
    S = A[i, j - 1] if j > 0 else 0.0
    if 0 < i < NX and 0 < j < NY:      #caso 1 interior
        return 0.25 * (E + W + Nn + S) - 0.125 * (vx * (E - W) + vy * (Nn - S))
    if 0 < i < NX and j == 0:          #caso 2 borde inferior
        return 0.25 * (E + W + Nn) - 0.125 * (vx * (E - W) + vy * Nn)
    if 0 < i < NX and j == NY:         #caso 3 borde superior
        return 0.25 * (E + W + S) - 0.125 * (vx * (E - W) - vy * S)
    if i == 0 and 0 < j < NY:          #caso 4 borde izquierdo
        return 0.25 * (E + Nn + S) - 0.125 * (vx * E + vy * (Nn - S))
    if i == NX and 0 < j < NY:         #caso 5 borde derecho
        return 0.25 * (W + Nn + S) - 0.125 * (-vx * W + vy * (Nn - S))
    if i == 0 and j == 0:              #caso 6 esquina inferior izquierda
        return 0.25 * (E + Nn) - 0.125 * (vx * E + vy * Nn)
    if i == NX and j == 0:             #caso 7 esquina inferior derecha 
        return 0.25 * (W + Nn) - 0.125 * (-vx * W + vy * Nn)
    if i == 0 and j == NY:             #caso 8 esquina superior izquierda 
        return 0.25 * (E + S) - 0.125 * (vx * E - vy * S)
    return 0.25 * (W + S) - 0.125 * (-vx * W - vy * S)      #caso 9 esquina superior derecha


def verificaciones(log):
    rng = np.random.default_rng(2026)
    res = {}
    
    z = rng.uniform(-1.0, 1.0, N)
    Vx, Vy = desempaquetar(z)
    F_vec = residuo(z, Frontera(0.0, 0.0))
    F_nod = np.empty(N)
    for i in range(nx):
        for j in range(ny):
            kk = i * ny + j
            F_nod[kk] = Vx[i, j] - rhs_9_casos(Vx, Vx, Vy, i, j)
            F_nod[n + kk] = Vy[i, j] - rhs_9_casos(Vy, Vx, Vy, i, j)
    res["dif_9_casos"] = float(np.abs(F_vec - F_nod).max())
    log(f"  (a) residuo vectorizado vs 18 ecuaciones de los 9 casos : max|dif| = {res['dif_9_casos']:.2e}")
    
    bc = Frontera(1.0, 0.2)
    z = rng.uniform(-0.5, 0.5, N)
    J = jacobiano(z, bc)
    errs = []
    for _ in range(5):
        v = rng.standard_normal(N)
        eps = 1e-6
        fd = (residuo(z + eps * v, bc) - residuo(z - eps * v, bc)) / (2 * eps)
        errs.append(np.abs(J @ v - fd).max() / np.abs(fd).max())
    res["err_jacobiano"] = float(max(errs))
    log(f"  (b) Jacobiano analitico vs diferencias finitas          : error relativo max = {res['err_jacobiano']:.2e}")
    return res

#Inicializacion por gradiente fisico
def inicializar(vx_ent, vy_ent):
    col = 1.0 - np.arange(nx) / NX                    
    Vx0 = vx_ent * np.tile(col[:, None], (1, ny))    #Matriz 2d para Vx 
    Vy0 = vy_ent * np.tile(col[:, None], (1, ny))    #Matriz 2d para Vy
    return Vx0, Vy0

#Metodo para el paso de newton 
def paso_A_inversa(J, F):
    Jinv = sla.inv(J.toarray())
    return -(Jinv @ F)


def factorizar_B(J):
    Jp = J.tocsr()[PERM][:, PERM].tocsc()
    return spla.splu(Jp, permc_spec="NATURAL", diag_pivot_thresh=0.0, options=dict(SymmetricMode=True))


def paso_B_lu(J, F, lu=None):
    if lu is None:
        lu = factorizar_B(J)
    d = lu.solve(-F[PERM])
    dz = np.empty_like(d)
    dz[PERM] = d
    return dz


METODOS = {"A": ("Inversa LAPACK  dz = -inv(J) F", paso_A_inversa),
           "B": ("LU sin pivoteo  J dz = -F", paso_B_lu)}


def newton(z0, bc, metodo, tol, maxit=MAXIT):
    paso = METODOS[metodo][1]
    z = z0.copy()
    F = residuo(z, bc)
    historia = [z.copy()]
    filas = []
    t_total = 0.0
    for k in range(1, maxit + 1):
        F0 = np.linalg.norm(F, np.inf)
        if F0 < tol:
            break
        t0 = time.perf_counter(); J = jacobiano(z, bc); t_ens = time.perf_counter() - t0
        t0 = time.perf_counter(); dz = paso(J, F); t_paso = time.perf_counter() - t0
        z = z + dz
        F = residuo(z, bc)
        t_total += t_ens + t_paso
        filas.append(dict(k=k, F_antes=float(F0), dz_inf=float(np.abs(dz).max()),
                          F_inf=float(np.linalg.norm(F, np.inf)), F_2=float(np.linalg.norm(F)),
                          t_ensamblaje=t_ens, t_paso=t_paso))
        historia.append(z.copy())
    convergio = bool(np.linalg.norm(F, np.inf) < tol)
    return dict(z=z, filas=filas, historia=historia, convergio=convergio, t_total=t_total, F_final=float(np.linalg.norm(F, np.inf)))

#Costo: tiempos, FLOPS, memoria
def mediana_tiempo(fn, rep=5):
    ts = []
    for _ in range(rep):
        t0 = time.perf_counter(); fn(); ts.append(time.perf_counter() - t0)
    return float(np.median(ts)), float(np.min(ts))


def flops_lu_disperso(lu):
    L, U = lu.L.tocsc(), lu.U.tocsr()
    nl = np.diff(L.indptr) - 1          
    nu = np.diff(U.indptr) - 1          
    fact = float(np.sum(nl + 2.0 * nl * nu))
    resol = 2.0 * (L.nnz + U.nnz)
    return fact, resol, L.nnz, U.nnz


def experimento_costo(J, F, log):
    out = {}
    tA, tA_min = mediana_tiempo(lambda: paso_A_inversa(J, F))
    flopA_inv, flopA_mv = 2.0 * N ** 3, 2.0 * N ** 2          
    memA = 2 * N * N * 8                                       
    tB, tB_min = mediana_tiempo(lambda: paso_B_lu(J, F))
    tB_fact, _ = mediana_tiempo(lambda: factorizar_B(J))
    lu = factorizar_B(J)
    tB_sol, _ = mediana_tiempo(lambda: lu.solve(-F[PERM]))
    f_fact, f_sol, nnzL, nnzU = flops_lu_disperso(lu)
    memB = (nnzL + nnzU) * 12                                  
    sin_pivoteo = bool(np.array_equal(lu.perm_r, np.arange(N)))
    tC, _ = mediana_tiempo(lambda: sla.lu_solve(sla.lu_factor(J.toarray()), -F))
    out.update(tC=tC, flopsC=(2.0 / 3.0) * N ** 3 + 2.0 * N ** 2, memC=N * N * 8)
    out.update(dict(
        tA=tA, tA_min=tA_min, tB=tB, tB_min=tB_min, tB_fact=tB_fact, tB_sol=tB_sol,
        flopsA=flopA_inv + flopA_mv, flopsA_inv=flopA_inv, flopsB=f_fact + f_sol, flopsB_fact=f_fact,
        flopsB_sol=f_sol, flops_LU_denso_ref=(2.0 / 3.0) * N ** 3 + 2.0 * N ** 2,
        memA=memA, memB=memB, nnzL=int(nnzL), nnzU=int(nnzU), nnzJ=int(J.nnz),
        ancho_banda=int(np.abs((lambda M: M.row - M.col)(J.tocsr()[PERM][:, PERM].tocoo())).max()),
        sin_pivoteo=sin_pivoteo))

    dzA, dzB = paso_A_inversa(J, F), paso_B_lu(J, F)
    out["dif_pasos"] = float(np.abs(dzA - dzB).max() / max(np.abs(dzA).max(), 1e-300))

    A = J.tocsr()
    diag = np.abs(A.diagonal())
    off = np.asarray(abs(A).sum(axis=1)).ravel() - diag
    out["frac_dominante"] = float(np.mean(diag >= off - 1e-14))
    out["frac_estricta"] = float(np.mean(diag > off + 1e-14))
    out["min_diag_menos_off"] = float(np.min(diag - off))
    U = lu.U.tocsr()
    out["pivote_min"] = float(np.abs(U.diagonal()).min())
    out["crecimiento"] = float(np.abs(U.data).max() / np.abs(A.data).max())
    lu_piv = spla.splu(J.tocsc())                                    
    dz_piv = lu_piv.solve(-F)
    out["dif_vs_pivoteo"] = float(np.abs(dz_piv - paso_B_lu(J, F)).max() / max(np.abs(dz_piv).max(), 1e-300))
    out["cond2"] = float(np.linalg.cond(J.toarray()))
    return out

#Mapas
def _mapa(ax, campo, titulo, cmap, norm=None, etiqueta="", vmin=None, vmax=None):
    im = ax.imshow(campo.T, origin="lower", cmap=cmap, norm=norm, vmin=None if norm else vmin,
                   vmax=None if norm else vmax, aspect="equal", extent=(-0.5, nx - 0.5, -0.5, ny - 0.5),
                   interpolation="nearest")
    ax.set_title(titulo, loc="left", fontsize=11)
    ax.set_ylabel("y (índice j)")
    cb = plt.colorbar(im, ax=ax, fraction=0.035, pad=0.015)
    cb.set_label(etiqueta)
    return im


def fig_mapas(Vx, Vy, bc, ruta, sufijo=""):
    rap = np.sqrt(Vx ** 2 + Vy ** 2)
    div = divergencia(Vx, Vy, bc)
    fig, axs = plt.subplots(4, 1, figsize=(13, 9.6), sharex=True)
    _mapa(axs[0], Vx, "Componente $V^x_{i,j}$", "viridis", etiqueta="m/s", vmin=0, vmax=max(Vx.max(), 1e-12))
    vm = float(np.abs(Vy).max())
    if vm < 1e-9:
        _mapa(axs[1], Vy, "Componente $V^y_{i,j}$ — idénticamente nula", "RdBu_r",
              norm=TwoSlopeNorm(0.0, -1.0, 1.0), etiqueta="m/s")
    else:
        _mapa(axs[1], Vy, "Componente $V^y_{i,j}$", "RdBu_r", norm=TwoSlopeNorm(0.0, -vm, vm), etiqueta="m/s")
    _mapa(axs[2], rap, r"Rapidez $\sqrt{(V^x)^2+(V^y)^2}$", "viridis", etiqueta="m/s", vmin=0, vmax=max(rap.max(), 1e-12))
    dm = float(np.abs(div).max())
    _mapa(axs[3], div, r"Divergencia discreta $\nabla_h\cdot V$ (diagnóstico)", "RdBu_r",
          norm=TwoSlopeNorm(0.0, -max(dm, 1e-12), max(dm, 1e-12)), etiqueta="1/s")
    axs[3].set_xlabel("x (índice i)")
    fig.tight_layout()
    fig.savefig(os.path.join(ruta, f"fig_mapas_calor{sufijo}.png"), dpi=170)
    plt.close(fig)


def fig_inicial_vs_final(V0, Vf, ruta):
    fig, axs = plt.subplots(4, 1, figsize=(13, 9.0), sharex=True)
    vmx = max(1.0, Vf[0].max(), V0[0].max())
    _mapa(axs[0], V0[0], "$V^x$ inicial (gradiente lineal por columnas)", "viridis", etiqueta="m/s", vmin=0, vmax=vmx)
    _mapa(axs[1], Vf[0], "$V^x$ solución de Newton", "viridis", etiqueta="m/s", vmin=0, vmax=vmx)
    vm = max(float(np.abs(V0[1]).max()), float(np.abs(Vf[1]).max()), 1e-9)
    _mapa(axs[2], V0[1], "$V^y$ inicial (gradiente lineal por columnas)", "RdBu_r", norm=TwoSlopeNorm(0.0, -vm, vm), etiqueta="m/s")
    _mapa(axs[3], Vf[1], "$V^y$ solución de Newton", "RdBu_r", norm=TwoSlopeNorm(0.0, -vm, vm), etiqueta="m/s")
    axs[3].set_xlabel("x (índice i)")
    fig.tight_layout()
    fig.savefig(os.path.join(ruta, "fig_inicializacion_vs_solucion.png"), dpi=170)
    plt.close(fig)


def fig_evolucion(historia, ruta):
    K = len(historia) - 1
    idx = list(range(K + 1)) if K <= 5 else [0, 1, 2, 3, K - 1, K]
    fig, axs = plt.subplots(len(idx), 2, figsize=(14, 1.25 * len(idx) + 0.6), sharex=True)
    for r, it in enumerate(idx):
        Vx, Vy = desempaquetar(historia[it])
        axs[r, 0].imshow(Vx.T, origin="lower", cmap="viridis", vmin=0, vmax=1.0, aspect="equal", interpolation="nearest")
        vm = max(float(np.abs(desempaquetar(historia[0])[1]).max()), 1e-9)
        axs[r, 1].imshow(Vy.T, origin="lower", cmap="RdBu_r", norm=TwoSlopeNorm(0.0, -vm, vm), aspect="equal", interpolation="nearest")
        axs[r, 0].set_ylabel(f"k = {it}", rotation=0, labelpad=26, va="center")
        axs[r, 0].set_yticks([]); axs[r, 1].set_yticks([])
    axs[0, 0].set_title("$V^x$ en cada iteración", loc="left"); axs[0, 1].set_title("$V^y$ en cada iteración", loc="left")
    fig.tight_layout()
    fig.savefig(os.path.join(ruta, "fig_evolucion_iteraciones.png"), dpi=150)
    plt.close(fig)


def fig_convergencia(resA, resB, tol, ruta):
    fig, ax = plt.subplots(figsize=(8.2, 4.6))
    for res, nombre, mk in ((resA, "Método A (inversa)", "o"), (resB, "Método B (LU sin pivoteo)", "s")):
        ks = [0] + [f["k"] for f in res["filas"]]
        Fs = [res["filas"][0]["F_antes"]] + [f["F_inf"] for f in res["filas"]]
        ax.semilogy(ks, np.maximum(Fs, 1e-18), marker=mk, label=nombre, alpha=0.85)
    ax.axhline(tol, color="k", ls="--", lw=1)
    ax.text(0.2, tol * 1.6, f"tolerancia {tol:.0e}", fontsize=9)
    ax.set_xlabel("iteración k"); ax.set_ylabel(r"$\|F(z_k)\|_\infty$")
    ax.set_title("Convergencia de Newton–Raphson"); ax.grid(alpha=0.3, which="both"); ax.legend()
    fig.tight_layout(); fig.savefig(os.path.join(ruta, "fig_convergencia.png"), dpi=170); plt.close(fig)


def fig_costo(c, ruta):
    fig, axs = plt.subplots(1, 3, figsize=(13.5, 4.0))
    nombres = ["A: inversa\nLAPACK", "B: LU sin\npivoteo (disperso)", "C (ref.): LU\ndenso LAPACK"]
    col = ["#c0504d", "#2f7fc1", "#9aa5ad"]
    for ax, vals, tit, un in ((axs[0], [c["tA"], c["tB"], c["tC"]], "Tiempo del paso (mediana)", "s"),
                              (axs[1], [c["flopsA"], c["flopsB"], c["flopsC"]], "Operaciones (FLOPs)", "FLOP"),
                              (axs[2], [c["memA"], c["memB"], c["memC"]], "Memoria", "bytes")):
        b = ax.bar(nombres, vals, color=col)
        ax.set_yscale("log"); ax.set_title(tit); ax.set_ylabel(un); ax.grid(alpha=0.3, axis="y", which="both")
        ax.tick_params(axis="x", labelsize=8.5)
        ax.set_ylim(min(vals) / 3, max(vals) * 8)
        for r, v in zip(b, vals):
            ax.text(r.get_x() + r.get_width() / 2, v * 1.2, f"{v:.2e}", ha="center", fontsize=9)
    fig.tight_layout(); fig.savefig(os.path.join(ruta, "fig_costo_metodos.png"), dpi=170); plt.close(fig)

#Programa principal
def correr_escenario(nombre, vx_ent, vy_ent, uin, vyin, tol, ruta, log, completo):
    log(f"\n=== ESCENARIO: {nombre} ===")
    log(f"    entrada exterior: Vx = {uin}, Vy = {vyin};  paredes y salida (exterior) = 0")
    bc = Frontera(uin, vyin)
    Vx0, Vy0 = inicializar(vx_ent, vy_ent)
    z0 = empaquetar(Vx0, Vy0)
    F0 = residuo(z0, bc)
    log(f"    Inicializacion por gradiente: Vx0 {Vx0[0,0]:.2f}->{Vx0[-1,0]:.2f},  Vy0 {Vy0[0,0]:.2f}->{Vy0[-1,0]:.2f}"
        f"   ||F(z0)||_inf = {np.linalg.norm(F0, np.inf):.3e}")
    resA = newton(z0, bc, "A", tol)
    resB = newton(z0, bc, "B", tol)
    for m, r in (("A", resA), ("B", resB)):
        log(f"    Metodo {m}: {len(r['filas'])} iteraciones, convergio = {r['convergio']}, ||F||_inf final = {r['F_final']:.2e}, "
            f"tiempo total Newton = {r['t_total']:.3f} s")
    dif = float(np.abs(resA["z"] - resB["z"]).max())
    log(f"    max|zA - zB| = {dif:.2e}")
    Vx, Vy = desempaquetar(resA["z"])     #Resultado de la inversa
    log(f"    Solucion: max Vx = {Vx.max():.6f}  min Vx = {Vx.min():.3e}  max|Vy| = {np.abs(Vy).max():.3e}  "
        f"max|div| = {np.abs(divergencia(Vx, Vy, bc)).max():.3e}")
    log("\n    Metodo A (inversa) — k   ||F(z_k-1)||inf   ||dz_k||inf    ||F(z_k)||inf    ||F(z_k)||_2")
    for f in resA["filas"]:
        log(f"   {f['k']:2d}   {f['F_antes']:13.3e}   {f['dz_inf']:11.3e}   {f['F_inf']:13.3e}   {f['F_2']:12.3e}")
    #Orden de convergencia estimado
    zs = resA["z"]
    errs = [np.abs(h - zs).max() for h in resA["historia"]]
    ordenes = []
    for a, b_, c_ in zip(errs[:-2], errs[1:-1], errs[2:]):
        if min(a, b_, c_) > 1e-13 and a != b_:
            ordenes.append(float(np.log(c_ / b_) / np.log(b_ / a)))
    out = dict(nombre=nombre, uin=uin, vyin=vyin, F_z0=float(np.linalg.norm(F0, np.inf)),
               A=dict(filas=resA["filas"], convergio=resA["convergio"], t_total=resA["t_total"], F_final=resA["F_final"]),
               B=dict(filas=resB["filas"], convergio=resB["convergio"], t_total=resB["t_total"], F_final=resB["F_final"]),
               dif_AB=dif, max_Vx=float(Vx.max()), min_Vx=float(Vx.min()), max_abs_Vy=float(np.abs(Vy).max()),
               max_abs_div=float(np.abs(divergencia(Vx, Vy, bc)).max()), ordenes=ordenes,
               Vx_perfil_j5=[float(v) for v in Vx[:, ny // 2]], Vx_i0=[float(v) for v in Vx[0, :]])
    suf = "" if completo else "_" + nombre.split()[0].lower()
    fig_mapas(Vx, Vy, bc, ruta, suf)
    if completo:
        fig_inicial_vs_final((Vx0, Vy0), (Vx, Vy), ruta)
        fig_evolucion(resA["historia"], ruta)
        fig_convergencia(resA, resB, tol, ruta)
        np.savetxt(os.path.join(ruta, "Vx.csv"), Vx, delimiter=",", fmt="%.12e")
        np.savetxt(os.path.join(ruta, "Vy.csv"), Vy, delimiter=",", fmt="%.12e")
        with open(os.path.join(ruta, "iteraciones_newton.csv"), "w", encoding="utf8") as fh:
            fh.write("metodo,k,F_inf_antes,dz_inf,F_inf,F_2,t_ensamblaje_s,t_paso_s\n")
            for m, r in (("A", resA), ("B", resB)):
                for f in r["filas"]:
                    fh.write(f"{m},{f['k']},{f['F_antes']:.6e},{f['dz_inf']:.6e},{f['F_inf']:.6e},{f['F_2']:.6e},"
                             f"{f['t_ensamblaje']:.6e},{f['t_paso']:.6e}\n")
    return out, resA, resB, bc, z0


def main():
    ap = argparse.ArgumentParser(description="Avance 2 — Navier–Stokes 2D con Newton–Raphson")
    ap.add_argument("--uin", type=float, default=1.0, help="Vx de entrada (valor exterior izquierdo)")
    ap.add_argument("--vy0", type=float, default=0.2, help="Vy en la entrada para la inicializacion (0.2 o 0.5)")
    ap.add_argument("--vy-in", type=float, default=None, help="Vy del dato de entrada (por defecto = vy0)")
    ap.add_argument("--tol", type=float, default=TOL_DEF, help="tolerancia ||F||_inf (por defecto 1e-14)")
    ap.add_argument("--out", default="resultados_avance2", help="carpeta de salida")
    args = ap.parse_args()
    warnings.filterwarnings("ignore")
    os.makedirs(args.out, exist_ok=True)
    lineas = []

    def log(s=""):
        print(s, flush=True); lineas.append(s)

    vyin = args.vy0 if args.vy_in is None else args.vy_in
    log("AVANCE 2 — Navier–Stokes 2D, Newton–Raphson, malla 100x10 (101x11 nodos), h = 1, nu = 1, grad P = 0")
    log(f"N = {N} ecuaciones no lineales;  tolerancia ||F||_inf < {args.tol:.1e}  (eps maquina = {np.finfo(float).eps:.2e})")
    log("\n[0] VERIFICACIONES")
    ver = verificaciones(log)

    principal, resA, resB, bc, z0 = correr_escenario(
        f"principal (entrada Vx={args.uin}, Vy={vyin})", args.uin, args.vy0, args.uin, vyin, args.tol, args.out, log, True)
    comparacion, _, _, _, _ = correr_escenario(
        "alterno (entrada horizontal, Vy de entrada = 0)", args.uin, args.vy0, args.uin, 0.0, args.tol, args.out, log, False)

    log("\n[3] EXPERIMENTO DE COSTO DEL PASO DE NEWTON (Jacobiano en z0, N = %d)" % N)
    J0 = jacobiano(z0, bc)
    F0 = residuo(z0, bc)
    costo = experimento_costo(J0, F0, log)
    log(f"    nnz(J) = {costo['nnzJ']}  (densidad {costo['nnzJ']/N**2:.4%});  ancho de banda tras reordenar por nodos = {costo['ancho_banda']}")
    log(f"    LU de B realmente sin pivoteo (perm_r = identidad): {costo['sin_pivoteo']}")
    log("\n    Metodo                        tiempo [s]   FLOPs        memoria [MB]   GFLOP/s efectivos")
    log(f"    A  inversa LAPACK + matvec    {costo['tA']:.4e}   {costo['flopsA']:.3e}   {costo['memA']/1e6:10.2f}   {costo['flopsA']/costo['tA']/1e9:8.2f}")
    log(f"    B  LU sin pivoteo (disperso)  {costo['tB']:.4e}   {costo['flopsB']:.3e}   {costo['memB']/1e6:10.2f}   {costo['flopsB']/costo['tB']/1e9:8.2f}")
    log(f"       (B: factorizar {costo['tB_fact']:.3e} s + resolver {costo['tB_sol']:.3e} s;  nnz(L)={costo['nnzL']}, nnz(U)={costo['nnzU']})")
    log(f"    C  (ref.) LU denso LAPACK     {costo['tC']:.4e}   {costo['flopsC']:.3e}   {costo['memC']/1e6:10.2f}   {costo['flopsC']/costo['tC']/1e9:8.2f}")
    log(f"    razon A/C (inversa vs resolver, ambos densos): tiempo = {costo['tA']/costo['tC']:.1f}x   FLOPs = {costo['flopsA']/costo['flopsC']:.1f}x")
    log(f"    razon C/B (denso vs disperso, ambos LU)      : tiempo = {costo['tC']/costo['tB']:.1f}x   FLOPs = {costo['flopsC']/costo['flopsB']:.0f}x")
    log(f"    razon A/B:  tiempo = {costo['tA']/costo['tB']:.1f}x   FLOPs = {costo['flopsA']/costo['flopsB']:.1f}x   memoria = {costo['memA']/costo['memB']:.1f}x")
    log(f"    ambos pasos coinciden: max|dzA - dzB| / max|dz| = {costo['dif_pasos']:.2e}")
    log(f"    LU sin pivoteo vs con pivoteo: diferencia relativa = {costo['dif_vs_pivoteo']:.2e}")
    log(f"    dominancia diagonal por filas (J en z0): debil {costo['frac_dominante']:.1%}, estricta {costo['frac_estricta']:.1%}, "
        f"min(|Jii| - sum|Jij|) = {costo['min_diag_menos_off']:.3f}")
    log(f"    pivote minimo |u_kk| = {costo['pivote_min']:.3f},  factor de crecimiento max|U|/max|J| = {costo['crecimiento']:.2f},  cond_2(J) = {costo['cond2']:.1f}")
    Jf = jacobiano(resA["z"], bc)
    Af = Jf.tocsr(); dg = np.abs(Af.diagonal()); of = np.asarray(abs(Af).sum(axis=1)).ravel() - dg
    costo["frac_dominante_sol"] = float(np.mean(dg >= of - 1e-14))
    costo["min_diag_menos_off_sol"] = float(np.min(dg - of))
    log(f"    dominancia diagonal por filas (J en la solucion): debil {costo['frac_dominante_sol']:.1%}, min(|Jii| - sum|Jij|) = {costo['min_diag_menos_off_sol']:.3f}")
    fig_costo(costo, args.out)

    with open(os.path.join(args.out, "costo_metodos.csv"), "w", encoding="utf8") as fh:
        fh.write("metodo,tiempo_s,flops,memoria_bytes\n")
        fh.write(f"A_inversa_LAPACK,{costo['tA']:.6e},{costo['flopsA']:.6e},{costo['memA']}\n")
        fh.write(f"B_LU_sin_pivoteo,{costo['tB']:.6e},{costo['flopsB']:.6e},{costo['memB']}\n")
        fh.write(f"C_ref_LU_denso_LAPACK,{costo['tC']:.6e},{costo['flopsC']:.6e},{costo['memC']}\n")
    with open(os.path.join(args.out, "resultados.json"), "w", encoding="utf8") as fh:
        json.dump(dict(verificaciones=ver, principal=principal, alterno=comparacion, costo=costo,
                       parametros=dict(NX=NX, NY=NY, nodos=n, N=N, tol=args.tol, vy0=args.vy0, vy_in=vyin, uin=args.uin)),
                  fh, indent=1, ensure_ascii=False)
    with open(os.path.join(args.out, "salida_consola.txt"), "w", encoding="utf8") as fh:
        fh.write("\n".join(lineas))
    log(f"\nListo. Resultados y figuras en: {os.path.abspath(args.out)}")


if __name__ == "__main__":
    main()

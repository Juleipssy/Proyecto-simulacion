
import os
import json
import time
import argparse
import warnings
import numpy as np
import scipy.sparse as sp
import scipy.linalg as sla
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt 

#Parametros 
NX, NY = 100, 10                  
nx, ny = NX + 1, NY + 1           
n = nx * ny                       
N = 2 * n                         
H_MALLA, NU = 1.0, 1.0            
C = H_MALLA / (8.0 * NU)          
UIN, VIN = 1.0, 0.2               
VY0 = 0.2                       

TOL_NEWTON = 1e-14       #Criterio de parada de newton       
MAXIT_NEWTON = 100
TOL_LINEAL = 1e-10       #Criterio de parada del sistema lineal
MAXIT_LINEAL = 20000     #Tope de interaciones internas        

#Modelo en forma de matrices
def vecinos(M, izq):
    P = np.zeros((nx + 2, ny + 2))
    P[1:-1, 1:-1] = M
    P[0, 1:-1] = izq
    return P[2:, 1:-1], P[:-2, 1:-1], P[1:-1, 2:], P[1:-1, :-2]


def residuo(U, V):
    EU, WU, NU_, SU = vecinos(U, UIN)
    EV, WV, NV, SV = vecinos(V, VIN)
    FU = U - 0.25 * (EU + WU + NU_ + SU) + C * (U * (EU - WU) + V * (NU_ - SU))
    FV = V - 0.25 * (EV + WV + NV + SV) + C * (U * (EV - WV) + V * (NV - SV))
    return FU, FV


def inicializar():
    #Inicializacion del avance 2
    col = 1.0 - np.arange(nx) / NX
    U0 = UIN * np.tile(col[:, None], (1, ny))
    V0 = VY0 * np.tile(col[:, None], (1, ny))
    return U0, V0


class Coeficientes:
    #Entradas del jacobiano en forma matricial
    def __init__(self, U, V):
        EU, WU, NU_, SU = vecinos(U, UIN)
        EV, WV, NV, SV = vecinos(V, VIN)
        I, Jj = np.meshgrid(np.arange(nx), np.arange(ny), indexing="ij")
        self.dUU = 1.0 + C * (EU - WU)
        self.dUV = C * (NU_ - SU)
        self.dVU = C * (EV - WV)
        self.dVV = 1.0 + C * (NV - SV)
        self.aE = np.where(I < NX, -0.25 + C * U, 0.0)
        self.aW = np.where(I > 0, -0.25 - C * U, 0.0)
        self.aN = np.where(Jj < NY, -0.25 + C * V, 0.0)
        self.aS = np.where(Jj > 0, -0.25 - C * V, 0.0)


def desplazar(M):
    P = np.zeros((nx + 2, ny + 2))
    P[1:-1, 1:-1] = M
    return P[2:, 1:-1], P[:-2, 1:-1], P[1:-1, 2:], P[1:-1, :-2]


def aplicar_J(c, HU, HV):
    #Producto JxH en forma matricial para cada nodo
    E, W, Nn, S = desplazar(HU)
    JU = c.dUU * HU + c.dUV * HV + c.aE * E + c.aW * W + c.aN * Nn + c.aS * S
    E, W, Nn, S = desplazar(HV)
    JV = c.dVV * HV + c.dVU * HU + c.aE * E + c.aW * W + c.aN * Nn + c.aS * S
    return JU, JV


def prod(AU, AV, BU, BV):
    return float(np.sum(AU * BU) + np.sum(AV * BV))

def norma(AU, AV):
    return np.sqrt(prod(AU, AV, AU, AV))

#Jacobiano ensamblado para analizar la estructura y para comparacion
def empaquetar(U, V):
    return np.concatenate([U.ravel(), V.ravel()])

def desempaquetar(z):
    return z[:n].reshape(nx, ny), z[n:].reshape(nx, ny)


def jacobiano(U, V):
    c = Coeficientes(U, V)
    I, Jj = np.meshgrid(np.arange(nx), np.arange(ny), indexing="ij")
    k = I * ny + Jj
    hayE, hayW, hayN, hayS = I < NX, I > 0, Jj < NY, Jj > 0
    rows, cols, vals = [], [], []

    def add(r, cc, v, mask=None):
        m = np.ones_like(r, dtype=bool) if mask is None else mask
        rows.append(r[m]); cols.append(cc[m]); vals.append(v[m])

    add(k, k, c.dUU); add(k, n + k, c.dUV)
    add(k, k + ny, c.aE, hayE); add(k, k - ny, c.aW, hayW); add(k, k + 1, c.aN, hayN); add(k, k - 1, c.aS, hayS)
    add(n + k, n + k, c.dVV); add(n + k, k, c.dVU)
    add(n + k, n + k + ny, c.aE, hayE); add(n + k, n + k - ny, c.aW, hayW)
    add(n + k, n + k + 1, c.aN, hayN); add(n + k, n + k - 1, c.aS, hayS)
    return sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(N, N))

#Metodos iterativos para el sistema lineal
class Contador:
    def __init__(self):
        self.matvec = 0       
        self.vec = 0          

def resolver_jacobi(c, RU, RV, tol, maxit, **_):
    cnt = Contador()
    HU, HV = np.zeros((nx, ny)), np.zeros((nx, ny))
    nR = norma(RU, RV)
    hist = []
    for m in range(maxit + 1):
        #Suma de los terminos de la diagonal evaluada con H^(m)
        E, W, Nn, S = desplazar(HU)
        SU = c.dUV * HV + c.aE * E + c.aW * W + c.aN * Nn + c.aS * S
        E, W, Nn, S = desplazar(HV)
        SV = c.dVU * HU + c.aE * E + c.aW * W + c.aN * Nn + c.aS * S
        cnt.matvec += 1
        #Residuo de H^(m)
        rU, rV = RU - SU - c.dUU * HU, RV - SV - c.dVV * HV
        hist.append(norma(rU, rV) / nR); cnt.vec += 2
        if hist[-1] < tol:
            break
        #Actualizacion de Jacobi 
        HU = (RU - SU) / c.dUU
        HV = (RV - SV) / c.dVV
        cnt.vec += 1
    return HU, HV, dict(iteraciones=len(hist) - 1, hist=hist, matvec=cnt.matvec, vec=cnt.vec,
                        memoria_floats=8 * n + 6 * N)


def resolver_gauss_seidel(c, RU, RV, tol, maxit, **_):
    cnt = Contador()
    HU, HV = np.zeros((nx, ny)), np.zeros((nx, ny))
    dUU, dUV, dVU, dVV = (c.dUU.tolist(), c.dUV.tolist(), c.dVU.tolist(), c.dVV.tolist())
    aE, aW, aN, aS = c.aE.tolist(), c.aW.tolist(), c.aN.tolist(), c.aS.tolist()
    ru, rv = RU.tolist(), RV.tolist()
    hu, hv = HU.tolist(), HV.tolist()
    nR = norma(RU, RV)
    hist = [1.0]                                   
    for m in range(1, maxit + 1):
        #Barrido de la matriz HU
        for i in range(nx):
            for j in range(ny):
                s = dUV[i][j] * hv[i][j]
                if i < NX: s += aE[i][j] * hu[i + 1][j]     
                if i > 0:  s += aW[i][j] * hu[i - 1][j]      
                if j < NY: s += aN[i][j] * hu[i][j + 1]      
                if j > 0:  s += aS[i][j] * hu[i][j - 1]      
                hu[i][j] = (ru[i][j] - s) / dUU[i][j]
        #Barrido de la matriz HV
        for i in range(nx):
            for j in range(ny):
                s = dVU[i][j] * hu[i][j]
                if i < NX: s += aE[i][j] * hv[i + 1][j]
                if i > 0:  s += aW[i][j] * hv[i - 1][j]
                if j < NY: s += aN[i][j] * hv[i][j + 1]
                if j > 0:  s += aS[i][j] * hv[i][j - 1]
                hv[i][j] = (rv[i][j] - s) / dVV[i][j]
        cnt.matvec += 1
        #Residuo para el criterio de parada 
        HU, HV = np.array(hu), np.array(hv)
        JU, JV = aplicar_J(c, HU, HV)
        hist.append(norma(RU - JU, RV - JV) / nR)
        cnt.matvec += 1; cnt.vec += 2
        if hist[-1] < tol:
            break
    return HU, HV, dict(iteraciones=len(hist) - 1, hist=hist, matvec=cnt.matvec, vec=cnt.vec,
                        memoria_floats=8 * n + 4 * N)


def resolver_richardson(c, RU, RV, tol, maxit, **_):
    cnt = Contador()
    HU, HV = np.zeros((nx, ny)), np.zeros((nx, ny))
    nR = norma(RU, RV)
    hist = []
    for m in range(maxit + 1):
        JU, JV = aplicar_J(c, HU, HV); cnt.matvec += 1
        rU, rV = RU - JU, RV - JV
        hist.append(norma(rU, rV) / nR); cnt.vec += 2
        if hist[-1] < tol:
            break
        HU = HU + rU                         
        HV = HV + rV
        cnt.vec += 1
    return HU, HV, dict(iteraciones=len(hist) - 1, hist=hist, matvec=cnt.matvec, vec=cnt.vec,
                        memoria_floats=8 * n + 5 * N)

ITERATIVOS = {                                   
    "Richardson":             resolver_richardson,
    "Jacobi":                 resolver_jacobi,
    "Gauss-Seidel":           resolver_gauss_seidel,
}




#Metodo de comparacion del avance 2, inversa del jacobiano
def paso_A_inversa(J, F):
    """Metodo A (Avance 2): X^{k+1} = X^k - J^{-1} F  ->  H = -inv(J) F  (inversa densa con LAPACK)."""
    return -(sla.inv(J.toarray()) @ F)

#Metodo de newton-raphson
def newton(metodo, U0, V0, tol=TOL_NEWTON, tol_lin=TOL_LINEAL, maxit=MAXIT_NEWTON, acople=True):
    U, V = U0.copy(), V0.copy()
    FU, FV = residuo(U, V)
    filas, historia = [], [(U.copy(), V.copy())]
    t_total = 0.0
    for k in range(1, maxit + 1):
        F_antes = max(np.abs(FU).max(), np.abs(FV).max())
        if F_antes < tol:
            break
        t0 = time.perf_counter()
        if metodo == "A":
            J = jacobiano(U, V)                               
            F = empaquetar(FU, FV)
            if acople:
                h = paso_A_inversa(J, F)
            else:
                h = np.concatenate([paso_A_inversa(J[:n, :n], F[:n]), paso_A_inversa(J[n:, n:], F[n:])])
            HU, HV = desempaquetar(h)
            info = dict(iteraciones=0, hist=[], matvec=0, vec=0)
        else:
            c = Coeficientes(U, V)                            
            if not acople:
                c.dUV = np.zeros_like(c.dUV)
                c.dVU = np.zeros_like(c.dVU)
            HU, HV, info = ITERATIVOS[metodo](c, -FU, -FV, tol_lin, MAXIT_LINEAL)
        t_paso = time.perf_counter() - t0
        t_total += t_paso
        lineal_ok = True
        if metodo != "A":
            ultimo = info["hist"][-1]
            lineal_ok = bool(np.isfinite(ultimo) and ultimo < tol_lin)
        if lineal_ok:
            U, V = U + HU, V + HV                             
            FU, FV = residuo(U, V)
        filas.append(dict(k=k, F_antes=float(F_antes), H_inf=float(max(np.abs(HU).max(), np.abs(HV).max())),
                          lineal_convergio=lineal_ok,
                          F_inf=float(max(np.abs(FU).max(), np.abs(FV).max())),
                          F_2=float(norma(FU, FV)), iter_lineal=int(info["iteraciones"]),
                          matvec=int(info["matvec"]), vec=int(info["vec"]), t_paso=t_paso,
                          hist_lineal=[float(x) for x in info["hist"]],
                          residuo_real=float(info.get("residuo_real", info["hist"][-1] if info["hist"] else 0.0)),
                          memoria_floats=int(info.get("memoria_floats", 0))))
        if not lineal_ok:                                     
            break
        historia.append((U.copy(), V.copy()))
    F_fin = max(np.abs(FU).max(), np.abs(FV).max())
    return dict(U=U, V=V, filas=filas, historia=historia, convergio=bool(F_fin < tol),
                falla_lineal=bool(filas and not filas[-1]["lineal_convergio"]),
                F_final=float(F_fin), t_total=t_total)

#Analisis de la estructura del jacobiano
def analizar_jacobiano(U, V, tol_lin):
    J = jacobiano(U, V)
    A = J.toarray()
    out = {}
    out["nnz"] = int(J.nnz)
    out["densidad"] = float(J.nnz / N ** 2)
    out["ancho_banda_UU"] = int(ny)
    #Simetria
    out["asim_max"] = float(np.abs(A - A.T).max())
    out["asim_rel_frob"] = float(np.linalg.norm(A - A.T) / np.linalg.norm(A))
    S = 0.5 * (A + A.T)
    out["lam_min_parte_simetrica"] = float(np.linalg.eigvalsh(S).min())
    #Dominancia diagonal por filas
    d = np.abs(np.diag(A)); off = np.abs(A).sum(axis=1) - d
    out["filas_dominantes_debil"] = float(np.mean(d >= off - 1e-14))
    out["filas_dominantes_estricta"] = float(np.mean(d > off + 1e-14))
    out["min_diag_menos_off"] = float(np.min(d - off))
    out["diag_min"], out["diag_max"] = float(np.diag(A).min()), float(np.diag(A).max())
    #Espectro de J
    ev = np.linalg.eigvals(A)
    out["lam_re_min"], out["lam_re_max"] = float(ev.real.min()), float(ev.real.max())
    out["lam_im_max"] = float(np.abs(ev.imag).max())
    #Radios espectrales de las matrices de iteracion
    I_ = np.eye(N)
    Q = {"richardson": I_,                       
         "jacobi": np.diag(np.diag(A)),         
         "gs": np.tril(A)}                      
    for m, Qm in Q.items():
        G = I_ - np.linalg.solve(Qm, A)
        out[f"rho_{m}"] = float(np.abs(np.linalg.eigvals(G)).max())
    out["cond2"] = float(np.linalg.cond(A))
    for m in ("jacobi", "gs", "richardson"):
        out[f"iter_predichas_{m}"] = float(np.log(tol_lin) / np.log(out[f"rho_{m}"]))
    return out, J


def radios_por_direccion(U, V):
    A = jacobiano(U, V).toarray()
    out = {}
    for nombre, B in (("U", A[:n, :n]), ("V", A[n:, n:])):
        I_ = np.eye(n)
        Q = {"richardson": I_, "jacobi": np.diag(np.diag(B)), "gs": np.tril(B)}
        for m, Qm in Q.items():
            G = I_ - np.linalg.solve(Qm, B)
            out[f"rho_{m}_{nombre}"] = float(np.abs(np.linalg.eigvals(G)).max())
    return out


def fig_acoplado_vs_direcciones(res, res_dir, elegido, tol, ruta):
    fig, ax = plt.subplots(figsize=(8.6, 4.6))
    for r, et, ls, mk in ((res[elegido], f"acoplado (J completo) con {elegido}", "-", "s"),
                          (res_dir[elegido], f"por direcciones (J_UU y J_VV) con {elegido}", "--", "o")):
        f = r["filas"]
        ks = [0] + [x["k"] for x in f]
        Fs = [f[0]["F_antes"]] + [x["F_inf"] for x in f]
        ax.semilogy(ks, np.maximum(Fs, 1e-18), marker=mk, ms=5, lw=1.8, ls=ls, color=COL[elegido] if ls == "-" else "#184f95",
                    label=f"{et} ({len(f)} it.)", mfc="white" if mk == "o" else None)
    ax.axhline(tol, color=INK2, ls="--", lw=1)
    ax.text(0.1, tol * 3, f"tolerancia {tol:.0e}", fontsize=9, color=INK2)
    ax.set_xlabel("iteración de Newton k"); ax.set_ylabel(r"$\|F(X^k)\|_\infty$")
    ax.set_title("Newton acoplado vs por direcciones", fontsize=11, color=INK, loc="left")
    _estilo(ax); ax.legend(frameon=False, fontsize=9)
    fig.tight_layout(); fig.savefig(os.path.join(ruta, "fig_acoplado_vs_direcciones.png"), dpi=170); plt.close(fig)



def rhs_9_casos(A, Vx, Vy, i, j):
    """Los 9 tipos de nodo del Avance 1 escritos uno a uno (vecinos exteriores = 0)."""
    vx, vy = Vx[i, j], Vy[i, j]
    E = A[i + 1, j] if i < NX else 0.0
    W = A[i - 1, j] if i > 0 else 0.0
    Nn = A[i, j + 1] if j < NY else 0.0
    S = A[i, j - 1] if j > 0 else 0.0
    return 0.25 * (E + W + Nn + S) - 0.125 * (vx * (E - W) + vy * (Nn - S))


def verificaciones(log):
    global UIN, VIN
    rng = np.random.default_rng(2026)
    res = {}
    U, V = rng.uniform(-1, 1, (nx, ny)), rng.uniform(-1, 1, (nx, ny))
    uin, vin = UIN, VIN
    UIN, VIN = 0.0, 0.0
    FU, FV = residuo(U, V)
    dif = 0.0
    for i in range(nx):
        for j in range(ny):
            dif = max(dif, abs(FU[i, j] - (U[i, j] - rhs_9_casos(U, U, V, i, j))),
                      abs(FV[i, j] - (V[i, j] - rhs_9_casos(V, U, V, i, j))))
    UIN, VIN = uin, vin
    res["dif_9_casos"] = float(dif)
    log(f"  (a) residuo matricial vs 18 ecuaciones de los 9 casos      : max|dif| = {dif:.2e}")
    U, V = rng.uniform(-0.5, 0.5, (nx, ny)), rng.uniform(-0.5, 0.5, (nx, ny))
    J = jacobiano(U, V)
    errs = []
    for _ in range(5):
        dU, dV = rng.standard_normal((nx, ny)), rng.standard_normal((nx, ny))
        eps = 1e-6
        Fp = empaquetar(*residuo(U + eps * dU, V + eps * dV))
        Fm = empaquetar(*residuo(U - eps * dU, V - eps * dV))
        fd = (Fp - Fm) / (2 * eps)
        errs.append(np.abs(J @ empaquetar(dU, dV) - fd).max() / np.abs(fd).max())
    res["err_jacobiano"] = float(max(errs))
    log(f"  (b) Jacobiano vs diferencias finitas                      : error relativo max = {res['err_jacobiano']:.2e}")
    c = Coeficientes(U, V)
    errs = []
    for _ in range(5):
        HU, HV = rng.standard_normal((nx, ny)), rng.standard_normal((nx, ny))
        JU, JV = aplicar_J(c, HU, HV)
        ref = J @ empaquetar(HU, HV)
        errs.append(np.abs(empaquetar(JU, JV) - ref).max() / np.abs(ref).max())
    res["err_forma_matricial"] = float(max(errs))
    log(f"  (c) J·H en forma matricial vs J ensamblada · [HU ; HV]     : error relativo max = {res['err_forma_matricial']:.2e}")
    return res

COL = {"Jacobi": "#2a78d6", "Gauss-Seidel": "#eb6834", "Richardson": "#1baf7a", "A": "#6250d6"}
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e1e0d9"


def _estilo(ax):
    ax.grid(True, color=GRID, lw=0.7, which="major")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#c3c2b7")
    ax.tick_params(colors=INK2, labelsize=10)
    ax.xaxis.label.set_color(INK2); ax.yaxis.label.set_color(INK2)


def fig_estructura(J, ruta):
    fig, ax = plt.subplots(figsize=(6.2, 6.2))
    ax.spy(J, markersize=0.35, color="#2a78d6", precision="present")   
    ax.axhline(n - 0.5, color=INK2, lw=0.8); ax.axvline(n - 0.5, color=INK2, lw=0.8)
    for (x, y, t) in ((n / 2, n / 2, "$J_{UU}$"), (1.5 * n, n / 2, "$J_{UV}$"),
                      (n / 2, 1.5 * n, "$J_{VU}$"), (1.5 * n, 1.5 * n, "$J_{VV}$")):
        ax.text(x + 250, y - 180, t, fontsize=13, color=INK)
    ax.set_title(f"Estructura de J (2 222 × 2 222, nnz = {J.nnz})", fontsize=11, color=INK, loc="left")
    ax.tick_params(labelsize=8, colors=INK2)
    fig.tight_layout(); fig.savefig(os.path.join(ruta, "fig_estructura_jacobiano.png"), dpi=170); plt.close(fig)


def fig_convergencia_lineal(res, tol_lin, ruta):
    """Residuo relativo del sistema lineal en el PRIMER paso de Newton, para los tres metodos aplicables."""
    fig, ax = plt.subplots(figsize=(8.6, 4.6))
    m_max = max(len(res[nm]["filas"][0]["hist_lineal"]) for nm in ITERATIVOS if not res[nm]["falla_lineal"])
    x_max = int(1.12 * m_max)
    for nombre in ITERATIVOS:
        h = res[nombre]["filas"][0]["hist_lineal"]
        nota = ", no converge" if res[nombre]["falla_lineal"] else ""
        ax.semilogy(range(min(len(h), x_max + 1)), h[:x_max + 1], color=COL[nombre], lw=1.8,
                    ls="--" if nombre == "Richardson" else "-", label=f"{nombre} ({len(h) - 1} it.{nota})")
        if res[nombre]["falla_lineal"]:
            ax.text(x_max * 0.98, h[x_max] * 0.45, f"sigue creciendo: {h[-1]:.1e} en m = {len(h) - 1}",
                    ha="right", va="top", fontsize=9, color=INK2)
    ax.set_xlim(-0.02 * x_max, x_max)
    ax.axhline(tol_lin, color=INK2, ls="--", lw=1)
    ax.text(5, tol_lin * 2.2, f"tolerancia {tol_lin:.0e}", fontsize=9, color=INK2)
    ax.set_xlabel("iteración del método lineal m")
    ax.set_ylabel(r"$\|J\,H^{(m)}+F\|_2\,/\,\|F\|_2$")
    ax.set_title("Convergencia del sistema lineal en el primer paso de Newton (k = 1)", fontsize=11, color=INK, loc="left")
    _estilo(ax); ax.legend(frameon=False, fontsize=9)
    fig.tight_layout(); fig.savefig(os.path.join(ruta, "fig_convergencia_lineal.png"), dpi=170); plt.close(fig)


def fig_newton_vs_lineal(res, elegido, tol, tol_lin, ruta):
    """Izquierda: lazo externo (Newton). Derecha: lazo interno (sistema lineal) del metodo elegido."""
    fig, axs = plt.subplots(1, 2, figsize=(10, 4.4))
    ax = axs[0]
    for m, et, mk in (("A", "Newton con inversa (A)", "o"), (elegido, f"Newton con {elegido}", "s")):
        f = res[m]["filas"]
        ks = [0] + [x["k"] for x in f]
        Fs = [f[0]["F_antes"]] + [x["F_inf"] for x in f]
        ax.semilogy(ks, np.maximum(Fs, 1e-18), marker=mk, ms=7 if mk == "o" else 5, lw=1.8,
                    color=COL[m], label=et, mfc="white" if mk == "o" else COL[m])
    ax.axhline(tol, color=INK2, ls="--", lw=1)
    ax.text(0.1, tol * 3, f"tolerancia {tol:.0e}", fontsize=9, color=INK2)
    ax.set_xlabel("iteración de Newton k"); ax.set_ylabel(r"$\|F(X^k)\|_\infty$")
    ax.set_title("Lazo externo: Newton–Raphson", fontsize=11, color=INK, loc="left")
    _estilo(ax); ax.legend(frameon=False, fontsize=9)
    ax = axs[1]
    rampa = ["#86b6ef", "#5598e7", "#2a78d6", "#1c5cab", "#104281", "#0d366b", "#0d366b", "#0d366b"]
    for r, x in enumerate(res[elegido]["filas"]):
        h = x["hist_lineal"]
        ax.semilogy(range(len(h)), h, color=rampa[min(r, len(rampa) - 1)], lw=1.8,
                    label=f"k = {x['k']} ({len(h) - 1} it.)")
    ax.axhline(tol_lin, color=INK2, ls="--", lw=1)
    ax.set_xlabel(f"iteración interna m ({elegido})")
    ax.set_ylabel(r"$\|J(X^k)H^{(m)}+F(X^k)\|_2\,/\,\|F(X^k)\|_2$")
    ax.set_title(f"Lazo interno: sistema lineal con {elegido}", fontsize=11, color=INK, loc="left")
    _estilo(ax); ax.legend(frameon=False, fontsize=9, title="paso de Newton", title_fontsize=9)
    fig.tight_layout(); fig.savefig(os.path.join(ruta, "fig_newton_vs_lineal.png"), dpi=170); plt.close(fig)


def fig_costo(costo, orden, elegido, ruta):
    orden = [m for m in orden if costo[m]["convergio"]]           
    fig, axs = plt.subplots(1, 3, figsize=(9.6, 4.8), sharey=True)
    nombres = [costo[m]["etiqueta"] for m in orden]
    colores = []
    for m in orden:
        if m == "A":
            colores.append("#898781")
        else:
            colores.append("#184f95" if m == elegido else "#86b6ef")
    for ax, clave, tit in ((axs[0], "tiempo_s", "Tiempo total de Newton [s]"),
                           (axs[1], "flops", "Operaciones (FLOPs)"),
                           (axs[2], "memoria_bytes", "Memoria del paso [bytes]")):
        vals = [costo[m][clave] for m in orden]
        y = np.arange(len(orden))
        ax.barh(y, vals, color=colores, height=0.62)
        ax.set_xscale("log"); ax.invert_yaxis()
        ax.set_xlim(min(vals) / 2.5, max(vals) * 40)
        for yy, v in zip(y, vals):
            ax.text(v * 1.25, yy, f"{v:.2e}", va="center", fontsize=9, color=INK)
        ax.set_title(tit, fontsize=11, color=INK, loc="left")
        _estilo(ax); ax.grid(axis="y", visible=False)
    axs[0].set_yticks(np.arange(len(orden))); axs[0].set_yticklabels(nombres, fontsize=10, color=INK)
    from matplotlib.patches import Patch
    fig.legend(handles=[Patch(color="#898781", label="inversa (Avance 2)"),
                        Patch(color="#86b6ef", label="iterativos (Avance 3)"),
                        Patch(color="#184f95", label=f"iterativo elegido ({elegido})")],
               loc="lower center", ncol=3, frameon=False, fontsize=10)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(os.path.join(ruta, "fig_costo_metodos.png"), dpi=170); plt.close(fig)


def _mapa(ax, campo, titulo, cmap, etiqueta, vmin=None, vmax=None, norm=None):
    """Dibuja una matriz de 101 x 11 como mapa de calor: x (indice i) horizontal, y (indice j) vertical."""
    im = ax.imshow(campo.T, origin="lower", cmap=cmap, aspect="equal", interpolation="nearest",
                   extent=(-0.5, nx - 0.5, -0.5, ny - 0.5), vmin=None if norm else vmin,
                   vmax=None if norm else vmax, norm=norm)
    ax.set_title(titulo, loc="left", fontsize=11, color=INK)
    ax.set_ylabel("y (índice j)", color=INK2)
    ax.tick_params(colors=INK2, labelsize=9)
    cb = plt.colorbar(im, ax=ax, fraction=0.035, pad=0.015)
    cb.set_label(etiqueta, color=INK2)
    cb.ax.tick_params(labelsize=8, colors=INK2)
    return im


def fig_mapas_calor(U, V, elegido, ruta):
    """Mapas de calor de la solucion final obtenida con Newton + el metodo lineal elegido."""
    from matplotlib.colors import TwoSlopeNorm
    rap = np.sqrt(U ** 2 + V ** 2)
    fig, axs = plt.subplots(3, 1, figsize=(13, 7.4), sharex=True)
    _mapa(axs[0], U, f"Velocidad horizontal $U = V^x$ (Newton + {elegido})", "viridis", "m/s", 0, U.max())
    vm = max(float(np.abs(V).max()), 1e-12)
    _mapa(axs[1], V, f"Velocidad vertical $V = V^y$ (Newton + {elegido})", "RdBu_r", "m/s",
          norm=TwoSlopeNorm(0.0, -vm, vm))
    _mapa(axs[2], rap, r"Rapidez $\sqrt{U^2+V^2}$", "viridis", "m/s", 0, rap.max())
    axs[2].set_xlabel("x (índice i)", color=INK2)
    fig.tight_layout()
    fig.savefig(os.path.join(ruta, "fig_mapas_calor.png"), dpi=170); plt.close(fig)


def fig_comparacion_mapas(UA, VA, UG, VG, elegido, ruta):
    """Sin metodo lineal (inversa, Avance 2) vs con metodo lineal iterativo (Avance 3) y su diferencia."""
    fig, axs = plt.subplots(3, 2, figsize=(15, 5.6), sharex=True)
    for col, (MA, MG, nom) in enumerate(((UA, UG, "U"), (VA, VG, "V"))):
        lo, hi = min(MA.min(), MG.min()), max(MA.max(), MG.max())
        cm = "viridis" if nom == "U" else "magma"
        _mapa(axs[0, col], MA, f"${nom}$ con la inversa (Avance 2)", cm, "m/s", lo, hi)
        _mapa(axs[1, col], MG, f"${nom}$ con {elegido} (Avance 3)", cm, "m/s", lo, hi)
        D = np.abs(MG - MA)
        sig = "".join(w[0] for w in elegido.replace("-", " ").split()).upper()    
        _mapa(axs[2, col], D, f"$|{nom}_{{{sig}}} - {nom}_{{inv}}|$  (máx = {D.max():.1e})", "Greys",
              "m/s", 0.0, max(D.max(), 1e-300))
        axs[2, col].set_xlabel("x (índice i)", color=INK2)
    fig.tight_layout()
    fig.savefig(os.path.join(ruta, "fig_comparacion_mapas.png"), dpi=170); plt.close(fig)


def fig_evolucion_newton(historia, elegido, ruta):
    """Mapa de calor de U en cada iteracion de Newton (k = 0 es la inicializacion)."""
    K = len(historia)
    fig, axs = plt.subplots(K, 1, figsize=(12, 1.15 * K + 0.5), sharex=True)
    for k, (U, _) in enumerate(historia):
        axs[k].imshow(U.T, origin="lower", cmap="viridis", vmin=0, vmax=1.0, aspect="equal", interpolation="nearest")
        axs[k].set_yticks([])
        axs[k].set_ylabel(f"k = {k}", rotation=0, labelpad=24, va="center", color=INK2)
    axs[0].set_title(f"$U$ en cada iteración de Newton (sistema lineal con {elegido})", loc="left", fontsize=11, color=INK)
    axs[-1].set_xlabel("x (índice i)", color=INK2)
    fig.tight_layout()
    fig.savefig(os.path.join(ruta, "fig_evolucion_newton.png"), dpi=150); plt.close(fig)

def main():
    ap = argparse.ArgumentParser(description="Avance 3 — Newton–Raphson + metodos iterativos para J H = -F")
    ap.add_argument("--tol", type=float, default=TOL_NEWTON, help="tolerancia de Newton ||F||_inf (1e-14)")
    ap.add_argument("--tol-lineal", type=float, default=TOL_LINEAL, help="tolerancia relativa del sistema lineal (1e-10)")
    ap.add_argument("--rep", type=int, default=3, help="repeticiones para medir el tiempo (se reporta la mediana)")
    ap.add_argument("--out", default="resultados_avance3", help="carpeta de salida")
    args = ap.parse_args()
    warnings.filterwarnings("ignore")
    os.makedirs(args.out, exist_ok=True)
    lineas = []

    def log(s=""):
        print(s, flush=True); lineas.append(s)

    log("AVANCE 3 — Navier–Stokes 2D: Newton–Raphson + solucion iterativa de J(X^k) H^k = -F(X^k)")
    log(f"Malla 100x10 (101x11 nodos), N = {N} ecuaciones; entrada U = {UIN}, V = {VIN}; h = 1, nu = 1, grad P = 0")
    log(f"Criterios de parada: Newton ||F||_inf < {args.tol:.0e};  sistema lineal ||J H + F||_2/||F||_2 < {args.tol_lineal:.0e}, H^(0) = 0")

    log("\n[0] VERIFICACIONES DEL MODELO Y DE LA FORMA MATRICIAL")
    ver = verificaciones(log)

    U0, V0 = inicializar()
    log(f"\n    Inicializacion (Avance 2): U0 {U0[0,0]:.2f} -> {U0[-1,0]:.2f},  V0 {V0[0,0]:.2f} -> {V0[-1,0]:.2f} por columnas")
    log("\n[1] ESTRUCTURA DEL JACOBIANO Y METODOS APLICABLES")
    ref = newton("A", U0, V0, tol=args.tol)                   
    est = {}
    for nombre, (U, V) in (("X0", (U0, V0)), ("solucion", (ref["U"], ref["V"]))):
        e, J = analizar_jacobiano(U, V, args.tol_lineal)
        est[nombre] = e
        if nombre == "X0":
            J0 = J
        log(f"  J en {nombre}:")
        log(f"    nnz = {e['nnz']} (densidad {e['densidad']:.4%});  diagonal en [{e['diag_min']:.4f}, {e['diag_max']:.4f}]")
        log(f"    simetria: max|J - J^T| = {e['asim_max']:.3e},  ||J - J^T||_F/||J||_F = {e['asim_rel_frob']:.3e}  -> NO simetrica")
        log(f"    parte simetrica (J + J^T)/2: lambda_min = {e['lam_min_parte_simetrica']:.4f}")
        log(f"    dominancia diagonal por filas: debil {e['filas_dominantes_debil']:.1%}, estricta {e['filas_dominantes_estricta']:.1%}, "
            f"min(|Jii| - sum|Jij|) = {e['min_diag_menos_off']:.4f}")
        log(f"    autovalores de J: Re en [{e['lam_re_min']:.4f}, {e['lam_re_max']:.4f}], max|Im| = {e['lam_im_max']:.2e};  cond_2(J) = {e['cond2']:.1f}")
        log(f"    radio espectral de G = I - Q^-1 J:  Richardson (Q = I) {e['rho_richardson']:.5f}   "
            f"Jacobi (Q = D) {e['rho_jacobi']:.5f}   Gauss-Seidel (Q = D + L) {e['rho_gs']:.5f}")
        log(f"    iteraciones predichas ln(tol)/ln(rho): Richardson {e['iter_predichas_richardson']:.0f}, "
            f"Jacobi {e['iter_predichas_jacobi']:.0f}, Gauss-Seidel {e['iter_predichas_gs']:.0f}")
    simetrica = est["X0"]["asim_max"] < 1e-12 and est["solucion"]["asim_max"] < 1e-12
    log(f"  gradiente descendente y gradiente conjugado: exigen J simetrica definida positiva (Kincaid 4.7, Lema 1)"
        f" -> J {'es' if simetrica else 'NO es'} simetrica: {'se pueden aplicar' if simetrica else 'NO se aplican'}")
    fig_estructura(J0, args.out)
    log("\n  (d) cada metodo resuelve J(X0) H = -F(X0): comparacion con la solucion con la inversa")
    FU0, FV0 = residuo(U0, V0)
    H_ref = paso_A_inversa(J0, empaquetar(FU0, FV0))
    c0 = Coeficientes(U0, V0)
    ver["dif_vs_inversa"] = {}
    for nombre, f in ITERATIVOS.items():
        HU, HV, info = f(c0, -FU0, -FV0, args.tol_lineal, MAXIT_LINEAL)
        d = float(np.abs(empaquetar(HU, HV) - H_ref).max() / np.abs(H_ref).max())
        ver["dif_vs_inversa"][nombre] = d
        log(f"      {nombre:22s}: {info['iteraciones']:5d} iteraciones, max|H - H_inv|/max|H_inv| = {d:.2e}")
    log("\n[2] NEWTON–RAPHSON CON CADA METODO PARA EL SISTEMA LINEAL")
    orden = ["A"] + list(ITERATIVOS)
    etiquetas = {"A": "A: inversa (Avance 2)"}
    res, tiempos = {}, {}
    for m in orden:
        ts = []
        for r in range(max(1, args.rep)):
            out = newton(m, U0, V0, tol=args.tol, tol_lin=args.tol_lineal)
            ts.append(out["t_total"])
        res[m] = out
        tiempos[m] = float(np.median(ts))
        tot = sum(x["iter_lineal"] for x in out["filas"])
        log(f"  {etiquetas.get(m, m):24s}: Newton {len(out['filas'])} it., convergio = {out['convergio']}, "
            f"||F||_inf final = {out['F_final']:.2e}, iteraciones lineales = "
            f"{[x['iter_lineal'] for x in out['filas']]} (total {tot}), tiempo (mediana de {len(ts)}) = {tiempos[m]:.4f} s")

    zA = empaquetar(res["A"]["U"], res["A"]["V"])
    dif_sol = {m: (float(np.abs(empaquetar(res[m]["U"], res[m]["V"]) - zA).max()) if res[m]["convergio"] else None)
               for m in orden}
    log("\n  Comparacion de la solucion final con la de la inversa (A): max|X_metodo - X_A|")
    for m in orden[1:]:
        log(f"      {m:22s}: " + (f"{dif_sol[m]:.2e}" if dif_sol[m] is not None else
                                  "Newton no convergio (el sistema lineal no se resolvio)"))

    for m in orden:
        log(f"\n  Newton con {etiquetas.get(m, m)} — k   ||F(X^(k-1))||inf   ||H||inf      ||F(X^k)||inf   it. lineales   t_paso [s]")
        for f in res[m]["filas"]:
            log(f"     {f['k']:2d}   {f['F_antes']:14.3e}   {f['H_inf']:11.3e}   {f['F_inf']:13.3e}   {f['iter_lineal']:8d}     {f['t_paso']:.4e}"
                + ("" if f["lineal_convergio"] else
                   f"   <- el sistema lineal NO se resolvio (residuo relativo final {f['hist_lineal'][-1]:.2e}); Newton se detiene"))

    ordenes = {}
    for m in orden:
        zs = empaquetar(res[m]["U"], res[m]["V"])
        errs = [np.abs(empaquetar(*h) - zs).max() for h in res[m]["historia"]]
        o = []
        for a, b, c_ in zip(errs[:-2], errs[1:-1], errs[2:]):
            if min(a, b, c_) > 1e-13 and a != b:
                o.append(float(np.log(c_ / b) / np.log(b / a)))
        ordenes[m] = o
    log("\n  Orden de convergencia de Newton estimado: " + ";  ".join(f"{m}: {[round(x, 2) for x in ordenes[m]]}" for m in orden))

    factores = {}
    for m in ITERATIVOS:
        fk = []
        for f in res[m]["filas"]:
            it = f["iter_lineal"]
            fk.append(float(f["hist_lineal"][-1] ** (1.0 / it)) if it > 0 else float("nan"))
        factores[m] = fk
    log("  Factor medio de reduccion del residuo por iteracion lineal (por paso de Newton):")
    for m in ITERATIVOS:
        log(f"      {m:22s}: {[round(x, 4) for x in factores[m]]}")

    log("\n[3] COSTO COMPUTACIONAL: inversa (A) vs metodos iterativos")
    nnzJ = est["X0"]["nnz"]
    costo = {}
    for m in orden:
        f = res[m]["filas"]; kN = len(f)
        if m == "A":
            fl = kN * (2.0 * N ** 3 + 2.0 * N ** 2); mem = 2 * N * N * 8
        else:
            fl = sum(x["matvec"] * 2.0 * nnzJ + x["vec"] * 2.0 * N for x in f)
            mem = max(x["memoria_floats"] for x in f) * 8
        costo[m] = dict(etiqueta=etiquetas.get(m, m), newton=kN,
                        iter_lineal_total=int(sum(x["iter_lineal"] for x in f)),
                        matvec_total=int(sum(x["matvec"] for x in f)),
                        tiempo_s=tiempos[m], flops=float(fl), memoria_bytes=float(mem), convergio=res[m]["convergio"])
    log("    metodo                     Newton  it.lineales  productos J·v   tiempo [s]    FLOPs        memoria [MB]   Newton convergio")
    for m in orden:
        cst = costo[m]
        log(f"    {cst['etiqueta']:26s} {cst['newton']:4d}   {cst['iter_lineal_total']:9d}   {cst['matvec_total']:11d}   "
            f"{cst['tiempo_s']:.4e}   {cst['flops']:.3e}   {cst['memoria_bytes'] / 1e6:10.4f}   {'si' if cst['convergio'] else 'NO'}")

    aplicables = [m for m in ITERATIVOS if costo[m]["convergio"]]
    por_iter = sorted(aplicables, key=lambda m: costo[m]["iter_lineal_total"])
    por_tiempo = sorted(aplicables, key=lambda m: costo[m]["tiempo_s"])
    por_flops = sorted(aplicables, key=lambda m: costo[m]["flops"])
    elegido = por_iter[0]
    log(f"\n[4] SELECCION entre {aplicables} (criterio: menor total de iteraciones, confirmado con las operaciones)")
    log("    ranking por iteraciones: " + " < ".join(f"{m} ({costo[m]['iter_lineal_total']})" for m in por_iter))
    log("    ranking por tiempo     : " + " < ".join(f"{m} ({costo[m]['tiempo_s']:.3f} s)" for m in por_tiempo))
    log("    ranking por FLOPs      : " + " < ".join(f"{m} ({costo[m]['flops']:.3e})" for m in por_flops))
    log(f"    metodo elegido: {elegido}  (las operaciones {'CONFIRMAN' if por_flops[0] == elegido else 'NO confirman'} la eleccion)")
    log(f"    razon de costo inversa / {elegido}: tiempo = {costo['A']['tiempo_s'] / costo[elegido]['tiempo_s']:.1f}x, "
        f"FLOPs = {costo['A']['flops'] / costo[elegido]['flops']:.0f}x, memoria = {costo['A']['memoria_bytes'] / costo[elegido]['memoria_bytes']:.0f}x")

    log("\n[5] NEWTON POR DIRECCIONES: J_UU H^U = -F^U  y  J_VV H^V = -F^V  (sin el acople J_UV, J_VU)")
    rd = radios_por_direccion(U0, V0)
    log(f"    radio espectral por direccion en X0:  Richardson U {rd['rho_richardson_U']:.5f}, V {rd['rho_richardson_V']:.5f};  "
        f"Jacobi U {rd['rho_jacobi_U']:.5f}, V {rd['rho_jacobi_V']:.5f};  Gauss-Seidel U {rd['rho_gs_U']:.5f}, V {rd['rho_gs_V']:.5f}")
    res_dir, costo_dir = {}, {}
    for m in orden:
        ts = []
        for r in range(max(1, args.rep)):
            out = newton(m, U0, V0, tol=args.tol, tol_lin=args.tol_lineal, acople=False)
            ts.append(out["t_total"])
        res_dir[m] = out
        tot = sum(x["iter_lineal"] for x in out["filas"])
        dif = float(np.abs(empaquetar(out["U"], out["V"]) - zA).max()) if out["convergio"] else None
        costo_dir[m] = dict(newton=len(out["filas"]), iter_lineal_total=int(tot), tiempo_s=float(np.median(ts)),
                            convergio=out["convergio"], F_final=out["F_final"], dif_vs_acoplado=dif)
        log(f"  {etiquetas.get(m, m):24s}: Newton {len(out['filas'])} it. (acoplado {costo[m]['newton']}), convergio = {out['convergio']}, "
            f"||F||_inf final = {out['F_final']:.2e}, iteraciones lineales total {tot} (acoplado {costo[m]['iter_lineal_total']}), "
            f"tiempo = {costo_dir[m]['tiempo_s']:.4f} s, max|X - X_A acoplado| = " + (f"{dif:.2e}" if dif is not None else "-"))
    log(f"\n  Newton con {elegido} por direcciones — k   ||F(X^(k-1))||inf   ||F(X^k)||inf   it. lineales")
    for f in res_dir[elegido]["filas"]:
        log(f"     {f['k']:2d}   {f['F_antes']:14.3e}   {f['F_inf']:13.3e}   {f['iter_lineal']:8d}")
    fig_acoplado_vs_direcciones(res, res_dir, elegido, args.tol, args.out)

    fig_convergencia_lineal(res, args.tol_lineal, args.out)
    fig_newton_vs_lineal(res, elegido, args.tol, args.tol_lineal, args.out)
    fig_costo(costo, orden, elegido, args.out)
    fig_mapas_calor(res[elegido]["U"], res[elegido]["V"], elegido, args.out)
    fig_comparacion_mapas(res["A"]["U"], res["A"]["V"], res[elegido]["U"], res[elegido]["V"], elegido, args.out)
    fig_evolucion_newton(res[elegido]["historia"], elegido, args.out)
    np.savetxt(os.path.join(args.out, "Vx.csv"), res[elegido]["U"], delimiter=",", fmt="%.12e")
    np.savetxt(os.path.join(args.out, "Vy.csv"), res[elegido]["V"], delimiter=",", fmt="%.12e")
    with open(os.path.join(args.out, "iteraciones_newton.csv"), "w", encoding="utf8") as fh:
        fh.write("metodo,k,F_inf_antes,H_inf,F_inf,F_2,iteraciones_lineales,productos_Jv,t_paso_s\n")
        for m in orden:
            for f in res[m]["filas"]:
                fh.write(f"{m},{f['k']},{f['F_antes']:.6e},{f['H_inf']:.6e},{f['F_inf']:.6e},{f['F_2']:.6e},"
                         f"{f['iter_lineal']},{f['matvec']},{f['t_paso']:.6e}\n")
    with open(os.path.join(args.out, "historial_sistema_lineal.csv"), "w", encoding="utf8") as fh:
        fh.write("metodo,k_newton,m,residuo_relativo\n")
        for m in ITERATIVOS:
            for f in res[m]["filas"]:
                for it, v in enumerate(f["hist_lineal"]):
                    fh.write(f"{m},{f['k']},{it},{v:.6e}\n")
    with open(os.path.join(args.out, "costo_metodos.csv"), "w", encoding="utf8") as fh:
        fh.write("metodo,iteraciones_newton,iteraciones_lineales_total,productos_Jv_total,tiempo_s,flops,memoria_bytes\n")
        for m in orden:
            cst = costo[m]
            fh.write(f"{m},{cst['newton']},{cst['iter_lineal_total']},{cst['matvec_total']},{cst['tiempo_s']:.6e},"
                     f"{cst['flops']:.6e},{cst['memoria_bytes']:.0f}\n")
    resumen = dict(parametros=dict(NX=NX, NY=NY, N=N, UIN=UIN, VIN=VIN, VY0=VY0, tol_newton=args.tol,
                                   tol_lineal=args.tol_lineal, rep=args.rep),
                   verificaciones=ver, estructura=est, costo=costo, dif_solucion_vs_A=dif_sol,
                   ordenes_newton=ordenes, factores_lineales=factores, elegido=elegido,
                   por_direcciones=dict(radios=rd, costo=costo_dir),
                   ranking_iteraciones=por_iter, ranking_tiempo=por_tiempo, ranking_flops=por_flops,
                   criterio="iteraciones, confirmado con operaciones", aplicables=aplicables,
                   newton={m: [{k: v for k, v in f.items() if k != "hist_lineal"} for f in res[m]["filas"]] for m in orden})
    with open(os.path.join(args.out, "resultados.json"), "w", encoding="utf8") as fh:
        json.dump(resumen, fh, indent=1, ensure_ascii=False)
    with open(os.path.join(args.out, "salida_consola.txt"), "w", encoding="utf8") as fh:
        fh.write("\n".join(lineas))
    log(f"\nListo. Resultados y figuras en: {os.path.abspath(args.out)}")


if __name__ == "__main__":
    main()

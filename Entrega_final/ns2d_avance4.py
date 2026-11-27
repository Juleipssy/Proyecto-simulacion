
import os
import json
import time
import argparse
import warnings

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm, LogNorm
from scipy.interpolate import (make_interp_spline, NdBSpline, CubicSpline, RectBivariateSpline,
                               RegularGridInterpolator)

import ns2d_avance3 as a3          

#Mallas
FACTOR = 4             #Agrupamiento 4x4                           
NX_G, NY_G = a3.NX, a3.NY      #Malla reducida                    
NX_F, NY_F = FACTOR * NX_G, FACTOR * NY_G    #Malla original   
XG = FACTOR * np.arange(NX_G + 1, dtype=float)     #Nodos de la malla reducida 101
YG = FACTOR * np.arange(NY_G + 1, dtype=float)     #Nodos de la malla reducida 11
XF = np.arange(NX_F + 1, dtype=float)        #Nodos de la malla original 401   
YF = np.arange(NY_F + 1, dtype=float)        #Nodos de la malla original 41  

#Spline cubico natural
def spline_natural_2d(xs, ys, M):
    bx = make_interp_spline(xs, M, k=3, bc_type="natural", axis=0)        
    by = make_interp_spline(ys, bx.c, k=3, bc_type="natural", axis=1)    
    C = np.moveaxis(by.c, 0, 1)                                         
    return NdBSpline((bx.t, by.t), C, 3)

def evaluar(S, x, y, nu=(0, 0)):
    X, Y = np.meshgrid(x, y, indexing="ij")
    return S(np.stack([X.ravel(), Y.ravel()], axis=-1), nu=nu).reshape(len(x), len(y))

#Spline del libro Cheney y Kincaid, solo para verificar
def spline_natural_libro(xs, ys_):
    t, y = np.asarray(xs, float), np.asarray(ys_, float)
    n = len(t) - 1
    h = np.diff(t)
    b = np.diff(y) / h
    u = np.zeros(n); v = np.zeros(n)
    u[1] = 2 * (h[0] + h[1]); v[1] = 6 * (b[1] - b[0])
    for i in range(2, n):           #Eliminacion hacia adelante                       
        u[i] = 2 * (h[i] + h[i - 1]) - h[i - 1] ** 2 / u[i - 1]
        v[i] = 6 * (b[i] - b[i - 1]) - h[i - 1] * v[i - 1] / u[i - 1]
    z = np.zeros(n + 1)
    for i in range(n - 1, 0, -1):     #Eliminacion hacia atras                
        z[i] = (v[i] - h[i] * z[i + 1]) / u[i]

    def S(x):
        x = np.asarray(x, float)
        i = np.clip(np.searchsorted(t, x, side="right") - 1, 0, n - 1)
        hi, dx, dr = h[i], x - t[i], t[i + 1] - x
        return (z[i] / (6 * hi) * dr ** 3 + z[i + 1] / (6 * hi) * dx ** 3
                + (y[i + 1] / hi - z[i + 1] * hi / 6) * dx + (y[i] / hi - z[i] * hi / 6) * dr)
    return S


def conteo_ecuaciones():
    n_x, n_y = NX_G, NY_G     #Intervalos por direccion                           
    uno_d = 4 * n_x                                      
    celdas = n_x * n_y
    dos_d = 16 * celdas                              
    return dict(una_fila_1d=uno_d, celdas=celdas, por_componente_2d=dos_d, total_UV=2 * dos_d,
                coef_bspline_por_componente=(n_x + 3) * (n_y + 3), datos_por_componente=(n_x + 1) * (n_y + 1))

#Verificaciones 
def verificaciones(U, S, log):
    res = {}
    Uf = evaluar(S, XF, YF)
    res["nodos"] = float(np.abs(Uf[::FACTOR, ::FACTOR] - U).max())
    log(f"  (a) S(4i, 4j) = U_ij en los 1 111 nodos de la malla reducida      : max|dif| = {res['nodos']:.1e}")
    bordes = {"d2S/dx2 en x = 0": evaluar(S, [0.0], YF, (2, 0)), "d2S/dx2 en x = 400": evaluar(S, [400.0], YF, (2, 0)),
              "d2S/dy2 en y = 0": evaluar(S, XF, [0.0], (0, 2)), "d2S/dy2 en y = 40": evaluar(S, XF, [40.0], (0, 2))}
    res["natural"] = {k: float(np.abs(v).max()) for k, v in bordes.items()}
    res["d2_interior_max"] = float(max(np.abs(evaluar(S, XF, YF, (2, 0))).max(), np.abs(evaluar(S, XF, YF, (0, 2))).max()))
    log("  (b) condicion natural en los bordes: " + ", ".join(f"{k} = {v:.1e}" for k, v in res["natural"].items())
        + f"   (en el interior la segunda derivada llega a {res['d2_interior_max']:.1e})")
    e = 1e-7
    s2, s3 = 0.0, 0.0
    for xk in XG[1:-1]:
        a, b = evaluar(S, [xk - e], YF, (2, 0)), evaluar(S, [xk + e], YF, (2, 0))
        s2 = max(s2, float(np.abs(a - b).max()))
        a, b = evaluar(S, [xk - e], YF, (3, 0)), evaluar(S, [xk + e], YF, (3, 0))
        s3 = max(s3, float(np.abs(a - b).max()))
    res["salto_d2"], res["salto_d3"] = s2, s3
    log(f"  (c) a traves de los 99 nodos interiores en x: salto max de d2S/dx2 = {s2:.1e} (continua);  "
        f"salto max de d3S/dx3 = {s3:.1e} (no continua: un cubico por intervalo)")
    xy = CubicSpline(YG, CubicSpline(XG, U, axis=0, bc_type="natural")(XF), axis=1, bc_type="natural")(YF)
    yx = CubicSpline(XG, CubicSpline(YG, U, axis=1, bc_type="natural")(YF), axis=0, bc_type="natural")(XF)
    res["vs_cubicspline_xy"] = float(np.abs(Uf - xy).max())
    res["vs_cubicspline_yx"] = float(np.abs(Uf - yx).max())
    log(f"  (d) NdBSpline vs CubicSpline(bc_type='natural') primero en x: {res['vs_cubicspline_xy']:.1e};  "
        f"primero en y: {res['vs_cubicspline_yx']:.1e}")
    fila = spline_natural_libro(XG, U[:, 5])(XF)
    col = spline_natural_libro(YG, U[0, :])(YF)
    bx = make_interp_spline(XG, U[:, 5], k=3, bc_type="natural")(XF)
    byy = make_interp_spline(YG, U[0, :], k=3, bc_type="natural")(YF)
    res["vs_libro"] = float(max(np.abs(fila - bx).max(), np.abs(col - byy).max()))
    log(f"  (e) make_interp_spline(bc_type='natural') vs algoritmo de Cheney y Kincaid 9.2 (fila y = 20 y columna x = 0): "
        f"max|dif| = {res['vs_libro']:.1e}")
    return res


def otras_funciones(U, S, log):
    Uf = evaluar(S, XF, YF)
    out = {}
    rb = RectBivariateSpline(XG, YG, U, kx=3, ky=3, s=0)
    out["RectBivariateSpline(kx=3, ky=3, s=0)"] = dict(
        d2_borde=float(max(np.abs(rb(np.array([0.0]), YF, dx=2)).max(), np.abs(rb(XF, np.array([0.0]), dy=2)).max())),
        dif=float(np.abs(rb(XF, YF) - Uf).max()))
    rg = RegularGridInterpolator((XG, YG), U, method="cubic")
    X, Y = np.meshgrid(XF, YF, indexing="ij")
    vals = rg(np.stack([X.ravel(), Y.ravel()], -1)).reshape(len(XF), len(YF))
    out["RegularGridInterpolator(method='cubic')"] = dict(d2_borde=None, dif=float(np.abs(vals - Uf).max()))
    for k, v in out.items():
        log(f"    {k:42s}: max|d2/dx2, d2/dy2| en los bordes = "
            + (f"{v['d2_borde']:.1e}" if v["d2_borde"] is not None else "no lo expone")
            + f";  diferencia con el spline natural = {v['dif']:.1e}")
    return out


def validacion(U, V, log):
    oculto = np.ones((len(XG), len(YG)), dtype=bool)
    oculto[::2, ::2] = False
    out = {}
    for comp, M in (("U", U), ("V", V)):
        Sp = spline_natural_2d(XG[::2], YG[::2], M[::2, ::2])
        e = np.abs(evaluar(Sp, XG, YG) - M)
        L = RegularGridInterpolator((XG[::2], YG[::2]), M[::2, ::2], method="linear")
        X, Y = np.meshgrid(XG, YG, indexing="ij")
        el = np.abs(L(np.stack([X.ravel(), Y.ravel()], -1)).reshape(len(XG), len(YG)) - M)
        out[comp] = dict(max=float(e[oculto].max()), rms=float(np.sqrt(np.mean(e[oculto] ** 2))),
                         max_entrada=float(e[:5][oculto[:5]].max()), max_resto=float(e[5:][oculto[5:]].max()),
                         lineal_max=float(el[oculto].max()), lineal_rms=float(np.sqrt(np.mean(el[oculto] ** 2))))
        f = out[comp]
        log(f"    {comp}: spline natural  max = {f['max']:.2e}, rms = {f['rms']:.2e}  (entrada x <= 16: {f['max_entrada']:.2e};"
            f" resto: {f['max_resto']:.2e});   referencia bilineal  max = {f['lineal_max']:.2e}, rms = {f['lineal_rms']:.2e}")
    return out


def refleja_simulacion(U, V, Uf, Vf, log):
    #Comprueba que el campo interpolado conserva lo que que muestra la simulacion
    c = Uf[:, NY_F // 2]
    r = dict(
        rango_U=[float(Uf.min()), float(Uf.max())], rango_U_datos=[float(U.min()), float(U.max())],
        rebase_rel=float((Uf.max() - U.max()) / (U.max() - U.min())),
        centro_crece=int(np.sum(np.diff(c) > 0)),
        relacion_V_U=float(np.abs(Vf - 0.2 * Uf).max()), relacion_V_U_datos=float(np.abs(V - 0.2 * U).max()),
        y_max_perfil=[int(v) for v in (np.argmax(Uf[:100], axis=1).min(), np.argmax(Uf[:100], axis=1).max())])
    log(f"    rango de U: datos [{r['rango_U_datos'][0]:.2e}, {r['rango_U_datos'][1]:.4f}] -> interpolado "
        f"[{r['rango_U'][0]:.2e}, {r['rango_U'][1]:.4f}]  (rebase {r['rebase_rel']:.2%}; ningun valor negativo)")
    log(f"    linea central y = 20: puntos donde U crece hacia aguas abajo = {r['centro_crece']} (decrece en todo el canal)")
    log(f"    relacion V = 0.2 U de la simulacion: datos {r['relacion_V_U_datos']:.1e}, interpolado {r['relacion_V_U']:.1e}")
    log(f"    maximo de cada perfil transversal (x < 100) en y = {r['y_max_perfil'][0]}..{r['y_max_perfil'][1]} (centro del canal)")
    return r

#Mapas
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e1e0d9"

def _estilo(ax):
    ax.grid(True, color=GRID, lw=0.7)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#c3c2b7")
    ax.tick_params(colors=INK2, labelsize=9)
    ax.xaxis.label.set_color(INK2); ax.yaxis.label.set_color(INK2)


def _mapa(ax, x, y, campo, titulo, cmap, etiqueta, vmin=None, vmax=None, norm=None):
    dx, dy = x[1] - x[0], y[1] - y[0]
    ext = (x[0] - dx / 2, x[-1] + dx / 2, y[0] - dy / 2, y[-1] + dy / 2)
    im = ax.imshow(campo.T, origin="lower", cmap=cmap, aspect="equal", interpolation="nearest", extent=ext,
                   vmin=None if norm else vmin, vmax=None if norm else vmax, norm=norm)
    ax.set_title(titulo, loc="left", fontsize=11, color=INK)
    ax.set_ylabel("y", color=INK2)
    ax.tick_params(colors=INK2, labelsize=9)
    cb = plt.colorbar(im, ax=ax, fraction=0.025, pad=0.012)
    cb.set_label(etiqueta, color=INK2); cb.ax.tick_params(labelsize=8, colors=INK2)
    return im


def fig_mapas_400x40(Uf, Vf, ruta):
    rap = np.sqrt(Uf ** 2 + Vf ** 2)
    vm = max(float(np.abs(Vf).max()), 1e-12)
    fig, axs = plt.subplots(3, 1, figsize=(14, 6.4), sharex=True)
    _mapa(axs[0], XF, YF, Uf, "Velocidad horizontal U en la malla original 400 × 40", "viridis", "m/s", 0, 1)
    _mapa(axs[1], XF, YF, Vf, "Velocidad vertical V", "RdBu_r", "m/s", norm=TwoSlopeNorm(0.0, -vm, vm))
    _mapa(axs[2], XF, YF, rap, r"Rapidez $\sqrt{U^2+V^2}$", "viridis", "m/s", 0, max(1.0, rap.max()))
    axs[2].set_xlabel("x", color=INK2)
    fig.suptitle("Solución en 401 × 41 nodos con el spline cúbico natural en dos variables",
                 x=0.01, ha="left", fontsize=11, color=INK2)
    fig.tight_layout()
    fig.savefig(os.path.join(ruta, "fig_mapas_calor_400x40.png"), dpi=170); plt.close(fig)


def fig_reducida_vs_original(U, Uf, ruta, xmax=120):
    fig, axs = plt.subplots(2, 1, figsize=(10, 7.2))
    kg, kf = XG <= xmax, XF <= xmax
    _mapa(axs[0], XG[kg], YG, U[kg], f"Malla reducida, zona de entrada (0 ≤ x ≤ {xmax}): datos de la simulación",
          "viridis", "m/s", 0, 1)
    _mapa(axs[1], XF[kf], YF, Uf[kf], "Malla original: S(x, y) evaluado en cada nodo", "viridis", "m/s", 0, 1)
    axs[1].set_xlabel("x", color=INK2)
    fig.tight_layout(); fig.savefig(os.path.join(ruta, "fig_reducida_vs_original.png"), dpi=170); plt.close(fig)


def fig_mapa_velocidad(Uf, Vf, ruta, xmax=120):
    rap = np.sqrt(Uf ** 2 + Vf ** 2)
    fig, axs = plt.subplots(2, 1, figsize=(13, 7.0), gridspec_kw=dict(height_ratios=[1, 1.35]))
    _mapa(axs[0], XF, YF, np.maximum(rap, 1e-12), "Rapidez en todo el canal (escala logarítmica)", "viridis",
          "m/s", norm=LogNorm(1e-12, 1))
    axs[0].set_xlabel("x", color=INK2)
    k = XF <= xmax
    _mapa(axs[1], XF[k], YF, rap[k], f"Vectores de velocidad (U, V) en la zona de entrada (0 ≤ x ≤ {xmax})",
          "viridis", "m/s", 0, 1)
    X, Y = np.meshgrid(XF[k], YF)
    s = 4
    axs[1].quiver(X[::s, ::s], Y[::s, ::s], Uf[k].T[::s, ::s], Vf[k].T[::s, ::s], color="white",
                  scale=22, width=0.0022, headwidth=3.5)
    axs[1].set_xlabel("x", color=INK2)
    fig.tight_layout(); fig.savefig(os.path.join(ruta, "fig_mapa_velocidad.png"), dpi=170); plt.close(fig)


def fig_perfiles(U, Uf, ruta):
    """Izquierda: linea central y = 20. Derecha: perfiles transversales. Circulos: datos de la simulacion."""
    fig, axs = plt.subplots(1, 2, figsize=(13, 4.5), gridspec_kw=dict(width_ratios=[1.5, 1]))
    ax = axs[0]
    ax.plot(XF, Uf[:, 20], color="#184f95", lw=1.8, label="S(x, 20): spline natural")
    ax.plot(XG, U[:, 5], "o", ms=3.6, mfc="white", mec=INK, label="datos de la malla reducida")
    ax.set_xlabel("x"); ax.set_ylabel("U [m/s]"); ax.set_xlim(0, 400)
    ax.set_title("Línea central y = 20", loc="left", fontsize=11, color=INK)
    _estilo(ax); ax.legend(frameon=False, fontsize=9)
    ax = axs[1]
    tonos = ["#0d366b", "#184f95", "#2a78d6", "#5598e7", "#86b6ef"]
    for c, x0 in zip(tonos, (0, 8, 20, 40, 80)):
        ax.plot(Uf[x0], YF, color=c, lw=1.8, label=f"x = {x0}")
        ax.plot(U[x0 // FACTOR], YG, "o", ms=4.5, color=c, mfc="white")
    ax.set_xlabel("U [m/s]"); ax.set_ylabel("y")
    ax.set_title("Perfiles transversales S(x₀, y)", loc="left", fontsize=11, color=INK)
    _estilo(ax); ax.legend(frameon=False, fontsize=9)
    fig.tight_layout(); fig.savefig(os.path.join(ruta, "fig_perfiles.png"), dpi=170); plt.close(fig)


def fig_segunda_derivada(S, ruta):
    xs = np.linspace(0, 60, 601)
    d2 = evaluar(S, xs, [20.0], (2, 0))[:, 0]
    rb = None
    fig, ax = plt.subplots(figsize=(8.6, 3.8))
    ax.plot(xs, d2, color="#184f95", lw=1.8, label=r"$\partial^2 S/\partial x^2$ en y = 20 (spline natural)")
    ax.axhline(0, color=INK2, lw=0.8)
    for xk in XG[XG <= 60]:
        ax.axvline(xk, color=GRID, lw=0.8, zorder=0)
    ax.plot([0], [d2[0]], "o", color="#E0782F", ms=7, label="borde x = 0: segunda derivada = 0")
    ax.set_xlabel("x (líneas grises: nodos de la malla reducida)"); ax.set_ylabel(r"$\partial^2 S/\partial x^2$")
    ax.set_title("Segunda derivada del spline: continua y lineal por tramos, cero en el borde", loc="left",
                 fontsize=11, color=INK)
    _estilo(ax); ax.legend(frameon=False, fontsize=9)
    fig.tight_layout(); fig.savefig(os.path.join(ruta, "fig_segunda_derivada.png"), dpi=170); plt.close(fig)

#Programa principal
def main():
    ap = argparse.ArgumentParser(description="Avance 4 — spline cubico natural en dos variables hacia la malla 400 x 40")
    ap.add_argument("--out", default="resultados_avance4", help="carpeta de salida")
    args = ap.parse_args()
    warnings.filterwarnings("ignore")
    os.makedirs(args.out, exist_ok=True)
    lineas = []

    def log(s=""):
        print(s, flush=True); lineas.append(s)

    log("AVANCE 4 — Navier–Stokes 2D: malla reducida 100 x 10 -> malla original 400 x 40 con spline cubico natural 2D")
    nG, nF = len(XG) * len(YG), len(XF) * len(YF)
    log(f"Malla reducida: {len(XG)} x {len(YG)} = {nG} nodos ({2 * nG} incognitas);  "
        f"malla original: {len(XF)} x {len(YF)} = {nF} nodos ({2 * nF} incognitas)")

    log("\n[1] SOLUCION EN LA MALLA REDUCIDA: Newton–Raphson + Gauss–Seidel (Avance 3, sin cambios)")
    U0, V0 = a3.inicializar()
    t0 = time.perf_counter()
    sol = a3.newton("Gauss-Seidel", U0, V0)
    t_sol = time.perf_counter() - t0
    U, V = sol["U"], sol["V"]
    log(f"    Newton {len(sol['filas'])} iteraciones, ||F||_inf = {sol['F_final']:.2e}, "
        f"iteraciones lineales = {sum(f['iter_lineal'] for f in sol['filas'])}, tiempo = {t_sol:.2f} s")

    log("\n[2] SPLINE CUBICO NATURAL EN DOS VARIABLES: v = S(x, y)")
    ec = conteo_ecuaciones()
    log(f"    escrito pieza por pieza: 1 fila (1D) = {ec['una_fila_1d']} ecuaciones;  2D = {ec['celdas']} celdas x 16 "
        f"coeficientes = {ec['por_componente_2d']} por componente, {ec['total_UV']} para U y V")
    log(f"    con B-splines (make_interp_spline + NdBSpline): {ec['coef_bspline_por_componente']} coeficientes por "
        f"componente, en sistemas en banda: 11 de tamano 103 (en x) y 103 de tamano 13 (en y)")
    t0 = time.perf_counter()
    SU, SV = spline_natural_2d(XG, YG, U), spline_natural_2d(XG, YG, V)
    t_cons = time.perf_counter() - t0
    t0 = time.perf_counter()
    Uf, Vf = evaluar(SU, XF, YF), evaluar(SV, XF, YF)
    t_eval = time.perf_counter() - t0
    log(f"    construir S_U y S_V: {t_cons * 1e3:.1f} ms;  evaluar en {nF} nodos: {t_eval * 1e3:.1f} ms")

    log("\n[3] VERIFICACIONES (sobre S_U)")
    ver = verificaciones(U, SU, log)
    log("    otras funciones cubicas de SciPy (interpolan, pero no imponen la condicion natural):")
    otras = otras_funciones(U, SU, log)

    log("\n[4] VALIDACION")
    log("    validacion cruzada (S con los nodos pares, evaluado en los impares):")
    cv = validacion(U, V, log)
    log("    ¿el mapa refleja lo simulado?")
    refl = refleja_simulacion(U, V, Uf, Vf, log)

    log("\n[5] RESULTADOS EN LA MALLA ORIGINAL 400 x 40")
    rap = np.sqrt(Uf ** 2 + Vf ** 2)
    c = Uf[:, NY_F // 2]
    x05, x005, x001 = (float(XF[np.argmax(c < v)]) for v in (0.5, 0.05, 0.01))
    res = dict(U_max=float(Uf.max()), V_max=float(Vf.max()), rapidez_max=float(rap.max()),
               x_U_05=x05, x_U_005=x005, x_U_001=x001,
               rapidez_x200=float(rap[200, 20]), rapidez_x400=float(rap[400, 20]))
    log(f"    U max = {res['U_max']:.4f}, V max = {res['V_max']:.4f}, rapidez max = {res['rapidez_max']:.4f}")
    log(f"    linea central: U < 0.5 desde x = {x05:.0f}, U < 0.05 desde x = {x005:.0f}, U < 0.01 desde x = {x001:.0f}")
    log(f"    rapidez en la linea central: x = 200 -> {res['rapidez_x200']:.1e},  x = 400 -> {res['rapidez_x400']:.1e}")

    fig_mapas_400x40(Uf, Vf, args.out)
    fig_reducida_vs_original(U, Uf, args.out)
    fig_mapa_velocidad(Uf, Vf, args.out)
    fig_perfiles(U, Uf, args.out)
    fig_segunda_derivada(SU, args.out)
    for nombre, M in (("U_400x40", Uf), ("V_400x40", Vf)):
        np.savetxt(os.path.join(args.out, nombre + ".csv"), M, delimiter=",", fmt="%.10e")
    for nombre, M in (("U_100x10", U), ("V_100x10", V)):
        np.savetxt(os.path.join(args.out, nombre + ".csv"), M, delimiter=",", fmt="%.12e")
    with open(os.path.join(args.out, "resultados.json"), "w", encoding="utf8") as fh:
        json.dump(dict(solucion_reducida=dict(newton=len(sol["filas"]), F_final=sol["F_final"], tiempo_s=t_sol),
                       ecuaciones=ec, tiempos_spline_s=dict(construir=t_cons, evaluar=t_eval),
                       verificaciones=ver, otras_funciones=otras, validacion_cruzada=cv,
                       refleja_simulacion=refl, resultado=res), fh, indent=1, ensure_ascii=False)
    with open(os.path.join(args.out, "salida_consola.txt"), "w", encoding="utf8") as fh:
        fh.write("\n".join(lineas))
    log(f"\nListo. Resultados y figuras en: {os.path.abspath(args.out)}")


if __name__ == "__main__":
    main()

"""Experimentos A, B y C (+ validaciones) de Fourier Synth Lab.
Sin argumento, el experimento C usa una señal de prueba sintética (grabacion_prueba.wav).
Genera figuras y resultados.json en ./resultados"""
import sys
import os
import json
import time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.io import wavfile
from scipy.signal import find_peaks
import dsp
from synth import BancoOsciladores, coeficientes, FORMAS
FS, N, B = 48000, 4096, 512
OUT = "resultados"
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": 7,
                     "axes.titlesize": 7, "axes.labelsize": 7, "xtick.labelsize": 6,
                     "ytick.labelsize": 6, "legend.fontsize": 6, "axes.linewidth": 0.5,
                     "lines.linewidth": 0.7, "grid.linewidth": 0.3})
R = {}
def sintetizar(f0, amp, fase, G=1.0, nbloques=N // B, fs=FS, proteger=True):
    """Usa el banco de osciladores real; empieza en n=0 (referencia temporal común)."""
    b = BancoOsciladores(fs)
    b.set_params(f0, amp, fase, np.ones(len(amp), bool), G, proteger, inmediato=True)
    return np.concatenate([b.generar(B) for _ in range(nbloques)]).astype(float)
# ------------------------------------------------------------ validación DFT/FFT/IDFT
def validacion_dft():
    rng = np.random.default_rng(1)
    x = rng.standard_normal(1024)
    X = dsp.dft_directa(x)
    err_fft = float(np.max(np.abs(X - np.fft.fft(x))))
    xr = dsp.idft_directa(X)
    err_idft = float(np.max(np.abs(xr - x)))
    im = float(np.max(np.abs(xr.imag)))
    tiempos = []
    for n in (256, 512, 1024, 2048):
        s = rng.standard_normal(n)
        t0 = time.perf_counter(); dsp.dft_directa(s); t1 = time.perf_counter()
        for _ in range(50):
            np.fft.fft(s)
        t2 = time.perf_counter()
        tiempos.append((n, (t1 - t0) * 1e3, (t2 - t1) / 50 * 1e3))
    R["dft"] = dict(err_fft=err_fft, err_idft=err_idft, im_idft=im, tiempos=tiempos)
# ------------------------------------------------------------ continuidad de fase
def continuidad():
    amp, fase = coeficientes("Cuadrada")
    b = BancoOsciladores(FS)
    b.set_params(440, amp, fase, np.ones(8, bool), 1.0, True, inmediato=True)
    x = np.concatenate([b.generar(B) for _ in range(200)]).astype(float)
    d = np.abs(np.diff(x))
    front = np.arange(1, 200) * B - 1          # saltos en las fronteras de bloque
    # referencia: bloques SIN acumulador (se reinicia theta en cada bloque)
    y = []
    for _ in range(200):
        b2 = BancoOsciladores(FS)
        b2.set_params(440, amp, fase, np.ones(8, bool), 1.0, True, inmediato=True)
        y.append(b2.generar(B))
    y = np.concatenate(y).astype(float)
    dy = np.abs(np.diff(y))
    R["continuidad"] = dict(max_salto_con=float(d[front].max()), max_salto_normal=float(d.max()),
                            max_salto_sin=float(dy[front].max()))
# ------------------------------------------------------------ Experimento A
def exp_A():
    f0 = 440.0
    k0 = 40
    f0_al = k0 * FS / N                          # alineada con la DFT (468.75 Hz)
    res = {}
    fig, ax = plt.subplots(4, 2, figsize=(3.4, 4.9), gridspec_kw=dict(width_ratios=[1, 1.15]))
    for i, forma in enumerate(FORMAS):
        amp, fase = coeficientes(forma)
        x = sintetizar(f0, amp, fase)
        m = int(3 * FS / f0)
        ax[i, 0].plot(np.arange(m) / FS * 1000, x[:m], color="k")
        ax[i, 0].set_title(forma, fontsize=7); ax[i, 0].set_ylim(-1.1, 1.1); ax[i, 0].grid(alpha=.4)
        row = {"teo": (amp).tolist(), "armonicos_impares_solo": bool(np.all(amp[1::2] < 1e-12))}
        for nom_v in ("Rectangular", "Hann"):
            f, A, _ = dsp.espectro(x, FS, nom_v)
            row["med440_" + nom_v] = [a for _, _, a in dsp.armonicos(f, A, f0, FS)]
            xa = sintetizar(f0_al, amp, fase)
            fa, Aa, _ = dsp.espectro(xa, FS, nom_v)
            row["medAl_" + nom_v] = [a for _, _, a in dsp.armonicos(fa, Aa, f0_al, FS)]
            if nom_v == "Hann":
                ax[i, 1].vlines(f, 0, A, color="C0", lw=0.6)
                ax[i, 1].set_xlim(0, 4200); ax[i, 1].grid(alpha=.4)
                ax[i, 1].set_ylim(0, max(0.7, A.max() * 1.1))
                ax[i, 1].set_title("espectro (Hann)", fontsize=7)
        # error relativo máximo sobre armónicos con amplitud teórica > 0
        msk = amp > 1e-12
        for key in ("med440_Rectangular", "med440_Hann", "medAl_Rectangular", "medAl_Hann"):
            med = np.array(row[key]); n = len(med)
            row["err_" + key] = float(np.max(np.abs(med[msk[:n]] - amp[:n][msk[:n]]) / amp[:n][msk[:n]]))
        row["pico"] = float(np.max(np.abs(x)))
        res[forma] = row
    ax[3, 0].set_xlabel("Tiempo (ms)"); ax[3, 1].set_xlabel("Frecuencia (Hz)")
    for a in ax[:, 0]: a.set_ylabel("Amplitud")
    for a in ax[:, 1]: a.set_ylabel("Magnitud")
    fig.tight_layout(pad=0.4); fig.savefig(f"{OUT}/expA.png", dpi=250); plt.close(fig)
    R["A"] = res
# ------------------------------------------------------------ Experimento B
def exp_B():
    f0 = 40 * FS / N                              # 468.75 Hz: bins 40 y 120
    A = 0.6
    fases = [0, np.pi / 4, np.pi / 2, np.pi]
    nom = ["0", "π/4", "π/2", "π"]
    res = []
    fig, ax = plt.subplots(2, 1, figsize=(3.4, 3.7))
    m = int(2 * FS / f0)
    for ph, nm, c in zip(fases, nom, ["k", "C0", "C3", "C2"]):
        amp = np.zeros(8); amp[0] = A; amp[2] = A / 2
        fas = np.zeros(8); fas[2] = ph
        x = sintetizar(f0, amp, fas)
        f, M, P = dsp.espectro(x, FS, "Rectangular")
        res.append(dict(phi=nm, A1=float(M[40]), A3=float(M[120]), ph1=float(P[40]),
                        ph3=float(P[120]), pico=float(np.max(np.abs(x))),
                        rms=float(np.sqrt(np.mean(x ** 2)))))
        ax[0].plot(np.arange(m) / FS * 1000, x[:m], color=c, label=f"φ = {nm}")
    ax[0].set_xlabel("Tiempo (ms)"); ax[0].set_ylabel("Amplitud"); ax[0].grid(alpha=.4)
    ax[0].legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.2), frameon=False)
    w = 0.18
    for j, r in enumerate(res):
        ax[1].bar(np.array([1, 3]) + (j - 1.5) * w, [r["ph1"], r["ph3"]], w,
                  label=f"φ = {r['phi']}", color=["k", "C0", "C3", "C2"][j])
    ax[1].set_xticks([1, 3]); ax[1].set_xticklabels(["k = 1 (468.75 Hz)", "k = 3 (1406.25 Hz)"])
    ax[1].set_ylabel("Fase de X[m] (rad)"); ax[1].grid(alpha=.4, axis="y"); ax[1].axhline(0, color="k", lw=.4)
    fig.tight_layout(pad=0.4); fig.savefig(f"{OUT}/expB.png", dpi=250); plt.close(fig)
    R["B"] = dict(f0=f0, filas=res)
# ------------------------------------------------------------ Experimento C
def senal_prueba(ruta):
    """Señal tipo voz (sintética): armónicos con glide de f0, formantes y envolvente de sílaba."""
    fs, dur = 22050, 1.5
    t = np.arange(int(fs * dur)) / fs
    f0 = 140 + 60 * t / dur
    th = 2 * np.pi * np.cumsum(f0) / fs
    x = np.zeros_like(t)
    for k in range(1, 26):
        fk = k * f0
        g = 1 / k * (1 + 3 * np.exp(-((fk - 700) / 250) ** 2) + 2 * np.exp(-((fk - 1800) / 350) ** 2))
        x += g * np.sin(k * th) * (fk < fs / 2)
    env = np.clip(np.sin(np.pi * t / dur) ** 0.5 * (0.6 + 0.4 * np.sin(2 * np.pi * 3 * t)), 0, None)
    x = x * env + 0.01 * np.random.default_rng(3).standard_normal(len(t))
    x = 0.8 * x / np.max(np.abs(x))
    wavfile.write(ruta, fs, (x * 32767).astype(np.int16))
def exp_C(ruta):
    if ruta is None:
        ruta = "grabacion_prueba.wav"
        if not os.path.exists(ruta):
            senal_prueba(ruta)
    fs, d = wavfile.read(ruta)
    d = d / 32768.0 if d.dtype == np.int16 else d.astype(float)
    if d.ndim > 1:
        d = d.mean(axis=1)
    x = d.astype(float)
    X = np.fft.rfft(x)
    res = dict(archivo=os.path.basename(ruta), fs=int(fs), n=len(x), dur=len(x) / fs, filas=[])
    ys = {}
    for p in (1.0, 0.10, 0.01):
        y = dsp.reconstruir_mayores(x, p)
        ys[p] = y
        n = max(1, int(round(p * len(X))))
        idx = np.argsort(np.abs(X))[::-1][:n]
        en = float(np.sum(np.abs(X[idx]) ** 2) / np.sum(np.abs(X) ** 2))
        res["filas"].append(dict(p=p, mse=dsp.mse(x, y), ser=dsp.ser_db(x, y), energia=en, n=n))
    pcts = np.logspace(-2, np.log10(90), 22)
    sers = [dsp.ser_db(x, dsp.reconstruir_mayores(x, q / 100)) for q in pcts]
    sers = [min(s, 300) for s in sers]
    fig, ax = plt.subplots(3, 1, figsize=(3.4, 5.2))
    t0 = int(0.45 * fs); m = int(0.03 * fs); tt = np.arange(m) / fs * 1000
    ax[0].plot(tt, x[t0:t0 + m], color="0.55", label="original")
    ax[0].plot(tt, ys[0.10][t0:t0 + m], "C3", label="10 %")
    ax[0].plot(tt, ys[0.01][t0:t0 + m], "C0", label="1 %")
    ax[0].set_xlabel("Tiempo (ms)"); ax[0].set_ylabel("Amplitud"); ax[0].legend(ncol=3, frameon=False)
    ax[0].grid(alpha=.4)
    f, A, _ = dsp.espectro(x, fs); _, A1, _ = dsp.espectro(ys[0.01], fs); _, A10, _ = dsp.espectro(ys[0.10], fs)
    A10 = np.where(A10 > 1e-9, A10, np.nan); A1 = np.where(A1 > 1e-9, A1, np.nan)   # bins eliminados no se dibujan
    ax[1].plot(f, dsp.a_db(A), color="0.55", label="original")
    ax[1].plot(f, dsp.a_db(A10), "C3.", ms=0.8, label="10 %"); ax[1].plot(f, dsp.a_db(A1), "C0.", ms=0.8, label="1 %")
    ax[1].set_xlim(0, 6000); ax[1].set_ylim(-120, 0); ax[1].set_xlabel("Frecuencia (Hz)")
    ax[1].set_ylabel("Magnitud (dB)"); ax[1].legend(ncol=3, frameon=False); ax[1].grid(alpha=.4)
    ax[2].semilogx(pcts, sers, "ko-", ms=2)
    ax[2].set_xlabel("Componentes conservadas (%)"); ax[2].set_ylabel("SER (dB)"); ax[2].grid(alpha=.4, which="both")
    fig.tight_layout(pad=0.4); fig.savefig(f"{OUT}/expC.png", dpi=250); plt.close(fig)
    res["curva"] = dict(p=pcts.tolist(), ser=sers)
    R["C"] = res
# ------------------------------------------------------------ fuga espectral y resolución
def fuga_resolucion():
    f0 = 440.0
    n = np.arange(N)
    x = 0.8 * np.sin(2 * np.pi * f0 * n / FS)
    fig, ax = plt.subplots(figsize=(3.4, 2.1))
    pk = {}
    for nom, c in (("Rectangular", "C3"), ("Hann", "C0")):
        f, A, _ = dsp.espectro(x, FS, nom)
        ax.plot(f, dsp.a_db(A), color=c, label=nom)
        pk[nom] = float(A.max())
        k = int(np.argmax(A)); lejos = A[(np.abs(f - f0) > 400)]
        pk[nom + "_lejos_db"] = float(dsp.a_db(lejos.max()))
    ax.set_xlim(0, 1500); ax.set_ylim(-140, 0); ax.set_xlabel("Frecuencia (Hz)"); ax.set_ylabel("Magnitud (dB)")
    ax.legend(frameon=False); ax.grid(alpha=.4)
    fig.tight_layout(pad=0.4); fig.savefig(f"{OUT}/fuga.png", dpi=250); plt.close(fig)
    # resolución: dos tonos separados 30 Hz
    f1, f2 = 440.0, 470.0
    tabla = []
    for Nn in (1024, 4096):
        nn = np.arange(Nn)
        s = 0.4 * np.sin(2 * np.pi * f1 * nn / FS) + 0.4 * np.sin(2 * np.pi * f2 * nn / FS)
        for nom in ("Rectangular", "Hann"):
            f, A, _ = dsp.espectro(s, FS, nom)
            sel = (f > 300) & (f < 600)
            pks, _ = find_peaks(A[sel], prominence=0.1 * A[sel].max())
            tabla.append(dict(N=Nn, ventana=nom, df=FS / Nn, picos=int(len(pks)),
                              fpicos=[float(v) for v in f[sel][pks]]))
    R["fuga"] = dict(pk=pk, resolucion=tabla)
# ------------------------------------------------------------ aliasing
def aliasing():
    f0 = 7000.0
    amp, fase = coeficientes("Diente de sierra")
    fig, ax = plt.subplots(2, 1, figsize=(3.4, 2.9), sharex=True)
    res = {}
    for i, prot in enumerate((True, False)):
        x = sintetizar(f0, amp, fase, proteger=prot)
        f, A, _ = dsp.espectro(x, FS, "Hann")
        pks, _ = find_peaks(A, height=2e-3)
        res["prot" if prot else "sinprot"] = [(float(f[p]), float(A[p])) for p in pks]
        ax[i].vlines(f, 0, A, color="C0", lw=.6)
        ax[i].set_ylabel("Magnitud"); ax[i].grid(alpha=.4); ax[i].set_xlim(0, 24000)
        ax[i].set_title("protección activada" if prot else "protección desactivada", fontsize=7)
    ax[1].set_xlabel("Frecuencia (Hz)")
    fig.tight_layout(pad=0.4); fig.savefig(f"{OUT}/alias.png", dpi=250); plt.close(fig)
    tab = []
    for k in range(1, 9):
        fk = k * f0
        fa = abs(fk - round(fk / FS) * FS)
        tab.append((k, fk, fa))
    res["tabla"] = tab
    R["alias"] = res
if __name__ == "__main__":
    ruta = sys.argv[1] if len(sys.argv) > 1 else None
    validacion_dft(); continuidad(); exp_A(); exp_B(); exp_C(ruta); fuga_resolucion(); aliasing()
    with open(f"{OUT}/resultados.json", "w") as fh:
        json.dump(R, fh, indent=1, default=float)
    print("Listo: figuras y resultados.json en", OUT)
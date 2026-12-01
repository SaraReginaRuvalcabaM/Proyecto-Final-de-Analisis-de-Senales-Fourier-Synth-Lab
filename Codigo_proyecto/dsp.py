"""Algoritmos DSP: DFT/IDFT directas, ventanas, espectro normalizado, reconstrucción, métricas."""
import numpy as np


def dft_directa(x):

    x = np.asarray(x, float)
    N = len(x)
    n = np.arange(N)
    return (x * np.exp(-2j * np.pi * np.outer(n, n) / N)).sum(axis=1)


def idft_directa(X):

    X = np.asarray(X, complex)
    N = len(X)
    n = np.arange(N)
    return (np.exp(2j * np.pi * np.outer(n, n) / N) @ X) / N


def ventana(nombre, N):
    if nombre == "Hann":
        n = np.arange(N)
        return 0.5 * (1 - np.cos(2 * np.pi * n / (N - 1)))
    return np.ones(N)


def espectro(x, fs, nombre="Rectangular"):

    N = len(x)
    w = ventana(nombre, N)
    Xw = np.fft.rfft(x * w)
    f = np.fft.rfftfreq(N, 1 / fs)
    A = 2 * np.abs(Xw) / w.sum()
    A[0] /= 2
    if N % 2 == 0:
        A[-1] /= 2
    return f, A, np.angle(Xw)


def a_db(A, ref=1.0, eps=1e-12):
    return 20 * np.log10(np.maximum(A, eps) / ref)            # Ec. 30


def pico_principal(f, A):

    k = int(np.argmax(A[1:])) + 1
    if 1 <= k < len(A) - 1:
        a, b, c = np.log(A[k - 1] + 1e-12), np.log(A[k] + 1e-12), np.log(A[k + 1] + 1e-12)
        d = 0.5 * (a - c) / (a - 2 * b + c) if (a - 2 * b + c) != 0 else 0.0
        return f[k] + d * (f[1] - f[0]), float(np.exp(b - 0.25 * (a - c) * d))
    return f[k], float(A[k])


def armonicos(f, A, f0, fs, n=8):

    df = f[1] - f[0]
    out = []
    for k in range(1, n + 1):
        if k * f0 >= fs / 2:
            break
        m = int(round(k * f0 / df))
        out.append((k, k * f0, float(A[max(m - 2, 0):m + 3].max())))
    return out


def reconstruir_mayores(x, fraccion):

    X = np.fft.rfft(x)
    n = max(1, int(round(fraccion * len(X))))
    idx = np.argsort(np.abs(X))[::-1][:n]
    Y = np.zeros_like(X)
    Y[idx] = X[idx]
    return np.fft.irfft(Y, n=len(x))


def reconstruir_banda(x, fs, fmin, fmax):
    X = np.fft.rfft(x)
    f = np.fft.rfftfreq(len(x), 1 / fs)
    X[(f < fmin) | (f > fmax)] = 0
    return np.fft.irfft(X, n=len(x))


def mse(x, xh):
    return float(np.mean(np.abs(x - xh) ** 2))


def ser_db(x, xh):
    e = np.sum(np.abs(x - xh) ** 2)
    return float("inf") if e == 0 else float(10 * np.log10(np.sum(np.abs(x) ** 2) / e))

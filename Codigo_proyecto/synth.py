"""Banco de osciladores, motor de síntesis aditiva y búfer de muestras."""
import threading
import numpy as np

TWO_PI = 2 * np.pi
NUM_OSC = 8
FORMAS = ["Sinusoidal", "Cuadrada", "Triangular", "Diente de sierra"]


def coeficientes(forma, n=NUM_OSC):
    k = np.arange(1, n + 1)
    c = np.zeros(n)
    impar = k % 2 == 1
    if forma == "Sinusoidal":
        c[0] = 1
    elif forma == "Cuadrada":
        c[impar] = 1 / k[impar]
    elif forma == "Triangular":
        c[impar] = (-1.0) ** ((k[impar] - 1) // 2) / k[impar] ** 2
    elif forma == "Diente de sierra":
        c = (-1.0) ** (k + 1) / k
    amp = np.abs(c)
    fase = np.where(c < 0, np.pi, 0.0)
    return amp / amp.sum(), fase


class BancoOsciladores:

    def __init__(self, fs=48000, n=NUM_OSC):
        self.fs, self.n = fs, n
        self._lock = threading.Lock()
        self.f0 = 440.0
        self.amp = np.zeros(n)
        self.fase = np.zeros(n)
        self.on = np.ones(n, bool)
        self.ganancia = 0.1
        self.proteger = True
        self.theta = np.zeros(n)
        self._amp_prev = np.zeros(n)
        self._fase_prev = np.zeros(n)
        self._g_prev = self.ganancia
        self.pico = 0.0

    def set_params(self, f0, amp, fase, on, ganancia, proteger, inmediato=False):
        with self._lock:
            self.f0 = float(f0)
            self.amp = np.array(amp, float)
            self.fase = np.array(fase, float)
            self.on = np.array(on, bool)
            self.ganancia = float(ganancia)
            self.proteger = bool(proteger)
            if inmediato:
                self._amp_prev = self.amp * self.on
                self._fase_prev = self.fase.copy()
                self._g_prev = self.ganancia

    def frecuencias(self):
        return np.arange(1, self.n + 1) * self.f0

    def generar(self, B):

        with self._lock:
            f0, amp, fase, on = self.f0, self.amp.copy(), self.fase.copy(), self.on.copy()
            g_t, prot = self.ganancia, self.proteger
        f = np.arange(1, self.n + 1) * f0
        activo = on & ((f < self.fs / 2) | (not prot))        # Ec. 14-16
        amp_t = np.where(activo, amp, 0.0)
        inc = TWO_PI * f / self.fs
        i = np.arange(B)
        r = i / B
        theta = self.theta[:, None] + inc[:, None] * i
        a = self._amp_prev[:, None] + (amp_t - self._amp_prev)[:, None] * r
        p = self._fase_prev[:, None] + (fase - self._fase_prev)[:, None] * r
        x = (a * np.sin(theta + p)).sum(axis=0)               # mezclador (RF05)
        y = (self._g_prev + (g_t - self._g_prev) * r) * x
        self.theta = (self.theta + inc * B) % TWO_PI
        self._amp_prev, self._fase_prev, self._g_prev = amp_t, fase, g_t
        self.pico = float(np.max(np.abs(y)))
        return np.clip(y, -1, 1).astype(np.float32)


class BufferMuestras:


    def __init__(self, cap=65536):
        self.buf = np.zeros(cap, np.float32)
        self.cap, self.w = cap, 0
        self._lock = threading.Lock()

    def escribir(self, x):
        with self._lock:
            self.buf[(self.w + np.arange(len(x))) % self.cap] = x
            self.w += len(x)

    def ultimas(self, n):
        with self._lock:
            return self.buf[(self.w - n + np.arange(n)) % self.cap].copy()

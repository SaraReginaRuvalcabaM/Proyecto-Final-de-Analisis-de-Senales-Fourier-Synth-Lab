
import sys
import numpy as np
import pyqtgraph as pg
import sounddevice as sd
from PySide6 import QtWidgets as W, QtCore as C
from scipy.io import wavfile

import dsp
from synth import BancoOsciladores, BufferMuestras, coeficientes, FORMAS, NUM_OSC
from audio import MotorAudio


class Ventana(W.QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Laboratorio de sintetización")
        self.resize(1300, 800)
        self.fs = 48000
        self.banco = BancoOsciladores(self.fs)
        self.buffer = BufferMuestras()
        self.motor = MotorAudio(self.banco, self.buffer, self.fs)
        self.x_orig = self.y_rec = None
        self.fs_orig = self.fs

        tabs = W.QTabWidget()
        tabs.addTab(self._tab_sintesis(), "Síntesis y análisis")
        tabs.addTab(self._tab_reconstruccion(), "Reconstrucción (IDFT)")
        self.setCentralWidget(tabs)

        self._aplicar_forma("Sinusoidal")
        self.timer = C.QTimer(self)
        self.timer.timeout.connect(self.actualizar)
        self.timer.start(40)


    def _tab_sintesis(self):
        raiz = W.QWidget()
        lay = W.QHBoxLayout(raiz)
        izq = W.QVBoxLayout()
        lay.addLayout(izq, 0)

        g = W.QGroupBox("Configuración general")
        fl = W.QFormLayout(g)
        self.sp_f0 = W.QDoubleSpinBox(); self.sp_f0.setRange(20, 5000); self.sp_f0.setValue(440)
        self.sp_f0.setSuffix(" Hz"); self.sp_f0.setDecimals(2)
        self.cb_forma = W.QComboBox(); self.cb_forma.addItems(FORMAS)
        self.sl_vol = W.QSlider(C.Qt.Horizontal); self.sl_vol.setRange(0, 100); self.sl_vol.setValue(10)
        self.cb_fs = W.QComboBox(); self.cb_fs.addItems(["8000", "16000", "22050", "44100", "48000"])
        self.cb_fs.setCurrentText("48000")
        self.chk_prot = W.QCheckBox("Protección anti-aliasing (fk < fs/2)"); self.chk_prot.setChecked(True)
        self.btn_play = W.QPushButton("▶ Iniciar"); self.btn_play.setCheckable(True)
        self.lbl_sat = W.QLabel("")
        fl.addRow("Frecuencia fundamental", self.sp_f0)
        fl.addRow("Forma de onda", self.cb_forma)
        fl.addRow("Volumen", self.sl_vol)
        fl.addRow("Frecuencia de muestreo", self.cb_fs)
        fl.addRow(self.chk_prot)
        fl.addRow(self.btn_play)
        fl.addRow(self.lbl_sat)
        izq.addWidget(g)

        go = W.QGroupBox("Osciladores")
        gl = W.QGridLayout(go)
        for j, t in enumerate(["On", "Amplitud", "Fase (°)", "Frecuencia"]):
            gl.addWidget(W.QLabel(t), 0, j)
        self.o_on, self.o_amp, self.o_fase, self.o_frq = [], [], [], []
        for i in range(NUM_OSC):
            c = W.QCheckBox(f"{i + 1}"); c.setChecked(True)
            a = W.QDoubleSpinBox(); a.setRange(0, 1); a.setDecimals(4); a.setSingleStep(0.01)
            p = W.QDoubleSpinBox(); p.setRange(0, 360); p.setSingleStep(15); p.setWrapping(True)
            l = W.QLabel("")
            for j, w in enumerate((c, a, p, l)):
                gl.addWidget(w, i + 1, j)
            self.o_on.append(c); self.o_amp.append(a); self.o_fase.append(p); self.o_frq.append(l)
        izq.addWidget(go)

        ga = W.QGroupBox("Configuración del análisis")
        fa = W.QFormLayout(ga)
        self.cb_N = W.QComboBox(); self.cb_N.addItems(["512", "1024", "2048", "4096", "8192", "16384"])
        self.cb_N.setCurrentText("4096")
        self.cb_win = W.QComboBox(); self.cb_win.addItems(["Rectangular", "Hann"])
        self.cb_esc = W.QComboBox(); self.cb_esc.addItems(["Lineal", "Logarítmica (dB)"])
        fa.addRow("Bloque N", self.cb_N); fa.addRow("Ventana", self.cb_win); fa.addRow("Escala", self.cb_esc)
        izq.addWidget(ga)
        izq.addStretch()

        gl_ = pg.GraphicsLayoutWidget()
        lay.addWidget(gl_, 1)
        self.p_t = gl_.addPlot(row=0, col=0, title="Dominio del tiempo")
        self.p_t.setLabel("bottom", "Tiempo (ms)"); self.p_t.setLabel("left", "Amplitud")
        self.p_t.setYRange(-1.05, 1.05); self.p_t.showGrid(x=True, y=True)
        self.c_t = self.p_t.plot(pen="y")
        self.p_m = gl_.addPlot(row=1, col=0, title="Espectro de magnitud")
        self.p_m.setLabel("bottom", "Frecuencia (Hz)"); self.p_m.setLabel("left", "Magnitud")
        self.p_m.showGrid(x=True, y=True)
        self.c_m = self.p_m.plot(pen="c")
        self.p_f = gl_.addPlot(row=2, col=0, title="Espectro de fase")
        self.p_f.setLabel("bottom", "Frecuencia (Hz)"); self.p_f.setLabel("left", "Fase (rad)")
        self.p_f.setYRange(-3.3, 3.3); self.p_f.showGrid(x=True, y=True)
        self.p_f.setXLink(self.p_m)
        self.c_f = self.p_f.plot(pen=None, symbol="o", symbolSize=4, symbolBrush="m")
        self.lbl_info = W.QLabel("")
        izq.addWidget(self.lbl_info)

        self.btn_play.toggled.connect(self._toggle_audio)
        self.cb_forma.currentTextChanged.connect(self._aplicar_forma)
        self.cb_fs.currentTextChanged.connect(self._cambiar_fs)
        self.cb_esc.currentIndexChanged.connect(self._cambio_escala)
        self.sp_f0.valueChanged.connect(self._push)
        self.sl_vol.valueChanged.connect(self._push)
        self.chk_prot.toggled.connect(self._push)
        for w in self.o_on: w.toggled.connect(self._push)
        for w in self.o_amp + self.o_fase: w.valueChanged.connect(self._push)
        self._cambio_escala()
        return raiz

    def _aplicar_forma(self, forma):
        amp, fase = coeficientes(forma)
        for i in range(NUM_OSC):
            for w in (self.o_amp[i], self.o_fase[i]): w.blockSignals(True)
            self.o_amp[i].setValue(amp[i]); self.o_fase[i].setValue(np.degrees(fase[i]))
            for w in (self.o_amp[i], self.o_fase[i]): w.blockSignals(False)
        self._push()

    def _push(self, *_):
        f0 = self.sp_f0.value()
        self.banco.set_params(f0, [w.value() for w in self.o_amp],
                              np.radians([w.value() for w in self.o_fase]),
                              [w.isChecked() for w in self.o_on],
                              self.sl_vol.value() / 100, self.chk_prot.isChecked())
        for k, l in enumerate(self.o_frq, 1):
            fk = k * f0
            l.setText(f"{fk:.1f} Hz" + ("  ⚠ alias" if fk >= self.fs / 2 else ""))
        self.p_m.setXRange(0, min(self.fs / 2, max(16 * f0, 2000)), padding=0)

    def _toggle_audio(self, on):
        if on:
            self.motor.iniciar(); self.btn_play.setText("⏸ Pausar")
        else:
            self.motor.detener(); self.btn_play.setText("▶ Iniciar")

    def _cambiar_fs(self, txt):
        activo = self.motor.activo
        self.motor.detener()
        self.fs = int(txt); self.motor.fs = self.fs; self.banco.fs = self.fs
        if activo: self.motor.iniciar()
        self._push()

    def _cambio_escala(self, *_):
        if self.cb_esc.currentIndex() == 1:
            self.p_m.setLabel("left", "Magnitud (dB)"); self.p_m.setYRange(-120, 5, padding=0)
        else:
            self.p_m.setLabel("left", "Magnitud (lineal)"); self.p_m.enableAutoRange(axis="y")

    def actualizar(self):
        if not self.motor.activo:
            return
        N = int(self.cb_N.currentText())
        x = self.buffer.ultimas(N)
        f0, fs = self.sp_f0.value(), self.fs
        m = int(min(N, max(256, 4 * fs / f0)))
        s = 0
        if N - m > 2:
            c = np.nonzero((x[:N - m - 1] < 0) & (x[1:N - m] >= 0))[0]
            if len(c): s = int(c[0]) + 1
        seg = x[s:s + m]
        self.c_t.setData(np.arange(len(seg)) / fs * 1000, seg)

        f, A, ph = dsp.espectro(x, fs, self.cb_win.currentText())
        self.c_m.setData(f, dsp.a_db(A) if self.cb_esc.currentIndex() == 1 else A)
        mask = A > A.max() * 1e-3
        self.c_f.setData(f[mask], ph[mask])
        fp, ap = dsp.pico_principal(f, A)
        har = dsp.armonicos(f, A, f0, fs)
        self.lbl_info.setText(f"Pico principal: {fp:.1f} Hz (A≈{ap:.3f}) | Δf = {fs / N:.2f} Hz\n"
                              "Armónicos: " + "  ".join(f"{k}:{a:.3f}" for k, _, a in har))
        self.lbl_sat.setText("⚠ SATURACIÓN: reduce amplitudes o volumen" if self.banco.pico >= 1 else "")


    def _tab_reconstruccion(self):
        raiz = W.QWidget(); lay = W.QHBoxLayout(raiz)
        izq = W.QVBoxLayout(); lay.addLayout(izq, 0)
        g = W.QGroupBox("Señal y reconstrucción"); fl = W.QFormLayout(g)
        b1 = W.QPushButton("Cargar WAV..."); b1.clicked.connect(self._cargar_wav)
        b2 = W.QPushButton("Usar bloque sintetizado actual"); b2.clicked.connect(self._usar_synth)
        self.lbl_src = W.QLabel("(sin señal)")
        self.cb_modo = W.QComboBox(); self.cb_modo.addItems(["Mayores magnitudes (%)", "Banda de frecuencias"])
        self.sp_pct = W.QDoubleSpinBox(); self.sp_pct.setRange(0.01, 100); self.sp_pct.setValue(10); self.sp_pct.setSuffix(" %")
        self.sp_fmin = W.QDoubleSpinBox(); self.sp_fmin.setRange(0, 24000); self.sp_fmin.setSuffix(" Hz")
        self.sp_fmax = W.QDoubleSpinBox(); self.sp_fmax.setRange(0, 24000); self.sp_fmax.setValue(2000); self.sp_fmax.setSuffix(" Hz")
        b3 = W.QPushButton("Reconstruir"); b3.clicked.connect(self._reconstruir)
        b4 = W.QPushButton("▶ Original"); b4.clicked.connect(lambda: self._reproducir(self.x_orig))
        b5 = W.QPushButton("▶ Reconstruida"); b5.clicked.connect(lambda: self._reproducir(self.y_rec))
        self.lbl_met = W.QLabel("")
        for w in (b1, b2, self.lbl_src): fl.addRow(w)
        fl.addRow("Modo", self.cb_modo); fl.addRow("Conservar", self.sp_pct)
        fl.addRow("f mín", self.sp_fmin); fl.addRow("f máx", self.sp_fmax)
        for w in (b3, b4, b5, self.lbl_met): fl.addRow(w)
        izq.addWidget(g); izq.addStretch()
        gw = pg.GraphicsLayoutWidget(); lay.addWidget(gw, 1)
        self.r_t = gw.addPlot(row=0, col=0, title="Tiempo: original (gris) vs reconstruida (rojo)")
        self.r_t.setLabel("bottom", "Tiempo (s)"); self.r_t.setLabel("left", "Amplitud"); self.r_t.showGrid(x=True, y=True)
        self.r_t.setDownsampling(auto=True, mode="peak"); self.r_t.setClipToView(True)
        self.rc_o = self.r_t.plot(pen=pg.mkPen(150, 150, 150)); self.rc_r = self.r_t.plot(pen="r")
        self.r_f = gw.addPlot(row=1, col=0, title="Espectro (dB)")
        self.r_f.setLabel("bottom", "Frecuencia (Hz)"); self.r_f.setLabel("left", "dB"); self.r_f.showGrid(x=True, y=True)
        self.rf_o = self.r_f.plot(pen=pg.mkPen(150, 150, 150)); self.rf_r = self.r_f.plot(pen="r")
        return raiz

    def _cargar_wav(self):
        ruta, _ = W.QFileDialog.getOpenFileName(self, "WAV", "", "WAV (*.wav)")
        if not ruta: return
        fs, d = wavfile.read(ruta)
        if d.dtype == np.int16: d = d / 32768.0
        elif d.dtype == np.int32: d = d / 2147483648.0
        elif d.dtype == np.uint8: d = (d.astype(float) - 128) / 128
        d = d.astype(float)
        if d.ndim > 1: d = d.mean(axis=1)          # a un solo canal
        self.x_orig, self.fs_orig = d, fs
        self.lbl_src.setText(f"{ruta.split('/')[-1]}\nfs = {fs} Hz, {len(d)} muestras ({len(d) / fs:.2f} s)")
        self._reconstruir()

    def _usar_synth(self):
        N = int(self.cb_N.currentText())
        self.x_orig, self.fs_orig = self.buffer.ultimas(N).astype(float), self.fs
        self.lbl_src.setText(f"Bloque sintetizado: fs = {self.fs} Hz, N = {N}")
        self._reconstruir()

    def _reconstruir(self):
        if self.x_orig is None: return
        x, fs = self.x_orig, self.fs_orig
        if self.cb_modo.currentIndex() == 0:
            y = dsp.reconstruir_mayores(x, self.sp_pct.value() / 100)
        else:
            y = dsp.reconstruir_banda(x, fs, self.sp_fmin.value(), self.sp_fmax.value())
        self.y_rec = y
        t = np.arange(len(x)) / fs
        self.rc_o.setData(t, x); self.rc_r.setData(t, y)
        f, A, _ = dsp.espectro(x, fs); _, B, _ = dsp.espectro(y, fs)
        self.rf_o.setData(f, dsp.a_db(A)); self.rf_r.setData(f, dsp.a_db(B))
        self.lbl_met.setText(f"MSE = {dsp.mse(x, y):.3e}\nSER = {dsp.ser_db(x, y):.2f} dB")

    def _reproducir(self, x):
        if x is not None:
            sd.play(np.clip(x, -1, 1).astype(np.float32) * 0.5, self.fs_orig)

    def closeEvent(self, e):
        self.motor.detener(); super().closeEvent(e)


if __name__ == "__main__":
    pg.setConfigOptions(antialias=True)
    app = W.QApplication(sys.argv)
    v = Ventana(); v.show()
    sys.exit(app.exec())

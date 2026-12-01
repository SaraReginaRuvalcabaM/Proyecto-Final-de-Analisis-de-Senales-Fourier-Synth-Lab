"""Motor de audio: transfiere bloques del sintetizador a la tarjeta de sonido."""
import sounddevice as sd


class MotorAudio:
    def __init__(self, banco, buffer, fs=48000, bloque=512):
        self.banco, self.buffer, self.fs, self.bloque = banco, buffer, fs, bloque
        self.stream = None

    @property
    def activo(self):
        return self.stream is not None and self.stream.active

    def _callback(self, outdata, frames, tiempo, estado):
        y = self.banco.generar(frames)
        outdata[:, 0] = y
        self.buffer.escribir(y)

    def iniciar(self):
        if self.activo:
            return
        self.banco.fs = self.fs
        self.stream = sd.OutputStream(samplerate=self.fs, channels=1, dtype="float32",
                                      blocksize=self.bloque, callback=self._callback)
        self.stream.start()

    def detener(self):
        if self.stream is not None:
            self.stream.stop()
            self.stream.close()
            self.stream = None

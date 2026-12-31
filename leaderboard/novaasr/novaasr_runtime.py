"""Native NovaASR transport. No text, labels, clip IDs or paths in the audio protocol."""
import os, subprocess, struct, contextlib
import numpy as np

def pcm(audio):
    x = np.asarray(audio, dtype=np.float32)
    if x.ndim != 1 or not x.size or not np.isfinite(x).all():
        raise ValueError("Expected nonempty finite 16 kHz mono PCM")
    return np.clip(np.rint(x * 32768.0), -32768, 32767).astype('<i2').tobytes()

class Engine:
    def __init__(self, exe, weights):
        self.proc = subprocess.Popen([str(exe), str(weights), '--worker'],
                                     stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        try:
            if self._read(4) != b'SA15':
                raise RuntimeError("Bad NovaASR protocol")
        except BaseException:
            self.close()
            raise

    def _read(self, n):
        out = self.proc.stdout.read(n)
        if len(out) != n:
            raise RuntimeError(f"NovaASR ended during response ({self.proc.poll()})")
        return out

    def transcribe(self, audios):
        clips = [pcm(x) for x in audios]
        if not 1 <= len(clips) <= 64 or sum(map(len, clips)) > 2 * 16000 * 3600:
            raise ValueError("Expected 1–64 clips, at most one hour per batch")
        f = self.proc.stdin
        f.write(struct.pack('<I', len(clips)))
        for x in clips:
            f.write(struct.pack('<I', len(x)//2))
            f.write(x)
        f.flush()
        result = []
        for _ in clips:
            n, = struct.unpack('<I', self._read(4))
            if n > 16*1024*1024:
                raise RuntimeError('Invalid response size')
            result.append(self._read(n).decode('utf-8', errors='replace').strip())
        return result

    def warmup(self):
        rng = np.random.default_rng(15)
        self.transcribe([rng.normal(0, .015, 16000*n) for n in (2, 5, 10, 16)])

    def close(self):
        with contextlib.suppress(BrokenPipeError):
            self.proc.stdin.close()
        try:
            self.proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            self.proc.wait()
        self.proc.stdout.close()

    def __enter__(self): return self
    def __exit__(self, *args): self.close()

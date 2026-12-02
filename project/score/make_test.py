import numpy as np
from scipy import signal
from scipy.io import wavfile

SR = 44100
BPM = 84
BEAT = 60.0 / BPM
NOTES = {'REST':0.0,'E3':164.81,'G3':196.00,'B3':246.94,'D4':293.66,
         'E4':329.63,'F#4':369.99,'G4':392.00,'A4':440.00}

def render(score, kind, vol=0.5):
    out = []
    for note, beats in score:
        n = int(SR * beats * BEAT)
        f = NOTES[note]
        if f == 0:
            out.append(np.zeros(n)); continue
        a = int(n * 0.92)
        t = np.arange(a) / SR
        w = signal.square(2*np.pi*f*t) if kind == 'square' else signal.sawtooth(2*np.pi*f*t)
        out += [vol*w, np.zeros(n - a)]
    return np.concatenate(out)

# Placeholder melody from pythonhowto.txt (NOT the real song), played twice
vocal  = [('E4',.5),('F#4',.5),('G4',1.5),('F#4',.5),('E4',2.0),('REST',1.0)] * 2
violin = [('E3',3.0),('B3',3.0)] * 2
left   = render(vocal,  'square',   0.5)
right  = render(violin, 'sawtooth', 0.5)
n = min(len(left), len(right)); left, right = left[:n], right[:n]

# 1) What the laptop sends: raw stereo (L = square, R = sawtooth)
wavfile.write("parle_moi_conductor.wav", SR,
              np.int16(np.column_stack((left, right)) * 32767))

# 2) What the breadboard should sound like (filters simulated, your values)
def lp(num, den, x):
    b, a = signal.bilinear(num, den, SR)
    return signal.lfilter(b, a, x)

r1, r2, r3, c = 10e3, 10e3, 60e3, 10e-9          # Stage 1 MFB bandpass
voice = lp([-1/(r1*c), 0], [1, 2/(r3*c), (r1+r2)/(r1*r2*r3*c*c)], left)

rs, cs = 10e3, 10e-9                              # Stage 2 Sallen-Key LPF
strings = lp([1], [rs*rs*cs*cs, 2*rs*cs, 1], right)

mix = -(voice + strings)                          # Stage 3 inverting summer
mix /= np.abs(mix).max() / 0.8                    # normalise for listening
wavfile.write("parle_moi_breadboard_preview.wav", SR, np.int16(mix * 32767))
print("done", n / SR, "s")

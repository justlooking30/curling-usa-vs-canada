"""Records the game's voices with the open-source Kokoro-82M text-to-speech model (Apache-2.0) into audio/clips.js
(window.CURL_CLIPS = {id: 'data:audio/mpeg;base64,...'}).

  skip_<TEAM>_<group><n>  each team's skip calling the sweep (tools/lines.json "skip")
  ann_<id>                the arena announcer (end numbers, scores, hammer, winner)
  crowd_<id>              crowds built by layering many voices, pitches and timings (ooh, aww, cheer, chants)

Run: /opt/kokoro/venv/bin/python -I tools/build_audio.py /opt/kokoro tools/lines.json audio
/opt/kokoro holds kokoro-v1.0.onnx and voices-v1.0.bin from github.com/thewh1teagle/kokoro-onnx releases (model-files-v1.0).
Needs ffmpeg. The crowd mixes are random, so seed changes them."""
import sys, json, base64, subprocess, io, random, numpy as np, soundfile as sf
from kokoro_onnx import Kokoro
K, LINES, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
random.seed(7); np.random.seed(7)
kok = Kokoro(f'{K}/kokoro-v1.0.onnx', f'{K}/voices-v1.0.bin')
L = json.load(open(LINES))
SR = 24000

def say(text, voice, speed=1.0, lang='en-us'):
    a, sr = kok.create(text, voice=voice, speed=speed, lang=lang)
    assert sr == SR
    return a.astype(np.float32)

def mp3(a, filt, rate='48k'):
    """Encode through an ffmpeg filter chain (shaping and level) to mono MP3 at 24 kHz."""
    a = np.concatenate([a, np.zeros(int(SR * .08), np.float32)])
    w = io.BytesIO(); sf.write(w, a, SR, format='WAV', subtype='FLOAT')
    cmd = ['ffmpeg', '-loglevel', 'error', '-f', 'wav', '-i', 'pipe:0', '-af', filt, '-ac', '1', '-ar', str(SR), '-codec:a', 'libmp3lame', '-b:a', rate, '-f', 'mp3', 'pipe:1']
    return subprocess.run(cmd, input=w.getvalue(), capture_output=True, check=True).stdout

# A skip yells down 45 m of ice: tighter low end, forward mids, pushed hard into a limiter with a touch of grit.
SHOUT = 'highpass=f=160,equalizer=f=1800:t=q:w=1.1:g=6,equalizer=f=350:t=q:w=1:g=-3,acompressor=threshold=-24dB:ratio=6:attack=3:release=80:makeup=8,aeval=tanh(1.6*val(0))/tanh(1.6),loudnorm=I=-14:TP=-1.5:LRA=7'
# The PA: bandwidth of an arena horn (no deep bass, no air), compressed, a little level boost.
PA = 'highpass=f=220,lowpass=f=6500,equalizer=f=2500:t=q:w=1:g=4,acompressor=threshold=-20dB:ratio=4:attack=5:release=120:makeup=4,loudnorm=I=-16:TP=-1.5:LRA=7'
# Crowds are heard across the rink: soften the top, keep the body.
CROWD = 'highpass=f=120,lowpass=f=5200,acompressor=threshold=-18dB:ratio=3:attack=10:release=200:makeup=3,loudnorm=I=-18:TP=-1.5:LRA=9'

def shift(a, f):
    """Change pitch and length together by resampling (f > 1 is higher and shorter)."""
    n = int(len(a) / f)
    return np.interp(np.arange(n) * f, np.arange(len(a)), a).astype(np.float32)

CROWD_VOICES = ['af_heart', 'af_bella', 'af_nicole', 'af_sarah', 'af_sky', 'af_jessica', 'af_river', 'af_nova', 'am_adam', 'am_echo', 'am_eric',
                'am_fenrir', 'am_liam', 'am_michael', 'am_onyx', 'am_puck', 'bf_emma', 'bf_isabella', 'bm_george', 'bm_lewis', 'bm_daniel']

def crowd(texts, people, spread, length, chant=False):
    """Layer many different voices saying the lines at slightly different times, pitches and distances."""
    out = np.zeros(int(SR * length), np.float32)
    for i in range(people):
        v = CROWD_VOICES[i % len(CROWD_VOICES)]
        a = say(random.choice(texts), v, speed=random.uniform(1.0, 1.2) if not chant else random.uniform(.98, 1.04))
        a = shift(a, random.uniform(.88, 1.14) if not chant else random.uniform(.95, 1.05))
        a *= random.uniform(.35, 1.0) / (np.abs(a).max() + 1e-6)
        at = int(SR * (random.uniform(0, spread) if not chant else random.gauss(0, .045) + .05))
        at = max(0, at); n = min(len(a), len(out) - at)
        out[at:at + n] += a[:n]
    # room murmur under it so the voices sit in a crowd rather than a choir
    hum = np.random.randn(len(out)).astype(np.float32)
    k = np.ones(40, np.float32) / 40; hum = np.convolve(hum, k, mode='same') * .4
    env = np.minimum(1, np.arange(len(out)) / (SR * .15)) * np.exp(-np.arange(len(out)) / (SR * length * .6))
    out += hum * env * (np.abs(out).max() * .25)
    fade = int(SR * .4); out[-fade:] *= np.linspace(1, 0, fade)
    return out / (np.abs(out).max() + 1e-6) * .9

clips, total = {}, 0
def add(k, data):
    global total
    clips[k] = 'data:audio/mpeg;base64,' + base64.b64encode(data).decode(); total += len(data)

for team, voice in L['skip_voices'].items():
    for group, texts in L['skip'].items():
        for i, t in enumerate(texts):
            fast = group in ('sweep', 'off')
            add(f'skip_{team}_{group}{i}', mp3(say(t, voice, speed=1.22 if fast else 1.05), SHOUT))
for k, t in L['announcer'].items():
    add(f'ann_{k}', mp3(say(t, L['announcer_voice'], speed=.92), PA))
specs = {'ooh': (16, .25, 2.4, False), 'aww': (16, .3, 2.6, False), 'cheer': (24, .6, 3.2, False), 'chantUSA': (18, 0, 3.6, True), 'chantCAN': (18, 0, 3.6, True)}
for k, texts in L['crowd'].items():
    p, spread, length, chant = specs[k]
    add(f'crowd_{k}', mp3(crowd(texts, p, spread, length, chant), CROWD, '64k'))

js = '/* Curling voices: Kokoro-82M (Apache-2.0) text-to-speech, built by tools/build_audio.py from tools/lines.json. */\n'
js += 'window.CURL_CLIPS = %s;\n' % json.dumps(clips, separators=(',', ':'))
import os; os.makedirs(OUT, exist_ok=True)
open(f'{OUT}/clips.js', 'w').write(js)
print(len(clips), 'clips', round(total / 1024), 'KB mp3,', round(len(js) / 1024), 'KB js')

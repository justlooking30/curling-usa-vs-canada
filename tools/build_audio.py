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

def mp3(a, filt, rate='64k'):
    """Encode through an ffmpeg filter chain (shaping and level) to mono MP3 at 24 kHz."""
    a = np.concatenate([a, np.zeros(int(SR * .08), np.float32)])
    w = io.BytesIO(); sf.write(w, a, SR, format='WAV', subtype='FLOAT')
    cmd = ['ffmpeg', '-loglevel', 'error', '-f', 'wav', '-i', 'pipe:0', '-af', filt, '-ac', '1', '-ar', str(SR), '-codec:a', 'libmp3lame', '-b:a', rate, '-f', 'mp3', 'pipe:1']
    return subprocess.run(cmd, input=w.getvalue(), capture_output=True, check=True).stdout

# Voices are kept natural: a gentle low cut, light compression, soft fades at both ends (no clicks), even loudness.
EDGES = 'afade=t=in:d=0.012,areverse,afade=t=in:d=0.04,areverse'
SHOUT = 'highpass=f=80,equalizer=f=2800:t=q:w=1.4:g=2,acompressor=threshold=-22dB:ratio=2.5:attack=12:release=160:makeup=2,' + EDGES + ',loudnorm=I=-16:TP=-2:LRA=9'
# The PA: a little narrower than a voice in the room, but warm rather than tinny.
PA = 'highpass=f=110,lowpass=f=9000,acompressor=threshold=-22dB:ratio=2.5:attack=12:release=200:makeup=2,' + EDGES + ',loudnorm=I=-17:TP=-2:LRA=9'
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
            add(f'skip_{team}_{group}{i}', mp3(say(t, voice, speed=1.08 if fast else 1.0), SHOUT))
for k, t in L['announcer'].items():
    add(f'ann_{k}', mp3(say(t, L['announcer_voice'], speed=.95), PA))
specs = {'ooh': (16, .25, 2.4, False), 'aww': (16, .3, 2.6, False), 'cheer': (24, .6, 3.2, False), 'chantUSA': (18, 0, 3.6, True), 'chantCAN': (18, 0, 3.6, True)}
for k, texts in L['crowd'].items():
    p, spread, length, chant = specs[k]
    add(f'crowd_{k}', mp3(crowd(texts, p, spread, length, chant), CROWD, '64k'))

# Real recordings (tools/recordings, see CREDITS.md): applause and cheering, stereo
import os
REC = os.path.join(os.path.dirname(LINES), 'recordings')
for k, f, filt in [('rec_applause', 'applause_blender_yofrankie_ccby3.wav', 'atrim=start=0.2,asetpts=PTS-STARTPTS,afade=t=out:st=6.6:d=0.8,loudnorm=I=-18:TP=-1.5'),
                   ('rec_cheer', 'well_done_qubodup_cc0.ogg', 'silenceremove=start_periods=1:start_threshold=-45dB,afade=t=in:d=0.03,loudnorm=I=-18:TP=-1.5')]:
    out = subprocess.run(['ffmpeg', '-loglevel', 'error', '-i', os.path.join(REC, f), '-af', filt, '-ac', '2', '-ar', '44100', '-codec:a', 'libmp3lame', '-b:a', '96k', '-f', 'mp3', 'pipe:1'], capture_output=True, check=True).stdout
    add(k, out)
js = '/* Curling voices: Kokoro-82M (Apache-2.0) text-to-speech, built by tools/build_audio.py from tools/lines.json. Applause: Blender Foundation (Yo Frankie!), CC-BY 3.0; cheering: qubodup, CC0 (tools/recordings/CREDITS.md). */\n'
js += 'window.CURL_CLIPS = %s;\n' % json.dumps(clips, separators=(',', ':'))
import os; os.makedirs(OUT, exist_ok=True)
open(f'{OUT}/clips.js', 'w').write(js)
print(len(clips), 'clips', round(total / 1024), 'KB mp3,', round(len(js) / 1024), 'KB js')

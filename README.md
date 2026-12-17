# Curling: USA vs Canada

A fast, single-file browser curling game styled as a Winter Games gold medal final.

Open `index.html` in any modern browser — no build step, no dependencies.

## How to play
1. **Tap the ice** to place the skip's broom (your line).
2. **Pick a spin** (↺ / ↻) — the stone curls that way as it slows.
3. **Hold Throw** (or Space) and release at the weight you want.
4. **Hold anywhere** (or Space) while it slides to sweep: farther and straighter.

Keys: arrows nudge the broom, Q/E switch spin, M mutes.

Modes: play USA or Canada vs the computer (Easy / Club / Olympic), or 2 players on one device. 2–8 ends, 4 stones per team per end.

## Sound
Effects (stones on the ice, hits, brushes, the rink's echo, applause) are synthesised with Web Audio.
The skips' calls, the PA announcer and the crowd are recordings made with the open-source
[Kokoro-82M](https://github.com/thewh1teagle/kokoro-onnx) text-to-speech model (Apache-2.0), stored in `audio/clips.js`.
Rebuild them with `tools/build_audio.py` (lines in `tools/lines.json`); it needs Kokoro's model files and ffmpeg.
Applause and cheering are real recordings: applause by the Blender Foundation (*Yo Frankie!*, CC-BY 3.0) and cheering by qubodup (CC0), both via OpenGameArt; see `tools/recordings/CREDITS.md`.

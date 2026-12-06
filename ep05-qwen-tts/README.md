# Free AI voice generator on your Mac, fully offline (Qwen3-TTS + MLX Audio)

Video: **Free AI Voice Generator That Runs Offline on Your Own Computer (Qwen3-TTS Tutorial)** · deep dive: **How AI Voices Actually Work**

Needs an Apple silicon Mac (M1 or newer), [Homebrew](https://brew.sh) and about 3 GB of free space for the main model.
On a Windows or Linux PC with an NVIDIA card, the official [Qwen3-TTS package](https://github.com/QwenLM/Qwen3-TTS) runs the same models.

## Setup

```bash
brew install uv                              # only if `uv --version` fails
mkdir voice && cd voice
uv venv -p 3.13
source .venv/bin/activate
uv pip install -r requirements.txt           # or: uv pip install mlx-audio
hf download mlx-community/Qwen3-TTS-12Hz-1.7B-CustomVoice-8bit --local-dir qwen-tts
```

The download (3.08 GB) is the only step that needs the internet. The scripts load the model from the `qwen-tts`
folder, so run them from the `voice` folder.

First words, no script needed:

```bash
mlx_audio.tts.generate --model qwen-tts --voice aiden --text "Hello! I'm a voice that lives right here on this laptop." --play
```

## Scripts and commands

| What | Run |
|---|---|
| [speak.py](speak.py): type a line, hear it, saved as `line_1.wav`, `line_2.wav`, … (Ctrl+C to stop) | `python speak.py` |
| Another built-in voice | `python speak.py ryan` (also `serena`, `ono_anna`, …) |
| Tell it how to speak | `python speak.py aiden "Slow and calm, like a bedtime story."` |
| [book.py](book.py): a whole text file, one paragraph per call, joined into `book.wav` | `python book.py chapter1.txt` |
| Design a new voice from a description (second model, 3.08 GB) | see below |
| Copy a voice from a short recording (third model, 3.10 GB) | see below |

[chapter1.txt](chapter1.txt) is chapter 1 of *Alice's Adventures in Wonderland* by Lewis Carroll (public domain,
Project Gutenberg), one paragraph per line.

The nine built-in voices: `aiden`, `ryan`, `serena`, `vivian`, `uncle_fu`, `dylan`, `eric`, `ono_anna`, `sohee`. Each has a
home language, and every one can speak all ten: Chinese, English, Japanese, Korean, German, French, Russian, Portuguese,
Spanish and Italian.

### Design a voice

```bash
hf download mlx-community/Qwen3-TTS-12Hz-1.7B-VoiceDesign-8bit --local-dir voice-design
mlx_audio.tts.generate --model voice-design --instruct "An older British woman with a warm, slightly raspy voice." \
  --text "Hello, dear. I was made from a single sentence, a few seconds ago." --file_prefix design --play
```

### Copy a voice

Give it a few seconds of a recording (`--ref_audio`) and the exact words spoken in it (`--ref_text`). Only copy a
voice when you have permission to use it. In the video I used 5.8 seconds of a public domain LibriVox recording
(Ashleigh Jane reading *Alice's Adventures in Wonderland*).

```bash
hf download mlx-community/Qwen3-TTS-12Hz-1.7B-Base-8bit --local-dir base
mlx_audio.tts.generate --model base --ref_audio my_clip.wav --ref_text "The exact words spoken in my_clip.wav." \
  --text "Something new for the copied voice to say." --file_prefix clone --play
```

## Measured on an M4 MacBook (16 GB), offline

Measured on an idle machine (2026-12-05). Sizes in GB = 10⁹ bytes, as Finder shows them. Median of 3 runs, fresh
process each, two sentences of *Alice*, mlx-audio 0.6.9. "× real time" = seconds of speech per second of work.

| Model | On disk | Speed | Peak memory |
|---|---|---|---|
| 1.7B CustomVoice 8-bit (`qwen-tts`, voice aiden) | 3.08 GB | 1.62 × real time | 7.04 GB |
| same, with a style | | 1.64 × | 7.35 GB |
| same, `--stream` (first audio after 1.22 s) | | 1.67 × | 4.89 GB |
| 1.7B VoiceDesign 8-bit | 3.08 GB | 1.66 × | 7.45 GB |
| 1.7B Base 8-bit (voice copy) | 3.10 GB | 1.51 × | 6.54 GB |
| 0.6B CustomVoice 8-bit (9 voices, no styles) | 1.97 GB | 2.07 × | 6.13 GB |

Whole first chapter of *Alice* with `book.py` (24 paragraphs): 12.8 minutes of speech in 7.7 minutes, including loading.
For comparison, Kokoro (0.12 GB, from the first video on the channel) runs at about 7.4 × real time on the same Mac.

## If something goes wrong

- **Long text skips passages or stops at 10:55.** Don't give the model a whole chapter in one call: it can drop
  passages without a warning, and it stops after 8,192 frames (10 minutes 55 seconds). `book.py` sends one paragraph
  at a time.
- **A word is skipped or repeated.** Run the line again: every take comes out a little different.
- **A number sounds wrong.** Write it out in words.
- **A name sounds wrong.** Spell it the way it sounds.
- **The whisper style comes out as normal speech.** It doesn't land on every take; run it again.
- **It tries to download.** Run from the `voice` folder, next to `qwen-tts`.

## Model

Qwen3-TTS by the Qwen team at Alibaba (Apache 2.0), 8-bit MLX conversions from mlx-community, run with
[MLX Audio](https://github.com/Blaizzy/mlx-audio) 0.6.9.

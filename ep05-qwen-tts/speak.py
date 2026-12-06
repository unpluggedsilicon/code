import subprocess, sys, time
import numpy as np
from mlx_audio.tts.utils import load_model
from mlx_audio.audio_io import write

model = load_model("qwen-tts")
voice = sys.argv[1] if len(sys.argv) > 1 else "aiden"
style = sys.argv[2] if len(sys.argv) > 2 else None
n = 1

while True:
    text = input("\nwhat should I say? ")
    start = time.time()
    parts = model.generate(text=text, voice=voice, instruct=style, lang_code="english")
    audio = np.concatenate([np.array(p.audio) for p in parts])
    name = f"line_{n}.wav"
    write(name, audio, 24000)
    print(f"🔊 saved {name}: {len(audio) / 24000:.1f} s of speech in {time.time() - start:.1f} s")
    subprocess.run(["afplay", name])
    n += 1

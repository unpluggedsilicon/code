import sys, time
import numpy as np
from mlx_audio.tts.utils import load_model
from mlx_audio.audio_io import write

model = load_model("qwen-tts")
lines = [l.strip() for l in open(sys.argv[1]) if l.strip()]
start, pieces = time.time(), []

for i, line in enumerate(lines, 1):
    parts = model.generate(text=line, voice="aiden", lang_code="english")
    pieces += [np.array(p.audio) for p in parts] + [np.zeros(12000)]
    print(f"{i}/{len(lines)} done")

audio = np.concatenate(pieces)
write("book.wav", audio, 24000)
print(f"📖 book.wav: {len(audio) / 24000 / 60:.1f} min of speech in {(time.time() - start) / 60:.1f} min")

# Turn any image into an editable SVG on your Mac, fully offline (Unlimited-SVG + MLX)

Video: **Turn Any Image into an Editable SVG, Free & Offline** · deep dive: **How Image-to-SVG AI Actually Works**

Needs an Apple silicon Mac (M1 or newer), [Homebrew](https://brew.sh) and about 4 GB of free space.
Tested on an M4 with 16 GB of memory: peak memory was 6.3 GB.
On a Linux PC with an NVIDIA card, [Baidu's own instructions](https://github.com/baidu/Unlimited-SVG) run the
original model.

## Setup

```bash
brew install uv                              # only if `uv --version` fails
mkdir svg && cd svg
uv venv -p 3.13
source .venv/bin/activate
uv pip install -r requirements.txt           # or: uv pip install mlx-vlm==0.8.1 pillow
hf download Xylolabs/Unlimited-SVG-MLX-8bit --local-dir unlimited-svg
```

The download (3.92 GB) is the only step that needs the internet. Put [vectorize.py](vectorize.py) in the `svg`
folder; it loads the model from `unlimited-svg` next to it.

## Use

| What | Run |
|---|---|
| A chart, diagram, logo or icon (greedy: same picture, same SVG) | `python vectorize.py chart.png` → `chart.svg` |
| A photo (a little randomness, as Baidu suggests for photos) | `python vectorize.py photo.jpg --temperature 0.6` |
| Another take of a photo | `python vectorize.py photo.jpg --temperature 0.6 --seed 1` |
| Another model folder or output name | `--model path/to/model --out name.svg` |

It prints how long it took and the peak memory. The raw model output is saved next to the SVG as `.txt`, so you can
look at it if the SVG comes out incomplete.

What I measured (M4, 16 GB, 8-bit, internet blocked): a 1600 × 1000 chart, 830 tokens in about 7 s
(113 tokens/s); a photo at temperature 0.6, 10,189 tokens in about 2 minutes (86 tokens/s).

Edit the result as text, for example:

```bash
grep -c '<text' chart.svg                                  # every label is a <text> element
sed -i '' 's/Text to speech/Speech speed/g' chart.svg      # g: the words are also in a data-ocr attribute
```

## router.py (deep dive)

Logs which 6 of the 64 experts the decoder's router picks for every token it writes:

```bash
python router.py chart.png --model unlimited-svg --out router.json   # needs vectorize.py next to it
```


## Credits

Model: [Unlimited-SVG](https://huggingface.co/baidu/Unlimited-SVG) by Baidu ERNIE Multimodal Team (MIT).
Mac copy: [Xylolabs/Unlimited-SVG-MLX-8bit](https://huggingface.co/Xylolabs/Unlimited-SVG-MLX-8bit) (MIT), run with
[MLX-VLM](https://github.com/Blaizzy/mlx-vlm). vectorize.py follows the input preparation in Baidu's README and
borrows the row-by-row SAM attention idea from the Xylolabs script, so 2048-pixel input fits in 16 GB.

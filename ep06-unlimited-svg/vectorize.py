"""Unlimited-SVG on a Mac: one picture in, one editable SVG out.

    python vectorize.py picture.png                     # → picture.svg
    python vectorize.py photo.jpg --temperature 0.6     # photos: a little randomness

Needs mlx-vlm 0.8.1 and an MLX copy of baidu/Unlimited-SVG
(e.g. Xylolabs/Unlimited-SVG-MLX-8bit). Same input as Baidu's README:
alpha flattened on white, padded to one 2048 x 2048 view on gray, prompt
"<image> SVG:", greedy decoding unless --temperature is set.
"""

import argparse
import contextlib
import io
import re
import sys
import time
from pathlib import Path
from xml.etree import ElementTree

import mlx.core as mx
import numpy as np
from mlx.utils import tree_map
from mlx_vlm import load
from mlx_vlm.models.cache import KVCache
from mlx_vlm.models.deepseekocr import sam
from PIL import Image, ImageOps

SIZE, PROMPT, EOS, ROWS = 2048, "<image> SVG:", 1, 8
_stock_attention = sam.Attention.__call__


def chunked_attention(self, x):
    """SAM global attention a few rows at a time: same result, far less memory.

    At 2048 px the stock layer builds a 16,384 x 16,384 bias per head at once.
    """
    B, H, W, _ = x.shape
    N = H * W
    if not self.use_rel_pos or N <= 4096:
        return _stock_attention(self, x)
    heads = self.num_heads
    qkv = self.qkv(x).reshape(B, N, 3, heads, -1).transpose(2, 0, 3, 1, 4)
    q, k, v = qkv[0], qkv[1], qkv[2]
    dim = q.shape[-1]
    rel_h = sam.get_rel_pos(H, H, self.rel_pos_h)
    rel_w = sam.get_rel_pos(W, W, self.rel_pos_w)
    grid = q.reshape(B, heads, H, W, dim)
    out = []
    for top in range(0, H, ROWS):
        rows = grid[:, :, top : top + ROWS]
        n = rows.shape[2]
        bias_h = mx.einsum("bnhwc,hkc->bnhwk", rows, rel_h[top : top + n])
        bias_w = mx.einsum("bnhwc,wkc->bnhwk", rows, rel_w)
        bias = (bias_h[..., :, None] + bias_w[..., None, :]).reshape(B, heads, n * W, N)
        part = mx.fast.scaled_dot_product_attention(
            rows.reshape(B, heads, n * W, dim), k, v, scale=self.scale, mask=bias.astype(q.dtype)
        )
        mx.eval(part)
        out.append(part)
    y = mx.concatenate(out, axis=2)
    y = y.reshape(B, heads, H, W, dim).transpose(0, 2, 3, 1, 4).reshape(B, H, W, -1)
    return self.proj(y)


sam.Attention.__call__ = chunked_attention


def prepare(path):
    with Image.open(path) as image:
        image = ImageOps.exif_transpose(image)
        if image.mode in ("RGBA", "LA", "PA") or "transparency" in image.info:
            rgba = image.convert("RGBA")
            image = Image.new("RGB", rgba.size, (255, 255, 255))
            image.paste(rgba, mask=rgba.getchannel("A"))
        else:
            image = image.convert("RGB")
        return ImageOps.pad(image, (SIZE, SIZE), method=Image.Resampling.BICUBIC, color=(127, 127, 127))


def generate(model, processor, image, max_tokens, temperature, stats):
    t0 = time.time()
    inputs = processor(text=PROMPT, images=[image], inference_mode=False,
                       image_size=SIZE, base_size=SIZE, cropping=False)
    pixels = mx.array(np.asarray(image, dtype=np.float32) / 127.5 - 1.0).transpose(2, 0, 1)[None]
    embeds = model.get_input_embeddings(
        inputs["input_ids"], [inputs["images"][0], pixels],
        inputs["images_spatial_crop"], inputs["images_seq_mask"],
    ).inputs_embeds
    cache = [KVCache() for _ in model.language_model.layers]
    logits = model.language_model(inputs["input_ids"], inputs_embeds=embeds, cache=cache).logits[:, -1]
    mx.eval(logits)
    stats["prefill_s"] = time.time() - t0
    stats["prompt_tokens"] = int(inputs["input_ids"].shape[-1])
    for _ in range(max_tokens):
        if temperature > 0:
            token = mx.random.categorical(logits.astype(mx.float32) / temperature)
        else:
            token = mx.argmax(logits, axis=-1)
        mx.eval(token)
        if token.item() == EOS:
            return
        yield token.item()
        logits = model.language_model(token[None], cache=cache).logits[:, -1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("image")
    ap.add_argument("--model", default="unlimited-svg", help="folder of the MLX model")
    ap.add_argument("--out", help="default: the picture's name with .svg")
    ap.add_argument("--max-tokens", type=int, default=30000)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    mx.random.seed(args.seed)

    t0 = time.time()
    with contextlib.redirect_stdout(io.StringIO()):  # the processor prints its token setup
        model, processor = load(args.model)
    for part in (model.sam_model, model.vision_model, model.projector):
        part.update(tree_map(lambda p: p.astype(mx.float32), part.parameters()))
    load_s = time.time() - t0

    stats, ids = {}, []
    t1 = None
    for token in generate(model, processor, prepare(args.image), args.max_tokens, args.temperature, stats):
        ids.append(token)
        if t1 is None:
            t1 = time.time()
        elif len(ids) % 500 == 0:
            print(f"  {len(ids)} tokens, {(len(ids) - 1) / (time.time() - t1):.0f} tokens/s", file=sys.stderr)
    gen_s = time.time() - t1 if t1 else 0.0
    text = processor.tokenizer.decode(ids)

    out = Path(args.out or Path(args.image).with_suffix(".svg").name)
    out.with_suffix(".txt").write_text(text, encoding="utf-8")
    rate = (len(ids) - 1) / gen_s if gen_s else 0
    print(f"model loaded in {load_s:.1f} s")
    print(f"picture read in {stats['prefill_s']:.1f} s ({stats['prompt_tokens']} tokens)")
    print(f"{len(ids)} tokens in {gen_s:.1f} s ({rate:.0f} tokens/s)")
    print(f"peak memory {mx.get_peak_memory() / 1e9:.1f} GB")
    match = re.search(r"<svg\b.*?</svg>", text, re.DOTALL)
    if match is None:
        sys.exit(f"Incomplete SVG; raw output in {out.with_suffix('.txt')}")
    ElementTree.fromstring(match.group())
    out.write_text(match.group(), encoding="utf-8")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()

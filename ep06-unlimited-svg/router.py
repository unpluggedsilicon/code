"""Log the MoE router's expert picks for every generated token (deep dive scene b3).

    python router.py IMAGE --model DIR --out router.json

Runs the same pipeline as ep06's vectorize.py (greedy) and records, for each
written token, the 6 routed experts chosen in each of the 11 MoE layers.
"""

import argparse
import json
import sys
from pathlib import Path

import mlx.core as mx
from mlx.utils import tree_map

HERE = Path(__file__).resolve().parent              # vectorize.py next to this file, or in the video repo layout
sys.path[:0] = [str(HERE), str(HERE.parent / "ep06-unlimited-svg" / "code")]
import vectorize  # noqa: E402  (patches SAM attention on import)
from mlx_vlm import load  # noqa: E402
from mlx_vlm.models.deepseekocr import language  # noqa: E402

PICKS = []          # per forward pass: list of (layer, [experts]) for the last position
_gate_call = language.MoEGate.__call__


def logging_gate(self, x):
    inds, scores = _gate_call(self, x)
    mx.eval(inds)
    PICKS.append(inds.reshape(-1, inds.shape[-1])[-1].tolist())
    return inds, scores


language.MoEGate.__call__ = logging_gate


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("image")
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", default="router.json")
    args = ap.parse_args()
    model, processor = load(args.model)
    for part in (model.sam_model, model.vision_model, model.projector):
        part.update(tree_map(lambda p: p.astype(mx.float32), part.parameters()))
    n_moe = sum(1 for l in model.language_model.layers if isinstance(l.mlp, language.DeepseekV2MoE))
    tok = processor.tokenizer
    rows = []
    stats = {}
    gen = vectorize.generate(model, processor, vectorize.prepare(args.image), 30000, 0.0, stats)
    ids = list(gen)
    # PICKS: pass 0 = prefill (last prompt position); pass i + 1 = token i going in as input,
    # i.e. the experts that process token i.
    for i, token in enumerate(ids):
        step = PICKS[(i + 1) * n_moe:(i + 2) * n_moe]
        rows.append({"id": token, "text": tok.decode([token]), "experts": step})
    Path(args.out).write_text(json.dumps({"moe_layers": n_moe, "tokens": rows}, ensure_ascii=False))
    print(f"{len(rows)} tokens, {n_moe} MoE layers → {args.out}")


if __name__ == "__main__":
    main()

"""Give a checkpoint's 'deniable' input (unit feature 18) the learned weights of 'last-hittable' (feature 15), so a
creep it can deny embeds like one it can last-hit from the first step (the team bit, feature 4, still tells them
apart). Column 18 was always 0 before, so its weights never trained. Writes a checkpoint for selfplay --init.
Usage: python scripts/deny_init.py <in.pt> <out.pt> [scale]"""
import sys
from pathlib import Path

import torch

src, dst = Path(sys.argv[1]), Path(sys.argv[2])
scale = float(sys.argv[3]) if len(sys.argv) > 3 else 1.0
ck = torch.load(src, map_location="cpu")
w = ck["state_dict"]["unit_embed.0.weight"]   # [d, UNIT_DIM]
print(f"col 18 norm before {w[:, 18].norm():.3f}, col 15 norm {w[:, 15].norm():.3f}")
w[:, 18] = scale * w[:, 15]
dst.parent.mkdir(parents=True, exist_ok=True)
torch.save(ck, dst)
print(f"wrote {dst} (scale {scale})")

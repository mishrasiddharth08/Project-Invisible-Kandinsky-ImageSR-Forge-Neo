"""Compare output assembly in separate processes with identical decoded CPU tiles."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

os.environ.update(CUDA_VISIBLE_DEVICES="-1", OMP_NUM_THREADS="2", MKL_NUM_THREADS="2")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import psutil
import torch
from PIL import Image
from ksr_pipeline import TILE, _decode_rows
from ksr_reference.tiling import tile_positions, boundary_aware_window

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("method", choices=("rolling", "full"))
args = parser.parse_args()
if sys.platform != "win32":
    parser.error("This comparison uses the Windows peak working set counter.")

width = height = 4096
factor = 4
grid = tile_positions(width//factor, TILE//factor, 192)
tile = torch.from_numpy(np.random.default_rng(19).random((1,TILE,TILE,3), dtype=np.float32))
class Decoder:
    def decode(self, latent):
        return tile

process = psutil.Process()
initial = process.memory_info().peak_wset
start = time.perf_counter()
if args.method == "rolling":
    image = _decode_rows(Decoder(), [None]*len(grid)**2, grid, grid, width, height, factor,
                         lambda: None, lambda: None)
else:
    acc = torch.zeros(1,3,height,width)
    weights = torch.zeros(1,1,height,width)
    for y in grid:
        for x in grid:
            window = boundary_aware_window(TILE, TILE, top=y==grid[0], bottom=y==grid[-1],
                                           left=x==grid[0], right=x==grid[-1], device="cpu")
            region = (..., slice(y*factor,y*factor+TILE), slice(x*factor,x*factor+TILE))
            acc[region] += tile.movedim(-1,1)*window
            weights[region] += window
    frame = acc / weights.clamp_min(1e-6)
    image = Image.fromarray(frame[0].mul(255).clamp(0,255).byte().permute(1,2,0).numpy())
seconds = time.perf_counter()-start
peak = process.memory_info().peak_wset
print(json.dumps(dict(method=args.method, seconds=round(seconds,3),
                      extra_peak_MiB=round((peak-initial)/2**20,1),
                      pixel_hash=hashlib.sha256(image.tobytes()).hexdigest())))

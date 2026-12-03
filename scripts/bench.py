"""Benchmark train-step speed and peak GPU memory for a few model configs.

    python scripts/bench.py
"""
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.model import RoadLoss, build_model  # noqa: E402

# fail with OOM instead of silently spilling into slow shared memory (Windows)
torch.cuda.set_per_process_memory_fraction(0.92)
CONFIGS = [(a.split(":")[0], a.split(":")[1], int(a.split(":")[2]), int(a.split(":")[3])) for a in sys.argv[1:]] or [
    ("unet", "tu-efficientnet_b4", 512, 8),
    ("unet", "tu-efficientnet_b4", 512, 4),
    ("unet", "tu-efficientnet_b3", 512, 8),
    ("unet", "tu-resnet50d", 512, 8),
    ("unet", "tu-convnext_tiny", 512, 8),
    ("unet", "tu-regnety_032", 512, 8),
]
for arch, enc, size, bs in CONFIGS:
    try:
        m = build_model(arch, enc).cuda().to(memory_format=torch.channels_last)
        opt = torch.optim.AdamW(m.parameters(), 1e-4); crit = RoadLoss(w_cl=float(os.environ.get("CL", "0.5")))
        scaler = torch.amp.GradScaler()
        x = torch.randn(bs, 3, size, size, device="cuda").to(memory_format=torch.channels_last)
        y = (torch.rand(bs, 2, size, size, device="cuda") > 0.95).float()
        torch.cuda.reset_peak_memory_stats()
        for i in range(13):
            if i == 3:
                torch.cuda.synchronize(); t = time.time()
            with torch.autocast("cuda", dtype=torch.float16):
                out = m(x)
            loss = crit(out, y)
            opt.zero_grad(); scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
        torch.cuda.synchronize()
        dt = (time.time() - t) / 10
        print(f"{enc:24s} {size} bs{bs}: {bs/dt:6.1f} img/s  peak {torch.cuda.max_memory_allocated()/2**30:.2f} GB"
              f"  -> ~{7246*2/3/(bs/dt)/60:.1f} min/epoch (2/3 of train)", flush=True)
    except torch.OutOfMemoryError:
        print(f"{enc:24s} {size} bs{bs}: OOM", flush=True)
    except Exception as e:  # noqa: BLE001
        print(f"{enc:24s} {size} bs{bs}: ERROR {type(e).__name__}: {str(e)[:120]}", flush=True)
    finally:
        for v in ("m", "opt", "x", "y", "out", "loss"):
            globals().pop(v, None)
        torch.cuda.empty_cache()

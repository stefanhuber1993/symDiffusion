"""Regenerate the GPU images used in README.md (outputs to experiments/gallery/).

    python scripts/make_gallery.py --part v3      # v3 pipeline, many groups (~1 min/group on M1 Pro)
    python scripts/make_gallery.py --part views   # plane sampler, hybrid 0.5 (~2-3 min/group)

Then run `python scripts/make_figures.py` to build the montages in docs/img/.
"""
import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch

PROMPT = "red and blue fish, tightly intertwined, 3d rendering, detailed"
NEG = "blurry, ugly, watermark"
MODEL = "stable-diffusion-v1-5/stable-diffusion-v1-5"
DEVICE = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")


V3_CONFIGS = {
    # default v3: symmetric (orbit-copied) initial noise, symmetrise latent + eps every step
    "default": dict(),
    # "best" config from the 2026-06 pg grids: plain noise, symmetrise every 3 steps, skip 10%.
    # NOTE (2026-12-14): for p4 this collapses to a black image (variance loss from
    # averaging a non-symmetric latent, like v1) - kept here to document that.
    "best": dict(symmetric_noise=False, symmetrize_every_n=3, symmetrize_start_fraction=0.10),
}


def run_v3(groups, out, config="default"):
    from symmetric_diffusion import SymmetricDiffusionPipeline
    out.mkdir(parents=True, exist_ok=True)
    suffix = "" if config == "default" else f"_{config}"
    for name in groups:
        t0 = time.time()
        # fp32 as in generate_v3.py on MPS; attention slicing keeps memory down on a busy 16 GB Mac
        pipe = SymmetricDiffusionPipeline.from_pretrained(MODEL, wallpaper_group=name,
                                                          torch_dtype=torch.float32,
                                                          safety_checker=None)
        pipe.to(DEVICE)
        pipe.pipe.enable_attention_slicing()
        img = pipe(prompt=PROMPT, negative_prompt=NEG, num_inference_steps=30,
                   guidance_scale=7.5, width=512, seed=42, **V3_CONFIGS[config])
        img.save(out / f"{name}{suffix}.png")
        pipe.make_tiled_preview(img, 3, 3).save(out / f"{name}{suffix}_tiled.png")
        print(f"v3[{config}] {name}: {time.time() - t0:.0f}s", flush=True)
        del pipe
        if DEVICE == "mps":
            torch.mps.empty_cache()


def run_views(groups, out):
    from diffusers import StableDiffusionPipeline, DDIMScheduler
    from symmetric_diffusion.view_sampler import PlaneSampler
    from symmetric_diffusion.wallpaper_groups import get_group
    out.mkdir(parents=True, exist_ok=True)
    pipe = StableDiffusionPipeline.from_pretrained(
        MODEL, scheduler=DDIMScheduler.from_pretrained(MODEL, subfolder="scheduler"),
        torch_dtype=torch.float16, safety_checker=None).to(DEVICE)
    pipe.set_progress_bar_config(disable=True)
    for name in groups:
        t0 = time.time()
        s = PlaneSampler(pipe, get_group(name), cell_size=80)
        img = s(PROMPT, "blurry, lowres, text, watermark, white background", 25, 7.5, 4, 42, 96,
                mode="hybrid", switch=0.5, log=lambda *a: None)
        img.save(out / f"{name}.png")
        print(f"views {name}: {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", default="all", choices=["v3", "views", "all"])
    ap.add_argument("--v3-groups", default="p1,p2,p4,pg,pgg,pm,pmm,p4m,cm,p3,p6,p6m")
    ap.add_argument("--view-groups", default="p4,p2,pg,p3,p6,p4g")
    a = ap.parse_args()
    gal = ROOT / "experiments" / "gallery"
    if a.part in ("v3", "all"):
        run_v3(a.v3_groups.split(","), gal / "v3")
        run_v3(["pg", "p4"], gal / "v3", config="best")
    if a.part in ("views", "all"):
        run_views(a.view_groups.split(","), gal / "views")

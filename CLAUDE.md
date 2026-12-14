# Symmetric Diffusion: Escher-style wallpaper-group images

Goal: seamlessly tiling images with exact symmetry in any of the 17 wallpaper groups,
showing concrete, interlocking figures (Escher-like) in many styles. The user is a
protein crystallographer / cryo-EM scientist, so crystallographic language (asymmetric unit,
Wyckoff positions, site symmetry, Shubnikov groups) is welcome.

## Start here (handoff 2026-12-14)
- `README.md`: overview, gallery, status, what we learned, quick start.
- `docs/history.md`: lab notebook for v1→v4 (what failed and why). Read it before proposing
  sampler changes; several "obvious" ideas (symmetrise x_t, symmetrise x0 + recompute ε,
  average noise) are known to collapse to grey.
- `docs/roadmap.md`: ranked next experiments. **Next up:** Phase 0 (hybrid sweep,
  StochSync-style multi-step x̂0 + alternating non-overlapping views), then Phase 1
  (isohedral tile outline from `tactile-python` → ControlNet-conditioned plane sampler).
- `docs/literature_review.md`: survey (diffusion + tiling geometry).
- `docs/symmetry_math.md`: maths, the non-i.i.d. noise problem, which groups allow free figures.
- `docs/view_based_sampler.md`: v4 design notes.

## Layout
- `symmetric_diffusion/`: library. `wallpaper_groups.py` (17 groups + `pgh` variant, fractional
  coords), `symmetrize.py` (v3 projections), `circular_padding.py`, `pipeline.py` (v3),
  `view_sampler.py` (v4 PlaneSampler, current work).
- `scripts/run_plane_sampler.py` (v4 CLI), `scripts/generate_v3.py` (v3 CLI),
  `scripts/make_gallery.py` + `scripts/make_figures.py` (README images), `scripts/archive_v3/`
  (old grids; read their docstrings for what each tested).
- `tests/test_symmetry.py`: no-GPU maths tests. Run after touching group definitions.
- `experiments/`: gitignored outputs. Run scripts from the repo root.

## Environment / hardware
- 16 GB Apple M1 Pro, MPS. torch/diffusers live in `~/.pyenv/versions/3.12.2/bin/python`
  (the default `python3` is 3.14 without torch).
- Keep UNet calls at batch 2 (one view + CFG). Batch 8 thrashes. That is why `view_sampler.py`
  loops over views.
- Decode the VAE in fp32 (fp16 → NaN at ≥768 px on MPS). `--render 96` is the practical max.
- When the machine is busy (browser etc.), fp32 v3 at 512 px without attention slicing went into swap.
  fp32 + `enable_attention_slicing()` (as in `make_gallery.py`) runs at ~37 s/image (v3, 30 steps);
  v4 is ~2–3 min (4 views × 25 steps, fp16 UNet).
- Model: `stable-diffusion-v1-5/stable-diffusion-v1-5` (cached). SDXL base is also cached.

## Key facts to keep in mind
- Best v4 config: `--mode hybrid --switch 0.5 --cell 80 --views 4 --steps 25`. With it, pg and p2 give
  recognisable fish (2026-12-14); p4/p4g are abstract and p3/p6 blurry.
- v3 (re-checked 2026-12-14): the default config (symmetric noise, symmetrise every step) works for
  rect/square groups but collapses hex groups (p3/p6 flat colour). The 2026-06 "best" config (plain
  noise, every 3 steps, skip 10%) gives nice fish on pg but collapses p4 to grey/black.
- Symmetric (orbit-copied) noise at high noise levels → saturation/kaleidoscope. Use i.i.d. noise per
  view and synchronise x̂0 instead (SyncTweedies/StochSync).
- Mirror groups: a mirror can't cross an asymmetric figure. pmm/p4m/p3m1/p6m need symmetric figures
  on special positions. Free-form figure tiles only exist in p1, p2, p3, p4, p6, pg, pgg.
- Latent sizes must be multiples of 8 for exact periodicity inside the UNet (hex 440 px is not).
- pgg's 2-fold is at (¼,¼), not the origin (closure test catches this).

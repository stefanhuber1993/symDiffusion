# symDiffusion: Escher-style wallpaper-group images with diffusion

**Goal.** Generate images that tile the plane seamlessly and obey one of the
**17 wallpaper groups exactly**, while showing *concrete, recognisable figures*
(lizards, fish, birds, horsemen) that interlock like M.C. Escher's periodic
drawings. The style should be free: woodcut, watercolour, photographic,
ceramic and so on.

It is also a crystallography project. Every image is an infinite 2-D crystal:
a lattice, a plane group, an asymmetric unit and its Wyckoff positions. Much of
what we learned is best explained in those terms.

![All 17 plane groups, generated from the group definitions in this repo](docs/img/all_17_groups.png)
<sub>All 17 groups as implemented in `symmetric_diffusion/wallpaper_groups.py`. One chiral fish in general position is expanded by the group. Orange copies are related to it by proper motions, teal copies by mirrors or glides. Rendered with `python scripts/make_figures.py groups` (no GPU).</sub>

---

## Status at a glance (2026-12)

| | |
|---|---|
| Exact symmetry, all 17 groups | ✅ group definitions tested; exact in the plane sampler (v4) |
| Seamless tiling | ✅ |
| Hexagonal groups in true (unsheared) geometry | ✅ v4 |
| Natural colours (no over-saturation) | 🟡 v4 `hybrid` mode |
| **Recognisable figures** | 🟡 yes for pg and p2 (v4, see gallery); not yet for p4/p4g/hex |
| **Interlocking Escher tiles** (one figure per tile, no background) | ❌ not yet: needs an explicit tile boundary |
| Mirror groups (pm, pmm, p4m, …) | ❌ kaleidoscopic; needs figures on special positions (see below) |

The next big step is to **make the tile boundary explicit** (isohedral tilings
plus outline-conditioned diffusion). See [What's next](#whats-next).

---

## Gallery

### v3: unit-cell denoising with circular padding (`scripts/generate_v3.py`)

![v3 across groups](docs/img/v3_groups.png)
<sub>Tiled 3×3 previews, all with the same prompt ("red and blue fish, tightly intertwined, 3d rendering, detailed"), seed 42, 30 steps, CFG 7.5, default v3 configuration (symmetric initial noise, symmetrise every step). p1, p2 and pg give fish-like figures. p4 is busy and saturated. The mirror groups (pm, pmm, cm, p4m) look graphic or kaleidoscopic. The hex groups **collapse** (p3, p6 to flat colour, p6m to dots): bilinear hex averaging every step loses variance, just like v1. The v4 plane sampler avoids this collapse.</sub>

![v3 config comparison](docs/img/v3_config_comparison.png)
<sub>The 2026-06 "best" config (plain noise, symmetrise every 3 steps, first 10% free) gives the cleanest v3 fish for pg (order 2), but p4 (order 4) collapses to grey: averaging a non-symmetric latent over 4 copies is the v1 failure again.</sub>

### v4: view-based plane sampler (`scripts/run_plane_sampler.py`), current

![plane sampler across groups](docs/img/plane_sampler_groups.png)
<sub>Same prompt and seed, `--mode hybrid --switch 0.5 --cell 80 --views 4 --steps 25`. **pg and p2 show clearly recognisable, photographic fish**, the first real figures in this project. The glide and 2-fold groups put each copy upright in some view. p4 and p4g are still abstract shapes. p3 and p6 no longer collapse as in v3 and are rendered in true hex geometry, but they are blurry (nearest-neighbour aliasing at 60°/120° view rotations).</sub>

### Sampler modes (p4)

| ε-fusion vs. x̂₀-fusion | hybrid switch point |
|---|---|
| ![](docs/img/montage_ab.png) | ![](docs/img/montage_hybrid.png) |
| `eps`: symmetric noise all the way → saturated kaleidoscope. `x0`: fresh i.i.d. noise per view → clean but blobby | `hybrid 0.3`: creature-like, busy. `hybrid 0.5`: natural, interlocking, plush |

All images can be regenerated with `scripts/make_gallery.py` followed by `scripts/make_figures.py gallery`.

---

## Quick start

```bash
# Python 3.12 recommended (on this Mac: ~/.pyenv/versions/3.12.2/bin/python)
pip install -r requirements.txt      # or: pip install -e .
python -c "from huggingface_hub import login; login()"   # SD 1.5 weights

python tests/test_symmetry.py        # maths tests, no GPU
python scripts/make_figures.py groups  # the 17-group figure above, no GPU

# Current best (v4 plane sampler), ~2 min per image on an M1 Pro
python scripts/run_plane_sampler.py --groups p4,p6 --cell 80 --views 4 --steps 25 \
       --mode hybrid --switch 0.5 --render 96

# v3 pipeline (unit cell + circular padding), ~40 s per image
python scripts/generate_v3.py --group p4 --prompt "red and blue fish, tightly intertwined" \
       --seed 42 --guidance-scale 5 --output-dir experiments/v3
python scripts/generate_v3.py --list-groups
```

Run scripts from the repo root. Outputs go to `experiments/`, which is gitignored.

**Hardware notes (16 GB Apple Silicon).** Keep UNet calls at batch 2 (one view
plus CFG); batch 8 goes into swap. Decode the VAE in fp32 (fp16 gives NaN at
≥ 768 px on MPS). `--render 96` (768 px) is the practical maximum. If the
machine is busy, use fp16 with attention slicing (as `make_gallery.py` does).

---

## Repository layout

```
symmetric_diffusion/          the library
  wallpaper_groups.py         all 17 plane groups as fractional-coordinate maps (+ pgh variant)
  symmetrize.py               v3 projection: orbit averaging (rect/square) / bilinear (hex)
  circular_padding.py         periodic Conv2d padding → seamless tiles
  pipeline.py                 v3: SymmetricDiffusionPipeline (unit-cell denoising)
  view_sampler.py             v4: PlaneSampler (orbit representatives + rotated views)
  schedule.py                 strength schedules (v1.5, unused)
scripts/
  run_plane_sampler.py        CLI for v4 (current work)
  generate_v3.py              CLI for v3
  make_gallery.py             regenerate README images (GPU)
  make_figures.py             17-group figure + montages (CPU)
  archive_v3/                 the v1–v3 experiment grids, kept for reference
tests/test_symmetry.py        group closure / invariance / idempotence tests
docs/
  history.md                  lab notebook: every approach, result and reason (start here for details)
  view_based_sampler.md       v4 design notes and experiment log
  symmetry_math.md            the maths, the noise problem, which groups allow free figures
  literature_review.md        literature survey (diffusion + tiling geometry), 2026-12
  roadmap.md                  concrete next experiments
  img/                        figures used in the docs
experiments/                  (gitignored) outputs
```

---

## How it works (short)

1. **Groups as fractional-coordinate maps.** Every operation is
   (u,v) → (u',v') mod 1, so the definitions don't depend on resolution
   ([symmetry_math.md](docs/symmetry_math.md)).
2. **Periodic boundary conditions.** Either circular padding on every Conv2d
   (v3), or rendering crops of an infinite plane (v4).
3. **Symmetry enforcement during denoising.**
   * *v3:* the latent is the unit cell. Symmetrise the noise prediction (and the
     latent) every few steps by orbit averaging.
   * *v4:* the state is one value per **orbit representative** (exact by
     construction). Each step renders K rotated and translated 64×64 views of
     the plane, runs the UNet on each, and averages ε or x̂₀ back onto the
     representatives (MultiDiffusion / Visual-Anagrams style). Physical-space
     views mean hex lattices are no longer sheared, and the cell size is
     independent of the UNet resolution.

---

## What we learned

The full story is in [docs/history.md](docs/history.md).

1. **Naive projection kills the signal.** Symmetrising x_t (v1) or x̂₀ (v2)
   every step collapses to grey. Averaging shrinks variance, and over 50 steps
   only the mean survives.
2. **Symmetric initial noise must be *copied*, not averaged**, and it largely
   determines the outcome. A circular-padded UNet keeps the symmetry of its
   input almost by itself.
3. **…but symmetric noise at high noise levels is also the main source of
   saturation and kaleidoscope artifacts.** A symmetric x_t means non-i.i.d.
   noise: the same value appears many times per view, and copies meet at
   rotation axes. In v3 on pg, plain noise with symmetrisation every 3 steps
   was better, but that config collapses for higher-order groups like p4. Best v4 config: i.i.d.-noise x̂₀ fusion for the first half,
   then symmetric re-noise + ε fusion (`hybrid 0.5`).
4. **Rotation groups ≫ mirror groups.** p4, p2 and p6 give object-like content;
   pm, pmm and p4m look kaleidoscopic. There are two reasons:
   * SD-VAE latents encode oriented features, so mirrored latents are
     off-distribution.
   * More fundamentally (tiling theory), a mirror can't cross an asymmetric
     figure. In pmm, p4m, p3m1 and p6m the whole asymmetric unit is bounded by
     mirrors, so figures there *must* be symmetric objects sitting on special
     positions, like a bilateral molecule on a mirror plane.
5. **Geometry matters.** Generate in physical space, not in the sheared
   fractional frame. Latent sizes must be multiples of 8 for exact periodicity
   inside the UNet.
6. **Symmetry alone does not make Escher figures.** Even a perfect symmetric
   sampler produces a symmetric *texture*. In Escher's work every figure is
   one tile of an **isohedral tiling**: the tile boundary *is* the figure
   outline. Only 7 groups (p1, p2, p3, p4, p6, pg, pgg; the 28 Heesch types)
   admit free-form asymmetric figure tiles. This is the main open problem.

---

## What's next

Details and ranked experiments: [docs/roadmap.md](docs/roadmap.md). Survey:
[docs/literature_review.md](docs/literature_review.md).

Short version:

1. **Quick wins on the current sampler:** sweep the hybrid switch (0.35–0.45),
   50 steps, CFG ≈ 5, stronger single-object prompts, hex groups.
2. **Outline first, then fill:** generate an isohedral tile for group G
   (Kaplan's Tactile library), replicate its outline over the plane, and
   condition the plane sampler on it (ControlNet lineart/seg) so each tile
   contains exactly one figure.
3. **Escherization loop:** diffusion silhouette → Escherized tile
   (Koizumi–Sugihara / Nagata–Imahori) → fill → re-segment → repeat.
4. **Colour symmetry:** structure symmetric under G, colour under the subgroup
   G′ (two-colour / Shubnikov groups), as in most of Escher's drawings.
5. **Mirror groups via Wyckoff positions:** put bilateral figures on the mirror
   sites (beetles, butterflies, frontal faces) and asymmetric figures with a
   straight side along mirrors.
6. **Better noise handling and models:** SyncTweedies-style analysis of what to
   average, noise warping for exact i.i.d. views, a pixel-space or newer model
   for the final steps.

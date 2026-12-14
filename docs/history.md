# Lab notebook: what has been tried (2026-03 → 2026-10)

Chronological record of the approaches, what happened, and why. The short
version is in the [README](../README.md#what-we-learned); this file has the details.
Experiment scripts for v1–v3 are in [`scripts/archive_v3/`](../scripts/archive_v3/);
their output images were not kept (`experiments/` is gitignored and was not
carried over to the current machine). [`scripts/make_gallery.py`](../scripts/make_gallery.py)
regenerates a representative set.

All runs: Stable Diffusion 1.5, DDIM, mostly seed 42 and the prompt
*"red and blue fish, tightly intertwined, 3d rendering, detailed"*.

---

## Common ingredients

* **Circular padding** on every `Conv2d` of the UNet and VAE decoder
  (`symmetric_diffusion/circular_padding.py`). This gives periodic boundary
  conditions, so the generated cell tiles seamlessly. *Caveat:* it is only exact
  when the latent size is divisible by 8 (three stride-2 downsamplings); 440 px →
  55 latents for hex cells is **not** exactly periodic inside the UNet.
* **Fractional coordinates.** Every group is a list of maps (u,v) → (u',v') mod 1
  (`symmetric_diffusion/wallpaper_groups.py`), so the definitions are resolution
  independent. Checked by `tests/test_symmetry.py` (closure, idempotence, per-group
  invariances) and visually by [`docs/img/all_17_groups.png`](img/all_17_groups.png).
* **Two symmetrisation backends** (`symmetric_diffusion/symmetrize.py`):
  * *Orbit-based* for rectangular/square/centred lattices: union-find over pixel
    maps, then average within each orbit. Exactly idempotent (P² = P).
  * *Bilinear averaging* for hexagonal lattices: 120°/60° rotations don't map
    pixel centres onto pixel centres, and union-find merges *everything* into one
    orbit. Instead each pixel averages bilinear samples at its symmetry partners.
    Residual error ~0.1–0.2 after 5 passes.

See [symmetry_math.md](symmetry_math.md) for the maths.

---

## v1: symmetrise x_t after each scheduler step — **failed (grey)**

Project x_{t-1} onto the symmetric subspace after every DDIM step.
Result: collapse to uniform grey. Averaging k independent-ish values divides
their variance by ~k; repeated every step, the signal decays to the mean.

## v1.5: soft symmetrisation with strength / schedule — **fragile**

Blend x ← (1-s)·x + s·P(x) with s = 0.1–0.3, or every N steps, or an annealed
schedule (`symmetric_diffusion/schedule.py`, now unused). Low strength gave
visible symmetric shapes but heavily washed out; very parameter-sensitive.

## v2: symmetrise predicted x₀, recompute ε — **failed (grey)**

Symmetrise Tweedie's x̂₀, then recompute ε = (x_t − √ᾱ x̂₀)/√(1−ᾱ). Division by
√(1−ᾱ) blows up late in sampling; even the variant that never divides collapsed
for the same reason as v1.

## v3: symmetric noise + symmetrised ε — **works** (`pipeline.py`, `scripts/generate_v3.py`)

Inspired by RFdiffusion's handling of point-group symmetry:

1. **Symmetric initial noise by copying** (not averaging): sample the asymmetric
   unit, copy it to all partners. Each pixel is still N(0,1). (Averaging + √k
   rescaling was tried first and confused the model.) Hex: 5 bilinear passes,
   then rescale to unit variance.
2. Each step: symmetrise the latent (float drift), predict ε, symmetrise ε,
   plain DDIM step. Symmetry is then exact at every step with no strength knob.

### Findings (2026-03-25)

* **The symmetric initial noise determines everything.** For pm, all four
  combinations of {latent, ε} symmetrisation on/off gave nearly the same image;
  the circular-padded UNet preserves the symmetry of its input on its own.
  Per-step symmetrisation only corrects drift.
* **Rotation groups look far better than mirror groups.**

  | group | look |
  |---|---|
  | p1 | detailed, realistic |
  | p2 | good depth and texture |
  | p4 | **best**: recognisable objects in 4-fold arrangement |
  | pm | flat, graphic, no recognisable objects |
  | pmm, p4m | kaleidoscopic |

  Hypothesis: SD-VAE latent channels encode oriented features (edge direction,
  lighting). Mirroring the latent grid flips positions but not the meaning of
  the channels, so mirrored latents are off-distribution. Rotated features are
  still valid features. (Also: the content on a mirror line is forced to be
  mirror-symmetric, which cuts every figure in half; see the geometry review.)
* **CFG:** 3 chaotic · **5 good balance** · 7.5 default OK · ≥12 oversaturated.
* **Lattice geometry (2026-03-26):** pixel height = width · (|a2|/|a1|) · sin γ
  (`compute_cell_height`); hex 512 → 440. The UNet still works in the *sheared*
  fractional frame, see v4.
* **Bug fixed (2026-03-26):** pgg had its 2-fold at (0,0) instead of (¼,¼),
  generating an order-8 non-group. Caught by the closure test.

### v3 tuning grids (2026-06)

Scripts in `scripts/archive_v3/`, run in this order. Options added to
`pipeline.py`: `symmetric_noise`, `symmetrize_start_fraction`,
`symmetrize_every_n`, `noise_lowpass_sigma`, `noise_init_image`/`noise_init_blend`,
`pixel_space_symmetrize`.

Only the questions and the final winner were recorded (in the script
docstrings and the old CLAUDE.md). The per-grid images were not kept, so the
"answer" column only holds what was written down.

| script | question | recorded outcome |
|---|---|---|
| `run_timing_grid.py` | does symmetric noise / early symmetrisation kill large-scale structure? | "NO-sym-noise + skip 10% + every 3 was dramatically better than all sym-noise variants" (on pg) |
| `run_nosym_noise_grid.py` | which of {sym noise, skip 0/10/20%, every 1/3/5} matter? | winner: plain noise + every 3 + skip 10% |
| `run_everyn_sweep.py` | where is the grey-collapse threshold for every-N without symmetric noise? | not recorded |
| `run_noise_init_grid.py` | does band-pass / blob-shaped initial noise give bigger motifs? | FFT band-pass makes coloured blob tiles; prefer spatial low-pass |
| `run_gentle_hint_grid.py` | gentler hints (spatial low-pass, 3–8% symmetrised seed blends) on top of the winner | not recorded |
| `run_groups_best_config.py` | old vs new config across p2, p4, pg, p6 | not recorded |
| `run_step_comparison.py`, `debug_p1_vs_pg.py`, `test_pixel_*` | where does symmetry kill detail; latent vs pixel-space (decode → symmetrise → encode) symmetrisation | not recorded; pixel-space costs two VAE passes per step |

**Recorded winner (on pg):** plain i.i.d. initial noise, symmetrise every 3
steps, let the first 10% run free.

> **⚠ Re-checked 2026-12-14: this does not carry over to p4.** With
> `symmetric_noise=False, symmetrize_every_n=3, symmetrize_start_fraction=0.1`,
> p4 collapses (latent std 1.0 → 0.08 within 4 steps; the 30-step image is
> flat grey or black). Averaging a *non-symmetric* latent over 4 copies is the v1 variance
> collapse again. pg, with only 2 copies, survives it. The gallery
> (`scripts/make_gallery.py`) therefore uses the **default v3 config**
> (symmetric noise, symmetrise every step) and shows the "best" config for pg
> and p4 side by side. The default config has its own failure: **the hex
> groups collapse** (p3 and p6 to flat colour, p6m to dots), because the
> bilinear hex averaging every step loses variance in the same way.
>
> ![v3 groups](img/v3_groups.png)
> ![config comparison](img/v3_config_comparison.png)

The idea behind the pg winner still holds, and v4 confirmed it: *symmetric
noise at high noise levels* causes saturation and the kaleidoscope look.

![v3 baseline p4](img/v3_baseline_p4_tiled.png)

### Remaining v3 problems

1. Hex groups are generated in a sheared frame (the latent grid *is* the
   fractional grid; `rot120` is affine, not a rotation, in the UNet's frame).
2. Latent sizes not divisible by 8 break periodicity inside the UNet.
3. Cell size = UNet resolution, so motifs are tiny (p6m's asymmetric unit is 1/12
   of a 512² image).
4. The UNet has an orientation prior: rotated copies look "wrong", so it prefers
   orientation-free ornament.
5. Results are flat and saturated.

---

## v4: view-based "plane sampler" (2026-10) — **current**

`symmetric_diffusion/view_sampler.py`, `scripts/run_plane_sampler.py`.
Full design notes: [view_based_sampler.md](view_based_sampler.md).

The state is one latent texture over the unit cell, but only orbit
**representatives** are ever read or written, so symmetry is exact by
construction. Each step renders K ordinary 64×64 *views* of the infinite plane
(physical coordinates via the lattice basis B, so hex is not sheared; random
translation; rotations from the group's own point group), runs the UNet on each
view, scatters ε (or x̂₀) back to representatives and averages, then takes a
DDIM step. Same principle as MultiDiffusion / Visual Anagrams.

Results (p4, cell 80, 4 views, 25 steps, CFG 7.5):

| mode | idea | result |
|------|------|--------|
| `eps` | symmetric x_t, fuse ε | structure, but saturated/kaleidoscopic, artifacts at rotation centres |
| `eps --no-rotate` | no view rotation | ~identical → view rotation is irrelevant in eps mode |
| `x0` | symmetric x̂₀, **fresh i.i.d. noise** per view per step | clean, natural colours, but smooth blobs |
| `sync` | x̂₀ shared, per-view persistent noise | collapse to flat colour (copies disagree, averages wash out) |
| `hybrid 0.3` | x0 for 30% of steps, then symmetric re-noise + eps | organic creature-like shapes (eyes, scales), still busy |
| `hybrid 0.5` | same, switch at 50% | **best**: natural colours, interlocking red/blue shapes, no background; plush texture, no recognisable fish |

![eps vs x0](img/montage_ab.png)
![hybrid](img/montage_hybrid.png)

Key insight: **a symmetric image needs identical noise at symmetric copies,
which is not i.i.d.** Each p4 texel appears ~5× in a 64² view, and all copies
meet at rotation centres. Visual Anagrams avoids this because it constrains the
*views*, not the image. In our setting, symmetric noise at **high** noise
levels causes saturation; at **low** noise levels it is harmless. Hence the
hybrid: lay out with i.i.d. noise, then commit to detail with symmetric noise.

**Across groups (re-run 2026-12-14, hybrid 0.5, same prompt and seed):**
pg and p2 give clearly recognisable, photographic red and blue fish. That is
the first real figure result. p4 and p4g remain abstract plush shapes. p3 and
p6 no longer collapse (as in v3) but are blurry.

![plane sampler groups](img/plane_sampler_groups.png)

Other measured facts: ε shrinkage from averaging is *not* the cause (fused ε std
≈ per-view std, 1.011 vs 1.015 at t=961). Memory: batch 8 (4 views × CFG)
thrashes a 16 GB Mac → views run one at a time; fp16 VAE decode at ≥768 px → NaN
→ decode in fp32.

---

## Diagnosis at the end of v4

Two separate problems remain, and only the first is a sampler problem:

1. **Sampler / noise** (how to keep the UNet in-distribution while enforcing
   exact symmetry). Partially solved by the hybrid schedule.
2. **Figure/ground structure.** Even a perfect symmetric sampler produces a
   symmetric *texture*. Escher's figures come from the **tile boundary**: every
   figure is one tile of an isohedral tiling. Nothing in the current pipeline
   decides where one fish ends and the next begins. See
   [literature_review.md](literature_review.md) and the [roadmap](roadmap.md).

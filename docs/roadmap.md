# Roadmap (2026-12-14)

Built from [history.md](history.md) (what we know) and
[literature_review.md](literature_review.md) (what exists). Ordered by
expected gain per hour on a 16 GB M1 Pro.

## The core idea for the next phase

Split the problem the way a crystallographer would:

| | crystallography | this project | current status |
|---|---|---|---|
| **symmetry** | plane group G | exact orbit-representative state (v4) | ✅ solved |
| **packing** | where the molecules are, with no solvent | **tile partition**: isohedral tile, outline, which Wyckoff positions figures occupy | ❌ missing |
| **content** | what the molecule looks like | diffusion fills each tile with one figure, in any style | 🟡 needs the packing as conditioning |

So far we have asked diffusion to invent the packing. The literature says it
won't: every method that gets one figure per tile makes the tile explicit.

---

## Phase 0: quick wins on the existing plane sampler (≈ 1 day)

Everything here is a change to `view_sampler.py` only.

1. **Hybrid sweep** (from the v4 notes): `--switch 0.35/0.4/0.45`, 50 steps,
   CFG 5, single-object prompts ("one large red fish, side view, flat colours"),
   then p3/p6/pg/pgg.
2. **StochSync-style x0 mode.** This is the highest-value sampler change from the literature.
   * Replace the one-step Tweedie x̂₀ by a **multi-step x̂₀**: from each view's
     x_t, run 3–5 DDIM steps down to ≈ t/4 (to 0 at the end) and scatter that.
   * Use **two alternating sets of non-overlapping views** (the second shifted
     by half a view) instead of random overlapping views.
   * Keep fresh i.i.d. noise per view. Symmetric noise never enters at high t.
   * Measure against hybrid 0.5 on p4: blobbiness, recognisability, colour.
3. **RePaint/DDNM time-travel** in the last ≈ 40% of steps: after the x̂₀
   projection, re-noise j = 5–10 steps with fresh i.i.d. noise and denoise
   again (2–3×). Harmonises without symmetric noise.
4. **Batch views** if memory allows: one UNet call with batch 2K. Probably not
   on 16 GB; try fp16 + attention slicing at K = 2.
5. **Figure-scale views**: zoom the views so that one asymmetric unit (or one
   tile, later) fills ≈ 60% of a view.

## Phase 1: outline first, then fill (≈ 1 week) — **the main bet**

6. **Tile generator.** `pip install tactile` (tactile-python, BSD-3).
   * For a group G, list the compatible isohedral (IH) types. Derive the
     mapping by computing each type's symmetry group in code and checking it
     against our `wallpaper_groups.py`.
   * Expose the tiling-vertex parameters and the free edges. J edges are free,
     S edges are point-symmetric about the midpoint, U edges mirror-symmetric
     about the perpendicular bisector, and I edges straight. Represent each
     free edge as a low-order Fourier curve.
   * Render outline + per-tile mask + per-tile colour class in **fractional
     coordinates**, so it plugs straight into the orbit-representative texture.
     Add a check: the rasterised outline must be G-invariant.
   * Start with p4 (C4C4C4C4 Heesch type), then p3, p6, pg, pgg, p2, p1.
7. **Outline-conditioned plane sampler.**
   * ControlNet SD 1.5 (lineart / softedge / seg) gets each *view* of the
     replicated outline as its control image. Views are crops of the plane, so
     the conditioning is consistent across views and symmetric by construction.
   * Per-tile prompt via masked cross-attention, i.e. regional prompting:
     "a single lizard filling the shape, top view".
   * Optional IP-Adapter for style: woodcut, watercolour, mosaic, photo.
   * First test: a hand-made p4 tile with S-curved edges and the prompt "a
     stylised fish". Success criterion: one fish per tile, no background.
8. **Colour symmetry.** Pick (G, G′) from the 46 two-colour plane groups.
   Geometry and outline follow G; prompt and palette follow the G′ orbit ("dark
   lizard" / "light lizard"). This is how Escher separated figures, and the
   maths is the Shubnikov groups.

## Phase 2: make the tile *look like* the figure (Escherization, 1–3 weeks)

9. **Silhouette → tile loop (no training).**
   * SD: "black silhouette of a lizard, top view, white background" → threshold
     → contour.
   * Escherize the contour for every compatible IH type. Use Koizumi–Sugihara
     first (closed-form eigenvector, fast); Nagata–Imahori ARAP later for quality.
   * Score each candidate by shape error plus a recognisability check (CLIP,
     or a vision-LLM judge) on the untextured two-colour tiling.
   * Fill with Phase 1, segment the result, re-fit the tile, repeat 1–2×.
10. **Differentiable shape stage** (alternative to 9). Use J/U/S Fourier edges,
    or port **Generative Escher Meshes**' orbifold-Tutte tiles to MPS (swap
    nvdiffrast for `grid_sample`). Optimise the *silhouette only* with
    SDS/ISM/SDI or CLIP, then freeze the shape and render with the sampler.
    This avoids GEM's SDS colour problem.
11. **Multi-figure tilings.** Split-isohedral (Kaplan–Salesin dihedral): one
    free cut through the tile gives two figure orbits with two prompts
    (*Sky and Water*). Two cuts give lizard/fish/bat triples.

## Phase 3: the 10 mirror groups (Wyckoff-aware design)

12. A figure crossing a mirror must be mirror-symmetric, so design each group
    as a crystal structure:
    * **pm, cm, pmg, cmm, p4g, p31m:** asymmetric figures with a **straight
      side along the mirror** (a bird's flat back, a fish's belly), *or*
      bilateral figures centred on the mirror.
    * **pmm, p4m, p3m1, p6m:** the asymmetric unit is bounded only by mirrors,
      so the figures sit on special positions and must carry the site symmetry.
      * `m` sites: top-down beetle, butterfly, bat, frontal owl or face;
      * `2mm` sites: top-down crab or frog;
      * `4mm` sites: starfish, flower, four-armed creatures;
      * `3m` and `6mm` sites: snowflake-like figures and rosettes.
    * Prompt per site: "symmetrical top-down beetle". Optionally mask the
      special position so the model draws a centred object there.
13. **Measure VAE equivariance.** Compare decode(flip z) with flip(decode z),
    and the same for rot90. Fit a per-operation 4×4 latent-channel map M_g and
    use g∘M_g in all latent symmetrisation, or try **EQ-VAE**. This is cheap,
    appears to be new, and may remove the mirror flatness.

## Phase 4: better priors and polish

14. **Pixel-space stage.** Use DeepFloyd IF-I-M at 64 px (precompute the T5
    embeddings, then free T5): flips and rotations become exact permutations
    and the VAE problem disappears. Then upscale or SDEdit with SD 1.5 / SDXL
    under circular padding.
15. **Hex views without aliasing:** ∫-noise warping for the noise, and
    Laplacian-pyramid warping (LookingGlass) for the signal.
16. **Stronger model for "concrete figures in many styles":** SDXL (tight on
    16 GB), or **FLUX.2-klein-4B** in 4-bit MLX with x̂₀ sync (closed form in
    rectified flow) and toroidal attention / RoPE wrap.
17. **Symmetric-noise LoRA** (training, cloud GPU). Fine-tune on wallpaper
    images noised with *orbit-copied* noise, so symmetric x_t becomes
    in-distribution (the Go-with-the-Flow idea applied to symmetry; appears new).
    Use synthetic training data only: Escher's work is under EU copyright
    until 2042.
18. **Crisp tile edges:** exterior-boundary inpainting per tile (Sartor & Peers),
    followed by a pixel-space G-average.

## Phase 5: nice to have

19. A small UI: choose the group, drag the tile vertices or edges (Tactile
    parameters; closed-form Escher tile deformation by Chen & Kim 2025), see
    the tiling live, then press "paint".
20. Escher-style "metamorphosis" strips: interpolate tile shape and prompt
    along one axis (no longer periodic in that direction).

---

## Per-group plan (all 17)

| group | orbifold | tile freedom | strategy |
|---|---|---|---|
| p1 | o | free (TTTTTT, TTTT Heesch) | Phase 1–2 directly |
| p2 | 2222 | free | Phase 1–2 |
| pg | ×× | free | Phase 1–2; glide-related figure pairs (Escher's horsemen) |
| pgg | 22× | free | Phase 1–2 |
| p3 | 333 | free | Phase 1–2; 3-colour lizards (Escher's classic) |
| p4 | 442 | free | **first target**; pinwheel lizards/fish |
| p6 | 632 | free | Phase 1–2 |
| pm | \*\* | straight mirror sides | Phase 3: flat-sided or bilateral figures |
| cm | \*× | partly free | Phase 3 |
| pmg | 22\* | partly free | Phase 3 |
| cmm | 2\*22 | partly free | Phase 3 |
| p4g | 4\*2 | partly free | Phase 3; free edges between 4-fold centres |
| p31m | 3\*3 | partly free | Phase 3 |
| pmm | \*2222 | fixed (rectangle) | Phase 3: d1/d2 figures on special positions |
| p4m | \*442 | fixed (triangle) | Phase 3: d1/d4 figures |
| p3m1 | \*333 | fixed (triangle) | Phase 3: d1/d3 figures |
| p6m | \*632 | fixed (30-60-90 triangle) | Phase 3: d1/d6 figures |

## Housekeeping

* A small benchmark: a fixed set of (group, prompt, seed) triples, plus a
  CLIP "is this a fish?" score and a symmetry-residual metric, so samplers can
  be compared by numbers rather than by eye.
* Batch the views on a bigger machine. If a CUDA box becomes available, GEM and
  Sym2D run there unmodified as baselines.

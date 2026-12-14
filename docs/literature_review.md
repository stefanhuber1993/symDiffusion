# Literature review (2026-12-14)

Two surveys done for this project. **Part A** covers the diffusion side: symmetric
and tiling sampling, multi-view sync, noise, equivariance, models. **Part B**
covers the geometry side: Escher, isohedral tilings, Escherization, colour symmetry.
Citations were checked against arXiv, project pages or GitHub during the search.
Entries marked *[unverified]* or *from memory* could not be confirmed, so check
them before citing. The ranked plan built from both parts is in
[roadmap.md](roadmap.md).

## Synthesis in one page

1. **Our two failure modes are well understood in the literature.**
   * *Saturation and kaleidoscopes* come from feeding the UNet **non-i.i.d.
     (orbit-copied) noise**. Every training-free multi-view method (Visual
     Anagrams, SyncTweedies, StochSync) keeps each view's noise i.i.d. and
     synchronises only the clean estimate x̂₀.
   * In SyncTweedies' taxonomy the plane sampler is a "1-to-n" projection.
     There, ε-averaging degrades and **x̂₀-averaging is the robust choice**,
     which is exactly what we observed.
   * *Blobby x0-mode results* match StochSync's diagnosis: one-step Tweedie
     estimates are too smooth. Its fix is a **multi-step x̂₀** (a few DDIM steps
     per view) plus **alternating non-overlapping view sets**.
2. **No sampling-only method produces recognisable interlocking figures.**
   Every system that gets "one figure per tile, no background" makes the **tile
   shape explicit**: Generative Escher Meshes (SIGGRAPH 2024) optimises it with
   SDS; classical Escherization fits it to a silhouette. Kaplan showed that
   every tiling from Escher's own "layman's theory" is **isohedral**, so the
   isohedral machinery covers Escher completely.
3. **Tiling theory explains the mirror-group problem.** Free-form asymmetric
   figure tiles exist only in **p1, p2, p3, p4, p6, pg, pgg** (the 28 Heesch
   types). In pm, cm, pmg, cmm, p4g and p31m figures need a straight side along
   the mirrors, or must be bilateral and sit on them. In **pmm, p4m, p3m1 and
   p6m** the asymmetric unit is bounded entirely by mirrors, so figures *must*
   carry site symmetry. They have to be designed as "molecules on special
   positions".
4. **Escher mostly used colour symmetry.** MacGillavry (1965) classified 22
   of 41 analysed drawings as black-white (antisymmetry) groups, and 6 more as
   polychromatic. Colour is how figure separates from figure.
5. **Closest prior art:**
   * **Planar Symmetric Pattern Generation / Sym2D** (arXiv 2606.02073, 2026):
     exact symmetric field for all 17 groups, SDS + SDEdit at 0.4T. Abstract
     patterns only.
   * **Generative Escher Meshes**: figures, but SDS-saturated, slow, and 13
     groups.
   * No published work combines an isohedral tile outline, a recognisable
     figure and a proper diffusion sampler for all 17 groups. **That niche
     looks open.**
6. **Useful tools that exist today:**
   * `tactile-python` (all 81 isohedral types, edge classes J/U/S/I, BSD-3);
   * SD-1.5 ControlNets (lineart/softedge/seg);
   * GEM code (CUDA, portable);
   * EQ-VAE (equivariant SD-VAE);
   * DeepFloyd IF (pixel space, so flips and rotations are exact);
   * FLUX.2-klein-4B in 4-bit MLX (fits 16 GB).

---

# Part A: diffusion methods


**How to read this.** Each entry gives what the work does, why it matters for this project (tied to the v3 and v4 findings), whether it runs on a 16 GB Mac, and where the code is. Citations were checked against arXiv, project pages or GitHub during this session. Items marked **[unverified]** are ones I could not confirm. The ranked plan is at the end (Section 9).

---

## A0. Diagnosis: what the literature says about the problems we hit

1. **"Symmetric noise causes saturation or kaleidoscope artefacts."** This is the expected failure. Every training-free multi-view method relies on the same rule: the noise each view sees must still be i.i.d. N(0, I).
   - Visual Anagrams states the rule directly: views must be *orthogonal* linear maps, i.e. permutations or rotations of pixels, because only those preserve the spherical Gaussian.
   - A view of the plane that is larger than the asymmetric unit contains several copies of the same noise. The noise is then perfectly correlated across symmetry mates, which is out of distribution for a model trained on white noise.
   - At high noise levels the copied low-frequency noise looks to the UNet like strong periodic *signal*. The UNet then commits early to big periodic colour blobs, which you see as saturation and a kaleidoscope look.
2. **Why your x0-mode with fresh noise was clean but blobby.** In SyncTweedies terms, your plane sampler is a **1-to-n projection**: one canonical texel appears in many view pixels.
   - SyncTweedies (NeurIPS 2024) shows that averaging ε (their Cases 1 and 4; Case 4 is Visual Anagrams) degrades in the 1-to-n setting. Averaging Tweedie x̂0 (Cases 2 and 5) stays robust.
   - StochSync (ICLR 2025) adds that x̂0-sync with *deterministic* DDIM converges slowly and leaves seams or incoherence when conditioning is weak. A text prompt alone is weak conditioning.
   - StochSync's fix has three parts: maximum stochasticity (fresh noise each step, the same as your x0-mode), a **multi-step x̂0 estimate** (a few DDIM steps instead of one Tweedie step) for realism, and **alternating sets of non-overlapping views**.
   - Your "x0-mode" is StochSync without the multi-step x̂0. That missing piece is the one the paper credits for detail and realism, as opposed to blobby averages.
3. **"Mirror groups look flat; the SD VAE is not equivariant."** Several sources confirm this:
   - EQ-VAE (ICML 2025) shows that SD-VAE latents are not equivariant to rotation or scaling.
   - The Visual Anagrams authors used the pixel-space DeepFloyd IF for this reason.
   - The anagram multi-task paper (WACV 2025) notes that latent codes are not rotation-invariant and need extra steps.
   - Tiled Diffusion reports artefacts when it rotates latents for cross-axis tile constraints.
4. **"Hex groups get sheared or interpolated."** When a view is resampled at a 60°/120° angle (not a permutation), bilinear interpolation of noise lowers its variance and adds correlation. Two lines of work fix this:
   - ∫-noise warping (HIWYN, ICLR 2024; infinite-resolution version, ICLR 2025) keeps resampled noise Gaussian.
   - LookingGlass (CVPR 2025) uses *Laplacian-pyramid warping* to resample the signal in latent rectified-flow models.
5. **"No recognisable fish."** No sampling-only paper I found produces interlocking recognisable figures. Every system that reliably gets **one object per tile with no background** fixes or optimises an **explicit tile shape**:
   - Generative Escher Meshes (GEM, SIGGRAPH 2024) optimises tile shape and texture with SDS.
   - Its baselines show the failure: tiled-image SDS and prompt-only SD both leave large background regions.
   - The layout prior has to come from tile geometry. A text-to-image prior alone does not provide it.

---

## A1. Diffusion for symmetric, tileable or periodic images

### A1.1 Planar Symmetric Pattern Generation (Sym2D), the closest prior art for all 17 groups
- **Citation:** Lin, Chen, Chen, Cen, Li, Huang, Sun (Renmin Univ.). arXiv:2606.02073 (v2 Aug 2026), preprint. https://arxiv.org/abs/2606.02073. Code: https://github.com/GLAD-RUC/Sym2D (scripts `pattern_design.py`, `papper_cutting_design.py`, etc.; README is sparse).
- **What it does:** It parameterises a function on the plane that is *exactly* invariant under any of the 17 groups.
  - Each group G is conjugated into a subgroup of an affine reflection group W.
  - f(x) = Σ h_i(x) η_i(x), where the η_i are fixed G-invariant bases (a Hironaka-type decomposition) and the h_i are W-invariant hash-grid (InstantNGP-style) coefficient fields.
  - It handles symmorphic and non-symmorphic groups, including glides; supergroups are taken from a table lookup.
  - It then runs **SDS in the SD 2.1 latent space** (latent 128×128, 200–800 AdamW steps, CFG annealed 100→7.5, t annealed 0.4T→0), followed by an SDEdit-style refinement (noise to 0.4T, then 100 denoising steps).
  - It also trains a p1-only UNet and imposes other groups at sampling time (metamaterials), and fine-tunes SDXL with a LoRA for paper-cutting.
- **Relevance:**
  - This is a ready-made, exactly symmetric, resolution-free parameterisation for **all 17 groups, including hex without shear**. You could swap it in for your orbit texture in an SDS or "x0-fitting" loop.
  - The prompts are abstract patterns ("palm fronds", "snowflake"), so it does **not** solve recognisable interlocking figures.
  - Their "SDS then SDEdit refinement at 0.4T" recipe is essentially your hybrid schedule, reached independently.
- **Mac feasibility:** SDS uses one UNet call per iteration, which is fine at batch 2. 800 iterations at about 1 s each is roughly 15 min. The hash-grid code may assume CUDA; tiny-cuda-nn does not run on MPS, so a pure-PyTorch hash grid or a plain grid would be needed.

### A1.2 Tiled Diffusion
- **Citation:** Madar & Fried. arXiv:2412.15185 (Dec 2024). Project and code: https://madaror.github.io/tiled-diffusion.github.io/
- **What it does:** Sets tiling constraints between image sides (self-tiling, one-to-many, many-to-many). Each step it pads latents with context copied from the paired side. Rotated side pairings rotate the latents, and the authors note small artefacts there "because latent rotations don't match pixel rotations".
  - Backbones: SD 1.5/2.0 (also SDXL, SD3, ControlNet in the supplement).
- **Relevance:** This is a generalised circular padding with orientation-changing edge pairings, which are p4/p2-type edge gluings. It confirms the latent-rotation problem but offers nothing for glides or hex groups.

### A1.3 Content-aware tile generation with exterior boundary inpainting
- **Citation:** Sartor & Peers, SIGGRAPH Asia 2024 / ACM TOG. arXiv:2409.14184. Code: https://github.com/samsartor/content_aware_tiles
- **What it does:** Uses SD2 inpainting to fill tile interiors given boundary context, with Wang and Dual-Wang tiles. Its "Escher tiles" are cut along arbitrary self-tiling paths.
- **Relevance:** It shows that **inpainting with fixed boundary context** produces tileable content along non-square, Escher-like tile boundaries. That is a possible "layout first, fill second" tool.

### A1.4 Circular-padding and toroidal-attention community tools
- **Asymmetric tiling (SD WebUI, tjm35):** circular padding per axis, cited as a baseline by Tiled Diffusion.
- **ComfyUI-Universal-Seamless-Tiles:** https://github.com/OliverCrosby/ComfyUI-Universal-Seamless-Tiles. Notes that the Conv2d circular-padding trick has nothing to act on in patchified DiTs (Flux, etc.). Its workaround is circular VAE decoding.
- **ComfyUI-AdvancedTiling:** https://github.com/JosefKuchar/ComfyUI-AdvancedTiling. Uses "toroidal attention" for DiTs (FLUX.2-klein-4B, Qwen-Image) and offers a **hexagonal** tiling mode. Mechanism not documented; community tool, not peer reviewed.
- **Relevance:** Practical evidence that seamless wrapping works on DiTs through attention or RoPE wrapping, which matters if you move to Flux-class models (Section 7).

### A1.5 Controllable texture tiling with transformed RoPE (ControlTile)
- **Citation:** Huang, Zhang, Tang, Fu, Liao. arXiv:2606.22945 (2026, ACM venue). Code: https://github.com/junrongh/ControlTile
- **What it does:** Applies 2D affine transforms to the RoPE coordinates of reference tokens in a DiT, so the frozen model repeats a texture with a chosen orientation and scale.
- **Relevance:** Shows that **group actions can be encoded in RoPE coordinates** instead of warping pixels. That is a route to exact rotations or affine ops in DiTs without resampling. It is not a symmetry method itself.

### A1.6 Other symmetric or periodic items checked
- **TileGen** (arXiv:2206.05649) is a StyleGAN2 material generator, not diffusion.
- **Periodic Spatial GAN** (Bergmann et al., ICML 2017) is the classic periodic texture GAN.
- I found **no other diffusion paper explicitly targeting wallpaper groups or glide reflections** (searched 2022–2026).
- **"TileGPT": not found [unverified/likely nonexistent].**
- **Group-equivariant D4 diffusion for cytology** (arXiv:2607.25503, 2026) uses "equivariant noise coupling + frame averaging over D4 views" with a standard UNet at inference. It is the same idea as your plane sampler, but for anomaly detection.

---

## A2. Joint, multi-view and compositional sampling

| Work | Venue / ID | What is averaged | Code | Notes for this project |
|---|---|---|---|---|
| **MultiDiffusion** (Bar-Tal et al.) | ICML 2023, arXiv:2302.08113 | posterior mean x_{t-1} over overlapping crops | github.com/omerbt/MultiDiffusion | Your translational views. Tends to give many small objects when crops are smaller than the canvas. |
| **SyncDiffusion** (Lee et al.) | NeurIPS 2023, arXiv:2306.05178 | MultiDiffusion plus a **perceptual-similarity (LPIPS) gradient** on x̂0 between views | github.com/KAIST-Visual-AI-Group/SyncDiffusion | The coherence guidance fights view-wise segregation, which is useful against "every view invents its own object". |
| **DiffCollage** (Zhang et al.) | CVPR 2023, arXiv:2303.17076 | factor-graph score composition | (NVIDIA project page) | Theory for composing overlapping pieces. |
| **Visual Anagrams** (Geng, Park, Owens) | CVPR 2024, arXiv:2311.17919 | ε averaged over orthogonal views (pixel permutations) | github.com/dangeng/visual_anagrams | Uses DeepFloyd IF (pixel space). Orthogonality is required for noise to stay i.i.d. |
| **Factorized Diffusion** (Geng, Park, Owens) | ECCV 2024, arXiv:2404.11615 | ε split into linear components (e.g. low/high-pass) with different conditioning | github.com/dangeng/visual_anagrams (same repo) | Idea: impose symmetry only on some frequency bands per t (Section 9). |
| **Images that Sound** (Chen, Geng, Owens) | CVPR 2024, arXiv:2405.12221 | ε of an image model and an audio model on a shared latent | project page | Same compositional principle. |
| **Diffusion Illusions** (Burgert et al.) | CVPR 2024, arXiv:2312.03817 | SDS or a "dream target loss" on Fourier-feature "prime images" seen through arrangement ops | diffusionillusions.com | **Optimisation-based** analogue (Section 6). |
| **Visual Anagram as Multi-Task Learning** (Xu et al.) | WACV 2025, arXiv:2412.02693 | ε with **noise-vector balancing** (noise-aware CLIP) plus **anti-segregation** cross-attention overlap optimisation plus **noise variance rectification** | github.com/Pixtella/Anagram-MTL | Targets "concept segregation", the same pathology as tiny repeated motifs. Variance rectification addresses the averaging variance loss. |
| **SyncTweedies** (Kim, Koo, Yeo, Sung) | NeurIPS 2024, arXiv:2403.14370 | Systematic study of 5 cases; **Case 2 (denoise in instance space, average Tweedie x̂0 in canonical space)** is the only one that works for 1-to-1, 1-to-n and n-to-1 | synctweedies.github.io | Your sampler is 1-to-n. ε-averaging (Case 4) is predicted to degrade. Averaging x_t or x̂0 in canonical space for n-to-1 causes variance loss and blur. |
| **StochSync** (Yeo, Kim, Sung) | ICLR 2025, arXiv:2501.15445 | x̂0-sync with **maximum stochasticity** (σ_t = √(1−ᾱ_{t−1}), so ε drops out and fresh noise is used), **multi-step x̂0 via short DDIM runs** (iterated SDEdit), **alternating non-overlapping view sets** (2 sets, one a shifted copy) | stochsync.github.io (code "to be released"; status unclear) | **Most directly applicable upgrade** to your x0-mode. Base model SD 2.1-base. Unconditional 360° panoramas were their headline result. |
| **LookingGlass** (Chang et al., Disney/ETH) | CVPR 2025 oral, arXiv:2504.08902 | Visual Anagrams in **latent rectified flow**; averaging **x̂0 rather than noisy samples** gives better quality; **Laplacian Pyramid Warping** for non-permutation warps | no code (pseudocode in appendix) | Shows the anagram trick transfers to Flux-class RF models. Gives the resampling recipe for hex views. |
| **Making Images from Images** (Baluja et al.) | arXiv:2411.15925 (2024) | interleaves denoising with an energy-minimisation step over transformations | none | Constrained-optimisation view, background reading only. |
| **Tancik "Illusion Diffusion"** | 2023 blog/Colab (no paper) | alternating views with SD latent | — | First latent-SD anagrams. 180° rotation works; other views are weaker. |

**Takeaways for the plane sampler**
- Keep each view's noise **i.i.d. and view-local**, and synchronise only **x̂0** (SyncTweedies Case 2 / StochSync). Apply exact symmetry to the *clean estimate*; never to the noise at high t. Your hybrid is already moving this way.
- Improve the x̂0 estimate itself: run 2–5 DDIM steps per view from t down to roughly t/4 before scattering (StochSync). This is the main fix for blobbiness.
- Use **non-overlapping view tilings** that alternate between two offsets, instead of random overlapping views. Overlap averaging blurs.
- For segregation (each view makes its own small object), use SyncDiffusion LPIPS guidance or Anagram-MTL anti-segregation.

---

## A3. Noise handling under group constraints

- **How I Warped Your Noise (∫-noise)**
  - Citation: Chang, Tang, Gross, Azevedo. ICLR 2024 (arXiv:2504.03072).
  - Each pixel is the integral of an infinite-resolution white-noise field. Warped noise stays exactly Gaussian and spatially uncorrelated.
  - **Relevance:** Use it to render views at arbitrary rotations or translations (hex 60°/120° views, sub-pixel offsets) without the variance drop and correlation of bilinear noise interpolation.
  - The key subtlety: ∫-noise keeps each view's noise i.i.d. *within the view* only while the view does not contain two symmetry-related copies of the same area. For views larger than the asymmetric unit, correlation is unavoidable. That again argues for x̂0-sync with view-local fresh noise.
- **Infinite-Resolution Integral Noise Warping**
  - Citation: Deng et al. arXiv:2411.01212 (ICLR 2025).
  - A cheaper continuous-space algorithm, including a particle variant.
- **Go-with-the-Flow**
  - Citation: Burgert et al. CVPR 2025, arXiv:2501.08331. Code at eyeline-research.github.io/Go-with-the-Flow.
  - Real-time warped noise, plus **fine-tuning the model on warped (correlated) noise** so correlated noise is in distribution.
  - **Relevance:** This is the template for a "symmetric-noise LoRA": fine-tune SD on wallpaper images noised with *orbit-copied* noise. Symmetric x_t would then no longer be out of distribution (Section 8).
- **Projection or manifold methods.** All of these treat symmetrisation P (a linear orthogonal projection, P = P²) as a constraint:
  - **DDNM** (Wang, Yu, Zhang; ICLR 2023; arXiv:2212.00490): range/null-space decomposition applied to x̂0. For y = Px, the update is x̂0 ← P x̂0 (or x̂0 + Pᵀ(y − Px̂0)) each step. Your "x0-mode" is DDNM with the projection as the constraint. DDNM+ adds **time-travel**: re-noise by s steps and denoise again to harmonise.
  - **RePaint** (Lugmayr et al.; CVPR 2022; arXiv:2201.09865): resampling (jump back and forth) to harmonise constrained and free parts. It is cheap and directly applicable: after projecting x̂0, re-noise to t+j with fresh i.i.d. noise and denoise again, repeating r times.
  - **DPS** (Chung et al.; ICLR 2023; arXiv:2209.14687) and **MCG** (Chung et al.; NeurIPS 2022; arXiv:2206.00941): gradient guidance on ||x̂0 − P x̂0||². Soft symmetry that can be annealed to exact projection at the end. DPS needs a backward pass through the UNet, so it uses more memory on 16 GB but is feasible at batch 1–2 in fp16.
  - **Universal Guidance** (Bansal et al.; arXiv:2302.07121) and **FreeDoM** (Yu et al.; ICCV 2023; arXiv:2303.09833): "self-recurrence / time-travel" with fresh noise, the same harmonisation idea.
  - **TFG** (Ye et al.; NeurIPS 2024) unifies training-free guidance and is cited by Sym2D.

---

## A4. Equivariant diffusion, group averaging and canonicalisation

- **Frame averaging** (Puny et al., ICLR 2022, arXiv:2110.03336). For a finite group, averaging f over the whole group gives exact equivariance. Your ε- or x̂0-symmetrisation is exactly this.
  - Caveat from arXiv:2606.03003 (2026): frame averaging is only approximately equivariant at K× cost when the inner model is non-equivariant and inputs are interpolated. Residual error is around 1e-2.
- **Learned canonicalisation** (Kaba et al., ICML 2023, arXiv:2211.06489) and **Equivariant adaptation of large pretrained models** (Mondal et al., NeurIPS 2023, arXiv:2310.01647): put a pretrained model in a canonical orientation instead of averaging. **Relevance:** you could pick, per view, the rotation or flip of the view that the UNet "likes" most (e.g. upright objects), instead of averaging all group elements equally. That counters the averaging-blur effect.
- **SymDiff** (Zhang, Ashouritaklimi, Teh, Cornish; ICLR 2025; arXiv:2410.06262): stochastic symmetrisation of Markov kernels, i.e. symmetry by *random* group actions at sampling time rather than averaging. **Relevance:** supports sampling one random group element per view per step (stochastic frame) rather than averaging all of them. This keeps noise statistics clean, and symmetry emerges through the canonical x̂0.
- **Probabilistic symmetrisation** (Kim et al., NeurIPS 2023, arXiv:2306.02866). Background.
- **EQ-VAE** (Kouzelis et al., ICML 2025, arXiv:2502.09509). Fine-tunes SD-VAE for a few epochs with a loss that makes decode(T·z) ≈ T·image for rotations and scalings. **Relevance:** directly targets the "VAE not equivariant" problem.
  - Caveat: SD 1.5's UNet was trained on the original latent distribution, so a swapped VAE may shift things slightly. Test this.
  - EQ-VAE weights exist for SD-VAE-architecture models. Check the HF page for an SD-1.5-compatible checkpoint.

---

## A5. Escher-specific generative work

### A5.1 Generative Escher Meshes (GEM), the key reference for recognisable interlocking figures
- **Citation:** Aigerman & Groueix, SIGGRAPH 2024. arXiv:2309.14564. Project: https://imagine.enpc.fr/~groueixt/escher/. Code: https://github.com/ThibaultGROUEIX/GenerativeEscherMeshes
- **What it does:**
  - The tile is a 40×40 triangle mesh positioned by an **Orbifold Tutte Embedding**. The Laplacian edge weights are the differentiable parameters, so every iterate is a valid, overlap-free tile for its wallpaper group.
  - All 17 groups are defined, and the 13 with free (non-reflection) boundaries are used. The 4 pure-reflection groups have fixed convex tiles.
  - The texture is optimised jointly. The renderer is nvdiffrast. The loss is SDS through threestudio with SD, guidance 100; DeepFloyd is also supported in code.
  - Tricks against trivial squares and background: random background colours, untextured renders for half the steps, and a higher geometry learning rate. Greyscale is the default because colour SDS saturates.
  - Runtime: about 6000 iterations, about 30 min on an A100.
- **Limitations:** one object per tile (multi-object prompts fail), SDS saturation, thin features leave background.
- **Relevance:**
  - It is the **only** method I found that reliably gives Escher-like recognisable interlocking figures with no background, because it optimises the *figure boundary itself*.
  - **Port to Mac:** nvdiffrast needs CUDA. But the tiling is a piecewise-affine map of a fixed mesh, so rendering can be redone with `torch.nn.functional.grid_sample` on a precomputed inverse map, or with a small PyTorch rasteriser.
  - SDS on SD 1.5 at about 1 s per iteration means 6000 iterations take about 1.7 h. The number of iterations can probably be cut with ISM or SDI (Section 6).
  - **Best use:** a **layout generator** whose output (the tile shape and a coarse texture) seeds your exact-symmetry sampler via SDEdit at t ≈ 0.4–0.6.

### A5.2 Escher Tile Deformation via Closed-Form Solution
- **Citation:** Chen & Kim (ILM, Adobe). arXiv:2506.23388 (2025; reported as SIGGRAPH 2025, venue not on arXiv page). Project: https://cranehechen.com/proj_escher_tile.html. Code: not stated.
- **What it does:** Gives a closed-form, **group-equivariant periodic displacement field** for all 17 groups (cone points and mirror lines handled). Dragging one handle deforms tile boundaries and interiors consistently, in real time, for images, meshes and volumes.
- **Relevance:** A cheap, differentiable, exactly symmetric **warp of the plane**. Possible uses:
  - Deform a base tiling into figure-like shapes, optimising handles with an image prior.
  - Warp an existing symmetric image to reshape motifs without breaking symmetry.
- No learning involved.

### A5.3 Classical Escherization and tooling
- **Escherization** (Kaplan & Salesin, SIGGRAPH 2000): fit isohedral tile shapes (93 isohedral types) to a target silhouette.
- **Dihedral Escherization** (Kaplan & Salesin, GI 2004): two-shape tilings with figure-ground reversal.
- **ARAP Escherization** (Nagata & Imahori 2021) and exhaustive-search Escherization (Nagata & Imahori).
- Kaplan's PhD thesis has a chapter on Escher's tilings: https://cs.uwaterloo.ca/~csk/other/phd/
- **Tactile** libraries (isohedral tilings, BSD-3): C++ https://github.com/isohedral/tactile, JS https://github.com/isohedral/tactile-js, **Python** https://github.com/DBraun/tactile-python (`pip install tactile`).
  - **Relevance:** gives parameterised tile edges for all isohedral types, plus their symmetry group and colouring. That is what you need for a **figure/ground segmentation mask** to condition diffusion (Section 8). Mapping from isohedral type to wallpaper group is in Grünbaum & Shephard and Kaplan's thesis.
- **Generation of Escher Arts with Dual Perception** (Lin et al., IEEE TVCG, about 2017): non-learned figure-ground initialisation and warping.
- **Generative Whimsy Jigsaws** (ACM, DOI 10.1145/3829340.3842213): SDS-optimised piece shapes, cites GEM as closest. **[details unverified]**
- **ShapeShift** (arXiv:2503.14720): SDS arrangement of rigid shapes. Tangential.
- **"EscherNet"** (Kong et al., CVPR 2024, arXiv:2402.03908) is a multi-view 3D view-synthesis model and **unrelated to tilings**, despite the name.
- I found **no 2025–2026 paper combining diffusion *sampling* with Escherization or figure-ground tiling.** This looks like an open niche.

---

## A6. Score-distillation and texture-optimisation alternatives

- **DreamFusion SDS** (Poole et al., ICLR 2023, arXiv:2209.14988). Baseline. Saturates at high CFG.
- **VSD / ProlificDreamer** (Wang et al., NeurIPS 2023, arXiv:2305.16213). Less saturation, but it needs a LoRA trained alongside: memory-heavy, borderline on 16 GB.
- **ISM / LucidDreamer** (Liang et al., CVPR 2024, arXiv:2311.11284). DDIM-inversion-based targets, sharper results at modest CFG.
- **SDI: Score Distillation via Reparametrized DDIM** (Lukoianov et al., NeurIPS 2024, arXiv:2405.15891). Shows SDS ≈ DDIM with poor noise inference. Fixing the noise term removes most saturation and blur.
- **Diffusion Illusions** (above) uses Fourier-feature networks plus SDS or a "dream target" loss through arrangement ops, the closest analogue to optimising a symmetric texture seen through plane views.
- **StochSync** shows SDS ≈ DS with maximum stochasticity, and gets better results with a decreasing t schedule plus full l2 solves. It bridges your sampler and SDS.
- **Sym2D** (Section 1.1) is SDS on an exactly symmetric field for all 17 groups.

**Relevance:**
- An optimisation formulation lets you **parameterise exactly the thing you want**: G-invariant texture, plus optionally tile shape (GEM) or an equivariant warp (Escher Tile Deformation). Symmetry then becomes a hard constraint, never a noise statistic.
- Cost: minutes to hours per image on a Mac, and SDS's flat, saturated look unless you use ISM/SDI-style targets or a final SDEdit pass.

---

## A7. Newer base models and transfer to rectified flow or DiTs on a 16 GB Mac

| Model | Size / type | 16 GB Mac? | Notes for symmetry |
|---|---|---|---|
| SD 1.5 (current) | 860M UNet, latent | yes | Circular padding works. Weak at objects and composition. |
| SDXL (arXiv:2307.01952) | 2.6B UNet | tight (fp16 about 7 GB UNet; batch 1–2) | Circular padding works. Much better objects. Many LoRAs. |
| **FLUX.2 [klein] 4B** (BFL, Jan 2026, Apache-2.0) | 4B rectified-flow DiT | **yes with MLX 4-bit** (mflux ≥ 0.16, about 4.3 GB) | Patchified DiT, so circular *padding* doesn't apply. Use toroidal attention or RoPE wrap (ComfyUI-AdvancedTiling claims support). x̂0 is a cheap closed form in RF. |
| Z-Image-Turbo (Alibaba, Nov 2025, 6B) | DiT, few-step | yes with 4-bit MLX | Few-step distilled models are poor for multi-step sync schemes. |
| FLUX.1 schnell/dev | 12B | schnell 4-bit is borderline (about 9–10 GB pipeline) | Heavy. |
| SD3/3.5 (arXiv:2403.03206), Sana (arXiv:2410.10629), PixArt-Σ (arXiv:2403.04692) | MMDiT / linear DiT | Sana-0.6B and PixArt fit | Sana's 32× DC-AE latent is even less equivariant. |
| **DeepFloyd IF** (pixel space, 64→256→1024) | IF-I-M 400M / IF-I-L 900M; T5-XXL encoder about 9 GB fp16 | **yes if T5 embeddings are precomputed once** (CPU/8-bit) and freed | **Rotations and flips are exact pixel permutations**. What Visual Anagrams and SyncTweedies use for ambiguous images. 64 px stage-I is coarse but fine for layout. Stage II upscaler can run with circular padding and the same symmetrisation. |
| Newer pixel-space models: PixelDiT (arXiv:2511.20645, CVPR 2026), DeCo (arXiv:2511.19365), PixNerd (ICLR 2026), JiT (Li & He, arXiv:2511.13720), PixelFlow (2025) | 0.9–1.3B T2I variants | probably | **Weight availability and licences unverified.** Pixel space removes the VAE-equivariance problem entirely. |

**Transfer of joint-view tricks to rectified flow:**
- LookingGlass (CVPR 2025) is a peer-reviewed demonstration: the authors re-derive Visual Anagrams for latent RF and report that averaging **x̂0** beats averaging noisy samples.
- Community ports exist: visual_anagrams_with_flow_matching (https://github.com/factotumXD/visual_anagrams_with_flow_matching), and an experimental Iris-3B port with mixed results.
- RF has an explicit x̂0 = x_t − t·v, so StochSync-style x̂0 sync is natural.

**DiT positional embeddings vs circular padding:**
- In a DiT, seamless wrap requires (a) toroidal attention (each token attends to wrapped neighbours, or keys and queries use RoPE phases periodic in the cell size) and (b) a circular VAE decode.
- Exact rotations could be encoded through RoPE coordinate transforms (ControlTile).
- I found no peer-reviewed paper on RoPE-wrapped periodic generation; it remains community-level.

---

## A8. Training and fine-tuning options

1. **LoRA on tessellation art** (SD 1.5/SDXL/FLUX.2-klein).
   - Civitai has Escher *style* LoRAs (e.g. "Escher Staircases" SDXL, Flux "Painters: M.C. Escher"), but **no tessellation-specific LoRA** turned up.
   - **Copyright caveat:** Escher died in 1972, so his works are under copyright in the EU until 2042. Use synthetic data instead: GEM or Sym2D outputs, Tactile-tiled silhouettes rendered in styles, public-domain ornament, or your own best samples (bootstrapping).
   - LoRA training of SD 1.5 at 512 px on MPS is possible but slow. A cloud GPU (a few hours of A100/H100) is more practical.
2. **"Symmetric-noise LoRA"** (Go-with-the-Flow analogy). Fine-tune SD 1.5 on wallpaper-symmetric images where the forward process uses **orbit-copied noise**. That is exactly the noise your v3 sampler feeds it, so symmetric x_t becomes in distribution.
   - This attacks the root cause of the saturation and kaleidoscope artefacts.
   - Data: symmetrised photographs or illustrations; or Sym2D/GEM outputs; or SDXL-generated "repeating pattern" images symmetrised by projection.
   - I found no paper doing exactly this for wallpaper groups. It appears **novel**.
3. **ControlNet conditioning on tile geometry** (Zhang et al., ICCV 2023, arXiv:2302.05543).
   - Existing segmentation, soft-edge, scribble and lineart ControlNets for SD 1.5 can take the **tile outline of an isohedral tiling** (from Tactile, GEM or Escher Tile Deformation) as the control image. Pair this with **regional prompting** ("a fish" inside each tile, via masked cross-attention, MultiDiffusion regions or Dense Diffusion).
   - Because the outline is itself G-invariant, it is consistent with your symmetric sampler.
   - ControlNet adds about 360M parameters at SD 1.5 scale, which is fine on 16 GB at batch 2.
   - Shape-aware ControlNet (arXiv:2403.00467) is relevant if the outlines are rough.
   - A dedicated "fundamental-domain-boundary ControlNet" could be trained later.
4. **Small equivariant model.**
   - Train a small pixel-space diffusion model with group-equivariant convolutions (e.g. escnn for p4m/p6m) on a narrow domain (fish/bird silhouettes in tiles).
   - Wallpaper-group-equivariant architectures exist for GNNs (WallpaperNet, arXiv:2611.39891) and for any space group (arXiv:2512.13989).
   - Realistic only for a narrow domain, and won't give "many artistic styles". Low priority.

---

## A9. Ranked: what to try next

1. **Turn the plane sampler into StochSync.** (Highest expected gain per hour; pure sampler change; SD 1.5 on Mac.)
   - Keep x0-mode (fresh i.i.d. noise per view, canonical x̂0 averaged over orbits).
   - Replace one-step Tweedie with a **multi-step x̂0**: from each view's x_t, run 3–5 DDIM steps to about t/4, or to 0 at the end, and scatter that.
   - Use **two alternating sets of non-overlapping views** (offset by half a view) instead of random overlapping views.
   - Experiment: p4, cell 80, 25–40 outer steps, inner 1/3/5 steps, with and without alternating views. Compare blobbiness and fish recognisability against the current hybrid at switch 0.5.
2. **Layout from geometry: isohedral or Escherized tile masks, then regional prompts and ControlNet inside the symmetric sampler.**
   - Use tactile-python to generate a tile whose orbit under G tiles the plane (choose an isohedral type matching the wallpaper group). Rasterise its outline into the canonical texture; it is G-invariant by construction.
   - Feed it as a soft-edge, scribble or seg ControlNet control and as a cross-attention mask: "a fish" inside tiles; for 2-colour groups, "a red fish" / "a blue fish" per colour class.
   - Render **figure-centred views**: centre each view on a tile centroid, scaled so one tile fills about 60% of the view.
   - This addresses "no recognisable fish" directly. Cheap: about 1 GB more for ControlNet.
3. **Two-stage GEM-to-sampler pipeline.**
   - Port GEM's Orbifold-Tutte tile optimisation to MPS by replacing nvdiffrast with grid_sample-based rendering. Optimise tile shape plus a greyscale texture with SDS (or ISM/SDI) for about 1–2k iterations.
   - Then noise the resulting exactly symmetric image to t ≈ 0.4–0.6 and finish with the sampler from step 1, with prompt and style free.
   - Sym2D reports this "SDS then SDEdit at 0.4T" recipe.
   - Splits geometry (hard, needs optimisation) from appearance and style (easy, sampling).
4. **Make every group action an exact orthogonal operation.**
   - For square and rectangular groups with grid-aligned centres, the ops are **pixel permutations of the toroidal cell**. Use Visual-Anagrams-style ε (or x̂0) averaging with **non-symmetric i.i.d. x_T**, plus an exact projection only on x̂0 or at the end.
   - For hex groups, either work in lattice (oblique) coordinates, where the ops are integer matrices and therefore permutations (but the UNet sees shear), or render rotated views with **∫-noise warping** (noise) plus **Laplacian-pyramid warping** (signal) as LookingGlass does.
   - Experiment: p3/p6 with bilinear vs ∫-noise view rendering. Measure per-view noise variance and spatial autocorrelation before the UNet call.
5. **Measure and fix VAE equivariance for mirror groups.**
   - Cheap test: compare decode(flip(z)) with flip(decode(z)), and the same for rot90.
   - Then fit a **per-group-element 4×4 linear channel map M_g** such that E(g·img) ≈ g·M_g·E(img) over about 1k images. Use g·M_g, not bare g, in all latent symmetrisation.
   - Alternatively, swap in EQ-VAE.
   - If the mirror flatness comes from orientation-encoding channels, this could fix pm/pmm/p4m/p6m at almost no cost. Not found in the literature; a novel and simple experiment.
6. **Pixel-space prior for layout (DeepFloyd IF-I-M/L).**
   - Precompute T5 embeddings once and free T5. Run the symmetric sampler at 64×64 in pixel space, where flips and rotations are exact and there is no VAE problem. This is the setting of the Visual Anagrams and SyncTweedies ambiguous-image results.
   - Then upscale with IF-II under circular padding and symmetrisation, or SDEdit with SD 1.5/SDXL.
7. **RePaint / DDNM time-travel for harmonisation.** At each of the last ~40% of steps, after projecting x̂0, re-noise j = 5–10 steps with fresh i.i.d. noise and denoise again (r = 2–3 repeats). This smooths seams between orbit-averaged regions without symmetric noise at high t. Cost: about 2–3× more steps.
8. **Anti-segregation and coherence guidance.** Add SyncDiffusion's LPIPS gradient between views, or Anagram-MTL's cross-attention-overlap loss and noise-variance rectification. Targets the "every view paints its own tiny objects" failure. Needs UNet backward, so batch 1 on Mac.
9. **Exact-symmetry SDS baseline with Sym2D's parameterisation** (or your own orbit texture) using ISM or SDI instead of vanilla SDS. Gives an exact-symmetry reference for all 17 groups and a fallback for groups where sampling fails (glides, hex mirrors).
10. **Bigger or better prior: FLUX.2-klein-4B (MLX 4-bit) or SDXL.**
    - Better object rendering is likely necessary for "concrete figures in many styles".
    - Implement x̂0-sync (RF closed form, per LookingGlass) with toroidal attention or RoPE wrap for seamlessness.
    - Separately, consider a **symmetric-noise LoRA** (Section 8.2) on SD 1.5 or SDXL with cloud GPU time. This is the principled fix for symmetric-noise artefacts, but it is a training project.

---

### Sources (primary)
- Sym2D / Planar Symmetric Pattern Generation: https://arxiv.org/abs/2606.02073, https://github.com/GLAD-RUC/Sym2D
- Generative Escher Meshes: https://arxiv.org/abs/2309.14564, https://github.com/ThibaultGROUEIX/GenerativeEscherMeshes
- Escher Tile Deformation: https://arxiv.org/abs/2506.23388
- Tiled Diffusion: https://arxiv.org/abs/2412.15185
- Content-aware tiles: https://arxiv.org/abs/2409.14184, https://github.com/samsartor/content_aware_tiles
- SyncTweedies: https://arxiv.org/abs/2403.14370; StochSync: https://arxiv.org/abs/2501.15445
- Visual Anagrams: https://arxiv.org/abs/2311.17919, https://github.com/dangeng/visual_anagrams; Factorized Diffusion: https://arxiv.org/abs/2404.11615
- Diffusion Illusions: https://arxiv.org/abs/2312.03817; Anagram-MTL: https://arxiv.org/abs/2412.02693
- LookingGlass: https://arxiv.org/abs/2504.08902
- HIWYN: https://arxiv.org/abs/2504.03072; Infinite-res noise warping: https://arxiv.org/abs/2411.01212; Go-with-the-Flow: https://arxiv.org/abs/2501.08331
- EQ-VAE: https://arxiv.org/abs/2502.09509; SymDiff: https://arxiv.org/abs/2410.06262
- ControlTile (RoPE tiling): https://arxiv.org/abs/2606.22945; ComfyUI-AdvancedTiling: https://github.com/JosefKuchar/ComfyUI-AdvancedTiling
- Tactile: https://github.com/isohedral/tactile-js, https://github.com/DBraun/tactile-python
- mflux (MLX Flux / FLUX.2-klein): https://github.com/filipstrand/mflux
- Cited from prior knowledge and not re-fetched this session (well-known; IDs believed correct): MultiDiffusion 2302.08113, SyncDiffusion 2306.05178, DiffCollage 2303.17076, Images that Sound 2405.12221, DDNM 2212.00490, RePaint 2201.09865, DPS 2209.14687, MCG 2206.00941, Universal Guidance 2302.07121, FreeDoM 2303.09833, DreamFusion 2209.14988, ProlificDreamer 2305.16213, LucidDreamer 2311.11284, SDI 2405.15891, Frame Averaging 2110.03336, Kaba canonicalization 2211.06489, Mondal equivariant adaptation 2310.01647, ControlNet 2302.05543, SDXL 2307.01952, SD3 2403.03206, Sana 2410.10629, PixArt-Σ 2403.04692, JiT 2511.13720.

---

# Part B: tiling geometry and Escher

*Compiled 2026-12-14. Sources were checked by web search or by fetching the page unless marked **[from memory, unverified]**. Some paywalled or very large PDFs could not be fetched: Kaplan's thesis chapter is 16 MB, Schattschneider's AMS *Notices* article returned 403, and *Visions of Symmetry* is a book. Claims about their exact contents are flagged.*

---

## B0. Executive summary: why symmetry alone gives no Escher figures

A wallpaper group G tells you how copies are related. It says nothing about where one figure ends and the next begins. In Escher's drawings, the **tile boundary** is the thing that matters most. Each figure is one tile of an **isohedral (or k-isohedral) tiling**: a region bounded by curves that the group carries onto each other. Inside the tile, the figure is a recognisable silhouette. Diffusion fills a periodic texture well, but nothing pushes it to make figure-ground segmentation coincide with a tile partition.

The fix the literature suggests has two parts:

1. **Make the tile explicit.** Choose an isohedral type compatible with G and parameterise its outline (Grünbaum–Shephard / Kaplan IH types, edge classes J/U/S/I).
2. **Couple outline and content.** Either optimise the outline so it looks like the figure (Escherization), or condition diffusion on the outline so it paints exactly one figure per tile. Ideally, do both in a loop.

For mirror groups the theory gives a hard answer. A mirror line is fixed pointwise, so it cannot cross the interior of an asymmetric tile. One of two things must hold:

- (a) the mirror lies on a **straight** tile edge, or
- (b) the tile straddles the mirror and is itself **mirror-symmetric**. In crystallographic terms, the figure sits on a Wyckoff position whose site symmetry contains m.

For the four groups whose asymmetric unit is bounded entirely by mirrors (pmm, p4m, p3m1, p6m; orbifolds \*2222, \*442, \*333, \*632), an asymmetric tile is a fixed convex polygon with no freedom. Figures there **must** carry point symmetry: d1, d2, d4, d3, d6 tiles on special positions. Aigerman & Groueix leave exactly these four groups out of their main results, calling them "uninteresting" fixed convex shapes.

---

## B1. Escher's own system

### B1.1 *M. C. Escher: Visions of Symmetry* (Schattschneider)
- Doris Schattschneider, *M. C. Escher: Visions of Symmetry*, W. H. Freeman, 1990. Revised edition: Abrams, 2004. [Wikipedia summary](https://en.wikipedia.org/wiki/M._C._Escher:_Visions_of_Symmetry)
- **Chapter 2** covers the 1941–42 notebooks, where Escher wrote down his **"layman's theory"** of regular division of the plane and the classification system he used for his drawings. The book reproduces all 137 numbered periodic drawings plus 14 more, each with notes, and relates his system to crystallographic classification.
- The book contains a **table of the 28 Heesch types** (per Kaplan's thesis chapter: [kaplan_diss_escher_print.pdf](https://cs.uwaterloo.ca/~csk/other/phd/kaplan_diss_escher_print.pdf)).
- **Structure of the system [from memory, unverified details].** Escher grouped drawings into "systems" by which isometries relate neighbouring motifs: translation, rotation, glide reflection. These sit on top of an underlying parallelogram, rhombus, square or triangle lattice. Sub-cases A–D label "rotation aspects", and colour systems mark how many colours the motifs need. Kaplan's thesis ([chapter 4](https://cs.uwaterloo.ca/~csk/other/phd/kaplan_diss_escher_print.pdf)) states that **every monohedral tiling produced by the layman's theory is isohedral**. This is the key fact that lets the isohedral machinery cover Escher.
- Schattschneider, "Escher's combinatorial patterns", *Electronic Journal of Combinatorics* 4(2) R17, 1997. [PDF](https://www.combinatorics.org/ojs/index.php/eljc/article/download/v4i2r17/pdf). Escher developed the "layman's theory" in 1938–42 and also played a combinatorial game with a single motif under rotation "aspects" A–D. The answer to his question is "23 different patterns". This is a nice source of discrete pattern rules.
- **How often Escher used each group.** I could not find a verified per-group count online. Anecdotally, and visibly in the book, translation, half-turn, glide (pg, pgg) and the rotation groups p3, p4, p6 dominate. Pure mirror groups are rare, and where reflections occur, the motifs are bilateral and sit on the mirror. **Verify against VoS before quoting numbers.**
- Caroline H. MacGillavry, *Symmetry Aspects of M. C. Escher's Periodic Drawings*, 1965 (IUCr / Oosthoek). It classifies 41 drawings: 13 with classical symmetry, 22 with black-white (antisymmetry) symmetry, and 6 with polychromatic symmetry. [Wikipedia](https://en.wikipedia.org/wiki/Symmetry_aspects_of_M._C._Escher%27s_periodic_drawings). The ratio matters: Escher reached for **colour symmetry** more often than for plain symmetry.

### B1.2 Heesch types (28 asymmetric isohedral tile types)
- H. Heesch & O. Kienzle, *Flächenschluss*, Springer, 1963. The 28 types HK1–HK28 are words of 3–6 letters: **T** (translated edge), **C** (centrosymmetric edge or 2-fold centre), **C3/C4/C6** (edge pairs meeting at an n-fold centre), and **G** (glide-related edge pair).
- Kaplan's notation page: [Isohedral Tiles, Tilings, and Notations](https://isohedral.ca/isohedral-tiles-tilings-and-notations/). It says the HK types are exactly the IH types whose induced tile group is c1 and whose symmetry group has **no mirror reflections**: **p1, p2, p3, p4, p6, pg, pgg**. These are the 7 groups where you get free, curvy, asymmetric Escher tiles with no constraints from straight mirror edges.
- The same page lists **43 Bigalke–Wippermann types**: asymmetric tiles in tilings whose group *may* contain mirrors, with the tile still a fundamental region. Here the mirror segments are straight tile edges. This class covers asymmetric figures in cm, pm, pmg, cmm, p4g, p31m and similar groups.
- Practical reading: **an asymmetric figure without straight cuts exists only for p1, p2, p3, p4, p6, pg, pgg.** The other 10 groups need straight mirror edges, symmetric figures, or both.

---

## B2. Isohedral tilings and Escherization

### B2.1 Grünbaum & Shephard IH types (93 / 81)
- B. Grünbaum & G. C. Shephard, *Tilings and Patterns*, Freeman, 1987 (2nd ed. Dover, 2016). It defines 93 "marked" isohedral types IH1–IH93. Twelve need interior markings, so **81** are genuine tile-shape types ([isohedral.ca](https://isohedral.ca/isohedral-tiles-tilings-and-notations/)).
- Each type has an **incidence symbol** (tile symbol + adjacency symbol) together with one of the **11 Laves topologies**. The type fixes:
  - **tiling vertices**: a few real parameters, giving the polygon "template";
  - **edge classes**: which edges are copies of which, and how each edge may be shaped.
- **Edge shape classes** (TactileJS README, [github.com/isohedral/tactile-js](https://github.com/isohedral/tactile-js)):
  - **J**: any path.
  - **U**: invariant under reflection across the perpendicular bisector.
  - **S**: invariant under 180° rotation about the midpoint.
  - **I**: both U and S; this includes straight edges.
  
  Mirror-line edges of BW-type tilings are degenerate I edges (straight).
- **Each of the 17 groups has at least one IH type.** For pmm, p4m, p3m1 and p6m, every asymmetric-tile type is a polygon with straight edges. Curvy figures need tiles with point symmetry, i.e. IH types with induced tile group d1, d2, d3, d4 or d6. I did not obtain a verified per-group IH table online. Kaplan's book and thesis contain it: tiling type → symmetry group, plus "induced tile group". **Get the table from Tactile's data, or derive it by computing each type's symmetry group in code.**

### B2.2 Kaplan's work
- C. S. Kaplan & D. H. Salesin, "**Escherization**", SIGGRAPH 2000, pp. 499–510. [PDF](https://static.aminer.org/pdf/PDF/000/593/525/escherization.pdf), [SIGGRAPH archive](https://history.siggraph.org/learning/escherization-by-kaplan-and-salesin/). Given a goal outline S, find a tile T that is close to S and tiles the plane isohedrally. Simulated annealing runs over the tiling-vertex parameters of each IH type. Edges are fitted by projecting the goal polygon onto the template's edge constraints, and the result is scored with a polygon distance.
- C. S. Kaplan & D. H. Salesin, "**Dihedral Escherization**", Graphics Interface 2004, pp. 255–262. [PDF](https://cs.uwaterloo.ca/~csk/publications/Papers/kaplan_salesin_2004.pdf). Two goal shapes yield two tiles admitting a dihedral tiling. It introduces "split isohedral" tilings: take an isohedral tile and cut it with a path into two tiles. Demos include *Sky and Water* and Penrose tilings.
- C. S. Kaplan, PhD thesis, *Computer Graphics and Geometric Ornamental Design*, University of Washington, 2002. [Escher chapter](https://cs.uwaterloo.ca/~csk/other/phd/kaplan_diss_escher_print.pdf), [full thesis](https://cs.uwaterloo.ca/~csk/other/phd/kaplan_diss_full_print.pdf).
- C. S. Kaplan, *Introductory Tiling Theory for Computer Graphics*, Morgan & Claypool, Synthesis Lectures, 2009 ([Springer](https://link.springer.com/10.1007/978-3-031-79543-5)). Chapters: Symmetry, Tilings by Polygons, **Isohedral Tilings**, Aperiodic. This is the best implementer's reference.
- **Tactile** (C++: [github.com/isohedral/tactile](https://github.com/isohedral/tactile)), **TactileJS** ([github.com/isohedral/tactile-js](https://github.com/isohedral/tactile-js), BSD-3), a **Python port** ([github.com/DBraun/tactile-python](https://github.com/DBraun/tactile-python)), and a Rust crate ([docs.rs/tactile](https://docs.rs/crate/tactile/)). The library is described in [Bridges 2019](https://cs.uwaterloo.ca/~csk/publications/Papers/kaplan_2019.pdf). API:
  - `IsohedralTiling(type)` over the 81 types; `numParameters()` / `setParameters()` set the tiling vertices;
  - `shape()` / `parts()` yield, per edge, the canonical edge id, a 3×3 affine T, the class J/U/S/I and a reverse flag;
  - `fillRegionBounds()` yields tile transforms covering a rectangle;
  - `getColour()` gives a 3-colouring of adjacent tiles.
  
  **Directly usable from Python in this project**: it produces the tile mask and the list of group transforms.

### B2.3 Later Escherization algorithms
- H. Koizumi & K. Sugihara, "**Maximum eigenvalue problem for Escherization**", *Graphs and Combinatorics* 27:431–439, 2011. DOI [10.1007/s00373-011-1022-5](https://doi.org/10.1007/s00373-011-1022-5). With a Procrustes distance and the tile as a linear function of n boundary points, the best tile in each IH template is an eigenvector, so the solve is closed-form and fast. Known weakness: it depends on how points are sampled on the goal outline.
- Y. Nagata & S. Imahori, "An efficient algorithm for the Escherization problem in the polygon representation", [arXiv:1912.09605](https://arxiv.org/abs/1912.09605). Exhaustive search over templates and point assignments.
- Y. Nagata & S. Imahori, "Escherization with generalized distance functions focusing on local structural similarity", [arXiv:2011.10175](https://arxiv.org/abs/2011.10175).
- Y. Nagata & S. Imahori, "**Escherization with large deformations based on as-rigid-as-possible shape modeling**", *ACM TOG* 41(2):11, 2022. DOI [10.1145/3487017](https://doi.org/10.1145/3487017) ([dblp](https://dblp1.uni-trier.de/rec/journals/tog/NagataI22.html)). It allows large ARAP deformations of a triangulated goal shape, so even complex animals give natural-looking tiles. **This is the state of the art for "silhouette → Escher tile".** A dihedral ARAP follow-up is cited elsewhere, but I could not verify its details.
- A. Gangopadhyay, D. Dalal, P. Das, S. Raman, "**Flow Symmetrization for Parameterized Constrained Diffeomorphisms**", [arXiv:2312.06317](https://arxiv.org/abs/2312.06317) (v2, 2025). Differentiable, neural-ODE diffeomorphisms that respect the symmetry constraints of a tiling class. A template tile is deformed by gradient descent to match a target. The demo covers IH01–06, IH21 and IH28 with a rabbit target. [Project page](https://dwipddalal.github.io/FlowSymmetry/), code at [github.com/aalok1993/FlowSym](https://github.com/aalok1993/FlowSym). **Differentiable, so it can take gradients from a diffusion or CLIP loss.**
- C. H. Chen & V. G. Kim, "**Escher Tile Deformation via Closed-Form Solution**", SIGGRAPH 2025, [arXiv:2506.23388](https://arxiv.org/abs/2506.23388). Real-time deformation of textured Escher tiles, image or mesh, for **all 17 wallpaper groups**, via a closed-form periodic displacement field. Tiles stay gap- and overlap-free. Useful as the **interactive editor or refinement step** once a tile and texture exist. I found no code link.
- Liu et al., "Auxetic dihedral Escher tessellations", 2024 ([PDF](https://graphics.uni-konstanz.de/publikationen/Liu2024AuxeticdihedralEscher/paper.pdf)). Fabrication-oriented; peripheral.

### B2.4 Neural and diffusion Escherization (2023–2026)
- N. Aigerman & T. Groueix, "**Generative Escher Meshes**", SIGGRAPH 2024, [arXiv:2309.14564](https://arxiv.org/abs/2309.14564), [project](https://imagine.enpc.fr/~groueixt/escher/), [code](https://github.com/ThibaultGROUEIX/GenerativeEscherMeshes). **The closest prior work.**
  - **Representation.** Orbifold Tutte embedding (Aigerman & Lipman 2015). A 40×40 mesh has differentiable Laplacian edge weights, and solving a sparse linear system with the orbifold boundary conditions gives vertex positions. The paper proves this yields exactly the valid, overlap-free tiles. A global rotation is also optimised.
  - **Content.** A texture on fixed UVs, rendered with nvdiffrast.
  - **Loss.** SDS (threestudio) with Stable Diffusion or DeepFloyd, CFG 100, about 6000 Adam iterations, about 30 minutes on an A100. Shape and texture are optimised jointly. To avoid trivial square tiles, untextured silhouettes are rendered half the time, background colour is randomised, and geometry gets a higher learning rate.
  - **Groups.** 13 of the 17 in the main paper. pmm, p4m, p3m1 and p6m are left out because the boundary is fixed by mirrors.
  - **Extensions.** Multi-tile tilings (one tile split across several prompts, i.e. dihedral), internal symmetry ("uber tile"), DreamBooth.
  - **Weaknesses.** SDS saturation (results are mostly greyscale), multi-object prompts fail, thin features leave gaps, slow. The code's orbifold options are named `OrbifoldI–IV` plus Hybrid, Klein bottle, torus and others, not by wallpaper group.
  - **Gap this project can fill.** GEM has no real sampler. Its look is SDS-like, saturated and cartoon. The project's plane sampler could render the final texture with proper denoising once the GEM or Tactile shape is fixed.
- S. Sartor & P. Peers, "**Content-aware Tile Generation using Exterior Boundary Inpainting**", ACM TOG 2024 (SIGGRAPH Asia), [arXiv:2409.14184](https://arxiv.org/abs/2409.14184), [code](https://github.com/samsartor/content_aware_tiles). It makes textured "Escher tiles" with **arbitrary cut paths** by putting the cut halves outside the tile and inpainting inside with SD-2-inpainting. Content is texture, not figures, and shapes are not from isohedral classes. **Its exterior-boundary inpainting trick is a clean way to fill an arbitrarily shaped tile so it joins seamlessly with its neighbours.**
- O. Madar & O. Fried [authors from memory], "**Tiled Diffusion**", [arXiv:2412.15185](https://arxiv.org/abs/2412.15185) (CVPR 2025). It copies latent bands between constrained sides at each step for seamless tiles. It handles square tile edges only.
- Diffusion-based illusions are relevant as **multi-view constraint solvers**:
  - D. Geng, I. Park, A. Owens, "**Visual Anagrams**", CVPR 2024, [arXiv:2311.17919](https://arxiv.org/abs/2311.17919), [project](https://dangeng.github.io/visual_anagrams). Noise estimates are averaged across pixel permutations, including **jigsaw permutations**, with a pixel-space model (DeepFloyd IF) to avoid VAE issues. Polymorphic jigsaws are literally "the same pieces, two images".
  - R. Burgert et al., "**Diffusion Illusions**", CVPR 2024, [arXiv:2312.03817](https://arxiv.org/abs/2312.03817), [site](https://diffusionillusions.com/).
  - The project's view sampler is already a Visual-Anagrams-style sampler. Their tricks carry over directly (pixel-space model, permutation-based noise averaging, view-dependent prompts).
- **Found no paper (verified searches up to Dec 2026) that combines an isohedral tile outline, a recognisable-figure silhouette, and a proper diffusion sampler for all 17 groups.** Searches for "LLM/VLM Escher tile design" also found nothing. Peripheral 2026 items: *HyperbolicDiffusion* ([arXiv:2608.03422](https://arxiv.org/abs/2608.03422), hyperbolic, Circle-Limit-like; not checked in detail), *Moore, Escher, Penrose: A Conformal Golden Braid* (Feldman & Shocher, [arXiv:2610.02210](https://arxiv.org/abs/2610.02210), Print-Gallery self-reference by alternating denoising between spaces, not tilings), and *Escher's Cubes* ([arXiv:2606.26140](https://arxiv.org/abs/2606.26140), not checked). **This looks like an open niche.**

---

## B3. Multi-figure (k-isohedral) tilings

- Escher often uses 2–3 distinct figures per cell: lizard/fish/bat, bird/fish in *Sky and Water*, horseman pairs in two colours. Mathematically:
  - **same figure, different colours**: colour symmetry (Section 4), still isohedral;
  - **different figures**: k-isohedral, i.e. k tile orbits under G.
- How to parameterise:
  1. **Split isohedral** (Kaplan & Salesin 2004). Take an IH tile and cut it with a free path whose endpoints lie on the boundary. The cut copies under G, so two orbits come out. Simple, and it covers most two-figure Escher drawings.
  2. **Multi-tile GEM**. Split one Tutte tile into sub-meshes with separate prompts.
  3. **Asymmetric unit + Wyckoff thinking** (natural for a crystallographer). Each figure is a "molecule" placed on a Wyckoff position of G. A figure on a general position is asymmetric, and the asymmetric unit holds one copy. A figure on a special position must have the site symmetry, and the asymmetric unit holds a 1/|site| fraction of it. With k figures, the asymmetric unit is cut into k pieces whose union, mapped by G, covers the plane with no voids: "close packing with no solvent".
- **Delaney–Dress symbols** (combinatorial tiling theory; Dress, Delgado-Friedrichs, Huson) classify all k-isohedral tilings and could enumerate topologies. [from memory: Delgado-Friedrichs, "Data structures and algorithms for tilings I", *Theor. Comp. Sci.* 2003; Huson's "2DTiler"/RepTiles tools. Not verified in this session.]

---

## B4. Colour symmetry

- Two-colour (black-white, dichromatic, antisymmetry) plane groups: **46** proper ones. Together with the 17 colourless and 17 grey groups that gives **80** ([Dichromatic symmetry](https://en.wikipedia.org/wiki/Dichromatic_symmetry)). They were derived by Belov and co-workers in the 1950s; Belov & Belova made mosaics for the 46 groups (exact year 1956 or 1957; sources disagree). These are the 2D magnetic (Shubnikov) groups the user already knows.
- n-colour groups: [Polychromatic symmetry](https://en.wikipedia.org/wiki/Polychromatic_symmetry). Escher's 3-colour lizards are on p3 with colour permutation; his 4-colour designs exist too.
- **Use in diffusion**:
  - Define G′ ⊂ G (the colour-preserving subgroup, index n). Run the symmetric sampler on G′ only, and impose the colour-swap ops g ∈ G \ G′ as "same shape, swapped palette".
  - In practice: either **two prompts or region prompts** ("red lizard" for orbit 1, "blue lizard" for orbit 2) with geometry shared by G, or an explicit palette-swap operator in pixel space.
  - A latent-space colour swap is not a simple channel op in the SD VAE, so the option that preserves symmetry exactly is: share the **luminance/structure** across all of G, and let **colour** follow only G′.
  - This also gives figure-ground separation for free, since adjacent tiles get different colours. That is exactly how Escher made figures readable.
- TactileJS `getColour(t1, t2, aspect)` already gives a 3-colouring of adjacent tiles. For colour *symmetry*, though, you need a colouring compatible with a subgroup, which is a stronger condition.

---

## B5. Practical pipelines: tile shape + image generation

Building blocks, all off-the-shelf:

- **Mask/outline conditioning.** ControlNet (Zhang, Rao, Agrawala, ICCV 2023, [arXiv:2302.05543](https://arxiv.org/abs/2302.05543)) with segmentation, scribble, lineart or softedge inputs.
  - Feed the **periodic tile-boundary line drawing**, rendered in the same sampling frame, as the control image. Because the outline is G-invariant, the ControlNet residuals are G-equivariant up to CNN boundary effects. Circular padding plus the existing orbit averaging restore exactness.
  - Variant: "QR-code monster" / illusion-diffusion ControlNets with a silhouette mask make the figure luminance follow the tile shape. Popular in the community, no paper.
- **Regional prompts / attention masks** (e.g. MultiDiffusion, Bar-Tal et al. 2023, [arXiv:2302.08113](https://arxiv.org/abs/2302.08113); "regional prompter"). Give each tile orbit its own prompt for k-isohedral tilings or colour classes.
- **IP-Adapter** (Ye et al. 2023, [arXiv:2308.06721](https://arxiv.org/abs/2308.06721)) for **style**: one style image (woodcut, Escher lithograph, ukiyo-e, mosaic) shared by all tiles.
- **Exterior-boundary inpainting** (Sartor & Peers) to fill a tile so it matches its already-placed neighbours.
- **Silhouette-first.** Generate "black silhouette of a lizard, top view, white background" with SD, threshold, take the contour, Escherize it (Koizumi–Sugihara is fast; Nagata–Imahori ARAP gives better quality), then fill the tile with ControlNet-seg or inpainting at the tile mask. Vector silhouettes also give clean outlines that can be re-stylised with img2img at low strength.

---

## B6. Mathematical tools for implementing all 17 groups

- **International Tables for Crystallography Vol. A, plane groups**: asymmetric-unit definitions in fractional coordinates, Wyckoff positions, site symmetries. The project already uses fractional coordinates. The IUCr also made the 17 plane-group symmetry diagrams freely available ([IUCr newsletter](https://www.iucr.org/news/newsletter/volume-30/number-4/symmetry-diagrams-for-the-17-plane-groups-now-freely-available)).
- **Orbifold notation**: J. H. Conway, H. Burgiel, C. Goodman-Strauss, *The Symmetries of Things*, A K Peters, 2008. For tile design the orbifold signature tells you directly which boundary segments are free:
  - **o** (p1), **2222** (p2), **333** (p3), **442** (p4), **632** (p6), **××** (pg), **22×** (pgg): no mirrors, all boundaries free, giving Heesch types.
  - **\*×** (cm), **\*\*** (pm), **22\*** (pmg), **2\*22** (cmm), **4\*2** (p4g), **3\*3** (p31m): a **mixed** boundary, with mirror parts straight and other parts free. Asymmetric figures need a straight side, typically a flat back or a cut, or else symmetric figures sit on the mirrors.
  - **\*2222** (pmm), **\*442** (p4m), **\*333** (p3m1), **\*632** (p6m): the whole boundary is mirrors. Figures must have point symmetry at the special positions (e.g. p4m: a d4 figure on 4mm, or d1 figures on the .m. positions).
- **Free-edge rules for asymmetric-unit boundaries** (Heesch letters → Kaplan edge classes):
  - translation-paired edges: T → J pair;
  - an edge mapped to itself by a 2-fold at its midpoint: C → S;
  - edge pairs swapped by an n-fold rotation about their shared vertex: Cn → J pair (adjacent);
  - glide-paired edges: G → J pair;
  - an edge on a mirror: straight;
  - an edge reflected onto itself across its perpendicular bisector (a mirror ⟂ edge through its midpoint): U.
- **Sampling an asymmetric-unit boundary.** Represent each free edge class as a Fourier or Bezier curve with the class constraint built in:
  - J: free;
  - S: odd under midpoint rotation;
  - U: even under reflection.
  
  Apply the group ops to get the full tile, then rasterise to a soft mask (signed distance → sigmoid) for differentiability.
- **Self-intersection.** Free parameterisations can create overlapping tiles. Fixes: GEM's Tutte embedding (bijective by construction), Flow Symmetrization (a diffeomorphism), or penalties.

---

## B7. Software

| Tool | What | Use here |
|---|---|---|
| Tactile / TactileJS / tactile-python ([C++](https://github.com/isohedral/tactile), [JS](https://github.com/isohedral/tactile-js), [Py](https://github.com/DBraun/tactile-python)) | 81 IH types, parameters, edge classes J/U/S/I, plane fill, 3-colouring | **Tile outline generator + transforms**, BSD-3 |
| GenerativeEscherMeshes ([GitHub](https://github.com/ThibaultGROUEIX/GenerativeEscherMeshes)) | Orbifold Tutte + SDS shape and texture | Shape proposal, or as a baseline; needs CUDA, nvdiffrast |
| FlowSym ([GitHub](https://github.com/aalok1993/FlowSym)) | Differentiable IH-constrained diffeomorphisms | Differentiable shape stage |
| content_aware_tiles ([GitHub](https://github.com/samsartor/content_aware_tiles)) | Exterior-boundary inpainting tiles | Tile-filling trick |
| Visual Anagrams ([project](https://dangeng.github.io/visual_anagrams)), Diffusion-Illusions ([GitHub](https://github.com/RyannDaGreat/Diffusion-Illusions)) | Multi-view / jigsaw noise averaging | Sampler design reference |
| EscherSketch (levskaya/eschersketch) [from memory], Kali (Geometry Center; Amenta) [from memory], Escher Web Sketch (EPFL) ([page](https://www.epfl.ch/schools/sb/research/iphys/teaching/crystallography/escher-web-sketch/)) | Interactive wallpaper-group drawing | Hand-drawn outlines / UI inspiration |
| Kaplan's blog [isohedral.ca](https://isohedral.ca/the-tactile-libraries/) | Notation tables, Tactile docs | IH → group mapping |

---

## B8. Ranked, concrete ideas for this project

### 1. Tile-mask-conditioned symmetric sampling: outline first, then fill (highest value, low risk)

1. Pick G and an IH type for G. Start with p4 (IH types with C4C4C4C4), p3, p6, pg, pgg, p2 and p1: the Heesch groups.
2. Use tactile-python to get the tile polygon plus J/U/S edge curves. Write them as low-order Fourier series, render the outline and mask in the unit cell in fractional coordinates, and replicate the outline over the plane.
3. Run the existing plane or view sampler with
   - (a) ControlNet-lineart/softedge/seg on the replicated outline, and
   - (b) a mask-dependent prompt: "a single lizard filling the shape, top view, flat colour, woodcut".

   Orbit-averaging keeps G exact. Use colour symmetry (idea 4) so adjacent tiles get different palettes.
4. First test: a hand-picked p4 square-ish tile with S-shaped edges, prompt "a stylized fish".

This decouples figure/ground from symmetry: the outline fixes where figures are, and diffusion only has to paint one figure per region.

### 2. Escherization loop with a diffusion-generated silhouette

1. SD: "black silhouette of a [lizard], top view" → mask → contour.
2. Escherize the contour for the chosen IH types (Koizumi–Sugihara eigen-solve first for speed; Nagata–Imahori ARAP for quality). Choose among many IH types by score.
3. Fill with idea 1.
4. Optional loop: segment the generated figure inside the tile (SAM or thresholding), re-Escherize the new silhouette, regenerate.

This gives "tile looks like the figure" without training anything.

### 3. Differentiable shape stage with a recognisability critic

1. Parameterise tile edges (Fourier, J/U/S constraints) or use FlowSym / Tutte (GEM).
2. Render the **untextured silhouette tiling** in two colours.
3. Optimise the shape params with SDS from SD 1.5, or with CLIP similarity to "a tessellation of lizards, silhouettes". GEM's trick of rendering untextured shapes half the time suggests silhouette-only losses carry the figure signal.
4. Freeze the shape, then render the final art with the project's proper sampler, not SDS.
5. Use a VLM (e.g. Claude with vision) as an outer-loop judge: rank N candidate tiles and IH types by "does this read as a lizard?", or propose edge tweaks.

This avoids GEM's SDS-colour problems because SDS only sees shapes.

### 4. Colour-symmetry sampling (black-white / n-colour groups)

- Choose (G, G′) from the 46 dichromatic plane groups.
- Enforce structure symmetry over G, but give region prompts and palette by G′-orbit ("dark fish" / "light fish").
- This separates figure from ground the way Escher did, and pushes the diffusion model to treat each tile as an object. It is the natural framing for a crystallographer: Shubnikov groups.

### 5. Wyckoff-aware handling of mirror groups

- For the 10 mirror groups, place figures on special positions with matching site symmetry, and prompt for that symmetry: "symmetric top-down beetle / butterfly / bat / frontal owl face" on m sites, "four-fold symmetric flower / starfish-like" on 4mm sites.
- Or use BW-type asymmetric tiles whose mirror edges are straight, giving figures with a flat side (e.g. a bird's straight back along a mirror).
- Build the tile from the asymmetric unit, with mirror edges straight and the other edges free per orbifold. This removes the kaleidoscope look.
- For pmm, p4m, p3m1 and p6m, only symmetric-figure designs are possible. Say so in the UI or docs.

### 6. Split-isohedral / multi-figure tilings

- Take an IH tile and add one free cutting path (Kaplan–Salesin dihedral), giving two tile orbits per cell.
- Prompt per orbit ("bird" / "fish"), each with its own colour.
- Optimise the cut with ideas 2 and 3.
- This reproduces *Sky and Water*-like pairs and lizard/fish/bat triples, which need three orbits: two cuts.

### 7. Pixel-space or exterior-boundary refinement for crisp tile edges

- After latent sampling, do a final pass that inpaints each tile against its already-final neighbours, Sartor & Peers style, then G-average in **pixel space**.
- Or follow Visual Anagrams and use a pixel-space model (DeepFloyd IF) for the last stages.
- This fixes VAE blur at boundaries and the hex bilinear residuals.

### 8. Interactive editing with closed-form Escher tile deformation

- Use Chen & Kim (SIGGRAPH 2025) as a post-hoc, real-time editor. It handles all 17 groups and deforms textured tiles without gaps.
- Users drag a lizard's leg; the texture follows and the tiling stays valid.
- Rerun low-strength symmetric img2img afterwards. No code located; reimplementation would be needed.

### Concrete pipeline proposal (one-line form)

```
input: group G, figure prompt P (+ optional 2nd prompt, style ref)
1. candidates = [IH types compatible with G]          # tactile-python; Heesch types if G has no mirrors
2. silhouette S = SD("black silhouette of P, top view") -> contour
3. for each IH type: tile_k = Escherize(S, IH_k)       # Koizumi–Sugihara (fast) / Nagata–Imahori ARAP (quality)
   score_k = shape_error + VLM_or_CLIP("is this a P?") on 2-colour silhouette tiling
4. optionally refine best tile by gradient: SDS/CLIP on silhouette render, J/U/S Fourier edges
5. render periodic outline + orbit masks in unit-cell fractional coords
6. symmetric plane sampler (existing) + ControlNet(outline) + regional prompts per colour class (G' ⊂ G)
   + IP-Adapter style; exact G by orbit averaging; colour swap by G \ G'
7. segment result -> new silhouette -> goto 3 (1–2 iterations)
8. pixel-space G-average / boundary inpainting polish; tile the plane
```

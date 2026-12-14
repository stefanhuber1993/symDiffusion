# Symmetry mathematics used in the code

## Groups in fractional coordinates

`symmetric_diffusion/wallpaper_groups.py` defines each group by its coset
representatives with respect to the lattice translations, as maps on fractional
coordinates (u,v) ∈ [0,1)², taken mod 1. This is the same convention as the
*International Tables for Crystallography, Vol. A* general-position lists.
`group.order` is the number of operations per conventional cell, including
centring translations for cm/cmm.

| lattice | groups | γ | default \|a2\|/\|a1\| |
|---|---|---|---|
| oblique | p1, p2 | 90° in code (any angle is valid) | free |
| rectangular | pm, pg, pmm, pmg, pgg (+ `pgh` = pg with the glide along the other axis) | 90° | free |
| centred rectangular | cm, cmm (conventional cell, with (½,½) centring) | 90° | free |
| square | p4, p4m, p4g | 90° | 1 |
| hexagonal | p3, p3m1, p31m, p6, p6m | 120° | 1 |

The physical lattice basis is a1 = L·(1,0), a2 = L·r·(cos γ, sin γ)
(`view_sampler.lattice_basis`). A fractional map's linear part A becomes the
physical map B·A·B⁻¹; `rotation_angles()` uses that to find each group's
rotation angles, and the sign of det A separates proper from improper operations
(the orange and teal fish in `docs/img/all_17_groups.png`).

Checks: `python tests/test_symmetry.py` (closure, P² = P, invariance per group,
hex convergence) and `python scripts/make_figures.py groups`, which expands an
asymmetric motif by every group.

![all 17 groups](img/all_17_groups.png)

## Enforcing symmetry on a discrete grid

**v3 (unit-cell latent, `symmetrize.py`).**

* *Orbit averaging* for lattices where every operation maps pixel centres onto
  pixel centres (rectangular, square, centred). Build each operation's
  pixel permutation, union-find the orbits, and replace each pixel by its
  orbit mean. This is an orthogonal projection: exact and idempotent.
  Glides by ½ need even H or W (`requires_even_H/W`).
* *Bilinear averaging* for hexagonal lattices: on a rectangular sampling of
  the fractional cell, 3- and 6-fold rotations send pixel centres between
  pixels, and union-find over nearest neighbours merges all pixels into one
  orbit. Each pixel instead averages bilinear samples of its partners. This
  is approximate, with residual ~0.1–0.2 after 5 passes, and it low-pass
  filters the noise.
* *Symmetric noise by copying:* fill the asymmetric unit with N(0,1) and copy
  it to the partners. Per-pixel variance stays 1, but partners are perfectly
  correlated.

**v4 (plane sampler, `view_sampler.py`).** The texel grid samples the
fractional cell. Each texel maps to a canonical **representative**, the
minimum flat index over its images under all operations (`rep_full`). Only
representatives are stored and updated, so every symmetric copy reads the
same value and symmetry is exact by construction, with no projection step.
Views are physical-space crops (rotated and translated), mapped through B⁻¹
with nearest-neighbour lookup so the noise stays white. On hex lattices NN
lookup aliases slightly: some texels are duplicated or skipped in a view.

## The noise problem (why exact symmetry and diffusion fight)

A diffusion model expects x_t = √ᾱ·x₀ + √(1−ᾱ)·ε with **i.i.d.** ε. An exactly
symmetric x_t has ε constant on orbits. Inside one view the same noise value
appears |G/T| times or more, and all copies meet at special positions, where
the site symmetry makes the noise locally symmetric too. At high noise
levels, where ε dominates x_t, the model is off-distribution. That produces
saturation, kaleidoscopes and "stars" on rotation axes. At low noise levels
x₀ dominates and the correlation is harmless.

What we tried, from a sampling-theory point of view:

* averaging x_t (v1) is a projection that shrinks variance → grey;
* sharing x̂₀ and giving each view fresh i.i.d. noise (x0 mode) keeps every
  UNet call in distribution, but the sampler never commits → blobs;
* hybrid: i.i.d.-noise x̂₀ sampling for the first half of the steps, then
  re-noise with symmetric noise (SDEdit-style) and continue in ε mode. This
  is the best so far.

The literature review discusses principled alternatives: SyncTweedies, noise
warping, and running only the final steps in pixel space.

## Which groups can hold free-form figures (tiling theory)

From isohedral tiling theory (Heesch; Grünbaum & Shephard; Kaplan). A mirror
line is fixed pointwise, so it can never cross the interior of an asymmetric
figure. Either it is a **straight edge** of the tile, or the figure sitting
on it is itself mirror-symmetric. In crystallographic terms, the figure then
sits on a Wyckoff position whose site symmetry contains *m*.

| class | groups (orbifold) | what an Escher figure can look like |
|---|---|---|
| no mirrors: 28 Heesch types | p1 (o), p2 (2222), p3 (333), p4 (442), p6 (632), pg (××), pgg (22×) | free, curvy, asymmetric figures: lizards, fish, horsemen |
| some mirrors | pm (\*\*), cm (\*×), pmg (22\*), cmm (2\*22), p4g (4\*2), p31m (3\*3) | asymmetric figures with one straight side, or bilateral figures on the mirrors |
| asymmetric unit bounded entirely by mirrors | pmm (\*2222), p4m (\*442), p3m1 (\*333), p6m (\*632) | asymmetric tiles are fixed polygons, so figures must carry the site symmetry (top-down beetles, butterflies, frontal faces, flowers) |

This is the main explanation for the "mirror groups look kaleidoscopic"
finding. The sampler places figure content *across* mirror lines, and the
mirror then forces each figure to be half of a symmetric shape.

## Colour symmetry

Escher's drawings often use **colour (antisymmetry) groups**. MacGillavry (1965)
counted 22 of 41 analysed drawings as black-white symmetric. There are 46
two-colour plane groups, the 2-D Shubnikov groups. To implement this, share
*structure* over G and let *colour* follow only the colour-preserving
subgroup G′ (index 2), e.g. via per-orbit prompts ("dark fish" / "light fish").

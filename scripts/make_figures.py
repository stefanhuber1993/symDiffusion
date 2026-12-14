"""Build the README figures in docs/img/ (no GPU needed).

    python scripts/make_figures.py groups    # docs/img/all_17_groups.png  (pure geometry)
    python scripts/make_figures.py gallery   # montages from experiments/gallery/ (run make_gallery.py first)

`groups` places one asymmetric fish motif in general position and expands it with
the group operations from symmetric_diffusion/wallpaper_groups.py. Copies related
to the original by a proper motion (translation/rotation) are orange; copies
related by an improper one (mirror/glide) are teal - the two "enantiomers".
It is a visual check that all 17 group definitions are correct.
"""
import math
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from symmetric_diffusion.wallpaper_groups import get_group  # noqa: E402

IMG = ROOT / "docs" / "img"
GROUPS17 = ["p1", "p2", "pm", "pg", "cm", "pmm", "pmg", "pgg", "cmm",
            "p4", "p4m", "p4g", "p3", "p3m1", "p31m", "p6", "p6m"]
ORBIFOLD = {"p1": "o", "p2": "2222", "pm": "**", "pg": "xx", "cm": "*x", "pmm": "*2222",
            "pmg": "22*", "pgg": "22x", "cmm": "2*22", "p4": "442", "p4m": "*442",
            "p4g": "4*2", "p3": "333", "p3m1": "*333", "p31m": "3*3", "p6": "632", "p6m": "*632"}
# Lattice shapes for display (the ops are valid for any metric of that lattice type)
LATTICE = {"oblique": (75.0, 0.85), "rectangular": (90.0, 0.72),
           "centered_rectangular": (90.0, 0.62), "square": (90.0, 1.0), "hexagonal": (120.0, 1.0)}


def font(size):
    for f in ("/System/Library/Fonts/Helvetica.ttc", "/System/Library/Fonts/SFNS.ttf",
              "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(f, size)
        except OSError:
            pass
    return ImageFont.load_default()


def fish_mask(n=96):
    """Chiral fish silhouette in local coords [-1,1]^2 (dorsal fin breaks the mirror)."""
    im = Image.new("L", (n, n), 0)
    d = ImageDraw.Draw(im)
    s = lambda pts: [((x + 1) / 2 * n, (1 - (y + 1) / 2) * n) for x, y in pts]
    d.ellipse(s([(-0.75, 0.38), (0.55, -0.38)])[0] + s([(-0.75, 0.38), (0.55, -0.38)])[1], fill=255)
    d.polygon(s([(0.35, 0.0), (0.98, 0.5), (0.85, 0.0), (0.98, -0.5)]), fill=255)  # tail
    d.polygon(s([(-0.35, 0.3), (0.25, 0.85), (0.3, 0.3)]), fill=255)                # dorsal fin
    d.ellipse(s([(-0.55, 0.15), (-0.38, -0.02)])[0] + s([(-0.55, 0.15), (-0.38, -0.02)])[1], fill=0)  # eye
    return np.array(im) > 127


def op_jacobian_det(op):
    p, d = (0.3137, 0.1711), 1e-4
    o = op(*p)
    cols = []
    for dp in ((d, 0.0), (0.0, d)):
        q = op(p[0] + dp[0], p[1] + dp[1])
        cols.append([((q[k] - o[k] + 0.5) % 1.0 - 0.5) / d for k in range(2)])
    return np.linalg.det(np.array(cols).T)


def render_group(name, size=300, cell=110):
    g = get_group(name)
    ang, ar = LATTICE[g.lattice]
    th = math.radians(ang)
    B = np.array([[cell, cell * ar * math.cos(th)], [0.0, cell * ar * math.sin(th)]])
    Binv = np.linalg.inv(B)
    mask = fish_mask()
    n = mask.shape[0]
    ops = g.operations
    dets = np.array([op_jacobian_det(op) for op in ops])

    def coverage(pts, center, scale):
        """For physical points pts (P,2): per op, whether that copy covers the point."""
        f = pts @ Binv.T
        hits = []
        for op in ops:
            u, v = op(f[:, 0] % 1.0, f[:, 1] % 1.0)
            fu = np.stack([np.asarray(u) % 1.0, np.asarray(v) % 1.0], 1)
            # nearest lattice image of the motif centre
            fc = Binv @ center
            dfrac = (fu - fc + 0.5) % 1.0 - 0.5
            q = dfrac @ B.T / scale  # local coords
            ix = ((q[:, 0] + 1) / 2 * n).astype(int)
            iy = ((1 - (q[:, 1] + 1) / 2) * n).astype(int)
            ok = (ix >= 0) & (ix < n) & (iy >= 0) & (iy < n)
            h = np.zeros(len(pts), bool)
            h[ok] = mask[iy[ok], ix[ok]]
            hits.append(h)
        return np.stack(hits)  # (ops, P)

    # Search for the largest non-overlapping motif in general position
    rng = np.random.default_rng(0)
    probe = (np.stack(np.meshgrid(np.linspace(0, 1, 90, endpoint=False),
                                  np.linspace(0, 1, 90, endpoint=False)), -1).reshape(-1, 2)) @ B.T
    best = None
    for scale in np.linspace(0.36, 0.08, 18) * cell / math.sqrt(len(ops)) * 1.6:
        for _ in range(60):
            c = B @ rng.random(2)
            cov = coverage(probe, c, scale * 1.2)  # 20% margin so copies don't touch
            if cov.sum(0).max() <= 1:
                best = (c, scale)
                break
        if best:
            break
    c, scale = best

    # pixel (px,py) <-> physical (px-ox, oy-py); centre the origin cell in the panel
    cc = (B[:, 0] + B[:, 1]) / 2
    ox, oy = size / 2 - cc[0], size / 2 + cc[1]
    yy, xx = np.mgrid[0:size, 0:size].astype(float)
    pts = np.stack([xx.ravel() - ox, oy - yy.ravel()], 1)
    cov = coverage(pts, c, scale)
    proper = (cov & (dets[:, None] > 0)).any(0).reshape(size, size)
    improper = (cov & (dets[:, None] < 0)).any(0).reshape(size, size)
    first = cov[0].reshape(size, size)

    img = np.full((size, size, 3), 250, np.uint8)
    img[proper] = (233, 120, 40)
    img[improper] = (30, 140, 150)
    img[first] = (170, 60, 10)  # the motif itself and its pure lattice translates
    im = Image.fromarray(img)
    d = ImageDraw.Draw(im)
    corners = [np.zeros(2), B[:, 0], B[:, 0] + B[:, 1], B[:, 1]]
    poly = [(ox + p[0], oy - p[1]) for p in corners]
    d.line(poly + [poly[0]], fill=(40, 40, 40), width=2)
    return im


def make_groups_figure():
    cols, size, pad, head = 6, 300, 10, 62
    rows = math.ceil(len(GROUPS17) / cols)
    W = cols * size + (cols + 1) * pad
    H = rows * (size + head) + (rows + 1) * pad
    out = Image.new("RGB", (W, H), (255, 255, 255))
    d = ImageDraw.Draw(out)
    f1, f2 = font(26), font(18)
    for i, name in enumerate(GROUPS17):
        r, cc = divmod(i, cols)
        x = pad + cc * (size + pad)
        y = pad + r * (size + head + pad)
        g = get_group(name)
        d.text((x + 4, y + 4), f"{name}   ({ORBIFOLD[name]})", fill=(0, 0, 0), font=f1)
        d.text((x + 4, y + 36), f"{g.lattice.replace('_', ' ')} · {g.order} ops per cell",
               fill=(90, 90, 90), font=f2)
        out.paste(render_group(name, size), (x, y + head))
        print("rendered", name, flush=True)
    # legend in the last slot
    x = pad + 5 * (size + pad)
    y = pad + 2 * (size + head + pad) + head
    d.rectangle([x + 20, y + 40, x + 50, y + 70], fill=(170, 60, 10))
    d.text((x + 62, y + 42), "motif + lattice translates", fill=(0, 0, 0), font=f2)
    d.rectangle([x + 20, y + 90, x + 50, y + 120], fill=(233, 120, 40))
    d.text((x + 62, y + 92), "proper copies (rot./transl.)", fill=(0, 0, 0), font=f2)
    d.rectangle([x + 20, y + 140, x + 50, y + 170], fill=(30, 140, 150))
    d.text((x + 62, y + 142), "improper copies (mirror/glide)", fill=(0, 0, 0), font=f2)
    d.line([(x + 20, y + 205), (x + 50, y + 205)], fill=(40, 40, 40), width=2)
    d.text((x + 62, y + 195), "unit cell", fill=(0, 0, 0), font=f2)
    IMG.mkdir(parents=True, exist_ok=True)
    out.save(IMG / "all_17_groups.png", optimize=True)
    print("saved", IMG / "all_17_groups.png")


def label(im, text, f):
    d = ImageDraw.Draw(im)
    tw = d.textlength(text, font=f)
    d.rectangle([0, 0, tw + 16, f.size + 12], fill=(255, 255, 255))
    d.text((8, 5), text, fill=(0, 0, 0), font=f)
    return im


def grid(items, cols, tile, outpath, f=None):
    f = f or font(22)
    rows = math.ceil(len(items) / cols)
    out = Image.new("RGB", (cols * tile + (cols - 1) * 6, rows * tile + (rows - 1) * 6), (255, 255, 255))
    for i, (im, text) in enumerate(items):
        r, c = divmod(i, cols)
        im = im.convert("RGB")
        s = min(im.size)
        im = im.crop(((im.width - s) // 2, (im.height - s) // 2, (im.width + s) // 2, (im.height + s) // 2))
        out.paste(label(im.resize((tile, tile), Image.LANCZOS), text, f), (c * (tile + 6), r * (tile + 6)))
    out.save(outpath, optimize=True)
    print("saved", outpath)


def make_gallery_figures():
    gal = ROOT / "experiments" / "gallery"
    v3 = [(Image.open(p), p.stem.replace("_tiled", "")) for p in
          [gal / "v3" / f"{g}_tiled.png" for g in
           "p1,p2,p4,pg,pgg,cm,pm,pmm,p4m,p3,p6,p6m".split(",")] if p.exists()]
    if v3:
        grid(v3, 4, 300, IMG / "v3_groups.png")
    cmp = [(gal / "v3" / f, t) for f, t in [("pg_tiled.png", "pg default"), ("pg_best_tiled.png", "pg 'best'"),
                                             ("p4_tiled.png", "p4 default"), ("p4_best_tiled.png", "p4 'best'")]]
    cmp = [(Image.open(p), t) for p, t in cmp if p.exists()]
    if cmp:
        grid(cmp, 4, 260, IMG / "v3_config_comparison.png")
    views = [(Image.open(p), p.stem) for p in
             [gal / "views" / f"{g}.png" for g in "p4,p2,pg,p4g,p3,p6".split(",")] if p.exists()]
    if views:
        grid(views, 3, 340, IMG / "plane_sampler_groups.png")


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "groups"
    if what == "groups":
        make_groups_figure()
    else:
        make_gallery_figures()

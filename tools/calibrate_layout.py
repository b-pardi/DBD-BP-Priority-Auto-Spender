"""dev-only: rebuild the bloodweb slot table (Resolution.LATTICE_SEED) from saved raw frames.

the web is a FIXED layout: every node sits at one of 30 slots whose offset from the center node is
the same on every web (repeatable to ~1px), but the slots are NOT on an ideal polar grid, so the
table has to be measured. detect's online learning only tracks small moves (see detect.LEARN_*);
when a game update moves slots further than that, the live log says so and this tool re-measures
the table from a handful of saved frames.

how: run find_circles on each frame, express every circle relative to the center node's glow in
baseline px, and cluster across frames. a real slot recurs at the same spot on web after web,
while most junk does not survive the --min-frames cut. the 30 survivors are ordered ring by ring
(6, 12, 12) and printed as a tuple to paste into src/resolution.py.

frames: the debug screen's saved raws (%APPDATA%/dbdbp-pas/debug/frame_*_raw.png). use ~10 from
DIFFERENT webs so every slot is populated a few times; exact duplicates are ignored.

run: python tools/calibrate_layout.py "<dir or glob>" [--min-frames 4] [--overlay out.png]
"""

import argparse
import glob
import hashlib
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src import detect
from src.resolution import BASELINE_H, Resolution

CLUSTER_TOL = 14.0        # baseline px, circles this close across frames are the same spot
WEB_MIN, WEB_MAX = 60.0, 560.0   # baseline px from the center, the annulus slots can live in
RING_GAP_MIN = 60.0       # baseline px, the rings must separate by at least this in center distance
REFINE_MIN_HITS = 3       # ring fits needed before a biased centroid is overridden
REFINE_MIN_DELTA = 3.0    # baseline px, only override a centroid that is this far off its ring fit


def _frames(pattern):
    """unique readable frames under a dir or glob, as [(path, bgr)]. byte-identical saves (the debug
    screen re-saving one scan) are dropped so one web can't vote more than once per frame."""
    p = Path(pattern)
    files = sorted(p.glob("*_raw.png")) if p.is_dir() else sorted(Path(f) for f in glob.glob(pattern))
    seen, out = set(), []
    for f in files:
        h = hashlib.md5(f.read_bytes()).hexdigest()
        if h in seen:
            continue
        seen.add(h)
        img = cv2.imread(str(f))
        if img is not None:
            out.append((f, img))
    return out


def _observe(frames):
    """every circle of every frame as (dx, dy, frame_idx) in baseline px off the center glow, plus
    the per-frame (crop origin, center, scale) the overlay and ring refine need."""
    obs, meta = [], []
    for fi, (path, img) in enumerate(frames):
        res = Resolution.from_frame(img)
        box = res.web_bbox_fallback_px()
        crop = img[box["y0"]:box["yf"], box["x0"]:box["xf"]]
        center = detect.find_center_node(crop)
        if center is None:
            print(f"  skip {path.name}: no center node found")
            meta.append(None)
            continue
        scale = img.shape[0] / BASELINE_H
        meta.append((box["x0"], box["y0"], center[0], center[1], scale))
        for x, y, _ in detect.find_circles(crop):
            obs.append(((x - center[0]) / scale, (y - center[1]) / scale, fi))
    return np.asarray(obs, dtype=np.float64), meta


def _cluster(obs):
    """greedy clusters of the pooled circles: [(x, y, distinct frames, spread px)], median-centered."""
    used = np.zeros(len(obs), bool)
    out = []
    for i in np.argsort(np.hypot(obs[:, 0], obs[:, 1])):
        if used[i]:
            continue
        c = obs[i, :2]
        for _ in range(3):   # re-center on the median so the seed circle doesn't bias the cluster
            m = (np.hypot(obs[:, 0] - c[0], obs[:, 1] - c[1]) <= CLUSTER_TOL) & ~used
            c = np.median(obs[m, :2], axis=0)
        used |= m
        out.append((c[0], c[1], len(set(obs[m, 2].astype(int))), float(obs[m, :2].std(axis=0).max())))
    return np.asarray(out)


def _refine_on_ring(pt, frames, meta):
    """a slot's node-ring center from a local hough fit, or None without enough agreeing fits.
    the contour centroid find_circles reports is what detect compares against the table, so it stays
    the default; but on a few slots it sits a consistent ~6px off (the blob changes with the node's
    state), and there the ring is the truth."""
    hits = []
    for (_, img), m in zip(frames, meta):
        if m is None:
            continue
        x0, y0, cx, cy, s = m
        X, Y = int(round(x0 + cx + pt[0] * s)), int(round(y0 + cy + pt[1] * s))
        half = int(round(80 * s))
        if X - half < 0 or Y - half < 0 or X + half > img.shape[1] or Y + half > img.shape[0]:
            continue
        gray = cv2.GaussianBlur(cv2.cvtColor(img[Y - half:Y + half, X - half:X + half],
                                             cv2.COLOR_BGR2GRAY), (5, 5), 0)
        found = cv2.HoughCircles(gray, cv2.HOUGH_GRADIENT, dp=1, minDist=40 * s, param1=120,
                                 param2=28, minRadius=int(38 * s), maxRadius=int(50 * s))
        if found is None:
            continue
        found = found[0]
        d = np.hypot(found[:, 0] - half, found[:, 1] - half)
        i = int(np.argmin(d))
        if d[i] <= 16 * s:
            # -0.5: hough reports pixel-center coords, find_circles' centroids are pixel-index coords
            hits.append(((found[i, 0] - half) / s + pt[0] - 0.5, (found[i, 1] - half) / s + pt[1] - 0.5))
    if len(hits) < REFINE_MIN_HITS:
        return None
    hits = np.asarray(hits)
    if hits.std(axis=0).max() > 1.5:
        return None
    return np.median(hits, axis=0)


def _order(pts):
    """sort 30 slots into the table's index order: ring by ring outward (6, 12, 12), each ring by
    angle from its first slot. the split is by center distance, so it fails loudly if the rings
    ever stop separating instead of quietly mislabeling slots."""
    d = np.hypot(pts[:, 0], pts[:, 1])
    idx = np.argsort(d)
    bounds = np.cumsum((0,) + Resolution.LATTICE_SLOTS)
    for b in bounds[1:-1]:
        gap = d[idx[b]] - d[idx[b - 1]]
        if gap < RING_GAP_MIN:
            raise SystemExit(f"rings don't separate (gap {gap:.0f}px at slot {b}): the 6/12/12 "
                             "ring structure may have changed, the table can't be ordered")
    out = []
    for a, b, ns in zip(bounds, bounds[1:], Resolution.LATTICE_SLOTS):
        ring = pts[idx[a:b]]
        ang = np.degrees(np.arctan2(ring[:, 1], ring[:, 0])) % 360.0
        # a ring's first slot sits half a step past 0 degrees (or on it, wrapped), so shifting by a
        # quarter step keeps a slot jittered to 359 degrees from sorting last
        out.append(ring[np.argsort((ang + 90.0 / ns) % 360.0)])
    return np.concatenate(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("frames", help="dir of *_raw.png saves, or a glob")
    ap.add_argument("--min-frames", type=int, default=4,
                    help="distinct frames a spot must recur in to count as a slot (default 4)")
    ap.add_argument("--overlay", help="write the table drawn over the last frame to this png")
    args = ap.parse_args()

    frames = _frames(args.frames)
    if len(frames) < args.min_frames:
        raise SystemExit(f"need at least {args.min_frames} distinct frames, found {len(frames)}")
    print(f"{len(frames)} distinct frames")
    obs, meta = _observe(frames)
    if not len(obs):
        raise SystemExit("no circles found: are these bloodweb frames?")

    cl = _cluster(obs)
    d = np.hypot(cl[:, 0], cl[:, 1])
    in_web = (d > WEB_MIN) & (d < WEB_MAX)
    keep = in_web & (cl[:, 2] >= args.min_frames)
    n_slots = sum(Resolution.LATTICE_SLOTS)
    if keep.sum() != n_slots:
        print(f"found {int(keep.sum())} recurring spots, expected {n_slots}. every spot in the web, "
              "by how often it recurs:")
        for i in np.argsort(-cl[:, 2]):
            if in_web[i]:
                print(f"  ({cl[i, 0]:+7.1f}, {cl[i, 1]:+7.1f})  frames={int(cl[i, 2])}  spread={cl[i, 3]:.1f}")
        raise SystemExit("add frames from more webs (a rarely filled slot needs a few sightings), or "
                         "move --min-frames until exactly the real slots survive")

    pts = cl[keep, :2].copy()
    support = cl[keep, 2].astype(int)
    for i in range(len(pts)):
        ring = _refine_on_ring(pts[i], frames, meta)
        if ring is not None and np.hypot(*(ring - pts[i])) >= REFINE_MIN_DELTA:
            print(f"  centroid ({pts[i, 0]:+.1f}, {pts[i, 1]:+.1f}) sits off its ring, "
                  f"using the ring center ({ring[0]:+.1f}, {ring[1]:+.1f})")
            pts[i] = ring
    order = _order(pts)
    support = [int(support[np.argmin(np.hypot(pts[:, 0] - p[0], pts[:, 1] - p[1]))]) for p in order]

    print(f"\nall {n_slots} slots found (seen in {min(support)}-{max(support)} of {len(frames)} frames). "
          "paste into src/resolution.py:\n")
    print("    LATTICE_SEED = (")
    bounds = np.cumsum((0,) + Resolution.LATTICE_SLOTS)
    for a, b in zip(bounds, bounds[1:]):
        for start in range(a, b, 6):   # six slots a line
            print("        " + ", ".join(f"({x:.1f}, {y:.1f})" for x, y in order[start:start + 6]) + ",")
    print("    )")
    old = np.asarray(Resolution.LATTICE_SEED, dtype=np.float64)
    if old.shape == order.shape:
        move = np.hypot(*(order - old).T)
        print(f"\nvs the current table: median move {np.median(move):.1f}px, max {move.max():.1f}px "
              f"(slot {int(np.argmax(move))})")

    if args.overlay:
        img = frames[-1][1].copy()
        m = meta[-1]
        if m is not None:
            x0, y0, cx, cy, s = m
            for i, (x, y) in enumerate(order):
                p = (int(round(x0 + cx + x * s)), int(round(y0 + cy + y * s)))
                cv2.circle(img, p, int(round(Resolution.NODE_RADIUS * s)), (0, 255, 255), 1)
                cv2.putText(img, str(i), (p[0] - 8, p[1] + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                            (0, 255, 255), 1, cv2.LINE_AA)
            cv2.imwrite(args.overlay, img)
            print(f"overlay written to {args.overlay}")


if __name__ == "__main__":
    main()

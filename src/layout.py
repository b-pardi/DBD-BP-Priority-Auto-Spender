"""measure where the bloodweb's slots are from a frame, for the debug screen's layout editor.

the detector snaps nodes to a fixed 30 slot table (Resolution.LATTICE_SEED, or the user's own table
in detect.USR_LAYOUT). when a game update moves the web, the table has to be re-measured. this is the
frame side of that: find the center node, find the circles, and move each slot of a table onto the
circle that is plainly its node.

one frame can only place the slots that hold a node in that web (usually 20-25 of the 30): an empty
slot has nothing to measure, and it can't be interpolated from its neighbors because the slots are
not on an even ring grid (rings fitted through the others miss by 14px typically, 44px at worst).
so snapping leaves unseen slots where they were, and the editor lets the user drag those or snap
again on the next web. tools/calibrate_layout.py is the batch version over many saved frames.
"""

import hashlib

import cv2
import numpy as np

from . import detect
from .resolution import BASELINE_H, Resolution

CAPTURE_PX = 40.0   # baseline px: a slot is only moved onto a circle this close. junk sits 40px+ off a
                    # slot and the nearest other slot is 140px+ away, so inside this a circle is the node


def observe(frame, bbox=None):
    """the circles of one full bgr frame, relative to the center node.
    returns {'center': (x, y) full-frame px, 'scale': frame px per baseline px, 'pts': (n, 2) circle
    offsets from the center in baseline px}, or None when no center node is found (not a bloodweb
    frame). bbox (x0, y0, x1, y1) is the web crop to search; without one it is read off the ui
    anchors like a live scan, falling back to the fixed baseline crop."""
    if bbox is None:
        try:
            from . import ocr   # deferred: pulls tesseract, and a caller with a bbox never needs it
            bbox, _ = ocr.find_web_bbox(frame)
        except Exception:
            bbox = None
    if bbox is None:
        b = Resolution.from_frame(frame).web_bbox_fallback_px()
        bbox = (b["x0"], b["y0"], b["xf"], b["yf"])
    x0, y0, x1, y1 = (int(v) for v in bbox)
    crop = frame[y0:y1, x0:x1]
    center = detect.find_center_node(crop)
    if center is None:
        return None
    scale = frame.shape[0] / BASELINE_H
    # only circles that read as a live node are worth snapping to: one with no rarity color is fog or a
    # web junction, and a bought node's blob merges with its red path and centers ~17px off the node.
    # and the contour center itself is only a first guess (a blob that swallowed a web line sits up to
    # 25px off), so each survivor is re-centered on its colored plate, which lands within ~1px of the
    # node center (p95 3px over 253 nodes) and is what the slot should be measured from.
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    r = detect.node_radius() * scale
    pts = []
    for x, y, _ in detect.find_circles(crop):
        if detect.read_node_state(hsv, x, y, r) != detect.STATE_AVAILABLE:
            continue
        plate = _plate_center(crop, hsv, x, y, r)
        if plate is not None:
            pts.append(((plate[0] - center[0]) / scale, (plate[1] - center[1]) / scale))
    return {"center": (x0 + center[0], y0 + center[1]), "scale": scale,
            "pts": np.asarray(pts, dtype=np.float64).reshape(-1, 2)}


def _plate_center(crop, hsv, x, y, r):
    """center of the rarity-colored plate of the node at about (x, y), or None if nothing there
    isolates as one. two passes: the first plate found re-anchors the search, so a start that was off
    by half a node still ends on the whole plate rather than the slice of it inside the first roi."""
    found = None
    for _ in range(2):
        rarities = detect.rarity_candidates(detect.sample_disk_hsv(hsv, x, y, r))
        iso = next((i for i in (detect.isolate_node_contents(crop, x, y, detect.PLATE_R_FRAC * r, rar)
                                for rar in rarities) if i is not None), None)
        if iso is None:
            return found
        found = (iso[0], iso[1])
        x, y = found
    return found


def snap(table, pts, capture=CAPTURE_PX):
    """move each slot of table onto its circle. table is (n_slots, 2) and pts (n, 2), both baseline
    px off the center node. a slot takes the nearest circle within capture px, one circle per slot,
    closest pairs first; a slot with no circle in reach keeps its position.
    returns (new table, seen (n_slots,) bool: which slots found a circle)."""
    table = np.asarray(table, dtype=np.float64).copy()
    seen = np.zeros(len(table), dtype=bool)
    if not len(pts):
        return table, seen
    d = np.linalg.norm(table[:, None, :] - pts[None, :, :], axis=-1)   # (n_slots, n_pts)
    used = np.zeros(len(pts), dtype=bool)
    for flat in np.argsort(d, axis=None):
        i, j = np.unravel_index(flat, d.shape)
        if d[i, j] > capture:
            break
        if seen[i] or used[j]:
            continue
        table[i] = pts[j]
        seen[i] = used[j] = True
    return table, seen


def ring_of(slot):
    """indices of every slot on the same ring as slot (the table is ordered ring by ring)."""
    start = 0
    for n in Resolution.LATTICE_SLOTS:
        if slot < start + n:
            return np.arange(start, start + n)
        start += n
    raise IndexError(slot)


def frame_key(frame):
    """cheap identity of a frame, so re-snapping the same grab isn't counted as a second sighting."""
    return hashlib.md5(np.ascontiguousarray(frame[::16, ::16]).tobytes()).hexdigest()


class LayoutDraft:
    """a slot table being re-measured in the layout editor: the working positions plus what backs each.
    a slot is either still where it started, snapped onto nodes (the median of every frame it was seen
    in, so one bad plate read can't place it), or pinned by hand (snapping then leaves it alone)."""

    def __init__(self, table, node_radius):
        self.table = np.asarray(table, dtype=np.float64).copy()
        self.node_radius = float(node_radius)
        n = len(self.table)
        self.seen = np.zeros(n, dtype=bool)     # snapped onto a node in at least one frame
        self.pinned = np.zeros(n, dtype=bool)   # placed by hand
        self._sightings = [[] for _ in range(n)]
        self._frames = set()

    def snap_frame(self, obs, key):
        """snap to one frame's observe() result. returns (slots on a node in this frame, whether the
        frame was new). a repeat of an already counted frame re-reports without adding sightings."""
        new = key not in self._frames
        placed, hit = snap(self.table, obs["pts"])
        hit &= ~self.pinned
        if new:
            self._frames.add(key)
            for i in np.nonzero(hit)[0]:
                self._sightings[i].append(placed[i])
                self.table[i] = np.median(self._sightings[i], axis=0)
            self.seen |= hit
        return int(hit.sum()), new

    def move(self, slot, xy):
        """put one slot at xy by hand and pin it there."""
        self.table[slot] = xy
        self.pinned[slot] = True
        self.seen[slot] = False
        self._sightings[slot] = []

    def scale_ring(self, slot, factor, base):
        """grow or shrink slot's whole ring about the center node: every slot on it goes to factor
        times its position in base (the table when the drag began). a coarse move to bring a ring back
        within snapping reach, so it unpins and forgets the ring's sightings rather than pinning."""
        for j in ring_of(slot):
            self.table[j] = base[j] * factor
            self.pinned[j] = self.seen[j] = False
            self._sightings[j] = []

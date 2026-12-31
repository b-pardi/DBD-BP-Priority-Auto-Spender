"""single source of truth for every resolution-dependent constant in the detect/ocr pipeline.

everything here was hard-tuned against one 3440x1440 capture: find_circles' rmin/rmax and the ui
regions ocr.py reads. rmin/rmax scale by h/1440 (node size tracks height, not width). web-relative
zones (anchors, tooltip, park) stay frame fractions since the web is centered. but the top-bar reads
(bp / level / prestige crest) are EDGE-anchored in dbd's hud, so a width-fraction crop only lands
right at the baseline aspect ratio: on 16:9 the bp crop slid off the right-aligned number and read
only its trailing digits. those three are baseline px offsets from their anchor edge (scaled by
height, resolved by *_region_px); at the baseline they equal the old fractional crops, so ultrawide
is untouched.

GLYPH_SIZE (detect.py / scraper.py) is deliberately not here: it's a fixed template size the matcher
compares against, not a screen measurement, so it never scales.

Resolution.from_frame(frame) builds one off a real bgr capture; the bare Resolution() baseline
reproduces every constant's original hardcoded value, so a caller that passes no resolution behaves
exactly as before on the 3440x1440 fixtures.
"""

from dataclasses import dataclass

BASELINE_W = 3440
BASELINE_H = 1440


@dataclass(frozen=True)
class Resolution:
    """frame pixel size plus the constants find_circles/ocr key off it.
    w, h default to the 3440x1440 baseline the pipeline was originally tuned on."""
    w: int = BASELINE_W
    h: int = BASELINE_H

    # top-bar reads: baseline px offsets from an anchor edge (scaled by height in *_region_px), NOT
    # width fractions. left-anchored give (x0, x1) px from the LEFT edge; bp is (left, right) px from
    # the RIGHT edge (the counter is right-aligned, grows leftward with more digits). y is a fraction
    # of height. at the baseline these equal the old fractions (LEVEL 0.145/0.245, CREST 0.113/0.142,
    # BP 0.8765/0.9215 of w 3440), so ultrawide reads exactly as before.
    LEVEL_X = (499, 843)              # ocr.read_bloodweb_level: "BLOODWEB LEVEL n" strip below the name
    LEVEL_Y = (0.065, 0.088)
    PRESTIGE_CREST_X = (389, 489)    # ocr.read_prestige_level: crest digit left of the name (empty crest = prestige 0)
    PRESTIGE_CREST_Y = (0.045, 0.088)
    BP_X_FROM_RIGHT = (402, 240)     # ocr.read_bp: top-bar bp total
    BP_Y = (0.0472, 0.0764)

    # fractional ui regions (fx0, fy0, fx1, fy1) or (fx, fy): web-centered or generous zones, close
    # enough as a fraction of frame. centralized here so ocr.py and detect's debug cockpit share them.
    PRESTIGE_TOOLTIP_REGION = (0.29, 0.42, 0.55, 0.58)    # ocr.read_center_hover_text: where the hovered center's "PRESTIGE LEVEL n" tooltip lands
    OK_REGION = (0.87, 0.81, 0.96, 0.89)                  # ocr.find_ok_button: the REWARDS UNLOCKED screen's OK button
    OK_CLICK_XY = (0.910, 0.852)                          # ok button center, clicked to dismiss the rewards screen
    ANCHOR_TOP_ZONE = (0.08, 0.03, 0.52, 0.24)             # ocr.find_web_bbox: SHARED/SHAREABLE PERKS / SPEND BLOODPOINTS
    ANCHOR_BL_ZONE = (0.0, 0.82, 0.28, 1.0)                # ocr.find_web_bbox: BACK [ESC]
    PARK_XY = (0.01, 0.01)                                 # neutral cursor rest, off the web entirely. NOT (0,0): the exact corner is pydirectinput's failsafe point, so the first input call after parking there raises FailSafeException and kills the run
    WEB_BBOX_FALLBACK = (300 / BASELINE_W, 200 / BASELINE_H,
                          1500 / BASELINE_W, 1300 / BASELINE_H)  # detect.py debug cockpit's fixed test crop

    # bloodweb slot table in baseline px, as (dx, dy) offsets from the CENTER NODE (the glow
    # find_center_node reads), image coords so +y is down. nodes sit at 30 fixed slots in three rings
    # of 6, 12 and 12, the same spots on every web (repeatable to ~1px) but NOT on an ideal polar
    # grid: since the layout change first seen dec 2026 a slot sits up to 35px off the nearest ring/angle position
    # and the rings aren't centered on the center node, so the table is measured, not computed
    # (tools/calibrate_layout.py rebuilds it from saved frames). ordered ring by ring outward, each
    # ring by angle from its first slot (~30, ~15, ~0 degrees). every real node lands within a few px
    # of its slot and junk lands well off, so snapping separates them. detect fits the scale per
    # frame and tracks small per-slot moves on top of this (detect.LEARN_*), so it needs no
    # per-resolution tuning.
    LATTICE_SLOTS = (6, 12, 12)                            # slots per ring, inner to outer
    LATTICE_SEED = (
        (120.0, 68.0), (0.0, 148.0), (-120.0, 68.0), (-127.0, -45.0), (0.0, -118.0), (126.0, -52.5),
        (294.0, 89.0), (221.0, 208.0), (81.0, 282.0), (-80.0, 282.0), (-213.0, 208.0), (-282.0, 82.0),
        (-282.0, -52.0), (-213.0, -192.0), (-80.0, -270.0), (73.0, -271.0), (213.0, -192.0), (293.0, -58.0),
        (470.0, 9.0), (411.0, 249.0), (237.0, 411.0), (0.0, 476.0), (-230.0, 423.0), (-385.0, 262.0),
        (-458.0, 44.0), (-385.0, -218.0), (-222.0, -384.0), (0.0, -453.0), (240.0, -397.0), (392.0, -231.5),
    )
    NODE_RADIUS = 42.0                                     # node ring radius, snapped detections are forced to this

    @property
    def web_span_px(self):
        """web's full diameter in px (the furthest slot + a node disk, either side of the center).
        backstops ocr.find_web_bbox's right edge, which is unreliable off the baseline aspect ratio."""
        reach = max((x * x + y * y) ** 0.5 for x, y in self.LATTICE_SEED)
        return 2 * (reach + self.NODE_RADIUS) * self.scale

    @classmethod
    def from_frame(cls, frame):
        """Resolution sized to an actual bgr capture (frame.shape is (h, w, 3) or (h, w))."""
        h, w = frame.shape[:2]
        return cls(w=w, h=h)

    @property
    def scale(self):
        """pixel-size scale vs the baseline capture, height-based since node size tracks vertical
        resolution more directly than width (aspect ratio varies across monitors)."""
        return self.h / BASELINE_H

    @property
    def rmin(self):
        """find_circles' minimum node radius in this Resolution's pixels."""
        return round(30 * self.scale)

    @property
    def rmax(self):
        """find_circles' maximum node radius in this Resolution's pixels."""
        return round(100 * self.scale)

    def _left_region_px(self, xoff, yfrac):
        """a left-anchored top-bar crop {x0,y0,x1,y1}: x offsets are baseline px from the LEFT edge
        scaled by height, y is a fraction of height."""
        return {'x0': round(xoff[0] * self.scale), 'y0': round(yfrac[0] * self.h),
                'x1': round(xoff[1] * self.scale), 'y1': round(yfrac[1] * self.h)}

    def level_region_px(self):
        """read_bloodweb_level's crop box in this frame's px."""
        return self._left_region_px(self.LEVEL_X, self.LEVEL_Y)

    def prestige_crest_region_px(self):
        """read_prestige_level's crop box in this frame's px."""
        return self._left_region_px(self.PRESTIGE_CREST_X, self.PRESTIGE_CREST_Y)

    def bp_region_px(self):
        """read_bp's crop box in this frame's px, right-anchored (x = width - baseline offset scaled by
        height) so it tracks the right-aligned counter on any aspect ratio instead of drifting off it."""
        return {'x0': self.w - round(self.BP_X_FROM_RIGHT[0] * self.scale),
                'y0': round(self.BP_Y[0] * self.h),
                'x1': self.w - round(self.BP_X_FROM_RIGHT[1] * self.scale),
                'y1': round(self.BP_Y[1] * self.h)}

    def web_bbox_fallback_px(self):
        """WEB_BBOX_FALLBACK in this Resolution's own pixels, {'x0','y0','xf','yf'}
        (detect.py's debug cockpit crops fixtures with this before running detect on them)."""
        fx0, fy0, fx1, fy1 = self.WEB_BBOX_FALLBACK
        return {'x0': round(fx0 * self.w), 'y0': round(fy0 * self.h),
                'xf': round(fx1 * self.w), 'yf': round(fy1 * self.h)}

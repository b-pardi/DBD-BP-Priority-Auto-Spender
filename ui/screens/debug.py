"""debug / capture view: the annotated detector frame plus a maintenance group.

the left panel renders detect.draw_detections() frames (numpy bgr -> PIL -> ImageTk -> a scrollable
tk.Canvas), fed by a worker thread through a single-slot queue and drained on the main thread with
after() (Tk is not thread-safe). the run loop / a debug grab pushes the newest frame via push_frame.
the canvas has both scrollbars so a zoomed frame can be panned on either axis.

the right panel is maintenance the user asked for: open/clear the cache folder, open/clear the debug
output folder, and run the scraper (with a --force checkbox, off by default). clears are scoped to
regenerable artifacts only (the ncc *.npy cache and image files), never the sprites, the index, or
unrelated files, since in dev these dirs are the repo's data/ and .tmp/.

the left panel doubles as the web layout editor (Edit layout): the detector's 30 slot table drawn over
the clean frame as canvas items, to be snapped onto the frame's nodes and dragged where that isn't
enough, then saved as the user's own table (detect.save_layout). the fix for a game update that moves
the bloodweb, without waiting on a release.
"""

import os
import queue
import re
import threading
import time
import tkinter as tk

import customtkinter as ctk
import cv2
from PIL import Image, ImageTk

from src import paths

# src.scraper pulls in requests (~300ms) and is only needed once a scrape actually starts, so it's
# imported in the worker (see _scrape_worker) rather than at ui startup.

from .. import theme

IMG_MAX = (900, 680)  # cap the fit view so a 3440x1440 grab fits the panel
ZOOM_MIN, ZOOM_MAX, ZOOM_STEP = 10, 400, 25  # percent of native; min is low so a small fit can zoom out

# layout editor slot colors, by what backs the slot's position (layout.LayoutDraft)
SLOT_SEEN = "#00E000"      # snapped onto a node in a frame
SLOT_PINNED = "#3FA9FF"    # placed by hand
SLOT_UNSEEN = "#FFB000"    # neither yet: still where it started
SLOT_GRAB_PX = 10          # a click this close to a slot's circle (screen px) still grabs it at low zoom
NODE_RADIUS_STEP = 0.5     # baseline px per click of the node size buttons
SHIFT_MASK = 0x0001        # tk event.state bit for a held shift


class DebugScreen(ctk.CTkFrame):
    def __init__(self, master, app):
        super().__init__(master)
        self.app = app
        self._frame_q = queue.Queue(maxsize=1)  # newest annotated frame only
        self._status_q = queue.Queue(maxsize=1)  # newest ocr'd run status (bp/level/prestige)
        self._log_q = queue.Queue()
        self._tk_img = None        # keep a ref so the canvas PhotoImage isn't garbage-collected
        self._scraping = False
        self._selftesting = False  # a build self-test is running on a worker thread
        self._grabbing_regions = False  # an ocr-regions grab is running on a worker thread
        self._last_frame = None    # newest annotated bgr frame, kept full-res for zoom/save
        self._last_raw = None      # the clean grab behind it (None until a run supplies one)
        # zoom is always a real percent of native. _fit=True re-derives that percent to fit the panel
        # on each frame (and the % is shown), so zooming in/out steps from the actual fit scale rather
        # than jumping as if the fit view were 100%.
        self._fit = True
        self._zoom_pct = 100       # real percent of native; recomputed while _fit is on
        self._disp_scale = 1.0     # exact canvas px per frame px of the last render (the % is rounded)
        self._edit = None          # layout editor state while it is open (see _open_layout_editor)

        self.grid_rowconfigure(0, weight=1)
        self.grid_columnconfigure(0, weight=1)
        self._build_image_panel()
        self._build_maintenance()
        self.after(100, self._poll)

    # thread-safe producers (called from worker threads)
    def push_frame(self, bgr, raw=None):
        """replace the displayed frame with the newest annotated bgr frame (drops any stale one).
        raw, when given, is the clean grab the overlay was drawn on; kept alongside so Save frame
        can write both (a bug report wants the overlay AND the frame to re-run detection on)."""
        try:
            self._frame_q.get_nowait()
        except queue.Empty:
            pass
        self._frame_q.put((bgr, raw))

    def log(self, line):
        self._log_q.put(line)

    def push_status(self, status):
        """replace the shown ocr'd run status (dict of prestige/level/bp), dropping any stale one.
        fed by the run loop each live scan so the ocr reads behind the threshold/prestige features can
        be sanity-checked here against what the game actually shows."""
        try:
            self._status_q.get_nowait()
        except queue.Empty:
            pass
        self._status_q.put(status)

    # panels
    def _build_image_panel(self):
        left = ctk.CTkFrame(self)
        left.grid(row=0, column=0, sticky="nsew", padx=theme.PAD, pady=theme.PAD)
        left.grid_rowconfigure(3, weight=1)
        left.grid_columnconfigure(0, weight=1)
        ctk.CTkLabel(left, text="Detector view", font=theme.FONT_TITLE).grid(
            row=0, column=0, sticky="w", padx=theme.PAD, pady=theme.PAD)
        # the web layout editor's switch. up here in the title row, not in the maintenance column:
        # that column is already full at the default window height and the log at its foot is where
        # the editor reports what it did.
        self.layout_btn = ctk.CTkButton(left, text="Edit layout", width=150,
                                        command=self._toggle_layout_editor)
        self.layout_btn.grid(row=0, column=0, sticky="e", padx=theme.PAD, pady=theme.PAD)

        toolbar = ctk.CTkFrame(left, fg_color="transparent")
        toolbar.grid(row=1, column=0, sticky="ew", padx=theme.PAD, pady=(0, theme.PAD))
        ctk.CTkButton(toolbar, text="-", width=32, command=self._zoom_out).pack(side="left")
        self.zoom_label = ctk.CTkLabel(toolbar, text="Fit", font=theme.FONT_SMALL, width=48)
        self.zoom_label.pack(side="left", padx=4)
        ctk.CTkButton(toolbar, text="+", width=32, command=self._zoom_in).pack(side="left")
        ctk.CTkButton(toolbar, text="Fit", width=48, command=self._zoom_reset).pack(
            side="left", padx=(4, 0))
        # key for the overlay rings (detect.STATE_COLORS plus the priority colors). at fit zoom a
        # 3440px frame is scaled to ~26% and the per-node labels are unreadable, but the ring color
        # still is, so the color is the only read you get without zooming in. an available node is
        # green when a rule on the priority list wants it (brighter = higher on the list) and blue
        # when none does. hex here mirrors the bgr values in detect.
        ctk.CTkLabel(toolbar, text="nodes:", font=theme.FONT_SMALL, text_color="gray").pack(
            side="left", padx=(theme.PAD, 2))
        for text, color in (("on list (brighter = higher)", "#00E000"), ("not on list", "#1E90FF"),
                            ("bought", "#FF3B3B"), ("entity", "#FF5CFF")):
            ctk.CTkLabel(toolbar, text=text, font=theme.FONT_SMALL, text_color=color).pack(
                side="left", padx=3)
        # overlay the ocr read regions on every shown frame (on by default so a run's frames show
        # where bp/level/prestige/anchors are read); drawn at render time so it also toggles live.
        self.show_regions_var = ctk.BooleanVar(value=True)
        ctk.CTkCheckBox(toolbar, text="OCR regions", variable=self.show_regions_var,
                        font=theme.FONT_SMALL, command=self._rerender).pack(
            side="left", padx=(theme.PAD, 2))
        ctk.CTkButton(toolbar, text="Save frame", command=self._save_frame).pack(
            side="right")
        # optional filename for Save frame; left empty the timestamp default is used. packed after
        # the button (both side=right) so it lands just to its left.
        self.save_name = ctk.CTkEntry(toolbar, width=150, font=theme.FONT_SMALL,
                                      placeholder_text="filename (optional)")
        self.save_name.pack(side="right", padx=(0, 4))
        # ocr'd run status (prestige / bloodweb level / bp), fed by the run loop each live scan when a
        # threshold or auto-prestige is active, so the reads can be checked against the game.
        self.status_label = ctk.CTkLabel(
            toolbar, text="OCR: prestige — · level — · bp —", font=theme.FONT_SMALL)
        self.status_label.pack(side="right", padx=theme.PAD)

        # a plain tk.Canvas (not CTkScrollableFrame, which only scrolls one axis) so a zoomed frame
        # can be panned horizontally and vertically. the frame is drawn as one ImageTk image; the
        # scrollregion tracks its rendered size, so the bars engage exactly when it overflows.
        self._build_layout_bar(left)   # row 2, hidden until the layout editor opens
        canvas_wrap = ctk.CTkFrame(left, fg_color="transparent")
        canvas_wrap.grid(row=3, column=0, sticky="nsew", padx=theme.PAD, pady=(0, theme.PAD))
        canvas_wrap.grid_rowconfigure(0, weight=1)
        canvas_wrap.grid_columnconfigure(0, weight=1)
        self.canvas = tk.Canvas(canvas_wrap, highlightthickness=0, bd=0,
                                background=self._canvas_bg())
        self.canvas.grid(row=0, column=0, sticky="nsew")
        vbar = ctk.CTkScrollbar(canvas_wrap, orientation="vertical", command=self.canvas.yview)
        vbar.grid(row=0, column=1, sticky="ns")
        hbar = ctk.CTkScrollbar(canvas_wrap, orientation="horizontal", command=self.canvas.xview)
        hbar.grid(row=1, column=0, sticky="ew")
        self.canvas.configure(yscrollcommand=vbar.set, xscrollcommand=hbar.set)
        self._tk_img = None  # ImageTk.PhotoImage, kept so the canvas image isn't gc'd
        self._show_placeholder()
        # wheel over the frame: plain = pan vertically, shift = pan horizontally, ctrl = zoom (the
        # +/-/Fit buttons zoom too, so the gesture is a convenience not the only way).
        self.canvas.bind("<MouseWheel>", self._on_wheel_pan)
        self.canvas.bind("<Shift-MouseWheel>", self._on_wheel_hpan)
        self.canvas.bind("<Control-MouseWheel>", self._on_wheel_zoom)
        # left button drags a slot while the layout editor is open (no-ops otherwise)
        self.canvas.bind("<ButtonPress-1>", self._on_slot_press)
        self.canvas.bind("<B1-Motion>", self._on_slot_drag)
        self.canvas.bind("<ButtonRelease-1>", self._on_slot_release)

    def _build_layout_bar(self, parent):
        """the layout editor's controls, a strip between the toolbar and the canvas that only shows
        while the editor is open (Edit layout, top right of the panel)."""
        bar = ctk.CTkFrame(parent)
        bar.grid(row=2, column=0, sticky="ew", padx=theme.PAD, pady=(0, theme.PAD))
        bar.grid_remove()
        self.layout_bar = bar
        row = ctk.CTkFrame(bar, fg_color="transparent")
        row.pack(fill="x", padx=theme.PAD, pady=(theme.PAD, 2))
        ctk.CTkButton(row, text="Snap to this frame", width=130,
                      command=self._layout_snap).pack(side="left")
        ctk.CTkLabel(row, text="node size", font=theme.FONT_SMALL).pack(side="left", padx=(theme.PAD, 4))
        ctk.CTkButton(row, text="-", width=28,
                      command=lambda: self._layout_node_size(-NODE_RADIUS_STEP)).pack(side="left")
        self.node_size_label = ctk.CTkLabel(row, text="", font=theme.FONT_SMALL, width=40)
        self.node_size_label.pack(side="left", padx=2)
        ctk.CTkButton(row, text="+", width=28,
                      command=lambda: self._layout_node_size(NODE_RADIUS_STEP)).pack(side="left")
        ctk.CTkButton(row, text="Cancel", width=70, command=self._close_layout_editor).pack(side="right")
        ctk.CTkButton(row, text="Reset to built-in", width=120,
                      command=self._layout_reset).pack(side="right", padx=4)
        ctk.CTkButton(row, text="Apply", width=70, command=self._layout_apply).pack(side="right")
        hint = ctk.CTkFrame(bar, fg_color="transparent")
        hint.pack(fill="x", padx=theme.PAD, pady=(0, theme.PAD))
        ctk.CTkLabel(hint, text="drag a circle to move one slot  ·  shift-drag to resize its whole ring  ·",
                     font=theme.FONT_SMALL, text_color="gray").pack(side="left")
        for text, color in (("on a node", SLOT_SEEN), ("placed by hand", SLOT_PINNED),
                            ("not seen yet", SLOT_UNSEEN)):
            ctk.CTkLabel(hint, text=text, font=theme.FONT_SMALL, text_color=color).pack(
                side="left", padx=4)

    @staticmethod
    def _canvas_bg():
        """the current-theme CTkFrame fill, so the raw tk canvas blends with the ctk chrome."""
        fg = ctk.ThemeManager.theme["CTkFrame"]["fg_color"]
        return fg[0 if ctk.get_appearance_mode() == "Light" else 1]

    def _show_placeholder(self):
        """clear the canvas to the 'no frame yet' hint (before the first frame arrives)."""
        self.canvas.delete("all")
        self.canvas.create_text(16, 16, anchor="nw", fill="gray",
                                text="(no frame yet — start a run with debugging on)")
        self.canvas.configure(scrollregion=(0, 0, 0, 0))

    def _build_maintenance(self):
        right = ctk.CTkFrame(self, width=340)
        right.grid(row=0, column=1, sticky="ns", padx=(0, theme.PAD), pady=theme.PAD)
        right.grid_propagate(False)
        ctk.CTkLabel(right, text="Maintenance", font=theme.FONT_TITLE).pack(
            anchor="w", padx=theme.PAD, pady=theme.PAD)

        cache = ctk.CTkFrame(right)
        cache.pack(fill="x", padx=theme.PAD, pady=theme.PAD)
        ctk.CTkLabel(cache, text="Cache (regenerable match templates)", font=theme.FONT_SMALL).pack(
            anchor="w", padx=theme.PAD, pady=(theme.PAD, 0))
        ctk.CTkLabel(cache, text="everything in this folder rebuilds on demand, safe to delete",
                     font=theme.FONT_SMALL, text_color="gray", justify="left", wraplength=300).pack(
            anchor="w", padx=theme.PAD, pady=(0, 2))
        ctk.CTkButton(cache, text="Open cache folder",
                      command=lambda: self._open(paths.template_cache_dir())).pack(
            fill="x", padx=theme.PAD, pady=2)
        ctk.CTkButton(cache, text="Clear cache", command=self._clear_cache).pack(
            fill="x", padx=theme.PAD, pady=(2, theme.PAD))

        reg = ctk.CTkFrame(right)
        reg.pack(fill="x", padx=theme.PAD, pady=theme.PAD)
        ctk.CTkLabel(reg, text="OCR regions", font=theme.FONT_SMALL).pack(
            anchor="w", padx=theme.PAD, pady=(theme.PAD, 0))
        ctk.CTkLabel(reg, text="grabs your screen and draws where each ocr read looks (bp, level, "
                     "prestige, anchors). check the boxes land on the right text for your resolution.",
                     font=theme.FONT_SMALL, text_color="gray", justify="left", wraplength=300).pack(
            anchor="w", padx=theme.PAD, pady=(0, 2))
        self.ocr_regions_btn = ctk.CTkButton(
            reg, text="Show OCR regions", command=self._show_ocr_regions)
        self.ocr_regions_btn.pack(fill="x", padx=theme.PAD, pady=(2, theme.PAD))

        dbg = ctk.CTkFrame(right)
        dbg.pack(fill="x", padx=theme.PAD, pady=theme.PAD)
        ctk.CTkLabel(dbg, text="Debug output (saved overlays)", font=theme.FONT_SMALL).pack(
            anchor="w", padx=theme.PAD, pady=(theme.PAD, 0))
        ctk.CTkButton(dbg, text="Open debug folder",
                      command=lambda: self._open(paths.debug_dir())).pack(
            fill="x", padx=theme.PAD, pady=2)
        ctk.CTkButton(dbg, text="Clear debug images", command=self._clear_debug).pack(
            fill="x", padx=theme.PAD, pady=(2, theme.PAD))

        scrp = ctk.CTkFrame(right)
        scrp.pack(fill="x", padx=theme.PAD, pady=theme.PAD)
        ctk.CTkLabel(scrp, text="Icon library scrape", font=theme.FONT_SMALL).pack(
            anchor="w", padx=theme.PAD, pady=(theme.PAD, 0))
        self.force_var = ctk.BooleanVar(value=False)
        ctk.CTkCheckBox(scrp, text="--force (re-download existing)",
                        variable=self.force_var, font=theme.FONT_SMALL).pack(
            anchor="w", padx=theme.PAD, pady=2)
        self.scrape_btn = ctk.CTkButton(scrp, text="Run scraper", command=self._run_scraper)
        self.scrape_btn.pack(fill="x", padx=theme.PAD, pady=(2, theme.PAD))

        st = ctk.CTkFrame(right)
        st.pack(fill="x", padx=theme.PAD, pady=theme.PAD)
        ctk.CTkLabel(st, text="Build self-test", font=theme.FONT_SMALL).pack(
            anchor="w", padx=theme.PAD, pady=(theme.PAD, 0))
        ctk.CTkLabel(st, text="checks the build end to end: model/tesseract/library load, detection + "
                     "ocr on bundled fixtures, and an offline run. results below.",
                     font=theme.FONT_SMALL, text_color="gray", justify="left", wraplength=300).pack(
            anchor="w", padx=theme.PAD, pady=(0, 2))
        self.selftest_btn = ctk.CTkButton(st, text="Run test suite", command=self._run_selftest)
        self.selftest_btn.pack(fill="x", padx=theme.PAD, pady=(2, theme.PAD))

        # a textbox is borderless by default and its fill is the same charcoal as the column it sits
        # in, so without the hairline it has no edge at all and the log reads as loose text.
        self.logbox = ctk.CTkTextbox(right, height=160, font=theme.FONT_SMALL, border_width=1)
        self.logbox.pack(fill="both", expand=True, padx=theme.PAD, pady=(0, theme.PAD))

    # main-thread pump
    def _poll(self):
        try:
            while True:
                self._append_log(self._log_q.get_nowait())
        except queue.Empty:
            pass
        try:
            bgr, raw = self._frame_q.get_nowait()
            self._last_raw = raw
            self._render_frame(bgr)
        except queue.Empty:
            pass
        try:
            self._render_status(self._status_q.get_nowait())
        except queue.Empty:
            pass
        # re-enable the scrape button on the main thread once the worker has finished.
        if not self._scraping and str(self.scrape_btn.cget("state")) == "disabled":
            self.scrape_btn.configure(state="normal", text="Run scraper")
        # same for the self-test button.
        if not self._selftesting and str(self.selftest_btn.cget("state")) == "disabled":
            self.selftest_btn.configure(state="normal", text="Run test suite")
        # same for the ocr-regions grab button.
        if not self._grabbing_regions and str(self.ocr_regions_btn.cget("state")) == "disabled":
            self.ocr_regions_btn.configure(state="normal", text="Show OCR regions")
        self.after(100, self._poll)

    def _append_log(self, line):
        self.logbox.insert("end", line + "\n")
        self.logbox.see("end")

    def _render_status(self, status):
        """update the ocr status readout; a None value shows as an em dash (couldn't read)."""
        def fmt(v):
            return "—" if v is None else v
        self.status_label.configure(
            text=f"OCR: prestige {fmt(status.get('prestige'))} · "
                 f"level {fmt(status.get('level'))} · bp {fmt(status.get('bp'))}")

    def _rerender(self):
        """re-render the current frame after a view toggle (e.g. the OCR-regions checkbox)."""
        if self._last_frame is not None:
            self._render_frame(self._last_frame, keep=False)

    def _render_frame(self, bgr, keep=True):
        """render bgr at the current zoom. keep=True (a fresh frame off the queue) also stashes
        it full-res as self._last_frame, so zoom/save can re-render or write it without waiting
        on the next detector tick."""
        if keep:
            self._last_frame = bgr
        if self._edit is not None:
            # the layout editor works on the clean grab: detection circles and ocr boxes would sit
            # right where the slots are being lined up.
            bgr = self._last_raw if self._last_raw is not None else bgr
        elif self.show_regions_var.get():
            from src import ocr  # deferred like the rest; draw on a copy so _last_frame stays clean
            bgr = ocr.draw_ocr_regions(bgr)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        pil = Image.fromarray(rgb)
        w, h = pil.size
        if self._fit:
            # scale so the frame fits the panel cap without upscaling, and record that as the current
            # percent so a later zoom-in/out steps from the real fit scale (e.g. 30%), not from 100%.
            scale = min(IMG_MAX[0] / w, IMG_MAX[1] / h, 1.0)
            self._zoom_pct = max(ZOOM_MIN, round(scale * 100))
        else:
            scale = self._zoom_pct / 100
        disp = pil.resize((max(1, round(w * scale)), max(1, round(h * scale))), Image.LANCZOS)
        self._tk_img = ImageTk.PhotoImage(disp)
        self.canvas.delete("all")
        self.canvas.create_image(0, 0, anchor="nw", image=self._tk_img)
        self.canvas.configure(scrollregion=(0, 0, disp.width, disp.height))
        self._disp_scale = scale
        self._update_zoom_label()
        if self._edit is not None:
            self._draw_layout()   # canvas.delete("all") above took the slot overlay with the image

    # zoom controls
    def _update_zoom_label(self):
        if self._fit and self._last_frame is None:
            self.zoom_label.configure(text="Fit")   # no frame yet, no real percent to show
        else:
            self.zoom_label.configure(
                text=f"{self._zoom_pct}%" + (" (fit)" if self._fit else ""))

    def _set_zoom(self, pct):
        # an explicit +/- or wheel zoom leaves fit mode and pins a concrete percent of native.
        self._fit = False
        self._zoom_pct = max(ZOOM_MIN, min(ZOOM_MAX, pct))
        if self._last_frame is not None:
            self._render_frame(self._last_frame, keep=False)
        else:
            self._update_zoom_label()

    def _zoom_in(self):
        self._set_zoom(self._zoom_pct + ZOOM_STEP)

    def _zoom_out(self):
        self._set_zoom(self._zoom_pct - ZOOM_STEP)

    def _zoom_reset(self):
        # back to fit: re-derive the fit percent from the current frame on the next render.
        self._fit = True
        if self._last_frame is not None:
            self._render_frame(self._last_frame, keep=False)
        else:
            self._update_zoom_label()

    def _on_wheel_pan(self, event):
        self.canvas.yview_scroll(-1 if event.delta > 0 else 1, "units")
        return "break"

    def _on_wheel_hpan(self, event):
        self.canvas.xview_scroll(-1 if event.delta > 0 else 1, "units")
        return "break"

    def _on_wheel_zoom(self, event):
        self._zoom_in() if event.delta > 0 else self._zoom_out()
        return "break"

    def _save_stem(self):
        """the optional user-typed Save-frame name as a safe filename stem, or None to keep the
        timestamp default. a typed .png is dropped (the writes below re-append it), and characters
        windows rejects -- including path separators, so the file can't leave the debug dir -- are
        swapped for underscores."""
        name = self.save_name.get().strip()
        if name.lower().endswith(".png"):
            name = name[:-4]
        name = re.sub(r'[<>:"/\\|?*]', "_", name).strip(". ")
        return name or None

    def _save_frame(self):
        """write the shown frame to the debug folder: the annotated overlay plus, when a run
        supplied it, the raw grab it was drawn on (that's the one detection can be re-run against)."""
        if self._last_frame is None:
            self._append_log("no frame to save yet")
            return
        out_dir = paths.debug_dir()
        out_dir.mkdir(parents=True, exist_ok=True)
        tag = self._save_stem() or "frame_" + time.strftime("%Y%m%d_%H%M%S")
        out_path = out_dir / f"{tag}_annotated.png"
        cv2.imwrite(str(out_path), self._last_frame)
        self._append_log(f"saved frame: {out_path}")
        if self._last_raw is not None:
            raw_path = out_dir / f"{tag}_raw.png"
            cv2.imwrite(str(raw_path), self._last_raw)
            self._append_log(f"saved frame: {raw_path}")

    # web layout editor
    def _run_active(self):
        """is a spend run going? the run thread reads the slot table every scan, so the table isn't
        swapped under it: Apply and Reset wait for the run to stop."""
        loop = getattr(self.app.app_state, "loop", None)
        thread = getattr(loop, "thread", None)
        return thread is not None and thread.is_alive()

    def _toggle_layout_editor(self):
        if self._edit is None:
            self._open_layout_editor()
        else:
            self._close_layout_editor()

    def _open_layout_editor(self):
        """show the detector's slot table over the current clean frame, ready to snap and drag.
        with no frame from a run yet, the newest saved raw frame in the debug folder is used."""
        from src import detect, layout  # deferred like the rest of this screen's src imports
        if self._last_raw is None:
            saved = sorted(paths.debug_dir().glob("*_raw.png"), key=lambda p: p.stat().st_mtime)
            frame = cv2.imread(str(saved[-1])) if saved else None
            if frame is None:
                self._append_log("layout: no frame to edit on. run once with debugging on (or use "
                                 "Show OCR regions with the bloodweb on screen), then try again")
                return
            self._last_raw = frame
            self._append_log(f"layout: using saved frame {saved[-1].name}")
        obs = self._observe_frame()
        if obs is None:
            return
        slots, radius, custom = detect.get_layout()
        self._edit = {
            # start from the table in use (the saved one plus whatever learning has moved)
            "draft": layout.LayoutDraft(detect.slot_table(), radius),
            "obs": obs, "obs_key": layout.frame_key(self._last_raw),
            "items": [], "drag": None,
        }
        self.layout_btn.configure(text="Close layout editor")
        self.layout_bar.grid()
        self._refresh_node_size()
        self._append_log(f"layout: editing the {'custom' if custom else 'built-in'} table. "
                         "Snap to this frame moves each slot onto its node; drag what is left")
        self._render_frame(self._last_frame if self._last_frame is not None else self._last_raw,
                           keep=self._last_frame is None)

    def _observe_frame(self):
        """layout.observe on the current clean frame (finds the center node and the node plates,
        about a second), or None with the reason logged."""
        from src import layout
        self._append_log("layout: reading the frame...")
        self.update_idletasks()
        try:
            obs = layout.observe(self._last_raw)
        except Exception as e:
            self._append_log(f"layout: couldn't read the frame: {type(e).__name__}: {e}")
            return None
        if obs is None:
            self._append_log("layout: no center node found in this frame. is the bloodweb showing?")
        return obs

    def _close_layout_editor(self):
        """leave the editor without saving (Apply saves first, then lands here)."""
        self._edit = None
        self.layout_btn.configure(text="Edit layout")
        self.layout_bar.grid_remove()
        self._rerender()

    def _slot_canvas_xy(self, slot):
        """canvas position of a slot, and the node radius, at the current zoom."""
        e = self._edit
        cx, cy = e["obs"]["center"]
        k = e["obs"]["scale"] * self._disp_scale
        x, y = e["draft"].table[slot]
        return cx * self._disp_scale + x * k, cy * self._disp_scale + y * k, e["draft"].node_radius * k

    def _slot_color(self, slot):
        d = self._edit["draft"]
        return SLOT_PINNED if d.pinned[slot] else SLOT_SEEN if d.seen[slot] else SLOT_UNSEEN

    def _draw_layout(self):
        """(re)create every slot's circle + index on the canvas, over the frame image."""
        e = self._edit
        self.canvas.delete("layout")
        e["items"] = []
        for i in range(len(e["draft"].table)):
            x, y, r = self._slot_canvas_xy(i)
            col = self._slot_color(i)
            oval = self.canvas.create_oval(x - r, y - r, x + r, y + r, outline=col, width=2, tags="layout")
            text = self.canvas.create_text(x, y - r - 2, anchor="s", text=str(i), fill=col,
                                           font=("Consolas", 8), tags="layout")
            e["items"].append((oval, text))
        cx, cy = (v * self._disp_scale for v in e["obs"]["center"])
        self.canvas.create_line(cx - 8, cy, cx + 8, cy, fill="#FF5CFF", width=2, tags="layout")
        self.canvas.create_line(cx, cy - 8, cx, cy + 8, fill="#FF5CFF", width=2, tags="layout")

    def _move_slot_items(self, slots):
        """reposition + recolor the canvas items of the given slots after their table rows changed."""
        for i in slots:
            x, y, r = self._slot_canvas_xy(i)
            oval, text = self._edit["items"][i]
            col = self._slot_color(i)
            self.canvas.coords(oval, x - r, y - r, x + r, y + r)
            self.canvas.coords(text, x, y - r - 2)
            self.canvas.itemconfigure(oval, outline=col)
            self.canvas.itemconfigure(text, fill=col)

    def _event_baseline_xy(self, event):
        """a mouse event's position as a slot table offset: baseline px off the center node."""
        e = self._edit
        cx, cy = e["obs"]["center"]
        k = e["obs"]["scale"] * self._disp_scale
        return ((self.canvas.canvasx(event.x) - cx * self._disp_scale) / k,
                (self.canvas.canvasy(event.y) - cy * self._disp_scale) / k)

    def _on_slot_press(self, event):
        if self._edit is None:
            return
        px, py = self.canvas.canvasx(event.x), self.canvas.canvasy(event.y)
        best, best_d = None, None
        for i in range(len(self._edit["draft"].table)):
            x, y, r = self._slot_canvas_xy(i)
            d = ((px - x) ** 2 + (py - y) ** 2) ** 0.5
            if d <= r + SLOT_GRAB_PX and (best_d is None or d < best_d):
                best, best_d = i, d
        if best is None:
            return
        bx, by = self._event_baseline_xy(event)
        table = self._edit["draft"].table
        self._edit["drag"] = {
            "slot": best, "ring": bool(event.state & SHIFT_MASK), "base": table.copy(),
            # keep the grab point under the cursor instead of jumping the slot's center to it
            "off": (bx - table[best][0], by - table[best][1]),
        }

    def _on_slot_drag(self, event):
        drag = self._edit["drag"] if self._edit is not None else None
        if drag is None:
            return
        from src import layout
        draft = self._edit["draft"]
        bx, by = self._event_baseline_xy(event)
        x, y = bx - drag["off"][0], by - drag["off"][1]
        i = drag["slot"]
        if drag["ring"]:
            start = float((drag["base"][i] ** 2).sum()) ** 0.5
            if start < 1.0:
                return
            draft.scale_ring(i, max(0.2, (x * x + y * y) ** 0.5 / start), drag["base"])
            self._move_slot_items(layout.ring_of(i))
        else:
            draft.move(i, (x, y))
            self._move_slot_items([i])

    def _on_slot_release(self, _event):
        if self._edit is not None:
            self._edit["drag"] = None

    def _layout_snap(self):
        """move every slot that has a node in the shown frame onto that node. a frame only shows the
        slots its web filled, so the rest stay put (amber) until another web shows them or they are
        dragged; snapping more webs also steadies the ones already placed."""
        if self._edit is None or self._last_raw is None:
            return
        from src import layout
        key = layout.frame_key(self._last_raw)
        if key != self._edit["obs_key"]:      # a run pushed a newer frame since the last read
            obs = self._observe_frame()
            if obs is None:
                return
            self._edit["obs"], self._edit["obs_key"] = obs, key
        draft = self._edit["draft"]
        hit, new = draft.snap_frame(self._edit["obs"], key)
        self._draw_layout()
        left = int((~(draft.seen | draft.pinned)).sum())
        note = "" if new else " (this frame was already counted, nothing moved)"
        self._append_log(f"layout: {hit} slots sit on a node in this frame{note}; "
                         + (f"{left} not placed yet: drag them, or snap again on another web"
                            if left else "all slots placed"))

    def _refresh_node_size(self):
        self.node_size_label.configure(text=f"{self._edit['draft'].node_radius:.1f}")

    def _layout_node_size(self, step):
        if self._edit is None:
            return
        from src import detect
        d = self._edit["draft"]
        lo, hi = detect.NODE_RADIUS_RANGE
        d.node_radius = min(hi, max(lo, d.node_radius + step))
        self._refresh_node_size()
        self._move_slot_items(range(len(d.table)))

    def _layout_apply(self):
        if self._edit is None:
            return
        if self._run_active():
            self._append_log("layout: stop the run first, then Apply")
            return
        from src import detect
        d = self._edit["draft"]
        try:
            detect.save_layout(d.table, d.node_radius)
        except Exception as e:
            self._append_log(f"layout: couldn't save: {type(e).__name__}: {e}")
            return
        self._append_log(f"layout: saved to {detect.USR_LAYOUT}. the next scan uses it")
        self._close_layout_editor()

    def _layout_reset(self):
        """drop the user's saved table and reload the editor with the built-in one."""
        if self._edit is None:
            return
        if self._run_active():
            self._append_log("layout: stop the run first, then Reset")
            return
        from src import detect, layout
        had = detect.reset_layout()
        slots, radius, _ = detect.get_layout()
        self._edit["draft"] = layout.LayoutDraft(slots, radius)
        self._refresh_node_size()
        self._draw_layout()
        self._append_log("layout: back to the built-in table" + ("" if had else " (no custom one was saved)"))

    # maintenance actions
    def _open(self, path):
        path.mkdir(parents=True, exist_ok=True)
        try:
            os.startfile(str(path))  # windows
        except Exception as e:
            self._append_log(f"could not open {path}: {e}")

    def _clear_cache(self):
        """delete the regenerable match-template cache (*.npy ncc/embed banks + *.npz ring template)
        and drop the in-memory thumbnails. the dedicated template dir holds only disposable files, so
        the sprites, index, labels, and trained model (all in the data dir proper) are untouched."""
        n = 0
        for pat in ("*.npy", "*.npz"):
            for p in paths.template_cache_dir().glob(pat):
                try:
                    p.unlink()
                    n += 1
                except OSError:
                    pass
        if self.app.app_state.library is not None:
            self.app.app_state.library.clear_thumbnail_cache()
        self._append_log(f"cleared cache: {n} template file(s) + in-memory thumbnails")

    def _clear_debug(self):
        """delete saved debug images (*.png/*.jpg) in the debug dir. leaves any other files alone
        (in dev the debug dir is the repo .tmp/, which may hold unrelated notes)."""
        n = 0
        for pat in ("*.png", "*.jpg", "*.jpeg"):
            for p in paths.debug_dir().glob(pat):
                try:
                    p.unlink()
                    n += 1
                except OSError:
                    pass
        self._append_log(f"cleared {n} debug image(s) from {paths.debug_dir()}")

    def _show_ocr_regions(self):
        """grab a fresh screen frame to inspect the ocr read regions on (the diagnostic for the 16:9
        bp-misread class of bug); the render-time overlay draws the boxes. useful when idle, since a
        run already streams frames with the overlay on. guarded against a double click; _poll
        re-enables the button once the flag clears."""
        if self._grabbing_regions:
            return
        self.show_regions_var.set(True)  # main thread: make sure the overlay is on so the boxes show
        self._grabbing_regions = True
        self.ocr_regions_btn.configure(state="disabled", text="Grabbing…")
        threading.Thread(target=self._ocr_regions_worker, daemon=True).start()

    def _ocr_regions_worker(self):
        try:
            from src import capture  # deferred: capture pulls mss, only needed on click
            frame = capture.grab_bloodweb()
            self.push_frame(frame, frame)  # render overlays the ocr regions on top
            self.log(f"grabbed a {frame.shape[1]}x{frame.shape[0]} frame; ocr regions overlaid")
        except Exception as e:
            self.log(f"ocr region grab failed: {type(e).__name__}: {e}")
        finally:
            self._grabbing_regions = False  # _poll re-enables the button on the main thread

    def _run_selftest(self):
        """run the build self-test on a worker thread, teeing each result into the debug log.
        guarded against a double click; _poll re-enables the button once the flag clears."""
        if self._selftesting:
            return
        # the self-test runs its own offline loop, which resets detect's tuned gates; refuse while a
        # live run thread is alive so it can't stomp an in-flight run.
        loop = self.app.app_state.loop
        if loop is not None and getattr(loop, "thread", None) is not None and loop.thread.is_alive():
            self.log("self-test skipped: stop the current run first")
            return
        self._selftesting = True
        self.selftest_btn.configure(state="disabled", text="Testing…")
        self.log("=== build self-test ===")
        threading.Thread(target=self._selftest_worker, daemon=True).start()

    def _selftest_worker(self):
        try:
            from src import selftest   # deferred: pulls in detect/ocr/spender, only needed on click
            results = selftest.run_all(progress=lambda r: self.log(selftest.format_line(r)))
            p, w, f, s = selftest.summary(results)
            self.log(f"=== self-test: {p} passed, {w} warnings, {f} failed, {s} skipped ===")
        except Exception as e:
            self.log(f"self-test crashed: {type(e).__name__}: {e}")
        finally:
            self._selftesting = False  # _poll re-enables the button on the main thread

    def _run_scraper(self):
        if self._scraping:
            return
        self._scraping = True
        self.scrape_btn.configure(state="disabled", text="Scraping…")
        force = bool(self.force_var.get())
        self.log(f"scrape started (force={force}); this can take a few minutes…")
        threading.Thread(target=self._scrape_worker, args=(force,), daemon=True).start()

    def _scrape_worker(self, force):
        try:
            from src import scraper   # deferred: see the note by the imports
            categories = sorted(set(scraper.PREFIXES.values()))
            # log one line per stage change (not per icon) so the log shows progress without flooding
            last = {"stage": None}

            def on_progress(stage, cur=None, tot=None):
                if stage != last["stage"]:
                    last["stage"] = stage
                    self.log(f"  {stage}" + (f" ({tot} items)" if tot else "…"))

            index, skipped = scraper.scrape(
                categories, scraper.DEFAULT_OUT, scraper.DEFAULT_INDEX, force=force,
                progress=on_progress)
            self.log(f"scrape done: {len(index)} icons indexed"
                     + (f", {len(skipped)} skipped" if skipped else ""))
            # the index changed: drop the template caches (disk + detect's in-memory bank),
            # thumbnails, and the loaded library so they rebuild.
            from src import detect  # deferred like the rest of this screen's src imports
            for pat in ("*.npy", "*.npz"):
                for p in paths.template_cache_dir().glob(pat):
                    try:
                        p.unlink()
                    except OSError:
                        pass
            detect.reset_library_caches()
            if self.app.app_state.library is not None:
                self.app.app_state.library.clear_thumbnail_cache()
            self.app.app_state.library = None
            self.log("caches invalidated; library reloads on next use")
        except Exception as e:
            self.log(f"scrape failed: {type(e).__name__}: {e}")
        finally:
            self._scraping = False  # _poll re-enables the button on the main thread

"""run / monitor screen: start/pause + stop, status, dry-run + simulator toggles, live log.

mirrors the global hotkeys with on-screen buttons (both flip the same spender.Switch). on launch the
automation is idle and touches nothing until Start. the safe demo path is the offline simulator (no
game needed); a live, non-dry run is the only mode that actually clicks. the log pane shows the loop's
[dry-run] lines, teed from stdout via the controller's queue.
"""

import queue
import threading
import webbrowser

import customtkinter as ctk

from .. import theme
from ..library import Library
from ..run_controller import RunController

GITHUB_URL = "https://github.com/b-pardi/DBD-BP-Priority-Auto-Spender"


class RunScreen(ctk.CTkFrame):
    def __init__(self, master, app):
        super().__init__(master)
        self.app = app
        self.controller = None
        self.log_queue = queue.Queue()
        self._selftesting = False   # a build self-test is running on a worker thread

        self.grid_rowconfigure(2, weight=1)
        self.grid_columnconfigure(0, weight=1)

        keys = app.app_state.config or {}
        self._start_key = keys.get("start_key", "f7")
        self._kill_key = keys.get("kill_key", "f8")

        head = ctk.CTkFrame(self, fg_color="transparent")
        head.grid(row=0, column=0, sticky="ew", padx=theme.PAD, pady=theme.PAD)
        ctk.CTkLabel(head, text="Run", font=theme.FONT_TITLE).pack(side="left")
        # a soft ask, not a nag: the github page is also where updates and fixes land.
        follow = ctk.CTkLabel(
            head, text="enjoying it? ★ follow the project on GitHub",
            font=("Segoe UI", 11, "underline"), text_color=theme.ACCENT_BRIGHT, cursor="hand2")
        follow.pack(side="right")
        follow.bind("<Button-1>", lambda e: webbrowser.open(GITHUB_URL))

        bar = ctk.CTkFrame(self)
        bar.grid(row=1, column=0, sticky="ew", padx=theme.PAD, pady=theme.PAD)
        # start is the app's one primary action, so it gets the ember accent; stop is destructive,
        # so it gets the only other tinted button in the app (see theme). both carry their global
        # hotkey in the label, so nobody has to dig through settings to learn the keys.
        self.start_btn = ctk.CTkButton(bar, text=f"Start ({self._start_key})", width=130,
                                       fg_color=theme.ACCENT,
                                       hover_color=theme.ACCENT_HOVER, command=self._start)
        self.start_btn.pack(side="left", padx=theme.PAD, pady=theme.PAD)
        self.stop_btn = ctk.CTkButton(bar, text=f"Stop ({self._kill_key})", width=110,
                                      fg_color=theme.DANGER,
                                      hover_color=theme.DANGER_HOVER,
                                      command=self._stop)
        self.stop_btn.pack(side="left", padx=(0, theme.PAD), pady=theme.PAD)
        self.status = ctk.CTkLabel(bar, text="Idle", font=theme.FONT_BODY)
        self.status.pack(side="left", padx=theme.PAD)
        # a debug-only smoke test of the build itself (imports, model/tesseract/library load, detection
        # + ocr on bundled fixtures, an offline loop): so a fresh build can be sanity-checked before a
        # release, and a user can narrow down "is it the build or my setup" when reporting a problem.
        # packed/unpacked by _refresh_test_btn on the debug toggle, like the app's Debug nav button.
        self.test_btn = ctk.CTkButton(bar, text="🧪 Test build", width=120,
                                      command=self._run_selftest)

        self.sim_var = ctk.BooleanVar(value=False)  # off by default: real (non-simulator) run
        self.sim_chk = ctk.CTkCheckBox(bar, text="Use simulator", variable=self.sim_var,
                                       command=self._sync_toggles)
        self.sim_chk.pack(side="right", padx=theme.PAD)
        self.dry_var = ctk.BooleanVar(value=bool((app.app_state.config or {}).get("dry_run", False)))
        self.dry_chk = ctk.CTkCheckBox(bar, text="Dry run (no clicks)", variable=self.dry_var,
                                       command=self._refresh_mode_note)
        self.dry_chk.pack(side="right", padx=theme.PAD)
        self.debug_var = ctk.BooleanVar(value=bool((app.app_state.config or {}).get("debug", False)))
        self.debug_chk = ctk.CTkCheckBox(bar, text="Debugging", variable=self.debug_var,
                                         command=self._on_debug_toggle)
        self.debug_chk.pack(side="right", padx=theme.PAD)
        # loud, always-visible read of whether this run will actually touch the game: sits between the
        # start/stop group and the toggles it describes, and flips color the moment dry-run/sim change.
        self.mode_note = ctk.CTkLabel(bar, text="", font=("Segoe UI", 12, "bold"))
        self.mode_note.pack(side="right", padx=theme.PAD * 2)
        self._sync_toggles()
        self._refresh_test_btn()

        ctk.CTkLabel(
            self, font=theme.FONT_SMALL, justify="left",
            text=(f"hotkeys work globally, even with the game focused: {self._start_key} "
                  f"starts / pauses / resumes, {self._kill_key} stops. "
                  "live (non-dry, non-sim) runs click in-game."),
        ).grid(row=3, column=0, sticky="w", padx=theme.PAD)

        self.logbox = ctk.CTkTextbox(self, font=theme.FONT_SMALL)
        self.logbox.grid(row=2, column=0, sticky="nsew", padx=theme.PAD, pady=theme.PAD)

        # arm the controller (and so the global hotkeys) at build time, not on the first Start
        # click: the start hotkey now starts runs too, and it can't do that while unregistered.
        self._ensure_controller()
        self._shown = None   # the inputs _poll last drew the status widgets from (see _poll)
        self.after(150, self._poll)

    def _sync_toggles(self):
        # the simulator path is always dry, so pin + disable the dry-run box while sim is on.
        if self.sim_var.get():
            self.dry_var.set(True)
            self.dry_chk.configure(state="disabled")
        else:
            self.dry_chk.configure(state="normal")
        self._refresh_mode_note()

    def _refresh_mode_note(self):
        """flip the bar's mode note between the safe states (nothing is bought) and a live warning,
        so it's never a surprise which mode Start will run in. sim implies dry, so it's checked first."""
        if self.sim_var.get():
            text, color = "SIMULATOR — nothing is clicked or bought", theme.ACCENT_BRIGHT
        elif self.dry_var.get():
            text, color = "DRY RUN — nothing is clicked or bought", theme.ACCENT_BRIGHT
        else:
            text, color = "⚠ LIVE — will click and spend in-game", theme.DANGER_HOVER
        self.mode_note.configure(text=text, text_color=color)

    def _on_debug_toggle(self):
        # write through immediately (like Settings' toggle) so the Debug nav button appears right
        # away, even mid-run, without having to leave this screen.
        if self.app.app_state.config is not None:
            self.app.app_state.config["debug"] = bool(self.debug_var.get())
        self.app.refresh_nav()
        self._refresh_test_btn()

    def _refresh_test_btn(self):
        # the build self-test is a debugging aid, so it rides the same gate as the Debug screen: shown
        # only while debugging is on. re-pack appends it after the status label on the left group.
        if self.debug_var.get():
            if not self.test_btn.winfo_manager():
                self.test_btn.pack(side="left", padx=theme.PAD, pady=theme.PAD)
        elif self.test_btn.winfo_manager():
            self.test_btn.pack_forget()

    def on_show(self):
        # picks up a debug change made on the Settings screen since this screen was built.
        self.debug_var.set(bool((self.app.app_state.config or {}).get("debug", False)))
        self._refresh_test_btn()

    def _ensure_controller(self):
        if self.app.app_state.library is None:
            self.app.app_state.library = Library()
        if self.controller is None:
            debug_screen = self.app.screens.get("debug")
            frame_sink = debug_screen.push_frame if debug_screen is not None else None
            status_sink = debug_screen.push_status if debug_screen is not None else None
            self.controller = RunController(
                self.app.app_state.library.rows, self.log_queue, self.app.app_state.config or {},
                frame_sink=frame_sink, status_sink=status_sink)
            self.app.app_state.loop = self.controller  # so window-close stops the thread
        else:
            # a re-scrape rebinds library.rows to a fresh list (Library.reload); the controller holds
            # the reference it was built with, so a session spanning a re-scrape would keep matching
            # against the OLD library for the rest of the run (the 2026-07-16 stale-bank incident).
            # re-point it every start; the running loop keeps the rows it launched with.
            self.controller.rows = self.app.app_state.library.rows
        return self.controller

    def _start(self):
        cfg = self.app.app_state.config or {}
        cfg["dry_run"] = bool(self.dry_var.get())  # reflect the toggle into the config the loop reads
        self._ensure_controller().start(cfg, sim=self.sim_var.get(), dry_run=self.dry_var.get())

    def _stop(self):
        if self.controller is not None:
            self.controller.stop()

    def _run_selftest(self):
        """run the build self-test on a worker thread, teeing each result into the run log (the same
        queue the run loop uses). guarded so a second click while one is running is a no-op; the button
        is re-enabled by _poll once the flag clears (tk is main-thread only)."""
        if self._selftesting:
            return
        self._selftesting = True
        self.test_btn.configure(state="disabled", text="Testing…")
        self.log_queue.put("=== build self-test ===")
        threading.Thread(target=self._selftest_worker, daemon=True).start()

    def _selftest_worker(self):
        try:
            from src import selftest   # deferred: pulls in detect/ocr/spender, only needed on click
            results = selftest.run_all(progress=lambda r: self.log_queue.put(selftest.format_line(r)))
            p, w, f, s = selftest.summary(results)
            self.log_queue.put(f"=== self-test: {p} passed, {w} warnings, {f} failed, {s} skipped ===")
        except Exception as e:
            self.log_queue.put(f"self-test crashed: {type(e).__name__}: {e}")
        finally:
            self._selftesting = False  # _poll re-enables the button on the main thread

    def _poll(self):
        try:
            while True:
                line = self.log_queue.get_nowait()
                self.logbox.insert("end", line + "\n")
                self.logbox.see("end")
        except queue.Empty:
            pass

        # the start hotkey as a start button: pressed with no run thread alive (fresh launch, or a
        # finished/stopped run) it spawns a run with the current toggles, exactly like clicking
        # Start — so you can set up, tab into the game, and start from there. with a thread alive
        # the switch toggle has already handled pause/resume, so the event is just dropped.
        if self.controller is not None and self.controller.hotkey_start.is_set():
            self.controller.hotkey_start.clear()
            if not (self.controller.thread and self.controller.thread.is_alive()):
                self._start()

        state = self.controller.state() if self.controller else "Idle"
        active = (self.controller is not None and self.controller.thread is not None
                  and self.controller.thread.is_alive())
        # everything below only restates the widgets from these inputs, so skip it while none of them
        # has changed. a ctk configure() redraws the widget even when handed the value it already
        # has, and six of them every tick was ~17ms of the ui thread every 150ms, for the whole life
        # of the app: a steady hitch in window drags, scrolling and typing on every screen.
        shown = (state, active, self._selftesting, bool(self.sim_var.get()), bool(self.dry_var.get()),
                 self._start_key)
        if shown == self._shown:
            self.after(150, self._poll)
            return
        self._shown = shown
        self.status.configure(text=state)
        self.start_btn.configure(
            text={"Idle": "Start", "Running": "Pause", "Paused": "Resume"}[state]
                 + f" ({self._start_key})")
        # lock the mode toggles while a run thread is active so they can't change mid-run.
        if active:
            self.sim_chk.configure(state="disabled")
            self.dry_chk.configure(state="disabled")
        else:
            self.sim_chk.configure(state="normal")
            self._sync_toggles()  # restores dry_chk per the sim setting
        # self-test button: "Testing…" while its own worker runs, disabled during a live run (its
        # offline run resets detect's tuned gates, so it must not fire mid-run), else ready.
        if self._selftesting:
            self.test_btn.configure(state="disabled", text="Testing…")
        else:
            self.test_btn.configure(state=("disabled" if active else "normal"), text="🧪 Test build")
        self.after(150, self._poll)

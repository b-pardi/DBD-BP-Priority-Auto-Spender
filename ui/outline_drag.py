"""move and resize the main window as an outline instead of with live contents (windows only).

the window owns a couple of thousand native child windows (every tk widget is one), and windows'
cost to move a window grows with that count, so a live drag stutters, worst while the game is
running. with "show window contents while dragging" off, windows drags a rectangle and moves or
resizes the real window once on release, which costs nothing per step.

that switch is system-wide, so it is turned off only for the length of our own move or resize:
windows reads it when the operation starts, and the WM_SYSCOMMAND (SC_MOVE / SC_SIZE) that starts
one does not return until it ends, so the hook flips it off, lets it run, and turns it back on.
nothing is written to the user's profile and no settings-change broadcast is sent. if the user
already has it off we leave it alone.

a process killed mid-drag would leave the live setting off while the user's saved choice still says
on. install() repairs exactly that case on the next launch (see _repair_after_kill).

tk does not expose window messages, so this subclasses the toplevel's wrapper window through
ctypes. everything is best-effort: any failure leaves the window dragging the normal way.
"""

import atexit
import ctypes
import sys
from ctypes import wintypes

WM_SYSCOMMAND = 0x0112
SC_SIZE = 0xF000
SC_MOVE = 0xF010
GWLP_WNDPROC = -4
SPI_SETDRAGFULLWINDOWS = 0x0025
SPI_GETDRAGFULLWINDOWS = 0x0026
WRAPPER_CLASS = "TkTopLevel"  # tk's class for a toplevel's outer (title bar) window

_user32 = None
_thunk = None   # the one WNDPROC callback; module-level so it is never garbage collected
_hooked = {}    # wrapper hwnd -> the window procedure we replaced


def _load():
    """our own user32 handle, so the prototypes set here never leak into ctypes.windll.user32."""
    global _user32
    if _user32 is not None:
        return _user32
    u = ctypes.WinDLL("user32", use_last_error=True)
    lresult = ctypes.c_ssize_t
    # 32-bit user32 has no SetWindowLongPtrW export; there the plain Long calls are pointer-sized.
    u.set_proc = getattr(u, "SetWindowLongPtrW", None) or u.SetWindowLongW
    u.get_proc = getattr(u, "GetWindowLongPtrW", None) or u.GetWindowLongW
    u.set_proc.argtypes = [wintypes.HWND, ctypes.c_int, ctypes.c_void_p]
    u.set_proc.restype = ctypes.c_void_p
    u.get_proc.argtypes = [wintypes.HWND, ctypes.c_int]
    u.get_proc.restype = ctypes.c_void_p
    u.CallWindowProcW.argtypes = [ctypes.c_void_p, wintypes.HWND, wintypes.UINT,
                                  wintypes.WPARAM, wintypes.LPARAM]
    u.CallWindowProcW.restype = lresult
    u.SystemParametersInfoW.argtypes = [wintypes.UINT, wintypes.UINT, ctypes.c_void_p, wintypes.UINT]
    u.SystemParametersInfoW.restype = wintypes.BOOL
    u.GetClassNameW.argtypes = [wintypes.HWND, wintypes.LPWSTR, ctypes.c_int]
    u.GetClassNameW.restype = ctypes.c_int
    u.IsWindow.argtypes = [wintypes.HWND]
    u.IsWindow.restype = wintypes.BOOL
    u.WNDPROC = ctypes.WINFUNCTYPE(lresult, wintypes.HWND, wintypes.UINT,
                                   wintypes.WPARAM, wintypes.LPARAM)
    _user32 = u
    return u


def full_drag_enabled():
    """the live "show window contents while dragging" setting (True when it can't be read)."""
    val = wintypes.BOOL(1)
    if not _load().SystemParametersInfoW(SPI_GETDRAGFULLWINDOWS, 0, ctypes.byref(val), 0):
        return True
    return bool(val.value)


def set_full_drag(on):
    """flip the setting for this session only: fWinIni=0 means no profile write and no broadcast."""
    return bool(_load().SystemParametersInfoW(SPI_SETDRAGFULLWINDOWS, 1 if on else 0, None, 0))


def _wndproc(hwnd, msg, wparam, lparam):
    old = _hooked.get(hwnd)
    if old is None:
        return 0  # unreachable in practice: we only ever point hooked windows here
    call = _user32.CallWindowProcW
    # low 4 bits of wparam carry the hit-test code (the caption for a title-bar drag, which edge
    # or corner for a resize)
    if msg == WM_SYSCOMMAND and (wparam & 0xFFF0) in (SC_MOVE, SC_SIZE) and full_drag_enabled():
        if set_full_drag(False):
            try:
                return call(old, hwnd, msg, wparam, lparam)  # blocks until the move/resize ends
            finally:
                set_full_drag(True)
    return call(old, hwnd, msg, wparam, lparam)


def _saved_full_drag():
    """the user's saved choice for the setting (what the windows dialog writes), None if unreadable.
    we never write it, so it still says what the user picked even if a killed run left the live
    setting off."""
    try:
        import winreg
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, r"Control Panel\Desktop") as key:
            val, _ = winreg.QueryValueEx(key, "DragFullWindows")
        return str(val).strip() not in ("", "0")
    except Exception:
        return None


def _repair_after_kill():
    """if the saved choice is on but the live setting is off, a run of ours died mid-drag (or
    something else flipped it for this session only): turn it back on. a user who chose off has
    both off, and is left alone."""
    if _saved_full_drag() is True and not full_drag_enabled():
        set_full_drag(True)


def _wrapper_hwnd(root):
    """the toplevel's wrapper hwnd, or None while it doesn't exist yet (before the first map
    `wm frame` answers with the inner window, which never sees the title-bar messages)."""
    u = _load()
    hwnd = int(root.wm_frame(), 16)
    buf = ctypes.create_unicode_buffer(64)
    u.GetClassNameW(hwnd, buf, len(buf))
    return hwnd if buf.value == WRAPPER_CLASS else None


def _unhook(hwnd):
    """put the original procedure back, unless someone subclassed the window after us (then ours
    has to stay in the chain; it stays valid because the thunk is never freed)."""
    old = _hooked.get(hwnd)
    if old is None:
        return
    u = _user32
    ours = ctypes.cast(_thunk, ctypes.c_void_p).value
    if u.IsWindow(hwnd) and u.get_proc(hwnd, GWLP_WNDPROC) == ours:
        u.set_proc(hwnd, GWLP_WNDPROC, old)
        del _hooked[hwnd]


def _unhook_all():
    for hwnd in list(_hooked):
        _unhook(hwnd)


def install(root, _tries=50):
    """make `root` (a tk/ctk toplevel) move and resize as an outline. safe to call before the window is
    mapped: it retries until the wrapper window exists. returns True once the hook is in."""
    global _thunk
    if sys.platform != "win32":
        return False
    try:
        u = _load()
        hwnd = _wrapper_hwnd(root)
        if hwnd is None:
            if _tries > 0:
                root.after(100, lambda: root.winfo_exists() and install(root, _tries - 1))
            return False
        if hwnd in _hooked:
            return True
        if _thunk is None:
            _repair_after_kill()  # once per process, before our first hook can flip anything
            _thunk = u.WNDPROC(_wndproc)
            atexit.register(_unhook_all)  # never leave a window calling into a finalized python
        old = u.get_proc(hwnd, GWLP_WNDPROC)
        if not old:
            return False
        _hooked[hwnd] = old  # before the swap: messages can arrive the moment it is in
        if not u.set_proc(hwnd, GWLP_WNDPROC, ctypes.cast(_thunk, ctypes.c_void_p).value):
            del _hooked[hwnd]
            return False

        def on_destroy(event, hwnd=hwnd):
            if event.widget is root:
                _unhook(hwnd)  # <Destroy> fires before tk destroys the wrapper

        root.bind("<Destroy>", on_destroy, add="+")
        return True
    except Exception:
        return False

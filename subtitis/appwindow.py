"""VAJB appwindow 1.1 - the app's own window (WebView2 through pywebview) instead of Edge --app (P3).

Why: Edge --app closes on X at once (no "Save changes?"), the launcher has to find its window by title,
and Edge options (mini menu, writing assistant) are undocumented. Our own window can stop X and ask,
hide to the tray, and has no Edge menus (default context menu and browser keys are off).

    import appwindow
    if appwindow.available():                     # pywebview + WebView2 runtime; else keep Edge --app
        appwindow.run(url, title, icon, DATA / "webview", hidden=False, closing=on_closing)   # main thread, blocks
    appwindow.show() / hide() / visible() / destroy() / js("code")    # from any thread

closing() runs on the window's thread when X is pressed: return False to keep the window open.
It must not call show/hide/js itself (they wait for that same thread): start a thread for that.
"""
import threading

try:
    import applog
except ImportError:                 # the app keeps its modules in a package (kn/, k3d/)
    from . import applog

log = applog.get("window")
_win = None
_visible = False
_shown_once = False


def available() -> bool:
    """pywebview is installed and the WebView2 (Edge Chromium) runtime is there; never the old IE engine."""
    try:
        import webview  # noqa: F401
        from webview.platforms import winforms
        ok = bool(getattr(winforms, "is_chromium", False))
        if not ok:
            log.warning("WebView2 runtime not found: Edge --app window")
        return ok
    except Exception as e:
        log.warning("own window not available (%s): Edge --app window", e)
        return False


def run(url: str, title: str, icon, storage, hidden: bool = False, closing=None):
    """Creates the window and runs its loop on this (main) thread until the window is destroyed."""
    global _win, _visible, _shown_once
    import webview
    _win = webview.create_window(title, url, hidden=hidden, maximized=not hidden, text_select=True,
                                 min_size=(640, 480), background_color="#121316")
    _visible = _shown_once = not hidden

    def on_closing():
        global _visible
        if closing is not None and closing() is False:
            return False
        _visible = False
        return True

    _win.events.closing += on_closing
    webview.start(gui="edgechromium", private_mode=False, storage_path=str(storage), icon=str(icon))
    log.info("window loop ended")


def show():
    global _visible, _shown_once
    if not _win:
        return False
    _win.show()
    if not _shown_once:
        _win.maximize()
        _shown_once = True
    _visible = True
    return True


def hide():
    global _visible
    if _win:
        _win.hide()
        _visible = False


def visible() -> bool:
    return bool(_win) and _visible


def destroy():
    global _visible
    if _win:
        _visible = False
        try:
            _win.destroy()
        except Exception as e:
            log.warning("destroy: %s", e)


def js(code: str):
    """Runs JavaScript in the window without waiting for it (safe from any thread)."""
    if _win:
        threading.Thread(target=lambda: _win.evaluate_js(code), name="window-js", daemon=True).start()

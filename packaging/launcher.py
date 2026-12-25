"""Entry point of the frozen MR Studio app (PyInstaller) -- also works from source.

    MRStudio                      start the app (same options as run_app.py: --robot, --tab, --screenshot ...)
    MRStudio "mrstudio://open?tab=MobileTab&robot=..."
                                  open a Knowledge Map link (Windows passes the clicked URL as the argument;
                                  macOS sends it as an open-URL event instead); same as --open URL
    MRStudio --self-test [--report FILE]
                                  headless smoke test of the *bundle*: every library imports, Pinocchio and
                                  Modern Robotics agree on the UR5 dynamics, the Corke DH models and the
                                  bundled URDFs load, equations render, ffmpeg encodes and re-reads a short
                                  H.264 MP4, every tab imports; with a bundled Knowledge Map (MRSTUDIO_BUNDLE_KMAP
                                  build): Qt WebEngine imports, index.html and pyodide/pyodide.js are served by the
                                  kmap: scheme handler, no x_*.js / instructor content.
                                  Exit code 0 = OK. Used by the build scripts and CI after freezing.
    MRStudio --validate [--report FILE]
                                  run the full cross-validation suite (the Validation tab) headless.

A windowed app on Windows has no console (sys.stdout is None); output then goes to the --report file
and to the log file (`_log_file`: ~/Library/Logs/MR Studio/mrstudio.log on macOS,
%LOCALAPPDATA%\\MR Studio\\mrstudio.log on Windows). Native crashes (faulthandler) are written there too.
"""
from __future__ import annotations

import os
import sys
import time
import traceback

FROZEN = bool(getattr(sys, "frozen", False))
HERE = os.path.dirname(os.path.abspath(__file__))
if not FROZEN:  # running from source: make `mrstudio` and `bundle_config` importable
    sys.path.insert(0, os.path.dirname(HERE))
    sys.path.insert(0, HERE)


def _log_file() -> str:
    """Path of the app's log file. The app's own `log_path()` is preferred so that both write to one file;
    the fallback repeats its rule (macOS ~/Library/Logs/MR Studio, Windows %LOCALAPPDATA%\\MR Studio)."""
    try:
        from mrstudio.gui.app import log_path
        return str(log_path())
    except ImportError:
        pass
    if sys.platform == "darwin":
        base = os.path.join(os.path.expanduser("~"), "Library", "Logs", "MR Studio")
    elif sys.platform == "win32":
        base = os.path.join(os.environ.get("LOCALAPPDATA") or os.path.expanduser("~"), "MR Studio")
    else:
        base = os.path.join(os.environ.get("XDG_STATE_HOME") or os.path.join(os.path.expanduser("~"), ".local", "state"),
                            "MR Studio")
    return os.path.join(base, "mrstudio.log")


_LOG = None   # keeps the log file open for the whole run (faulthandler needs a live file object)


def _open_log():
    global _LOG
    if _LOG is None:
        try:
            path = _log_file()
            os.makedirs(os.path.dirname(path), exist_ok=True)
            _LOG = open(path, "a", encoding="utf-8", buffering=1)
        except OSError:
            _LOG = open(os.devnull, "w")
    return _LOG


def _ensure_streams() -> None:
    """GUI builds have no stdout/stderr; some libraries call sys.stderr.write directly. A frozen app also sends
    native crashes (segfaults in Qt/OpenGL) to the log file with a Python traceback."""
    if FROZEN:
        import faulthandler
        try:
            faulthandler.enable(file=_open_log(), all_threads=True)
        except (OSError, RuntimeError, ValueError):
            pass
    # A Windows console is cp1252: one "→" in a check name would raise UnicodeEncodeError mid-report.
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(errors="replace")
        except (AttributeError, ValueError):
            pass
    if sys.stdout is not None and sys.stderr is not None:
        return
    log = _open_log()
    if sys.stdout is None:
        sys.stdout = log
    if sys.stderr is None:
        sys.stderr = log


class _Report:
    def __init__(self, path: str | None):
        self.path, self.lines, self.failed = path, [], 0

    def __call__(self, ok: bool, name: str, detail: str = "") -> None:
        line = f"{'PASS' if ok else 'FAIL'}  {name}" + (f"  --  {detail}" if detail else "")
        self.failed += 0 if ok else 1
        self.lines.append(line)
        print(line, flush=True)

    def note(self, text: str) -> None:
        self.lines.append(text)
        print(text, flush=True)

    def close(self) -> int:
        self.note(f"{'OK' if not self.failed else 'FAILED'}: {self.failed} failure(s)")
        if self.path:
            with open(self.path, "w", encoding="utf-8") as f:
                f.write("\n".join(self.lines) + "\n")
        return 1 if self.failed else 0


def _step(rep: _Report, name: str, fn) -> object:
    try:
        out = fn()
        rep(True, name, "" if out is None else str(out))
        return out
    except Exception as e:  # noqa: BLE001 -- the point is to report anything
        rep(False, name, f"{type(e).__name__}: {e}")
        rep.note(traceback.format_exc())
        return None


def kmap_checks(rep: _Report, root, edition: str = "student") -> None:
    """Self-test of a bundled Knowledge Map in ``root`` (only run when the build has one)."""
    import importlib
    try:
        import bundle_config as cfg
        mods = cfg.KMAP_SELF_TEST_IMPORTS
    except ImportError:  # pragma: no cover
        mods = ["PySide6.QtWebEngineCore", "PySide6.QtWebEngineWidgets"]
    rep.note(f"Knowledge Map bundled: {root}")
    for m in mods:
        _step(rep, f"import {m}", lambda m=m: getattr(importlib.import_module(m), "__version__", None))

    def _index():
        p = os.path.join(str(root), "index.html")
        if not os.path.isfile(p):
            raise FileNotFoundError(p)
        return f"{os.path.getsize(p) / 1e6:.1f} MB"
    _step(rep, "Knowledge Map: index.html present", _index)

    def _helper():
        """The page itself is drawn by Qt's helper process; without it the map tab stays empty (macOS app bundle)."""
        if sys.platform != "darwin" or not getattr(sys, "frozen", False):
            return "not a macOS app bundle: nothing to check"
        p = os.environ.get("QTWEBENGINEPROCESS_PATH", "")
        if not (os.path.isfile(p) and os.access(p, os.X_OK)):
            raise FileNotFoundError(p or "QtWebEngineProcess is not in the app's QtWebEngineCore.framework")
        for v in ("QTWEBENGINE_RESOURCES_PATH", "QTWEBENGINE_LOCALES_PATH"):
            if not os.path.isdir(os.environ.get(v, "")):
                raise FileNotFoundError(f"{v}: {os.environ.get(v) or 'not set'}")
        return "helper process, resources and locales found"
    _step(rep, "Knowledge Map: Qt WebEngine helper process", _helper)

    def _served():
        from mrstudio.gui.kmap_view import serve_check
        out = []
        for rel, mime in (("index.html", "text/html"), ("pyodide/pyodide.js", "text/javascript")):
            job = serve_check(root, rel)
            if job.error is not None or not job.data or job.mime != mime:
                raise AssertionError(f"kmap://map/{rel}: error={job.error} mime={job.mime} bytes={len(job.data or b'')}")
            out.append(f"{rel} {len(job.data)} B")
        if serve_check(root, "../index.html").data:      # refused: an error, or an empty finished body (no content)
            raise AssertionError("kmap://map/../index.html was served (path traversal)")
        return "; ".join(out)
    _step(rep, "Knowledge Map: kmap: scheme handler serves index.html and pyodide/pyodide.js", _served)

    def _clean():
        from mrstudio.kmap_links import content_problems
        bad = content_problems(root, edition)
        if bad:
            raise AssertionError("; ".join(bad[:5]))
        return f"no x_* file, no instructor folder, no symlink, edition {edition}"
    _step(rep, "Knowledge Map: no instructor content", _clean)


def self_test(report: str | None = None, tabs: bool = True) -> int:
    """Headless check that the bundle contains everything MR Studio needs. Returns an exit code."""
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    os.environ.setdefault("MPLBACKEND", "Agg")
    import importlib
    import platform

    rep = _Report(report)
    rep.note(f"MR Studio self-test -- Python {platform.python_version()} on {platform.platform()}"
             f" ({'frozen' if FROZEN else 'source'})")
    try:
        import bundle_config as cfg
        mods = cfg.SELF_TEST_IMPORTS
        dists = cfg.METADATA_DISTS
        optional = set(cfg.METADATA_OPTIONAL)
    except ImportError:  # pragma: no cover
        mods, dists, optional = ["modern_robotics", "pinocchio", "roboticstoolbox", "PySide6.QtWidgets"], [], set()

    for m in mods:
        _step(rep, f"import {m}", lambda m=m: getattr(importlib.import_module(m), "__version__", None))

    def _metadata():
        from importlib import metadata
        missing, absent_ok = [], []
        for d in dists:
            try:
                metadata.version(d)
            except metadata.PackageNotFoundError:
                (absent_ok if d in optional else missing).append(d)
        if missing:
            raise RuntimeError(f"no metadata for {missing} (About box would show '-')")
        return f"{len(dists) - len(absent_ok)} distributions" + (
            f"; not pip-installed (conda-forge): {absent_ok}" if absent_ok else "")
    _step(rep, "package metadata (About box, report)", _metadata)

    def _dynamics():
        import numpy as np
        from mrstudio.dynamics import DynamicsEngine
        from mrstudio.robots import get_robot
        r = get_robot("UR5 (6R industrial)")
        rng = np.random.default_rng(0)
        th, dth, ddth = (rng.uniform(-1, 1, r.n) for _ in range(3))
        a = DynamicsEngine(r, backend="pinocchio").inverse(th, dth, ddth)
        b = DynamicsEngine(r, backend="mr").inverse(th, dth, ddth)
        err = float(np.max(np.abs(np.asarray(a) - np.asarray(b))))
        if not err < 1e-9:
            raise AssertionError(f"|tau_pin - tau_mr| = {err:.2e}")
        return f"UR5 RNEA Pinocchio vs MR: {err:.1e}"
    _step(rep, "Pinocchio == Modern Robotics (UR5 inverse dynamics)", _dynamics)

    def _dh_models():
        from mrstudio.robots import get_robot
        names = ["PUMA 560 (from Corke DH)", "Franka Panda (7R redundant)"]
        return ", ".join(f"{get_robot(n).n} joints" for n in names)
    _step(rep, "Corke DH models (rtb-data meshes bundled)", _dh_models)

    def _urdfs():
        from mrstudio import urdf_import as U
        ex = U.example_urdfs()
        if not any("bundled" in k for k in ex):
            raise FileNotFoundError(f"bundled iiwa7.urdf missing (DATA_DIR={U.DATA_DIR})")
        r = U.from_urdf(next(p for k, p in ex.items() if "bundled" in k))
        return f"{len(ex)} example URDFs; iiwa7 -> {r.n} joints"
    _step(rep, "URDF import (bundled + rtb-data examples)", _urdfs)

    def _mathtext():
        from mrstudio.gui.theory import validate_all
        bad = validate_all([r"$$T(\theta) = e^{[\mathcal{S}_1]\theta_1} \cdots e^{[\mathcal{S}_n]\theta_n} M$$"])
        if bad:
            raise RuntimeError(bad)
    _step(rep, "theory-panel equations render (matplotlib mathtext)", _mathtext)

    def _ffmpeg():
        import imageio_ffmpeg
        exe = imageio_ffmpeg.get_ffmpeg_exe()
        if not os.path.isfile(exe):
            raise FileNotFoundError(exe)
        return os.path.basename(exe)
    _step(rep, "ffmpeg binary for MP4 recording", _ffmpeg)

    def _mp4():
        """Encode a short clip with the Record button's settings and read it back (ffmpeg really runs)."""
        import tempfile

        import imageio.v2 as iio
        import numpy as np
        from mrstudio.video import open_writer
        n, fps = 30, 30
        fd, path = tempfile.mkstemp(prefix="mrstudio_selftest_", suffix=".mp4")
        os.close(fd)
        try:
            writer = open_writer(path, fps)
            try:
                for i in range(n):
                    frame = np.zeros((64, 64, 3), np.uint8)
                    frame[:, : 2 * (i + 1)] = (255, 128, 0)   # a moving edge: every frame differs
                    writer.append_data(frame)
            finally:
                writer.close()
            reader = iio.get_reader(path)
            try:
                got_fps, got_n = reader.get_meta_data().get("fps"), reader.count_frames()
            finally:
                reader.close()
            if got_fps is None or abs(float(got_fps) - fps) > 1e-6 or got_n != n:
                raise AssertionError(f"wrote {n} frames @ {fps} fps, read back {got_n} frames @ {got_fps} fps")
            return f"{got_n} frames @ {float(got_fps):g} fps, {os.path.getsize(path) / 1024:.1f} kB"
        finally:
            try:
                os.remove(path)
            except OSError:
                pass
    _step(rep, "MP4 (H.264) round trip with the recorder's settings", _mp4)

    def _toppra():
        import numpy as np
        import toppra as ta
        import toppra.algorithm as algo
        import toppra.constraint as constraint
        path = ta.SplineInterpolator(np.linspace(0, 1, 3), np.array([[0.0, 0.0], [0.5, 0.3], [1.0, 0.0]]))
        vlim = np.array([[-1.0, 1.0], [-1.0, 1.0]])
        alim = np.array([[-2.0, 2.0], [-2.0, 2.0]])
        inst = algo.TOPPRA([constraint.JointVelocityConstraint(vlim),
                            constraint.JointAccelerationConstraint(alim)], path, solver_wrapper="seidel")
        traj = inst.compute_trajectory(0, 0)
        if traj is None or not traj.duration > 0:
            raise RuntimeError("toppra returned no trajectory")
        return f"duration {traj.duration:.2f} s"
    _step(rep, "toppra solve (tiny time-optimal path)", _toppra)

    def _sympy():
        import sympy as sp
        x = sp.symbols("x")
        d = sp.simplify(sp.diff(sp.sin(x) ** 2 + sp.cos(x) ** 2 + x ** 2, x))
        if d != 2 * x:
            raise AssertionError(f"d/dx = {d}")
        return str(d)
    _step(rep, "sympy expression (simplify, diff)", _sympy)

    def _scipy_ls():
        import numpy as np
        from scipy.optimize import least_squares
        sol = least_squares(lambda p: np.array([p[0] - 1.0, 10.0 * (p[1] - p[0] ** 2)]), [0.0, 0.0])
        if not np.allclose(sol.x, [1.0, 1.0], atol=1e-6):
            raise AssertionError(f"solution {sol.x}")
        return f"x = {np.round(sol.x, 6).tolist()}"
    _step(rep, "scipy.optimize.least_squares", _scipy_ls)

    if tabs:
        def _tabs():
            from PySide6 import QtWidgets
            QtWidgets.QApplication.instance() or QtWidgets.QApplication([sys.argv[0]])
            from mrstudio.gui.app import TABS
            ok, skipped = [], []
            for mod, cls in TABS:
                try:
                    m = importlib.import_module(mod)
                except ModuleNotFoundError as e:
                    if e.name == mod:   # the app skips tabs that are not written yet, so do we
                        skipped.append(mod.rsplit(".", 1)[-1])
                        continue
                    raise
                getattr(m, cls)
                ok.append(cls)
            return f"{len(ok)} tabs import" + (f"; not present: {skipped}" if skipped else "")
        _step(rep, "every tab module imports", _tabs)
    if FROZEN and sys.platform == "win32":
        _step(rep, "3-D view with software OpenGL (--software-gl)", _gl_check_in_own_process)
    try:
        from mrstudio.kmap_links import app_edition, bundled_kmap_dir
        kmap_root = bundled_kmap_dir()        # frozen builds made with MRSTUDIO_BUNDLE_KMAP only
    except Exception as e:  # noqa: BLE001
        rep(False, "Knowledge Map lookup", f"{type(e).__name__}: {e}")
        kmap_root = None
    if kmap_root is not None:
        kmap_checks(rep, kmap_root, app_edition())
    return rep.close()


def gl_check(report: str | None = None) -> int:
    """Draw a robot with software OpenGL on the real display platform and look at the picture (``--gl-check``)."""
    rep = _Report(report)

    def _draw():
        from PySide6 import QtCore, QtWidgets

        from mrstudio.gui import app as A
        A.use_software_gl()
        QtWidgets.QApplication.setAttribute(QtCore.Qt.AA_ShareOpenGLContexts)
        app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(sys.argv[:1])
        if not A.opengl_available():
            raise RuntimeError("no OpenGL context")
        lib = A.share_software_gl_with_pyopengl()
        if sys.platform == "win32" and not lib:
            raise RuntimeError("Qt did not load its software OpenGL library (opengl32sw.dll)")
        import warnings
        errors = []

        def warned(message, category, *_):       # pyqtgraph reports an item it could not draw as a warning
            if "Traceback" in str(message):
                errors.append(str(message).strip().splitlines()[-1])
        warnings.showwarning = warned
        warnings.simplefilter("always")
        sys.excepthook = lambda et, ev, tb: errors.append(f"{et.__name__}: {ev}")   # errors inside paintGL
        import numpy as np

        from mrstudio.gui.viewer import RobotGraphic, SceneView
        from mrstudio.robots import get_robot
        view = SceneView()
        view.setAttribute(QtCore.Qt.WA_DontShowOnScreen)
        view.resize(480, 360)
        robot = get_robot("UR5 (6R industrial)")
        RobotGraphic(view, robot).update(np.zeros(robot.n))
        view.show()
        end = time.monotonic() + 1.5
        while time.monotonic() < end:
            app.processEvents()
            time.sleep(0.02)
        img = view.grabFramebuffer()
        if errors:
            raise RuntimeError(errors[0])
        colours = {img.pixel(x, y) for x in range(0, img.width(), 3) for y in range(0, img.height(), 3)}
        if len(colours) < 20:
            raise RuntimeError(f"the 3-D view is empty ({len(colours)} colours)")
        return f"{img.width()}x{img.height()}, {len(colours)} colours" + (f", {os.path.basename(lib)}" if lib else "")
    _step(rep, "3-D view with software OpenGL", _draw)
    return rep.close()


def _gl_check_in_own_process() -> str:
    """The self-test itself runs without a display platform, so ``--gl-check`` gets a process of its own."""
    import subprocess
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        out = os.path.join(tmp, "gl.txt")
        cmd = [sys.executable] + ([] if FROZEN else [os.path.abspath(__file__)]) + ["--gl-check", "--report", out]
        env = {k: v for k, v in os.environ.items() if k not in ("QT_QPA_PLATFORM", "QT_OPENGL")}
        code = subprocess.run(cmd, env=env, timeout=180).returncode
        text = open(out, encoding="utf-8").read().strip() if os.path.isfile(out) else ""
    if code != 0:
        raise RuntimeError(f"exit code {code}: {text or 'the process crashed'}")
    return text.splitlines()[0].partition("  --  ")[2]


def validate(report: str | None = None) -> int:
    """Full cross-validation suite, headless."""
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    os.environ.setdefault("MPLBACKEND", "Agg")
    from mrstudio import validation as V
    rep = _Report(report)
    t0 = time.perf_counter()
    res = V.run_all()
    for c in res:
        if V.is_skipped(c):
            rep.note(f"SKIP  {c.name}")
        else:
            rep(bool(c.passed), c.name, f"error {V.fmt_err(c.error)} / tol {V.fmt_err(c.tol)}")
    rep.note(f"{V.summary(res)}  ({time.perf_counter() - t0:.1f} s)")
    return rep.close()


def _pop_option(argv: list[str], name: str, has_value: bool = False):
    if name not in argv:
        return None
    i = argv.index(name)
    val = argv[i + 1] if has_value and i + 1 < len(argv) else True
    del argv[i:i + (2 if has_value else 1)]
    return val


def _cli_exit(fn, report: str | None) -> None:
    """Run a headless mode and end the process. A non-daemon thread (a preload, a worker) must not keep a frozen
    app alive after an error: in CI that hung the Windows job until its 1 h limit."""
    try:
        code = fn(report)
    except BaseException:  # noqa: BLE001 -- report it, then exit non-zero
        traceback.print_exc()
        code = 2
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.flush()
        except Exception:  # noqa: BLE001
            pass
    os._exit(code)


def _webengine_paths() -> None:
    """macOS app bundle with the Knowledge Map: point Qt WebEngine at its helper process and resources (an explicit
    setting of the user is kept). They are in ``Frameworks/PySide6/Qt/lib/QtWebEngineCore.framework``; a build made
    through a linked ``.venv`` had them in ``Frameworks/QtWebEngineCore.framework`` only, where Qt does not look."""
    if sys.platform != "darwin" or not getattr(sys, "frozen", False):
        return
    frameworks = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(sys.executable))), "Frameworks")
    for sub in (("PySide6", "Qt", "lib"), ()):
        base = os.path.join(frameworks, *sub, "QtWebEngineCore.framework", "Versions", "A")
        helper = os.path.join(base, "Helpers", "QtWebEngineProcess.app", "Contents", "MacOS", "QtWebEngineProcess")
        if os.path.isfile(helper):
            break
    res = os.path.join(base, "Resources")
    if os.path.isfile(helper):
        os.environ.setdefault("QTWEBENGINEPROCESS_PATH", helper)
    if os.path.isdir(res):
        os.environ.setdefault("QTWEBENGINE_RESOURCES_PATH", res)
        if os.path.isdir(os.path.join(res, "qtwebengine_locales")):
            os.environ.setdefault("QTWEBENGINE_LOCALES_PATH", os.path.join(res, "qtwebengine_locales"))


def run(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    argv = [a for a in argv if not a.startswith("-psn_")]   # old macOS Finder launch argument
    # an mrstudio:// link (Windows URL handler "%1") goes through unchanged: gui.app.main takes it as `url`.
    # Started by a link, the link is the only argument: anything after it can only come from a link whose text
    # broke out of the quotes of "%1" (e.g. "--self-test --report <file>" or "--screenshot <dir>"), so drop it.
    if argv and argv[0].lower().startswith("mrstudio:"):
        argv = argv[:1]
    _ensure_streams()
    _webengine_paths()
    report = _pop_option(argv, "--report", has_value=True)
    report = report if isinstance(report, str) else None
    if _pop_option(argv, "--self-test"):
        _cli_exit(self_test, report)
    if _pop_option(argv, "--gl-check"):
        _cli_exit(gl_check, report)
    if _pop_option(argv, "--validate"):
        _cli_exit(validate, report)
    from mrstudio.gui.app import main
    return main(argv)


if __name__ == "__main__":
    import multiprocessing
    multiprocessing.freeze_support()
    sys.exit(run())

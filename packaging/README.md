# Building the MR Studio installers

This folder turns MR Studio into installers that need no Python:

| Platform | Result (in `packaging/dist/`) | What students do |
|---|---|---|
| macOS 14 or later (Apple Silicon) | `MR-Studio-2026.12.0-macOS-arm64.dmg` | open the .dmg and drag **MR Studio** onto **Applications** |
| Windows 10/11 (64-bit) | `MR-Studio-2026.12.0-Windows-x64-setup.exe` | double-click it: Next, Next, Finish (no administrator rights needed) |
| Windows, no install | `MR-Studio-2026.12.0-Windows-x64.zip` | unzip it and double-click `MRStudio\MRStudio.exe` |

PyInstaller freezes Python 3.11 and every library (Pinocchio, Robotics Toolbox, TOPP-RA, PySide6, …)
into one folder. You can only build an installer **on the platform it is for**, so you cannot make the
Windows installer on a Mac. Use GitHub Actions (option A) to get both without owning a PC.

---

## Option A: let GitHub build both installers (recommended)

1. Put the project in a GitHub repository (the folder is not a git repository yet):
   ```bash
   cd "$HOME/Documents/Edu/Lectures/Robotics/MR Studio Project/MR-Studio"
   git init && git add . && git commit -m "MR Studio"
   gh repo create mr-studio --private --source . --push   # or create the repo on github.com and `git push`
   ```
   The project's `.gitignore` keeps `.venv/` (2 GB), `__pycache__/` and the build output out of the repository.
   Check with `git status` before the first commit that `.venv` is not listed.
2. Each push runs `.github/workflows/build.yml` on a Windows and a macOS machine. It installs
   `requirements.txt` (on Windows, Pinocchio comes from conda-forge, see option C), runs the whole test suite, builds the app, runs the frozen app's
   `--self-test`, and makes the installers.
3. Open the repository on github.com, then **Actions**, then the latest run. Download **MR-Studio-Windows** and
   **MR-Studio-macOS** from the *Artifacts* box. Each is a zip that contains the installer and the self-test report.
4. Optional: `git tag v2026.12.0 && git push --tags` also attaches the installers to a GitHub *Release*
   page that you can give to students.

A run takes about 20–30 minutes. You can start one by hand with **Actions**, then **build installers**, then **Run workflow**.

## Option B: build the Mac installer on your Mac

From the project root (the `.venv` already has every requirement):

```bash
cd "$HOME/Documents/Edu/Lectures/Robotics/MR Studio Project/MR-Studio"
./packaging/build_macos.sh
```

The script:
1. installs PyInstaller into `.venv` (`pip install -r packaging/requirements-build.txt`);
2. runs `pytest` (add `--skip-tests` to save time);
3. runs `pyinstaller packaging/mrstudio.spec` and makes `packaging/dist/MR Studio.app`;
4. runs `MR Studio.app/Contents/MacOS/MRStudio --self-test` and stops if anything is missing;
5. wraps the app in `packaging/dist/MR-Studio-<version>-macOS-arm64.dmg`.

Try the app before you share it: `open "packaging/dist/MR Studio.app"`.

## Option C: build the Windows installer on a Windows PC

1. Install **Miniforge** (https://conda-forge.org/download/, the Windows x86_64 installer, "just me").
   Pinocchio is not on PyPI for Windows (the `pin` wheels exist only for macOS and Linux), so the Windows build
   gets Pinocchio from conda-forge and everything else from pip. Miniforge brings its own Python; python.org
   Python is not needed.
2. Optional, for the `setup.exe`: install **Inno Setup 6** (https://jrsoftware.org/isdl.php). Without it you
   only get the portable zip.
3. Copy the project folder to the PC (not the `.venv` folder, because a Mac venv does not work on Windows). Then,
   in a **Miniforge Prompt** (Start menu):
   ```powershell
   cd C:\path\to\MR-Studio
   powershell -ExecutionPolicy Bypass -File packaging\build_windows.ps1
   ```
   The first run creates the conda environment `.conda-env\` (Python 3.11 + `pinocchio=4.1.0` from conda-forge)
   and pip-installs the rest of `requirements.txt` (TOPP-RA is compiled from source there, which needs the
   "Desktop development with C++" workload of the free Visual Studio Build Tools). After that it does the
   same steps as the Mac script (tests, PyInstaller, self-test, zip, Inno Setup).

Options of both scripts: `--skip-tests` / `-SkipTests`, `--no-install` / `-NoInstall` (PyInstaller is
already installed), and `--locked` / `-Locked` (install the exact package versions of the tested Mac venv
from `requirements-lock.txt`). The Mac script also reads `PYTHON=/path/to/python`; the Windows script takes `-Python`.

---

## Checking a built app

```bash
"packaging/dist/MR Studio.app/Contents/MacOS/MRStudio" --self-test     # about 3 s, prints PASS/FAIL per item
"packaging/dist/MR Studio.app/Contents/MacOS/MRStudio" --validate      # the full Validation-tab suite
```
On Windows, use `packaging\dist\MRStudio\MRStudio.exe --self-test --report st.txt`. The exe has no
console, so read `st.txt`. Normal options also work: `--robot`, `--tab`, `--projector`, `--screenshot`.

`--self-test` checks the things a frozen app is most likely to lose:
* every library imports (Pinocchio and its C++ libraries, eigenpy, coal, the Robotics Toolbox, TOPP-RA, PySide6/OpenGL);
* Pinocchio and Modern Robotics give the same UR5 inverse dynamics;
* the Corke DH models load, because they need the rtb-data mesh folders;
* the bundled and example URDFs import;
* the theory-panel equations render;
* the ffmpeg binary for the Record button is present;
* every tab module imports;
* with a bundled Knowledge Map only: Qt WebEngine imports, `index.html` and `pyodide/pyodide.js` are served by the
  `kmap:` scheme handler, `../` is refused, and there is no `x_*.js` or instructor content.

## Optional: the Knowledge Map tab (`MRSTUDIO_BUNDLE_KMAP`, local builds only)

The standard build (GitHub Actions, and every build without the variable) has **no** map and **no** Qt WebEngine.
The public repository and its CI never contain or bundle map content. To make a local installer with the
embedded **⑰ Knowledge Map** tab (see `docs/KMAP-LINKING.md`, section 1a):

```bash
MRSTUDIO_BUNDLE_KMAP="<built map folder, e.g. …/Robotics Knowledge Map App/content/student>" \
MRSTUDIO_KMAP_LEAK_CHECK="<path of the map pipeline's tests/leak_check.py>" \
  ./packaging/build_macos.sh
```

* `MRSTUDIO_KMAP_LEAK_CHECK` (**required for a student map**) is the path of the map pipeline's `tests/leak_check.py`
  (no path is built into this public repository). The build runs it on the map folder (`--control <sibling
  instructor folder>` when one exists next to it, e.g. `content/instructor`) and **stops** if it reports anything;
  it also stops if the variable is unset or the file is missing. The name checks below only see file names; this
  one reads the data files (answer keys, withheld solutions, exam text). `MRSTUDIO_KMAP_LEAK_CHECK=skip` turns it
  off inside the test suite only (a real build refuses it). The build prints
  `Knowledge Map bundle: <folder> (<edition>); leak check: passed (<script>, control yes|no)` so the log shows the gate ran. It does not apply to a map built for the instructor edition.

* `MRSTUDIO_KMAP_EDITION` (default `student`) is the edition the map must be. The build **stops** if the folder
  has no `index.html`, contains any `x_*` file (any case, any suffix: `X_01.JS`, `x_01.js.gz`, `x_01.mjs`), a folder called `instructor`, a symbolic link, has no `build-info.json` or one whose
  `edition` differs, or lies inside this repository (`bundle_config.kmap_bundle`).
* With the variable, `bundle_config` takes Qt WebEngine and what it needs (`WEBENGINE_MODULES`: QtWebEngineCore,
  QtWebEngineWidgets, QtWebChannel, QtQuick, QtQml, QtQuickWidgets, QtPositioning) out of `EXCLUDES`, adds them as
  hidden imports (PyInstaller's PySide6 hooks bring `QtWebEngineProcess` and its resources) and copies the map to
  `kmap/` in the bundle. Expect roughly +300 MB for Qt WebEngine and +200 MB for the map.
* Without the variable the module, data and exclude lists are exactly the standard ones (`tests/test_packaging.py`
  executes the spec both ways).
* Check the result with `--self-test` (the Knowledge Map lines appear only when a map is bundled) and by opening the
  last tab.

## Files

| File | Purpose |
|---|---|
| `mrstudio.spec` | PyInstaller recipe: one-folder build and a macOS `.app` bundle with its icon and Info.plist |
| `bundle_config.py` | What to bundle: hidden imports, data files, package metadata and excluded modules. `tests/test_packaging.py` checks it against the venv |
| `launcher.py` | Entry point of the frozen app. Adds `--self-test` and `--validate`, and starts `mrstudio.gui.app.main` otherwise. `--gl-check` draws a robot with software OpenGL (part of the Windows self-test) |
| `hooks/hook-pinocchio.py`, `hooks/hook-roboticstoolbox.py` | PyInstaller hooks for Pinocchio (cmeel wheel on macOS, conda-forge on Windows) and the Robotics Toolbox |
| `rthook_mrstudio.py` | Runtime hook: Agg matplotlib backend, PySide6 for pyqtgraph, DLL paths for Pinocchio on Windows |
| `mrstudio.iss` | Inno Setup script for the Windows `setup.exe` (installs per user, with Start-menu and desktop shortcuts and an uninstaller) |
| `build_macos.sh`, `build_windows.ps1` | One-command builds |
| `requirements-build.txt` | PyInstaller and its hooks, pinned to the tested versions (only needed to build) and pyserial (bundled for the Hardware / Haptics serial ports) |
| `requirements-lock.txt` | `pip freeze` of the tested macOS venv (constraints for reproducible builds) |
| `sync_pins.py` | copies the pins of `requirements.txt` into `requirements-lock.txt` and the lock's versions into `THIRD_PARTY_NOTICES.md` (`--check`: report only) |
| `icon.png`, `make_icon.py` | App icon (1024×1024, drawn with Qt). PyInstaller converts it to `.icns` and `.ico` |

What gets bundled:
* **Data files:** the KUKA iiwa URDF in `mrstudio/data`. From rtb-data (146 MB), only the 9 example URDFs and the
  PUMA 560 and Panda STL folders (about 10 MB), because `rtb.models.DH.Puma560()` and `.Panda()` fail without them.
* **Excluded:** Qt WebEngine (about 300 MB; only an `MRSTUDIO_BUNDLE_KMAP` build includes it), Qt Quick, Qt 3D, Qt Multimedia and the other Qt modules MR Studio
  never uses, plus tkinter and the optional Swift and bdsim back-ends of the toolbox.
* **Expected size:** about 450–600 MB unpacked and 200–250 MB as a `.dmg` or `setup.exe`. Most of it is Qt, SciPy and SymPy.

## Known limitations

* **Unsigned apps.** The first time a student opens the app:
  * On macOS: current macOS no longer offers right-click › Open for unnotarised apps. Open the `.dmg` and drag the app to
    Applications. On first launch double-click the app and dismiss the warning, then go to **System Settings › Privacy &
    Security**, scroll down and click **Open Anyway**. If macOS says the app is "damaged", run
    `xattr -dr com.apple.quarantine "/Applications/MR Studio.app"`.
  * On Windows SmartScreen: **More info**, then **Run anyway**. Releases publish `SHA256SUMS.txt` so that a download can be verified.

  To sign the Mac app, set `CODESIGN_IDENTITY="Developer ID Application: …"` before you run `build_macos.sh`.
  Notarisation (`xcrun notarytool submit … --wait`, then `xcrun stapler staple`) is not automated.
* **macOS 14 (Sonoma) or later.** The PySide6 6.12 wheel is built for macOS 14, so the app does not start on older macOS.
* **Windows needs conda to build** (not to run): see option C. In the Windows app the About box may show "—" as
  Pinocchio's version, because conda-forge's Pinocchio is not a pip distribution called `pin`.
* **Hardware.** pyserial is bundled; the myCobot SDK (`pymycobot`) only if it was installed when the app was built.
  The installed app cannot `pip install` anything afterwards.
  To include it in a local build, run `.venv/bin/python -m pip install -r requirements-hardware.txt` (pinned, tested; not part of `requirements.txt`, the lock or the CI builds) before `build_macos.sh`.
* **Apple Silicon only.** `macos-latest` is an arm64 machine. For Intel Macs, add an Intel runner label (for
  example `macos-15-intel`) to the matrix in `build.yml`. The pinned wheels must exist for x86_64.
* **First launch is slower** (10–20 s) while matplotlib builds its font cache. Later launches take a few seconds.
* **Local PDFs.** The PDF links in *Help → References* point to files on the author's Mac, so they are hidden
  elsewhere. The citations are still shown.
* **Not tested yet.** The installers were not built while these files were written: the spec, hooks and scripts were
  only checked statically (`tests/test_packaging.py`). The first real build is the GitHub Actions run, or
  `./packaging/build_macos.sh`, and its `--self-test` report shows anything still missing.

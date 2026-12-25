# Third-party notices

MR Studio's own source code is released under the MIT License (see `LICENSE`).

MR Studio is built on, and the installers (`.dmg`, Windows `setup.exe` and `.zip`) bundle, the open-source components
below. Licences were read from the installed package metadata (`pip show -v`, version in brackets). Each
component remains under its own licence; the full licence texts ship inside the installed package folders
(`*.dist-info/licenses`) of the bundle and at the project links.

| Component | Version | Licence (from package metadata) | Project |
|---|---|---|---|
| Qt for Python (PySide6, shiboken6) and the Qt libraries | 6.12.0 | LGPL-3.0-only (also offered as GPL-2.0-only / GPL-3.0-only) | https://www.qt.io , https://doc.qt.io/qtforpython-6/ |
| Mesa 3D software OpenGL (`opengl32sw.dll`, Windows only, as shipped by Qt; includes LLVM) | see Qt | MIT (Mesa); Apache-2.0 with LLVM exceptions (LLVM) | https://www.mesa3d.org , https://llvm.org |
| Pinocchio (`pin`) | 4.1.0 | BSD-3-Clause | https://github.com/stack-of-tasks/pinocchio |
| Coal (collision library used by Pinocchio) | 3.0.3 | BSD-3-Clause | https://github.com/coal-library/coal |
| EigenPy | 3.13.0 | BSD-2-Clause | https://github.com/stack-of-tasks/eigenpy |
| Boost (cmeel-boost) and other cmeel wheels (assimp, urdfdom, octomap, qhull, tinyxml2, zlib, console_bridge) | see wheels | cmeel-boost: BSL-1.0; others under their own permissive licences, stated in each wheel's `dist-info` | https://github.com/cmake-wheel |
| Robotics Toolbox for Python | 1.5.0 | MIT | https://github.com/petercorke/robotics-toolbox-python |
| Spatial Maths for Python | 1.1.18 | MIT | https://github.com/bdaiinstitute/spatialmath-python |
| rtb-data (example URDFs and meshes, subset) | see wheel | as stated in the wheel | https://github.com/petercorke/rtb-data |
| modern_robotics (Lynch & Park) | 1.1.1 | MIT | https://github.com/NxRLab/ModernRobotics |
| toppra | 0.6.3 | MIT | https://github.com/hungpham2511/toppra |
| NumPy | 2.4.6 | BSD-3-Clause (plus 0BSD, MIT, Zlib, CC0-1.0 parts) | https://numpy.org |
| SciPy | 1.17.1 | BSD-3-Clause (classifier: BSD License) | https://scipy.org |
| SymPy | 1.14.0 | BSD | https://www.sympy.org |
| Matplotlib | 3.11.2 | Matplotlib licence (PSF-based; classifier: Python Software Foundation License) | https://matplotlib.org |
| pyqtgraph | 0.14.0 | MIT | https://www.pyqtgraph.org |
| PyOpenGL | 3.1.10 | BSD (classifier: BSD License) | https://mcfletch.github.io/pyopengl/ |
| imageio | 2.38.1 | BSD-2-Clause | https://github.com/imageio/imageio |
| imageio-ffmpeg | 0.7.0 | BSD-2-Clause (the wrapper; see FFmpeg below) | https://github.com/imageio/imageio-ffmpeg |
| FFmpeg executable (shipped inside imageio-ffmpeg) | 7.1 | see below | https://ffmpeg.org |
| Pillow | 12.3.0 | MIT-CMU (HPND) | https://python-pillow.github.io |
| pyserial | 3.5 | BSD | https://github.com/pyserial/pyserial |
| Python (interpreter, PyInstaller bootloader) | 3.11 | PSF-2.0; PyInstaller is GPL-2.0-or-later with a special exception that permits bundling any program | https://www.python.org , https://pyinstaller.org |

## Qt / PySide6 (LGPL-3.0)

The app uses Qt for Python under the LGPL-3.0. Qt and PySide6 are **dynamically linked**: they are separate
shared libraries (`PySide6/`, `Qt*.dylib` / `*.dll`) in the application folder, not compiled into the MR Studio
executable, so you may replace them with your own build of the same version. On Windows the folder is the
install directory (or the unzipped portable folder); on macOS, `MR Studio.app/Contents/Frameworks` (and
`Contents/Resources`). The corresponding source code of Qt and PySide6 is available from
https://download.qt.io/official_releases/QtForPython/ and https://code.qt.io/cgit/pyside/pyside-setup.git .
The LGPL-3.0 text is at https://www.gnu.org/licenses/lgpl-3.0.html .

## FFmpeg (GPL build)

The Record button writes MP4 files with the `ffmpeg` command-line program that the `imageio-ffmpeg` wheel
ships as a **separate executable** (`imageio_ffmpeg/binaries/ffmpeg-*`); MR Studio starts it as a child
process and does not link against it. The macOS arm64 build inside the wheel (FFmpeg 7.1) reports `--enable-gpl`
and links libx264/libx265, i.e. it is licensed under the **GNU GPL (v2 or later)**. The Windows x64 binary
(`ffmpeg-win-x86_64-v7.1.exe`) was checked the same way and is also built with `--enable-gpl` and libx264. FFmpeg source code: https://ffmpeg.org/download.html
(release 7.1, https://ffmpeg.org/releases/ffmpeg-7.1.tar.xz); the build recipe of the wheel's binary is
documented at https://github.com/imageio/imageio-binaries and https://github.com/imageio/imageio-ffmpeg .
Anyone who redistributes MR Studio installers redistributes this GPL executable and must keep this notice and
make the source available.

## KUKA LBR iiwa 7 robot description

`mrstudio/data/urdf/iiwa7.urdf` is a changed copy (visual and collision meshes removed) of `iiwa7.urdf` from
https://github.com/facebookresearch/differentiable-robot-model (MIT). That file was generated from a KUKA iiwa ROS
description; its inertial values are those of `iiwa_description` in https://github.com/IFL-CAMP/iiwa_stack
(BSD-2-Clause). Both notices:

```text
MIT License

Copyright (c) Facebook, Inc. and its affiliates.

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

```text
BSD 2-Clause License

Copyright (c) 2016-2019, Salvatore Virga - salvo.virga@tum.de, Marco Esposito - marco.esposito@tum.de 
Technische Universität München 
Chair for Computer Aided Medical Procedures and Augmented Reality 
Fakultät für Informatik / I16, Boltzmannstraße 3, 85748 Garching bei München, Germany 
http://campar.in.tum.de
All rights reserved.

Copyright (c) 2015, Robert Krug & Todor Stoyanov, AASS Research Center, Orebro University, Sweden
All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

* Redistributions of source code must retain the above copyright notice, this
  list of conditions and the following disclaimer.

* Redistributions in binary form must reproduce the above copyright notice,
  this list of conditions and the following disclaimer in the documentation
  and/or other materials provided with the distribution.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
```

## MR Studio itself

Licence: MIT (see `LICENSE`).

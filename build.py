#!/usr/bin/env python3
"""Cross-platform build & packaging script for ProCull AI Desktop App."""

from __future__ import annotations

import argparse
import os
import platform
import shutil
import stat
import subprocess
import sys
import tarfile
import zipfile
from pathlib import Path


def _write_linux_launcher(dist_dir: Path, project_root: Path) -> None:
    """Create a .desktop launcher and install helper inside the Linux app folder."""
    icon_src = project_root / "assets" / "icon.png"
    icon_dst = dist_dir / "procull-ai.png"
    if icon_src.exists():
        shutil.copy2(icon_src, icon_dst)

    desktop_content = (
        "[Desktop Entry]\n"
        "Version=1.0\n"
        "Type=Application\n"
        "Name=ProCull AI\n"
        "Comment=100% Offline AI Photo Culling & Burst Comparison Suite\n"
        f"Exec={dist_dir / 'ProCullAI'}\n"
        f"Icon={icon_dst}\n"
        "Terminal=false\n"
        "Categories=Graphics;Photography;\n"
        "StartupNotify=true\n"
    )
    desktop_file = dist_dir / "ProCullAI.desktop"
    desktop_file.write_text(desktop_content, encoding="utf-8")

    install_sh = dist_dir / "install_desktop_app.sh"
    install_sh.write_text(
        "#!/usr/bin/env bash\n"
        "set -e\n"
        'APP_DIR="$(cd "$(dirname "$0")" && pwd)"\n'
        'TARGET="$HOME/.local/share/applications/procull-ai.desktop"\n'
        'mkdir -p "$(dirname "$TARGET")"\n'
        'sed "s|Exec=.*|Exec=$APP_DIR/ProCullAI|g; s|Icon=.*|Icon=$APP_DIR/procull-ai.png|g" '
        '"$APP_DIR/ProCullAI.desktop" > "$TARGET"\n'
        'chmod +x "$TARGET" "$APP_DIR/ProCullAI"\n'
        'echo "Installed ProCull AI launcher to $TARGET"\n',
        encoding="utf-8",
    )
    install_sh.chmod(install_sh.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)


def _create_archive(dist_root: Path, app_folder: Path) -> Path:
    os_name = {"linux": "linux", "darwin": "macos", "win32": "windows"}.get(sys.platform, sys.platform)
    arch = platform.machine().lower() or "x86_64"
    if sys.platform == "win32":
        archive_path = dist_root / f"ProCullAI-{os_name}-{arch}.zip"
        with zipfile.ZipFile(archive_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for item in sorted(app_folder.rglob("*")):
                if item.is_file():
                    zf.write(item, item.relative_to(dist_root))
        return archive_path

    archive_path = dist_root / f"ProCullAI-{os_name}-{arch}.tar.gz"
    with tarfile.open(archive_path, "w:gz") as tf:
        tf.add(app_folder, arcname=app_folder.name)
    return archive_path


def main() -> int:
    parser = argparse.ArgumentParser(description="Build ProCull AI standalone desktop app.")
    parser.add_argument("--clean", action="store_true", help="Remove previous build/ and dist/ folders first.")
    parser.add_argument(
        "--windowed",
        action="store_true",
        help="Build GUI-only app without a terminal window (recommended for Windows .exe and macOS .app).",
    )
    parser.add_argument(
        "--archive",
        action="store_true",
        help="Package the built app into a distributable .tar.gz / .zip archive.",
    )
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parent
    spec_file = project_root / "procull_ai.spec"

    if args.clean:
        for folder in (project_root / "build", project_root / "dist"):
            if folder.exists():
                shutil.rmtree(folder)

    env = os.environ.copy()
    env["PROCULL_WINDOWED"] = "1" if args.windowed else "0"

    cmd = [
        sys.executable,
        "-m",
        "PyInstaller",
        "--noconfirm",
        "--clean",
        str(spec_file),
    ]
    print(f"[ProCull AI Build] Running: {' '.join(cmd)} (windowed={args.windowed})")
    proc = subprocess.run(cmd, cwd=str(project_root), env=env)
    if proc.returncode != 0:
        return proc.returncode

    dist_root = project_root / "dist"
    app_dir = dist_root / "ProCullAI"
    if sys.platform == "linux" and app_dir.exists():
        _write_linux_launcher(app_dir, project_root)

    exe_name = "ProCullAI.exe" if sys.platform == "win32" else "ProCullAI"
    print(f"[ProCull AI Build] App ready: {app_dir / exe_name}")
    if sys.platform == "darwin" and (dist_root / "ProCullAI.app").exists():
        print(f"[ProCull AI Build] macOS bundle: {dist_root / 'ProCullAI.app'}")

    if args.archive:
        target = (dist_root / "ProCullAI.app") if (sys.platform == "darwin" and (dist_root / "ProCullAI.app").exists()) else app_dir
        archive = _create_archive(dist_root, target)
        size_mb = archive.stat().st_size / (1024 * 1024)
        print(f"[ProCull AI Build] Created distributable archive: {archive} ({size_mb:.1f} MB)")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

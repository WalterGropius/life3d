#!/usr/bin/env python3
"""Build the Rust core to WebAssembly and bundle it with the page into one HTML file.

    python3 build.py            # -> dist/life3d.html, and a copy in deploy/index.html

The output is fully self-contained (the .wasm is embedded as base64), so it runs
straight from disk with file:// and needs no server.
"""
import base64
import pathlib
import subprocess

ROOT = pathlib.Path(__file__).resolve().parent
TARGET = "wasm32-unknown-unknown"


def main() -> None:
    subprocess.run(
        ["cargo", "build", "--release", "--target", TARGET, "--lib"],
        cwd=ROOT,
        check=True,
    )
    wasm = ROOT / "target" / TARGET / "release" / "life3d.wasm"
    b64 = base64.b64encode(wasm.read_bytes()).decode("ascii")

    html = (ROOT / "web" / "index.html").read_text(encoding="utf-8")
    app = (ROOT / "web" / "app.js").read_text(encoding="utf-8")
    if "__WASM_BASE64__" not in html or "/*__APP_JS__*/" not in html:
        raise SystemExit("web/index.html is missing its placeholders")
    html = html.replace("__WASM_BASE64__", b64).replace("/*__APP_JS__*/", app)

    out = ROOT / "dist" / "life3d.html"
    out.parent.mkdir(exist_ok=True)
    out.write_text(html, encoding="utf-8")
    (ROOT / "deploy" / "index.html").write_text(html, encoding="utf-8")
    print(
        f"wrote {out.relative_to(ROOT)}: "
        f"{out.stat().st_size / 1024:.0f} KiB (wasm {wasm.stat().st_size / 1024:.0f} KiB)"
    )


if __name__ == "__main__":
    main()

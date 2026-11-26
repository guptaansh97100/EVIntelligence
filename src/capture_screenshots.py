"""Capture fully rendered live screenshots of all 7 pages of app.py via Chrome DevTools Protocol."""

from __future__ import annotations

import asyncio
import base64
import json
import os
import subprocess
import tempfile
import time
import urllib.parse
import urllib.request
from pathlib import Path

import websockets

SCREENSHOT_DIR = Path("screenshots")
CHROME_PATH = r"C:\Program Files\Google\Chrome\Application\chrome.exe"
EDGE_PATH = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"

PAGES = [
    ("01_home_dashboard.png", "Home Dashboard"),
    ("02_soh_prediction.png", "SOH Prediction"),
    ("03_rul_estimation.png", "RUL Estimation"),
    ("04_battery_health_classification.png", "Battery Health Classification"),
    ("05_battery_analytics.png", "Battery Analytics"),
    ("06_model_performance.png", "Model Performance"),
    ("07_about_project.png", "About Project"),
]


async def _capture_pages_cdp(port_st: int, port_cdp: int) -> None:
    targets = json.loads(urllib.request.urlopen(f"http://127.0.0.1:{port_cdp}/json", timeout=5).read())
    ws_url = next(t["webSocketDebuggerUrl"] for t in targets if t.get("type") == "page")

    async with websockets.connect(ws_url, max_size=20 * 1024 * 1024) as ws:
        msg_id = 0

        async def call(method: str, params: dict | None = None) -> dict:
            nonlocal msg_id
            msg_id += 1
            cur = msg_id
            await ws.send(json.dumps({"id": cur, "method": method, "params": params or {}}))
            while True:
                raw = await ws.recv()
                resp = json.loads(raw)
                if resp.get("id") == cur:
                    return resp

        await call("Page.enable")
        await call("Emulation.setDeviceMetricsOverride", {"width": 1440, "height": 1000, "deviceScaleFactor": 1, "mobile": False})

        for fname, page_name in PAGES:
            url = f"http://127.0.0.1:{port_st}/?page={urllib.parse.quote(page_name)}"
            await call("Page.navigate", {"url": url})
            # Wait until Streamlit renders real content (skeleton disappears)
            for _ in range(25):
                await asyncio.sleep(0.7)
                res = await call(
                    "Runtime.evaluate",
                    {"expression": "document.body ? document.body.innerText.length : 0", "returnByValue": True},
                )
                txt_len = res.get("result", {}).get("result", {}).get("value", 0)
                if txt_len and txt_len > 150:
                    await asyncio.sleep(2.2)
                    break

            shot = await call("Page.captureScreenshot", {"format": "png"})
            img_bytes = base64.b64decode(shot["result"]["data"])
            out_path = (SCREENSHOT_DIR / fname).resolve()
            out_path.write_bytes(img_bytes)
            print(f"Captured {fname}: {len(img_bytes) / 1024:.1f} KB")


def capture_all() -> None:
    SCREENSHOT_DIR.mkdir(parents=True, exist_ok=True)
    browser = CHROME_PATH if os.path.exists(CHROME_PATH) else EDGE_PATH
    port_st = 8517
    port_cdp = 9229

    st_proc = subprocess.Popen(
        [
            "streamlit", "run", "app.py",
            "--server.headless", "true",
            "--server.address", "127.0.0.1",
            "--server.port", str(port_st),
            "--browser.gatherUsageStats", "false",
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    tmp_profile = tempfile.mkdtemp(prefix="chrome_cdp_")
    br_proc = subprocess.Popen(
        [
            browser,
            "--headless=new",
            "--disable-gpu",
            "--no-sandbox",
            f"--remote-debugging-port={port_cdp}",
            f"--user-data-dir={tmp_profile}",
            "about:blank",
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )

    try:
        for _ in range(40):
            try:
                if urllib.request.urlopen(f"http://127.0.0.1:{port_st}", timeout=2).status == 200:
                    break
            except Exception:
                time.sleep(0.5)
        for _ in range(30):
            try:
                if urllib.request.urlopen(f"http://127.0.0.1:{port_cdp}/json", timeout=2).status == 200:
                    break
            except Exception:
                time.sleep(0.4)

        asyncio.run(_capture_pages_cdp(port_st, port_cdp))
    finally:
        for p in (br_proc, st_proc):
            p.terminate()
            try:
                p.wait(timeout=5)
            except Exception:
                p.kill()


if __name__ == "__main__":
    capture_all()

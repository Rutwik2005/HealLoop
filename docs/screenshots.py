"""Dashboard screenshots for the deck and video (light theme, 2x resolution).

Needs Playwright once:  pip install playwright   (uses your installed Google Chrome, no browser download)
Run after a pipeline run:  python docs/screenshots.py      -> docs/screenshots/*.png
It starts its own Streamlit server on port 8502 and stops it at the end.
"""
from __future__ import annotations

import subprocess
import sys
import time
import urllib.request
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "screenshots"
PORT = 8502
URL = f"http://localhost:{PORT}"


def wait_for_server(timeout=90):
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            urllib.request.urlopen(URL + "/_stcore/health", timeout=2)
            return
        except Exception:
            time.sleep(1)
    raise RuntimeError("Streamlit did not start")


def settle(page, seconds=3.0):
    page.wait_for_load_state("networkidle")
    page.wait_for_function("() => !document.querySelector('[data-testid=\"stStatusWidget\"]')?.innerText.includes('Running')")
    time.sleep(seconds)


def pick_subset(page, subset):
    page.locator('[data-testid="stSidebar"] [data-testid="stSelectbox"]').first.click()
    page.get_by_role("option", name=subset, exact=True).click()
    settle(page)


def open_tab(page, name):
    page.get_by_role("tab", name=name).click()
    settle(page)


def shot(page, name, clip_height=None):
    path = OUT / f"{name}.png"
    if clip_height:
        page.screenshot(path=str(path), clip={"x": 0, "y": 0, "width": 1440, "height": clip_height})
    else:
        page.screenshot(path=str(path))
    print(path)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    server = subprocess.Popen(
        [sys.executable, "-m", "streamlit", "run", "app/dashboard.py", "--server.headless", "true",
         "--server.port", str(PORT), "--theme.base", "light", "--browser.gatherUsageStats", "false"],
        cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        wait_for_server()
        with sync_playwright() as p:
            browser = p.chromium.launch(channel="chrome")
            page = browser.new_page(viewport={"width": 1440, "height": 900}, device_scale_factor=2)
            page.goto(URL)
            settle(page, 5)

            shot(page, "fleet_FD001")
            open_tab(page, "Engine detail")
            shot(page, "engine_FD001")
            page.mouse.wheel(0, 700)
            time.sleep(1.5)
            shot(page, "engine_FD001_order")
            page.mouse.wheel(0, -2000)
            open_tab(page, "Models & MLOps")
            shot(page, "mlops")
            open_tab(page, "Drift")
            shot(page, "drift_FD001")
            open_tab(page, "Data quality")
            shot(page, "data_quality_FD001")

            pick_subset(page, "FD004")
            open_tab(page, "Fleet overview")
            shot(page, "fleet_FD004")
            open_tab(page, "Work orders")
            shot(page, "workorders_FD004")
            browser.close()
    finally:
        server.terminate()


if __name__ == "__main__":
    main()

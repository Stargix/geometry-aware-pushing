# Usage: python check.py geometry-aware-pushing-lecture.html [shots_dir]
# Screenshot of every section (and every tab of the hands-on sections) + console errors.
import os
import sys

from playwright.sync_api import sync_playwright

html = os.path.abspath(sys.argv[1])
shots = sys.argv[2] if len(sys.argv) > 2 else "shots"
os.makedirs(shots, exist_ok=True)
exe = next((x for x in [r"C:\Program Files\Google\Chrome\Application\chrome.exe",
                        "/usr/bin/google-chrome", "/usr/bin/chromium"] if os.path.exists(x)), None)
with sync_playwright() as p:
    b = p.chromium.launch(executable_path=exe, args=["--use-gl=swiftshader", "--enable-unsafe-swiftshader",
                                                     "--ignore-gpu-blocklist"])
    pg = b.new_page(viewport={"width": 1440, "height": 900})
    errs = []
    pg.on("pageerror", lambda e: errs.append(f"pageerror: {e}"))
    pg.on("console", lambda m: m.type == "error" and "GL Driver" not in m.text and errs.append(m.text))
    pg.goto("file:///" + html.replace("\\", "/"))
    pg.wait_for_timeout(1200)
    ids = pg.evaluate("[...document.querySelectorAll('section.sec')].map(s => [s.id, !!s.dataset.scene, s.querySelectorAll('[role=tab]').length])")
    for i, (sid, has3d, ntabs) in enumerate(ids):
        pg.evaluate(f"document.getElementById('{sid}').scrollIntoView({{behavior:'instant'}})")
        pg.wait_for_timeout(800)
        if has3d and not pg.evaluate(f"!!document.querySelector('#{sid} .stage canvas')"):
            errs.append(f"#{sid}: data-scene set but no canvas mounted")
        pg.screenshot(path=f"{shots}/{i:02d}-{sid}.png")
        for t in range(1, ntabs):
            pg.evaluate(f"document.querySelectorAll('#{sid} [role=tab]')[{t}].click()")
            pg.wait_for_timeout(450)
            pg.screenshot(path=f"{shots}/{i:02d}-{sid}-tab{t + 1}.png")
    print(f"{len(ids)} sections")
    print("ERRORS:\n" + "\n".join(errs) if errs else "no errors")
    b.close()

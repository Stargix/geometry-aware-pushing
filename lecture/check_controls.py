# Usage: python check_controls.py geometry-aware-pushing-lecture.html [--frame]
# Operates every slider, switch, button, table header and key of the lecture and reports what reacts.
# The last part runs the page with the real mouse inside a frame of another site, as claude.ai shows it. --frame runs only that part.
import hashlib
import os
import sys

from playwright.sync_api import sync_playwright

html = os.path.abspath(sys.argv[1])
exe = next((x for x in [r"C:\Program Files\Google\Chrome\Application\chrome.exe",
                        "/usr/bin/google-chrome", "/usr/bin/chromium"] if os.path.exists(x)), None)
# What the audience can see in a section: text, drawn attributes, pressed and checked states, slider values.
STATE = """s => { const p = s.querySelector('[role=tabpanel]:not([hidden])') || s;
  const guides = [...s.querySelectorAll('.guide')].map(g => [g, g.style.display]); guides.forEach(([g]) => (g.style.display = 'none')); // only the effect counts
  const text = [s, p].map(n => n.innerText); guides.forEach(([g, d]) => (g.style.display = d));
  const parts = text.concat([...s.querySelectorAll('.main img')].map(i => i.src.length + '')).concat([...s.querySelectorAll('svg')].filter(v => v.getBoundingClientRect().width).map(v => v.innerHTML));
  return JSON.stringify(parts); }"""
CONTROLS = """(s) => { document.querySelectorAll('[data-audit]').forEach(e => e.removeAttribute('data-audit'));
  const p = [...s.querySelectorAll('[role=tabpanel]')].find(x => !x.hidden);
  const all = [...s.querySelectorAll('input,button:not([role=tab]),.sortable th,[role=button]')].filter(e => e.getClientRects().length);
  all.forEach((e, i) => e.setAttribute('data-audit', i));
  return all.map(e => [e.tagName, e.type || '', (e.closest('label') || e.parentElement.querySelector('label') || e).innerText?.trim().slice(0, 45) || e.title || e.getAttribute('aria-label') || '', e.id || '', e.closest('.try') ? 1 : 0]); }"""
sys.stdout.reconfigure(encoding="utf-8")
problems, count, taken, off = [], 0, {}, []


def note(ok, where, text):
    if not ok:
        problems.append(f"{where}: {text}")
    print(("  ok   " if ok else "  FAIL ") + text)


def framed(b):
    """The page in a frame of another site: the slide in view is the current one and its controls react to the mouse."""
    print("in a frame of another site")
    for w, h in [(1440, 900), (1000, 700)]:
        pg = b.new_page(viewport={"width": w, "height": h}, reduced_motion="reduce")
        pg.on("pageerror", lambda e: problems.append(f"pageerror in the frame: {e}"))
        pg.route("http://host.test/", lambda r: r.fulfill(content_type="text/html", body="<body style='margin:0'><div style='height:52px'></div><iframe src='http://deck.test/' style='border:0;width:100vw;height:calc(100vh - 60px)'></iframe>"))
        pg.route("http://deck.test/", lambda r: r.fulfill(content_type="text/html; charset=utf-8", path=html))
        pg.goto("http://host.test/"); pg.wait_for_timeout(2500)
        f = next(x for x in pg.frames if "deck.test" in x.url)
        where, size = "frame", f"{w} x {h}"
        ids = f.evaluate("[...document.querySelectorAll('section.sec')].map(s => s.id)")
        cur = "[document.querySelector('.sec.is-active').id, document.querySelector('.rail [aria-current=true]').getAttribute('href').slice(1), document.elementFromPoint(innerWidth * .3, innerHeight / 2).closest('section')?.id]"

        def picture(sid):
            f.evaluate("new Promise(r => setTimeout(r, 150))")
            return hashlib.md5(f.query_selector(f"#{sid} .stage canvas").screenshot()).hexdigest()

        wrong = []
        for sid in ids:
            f.evaluate(f"document.getElementById('{sid}').scrollIntoView({{behavior:'instant'}})"); pg.wait_for_timeout(120)
            c = f.evaluate(cur)
            if c != [sid] * 3:
                wrong.append((sid, c))
        note(not wrong, where, f"{size}: the slide in view is the current one on {len(ids) - len(wrong)} of {len(ids)} slides {wrong[:3] or ''}")
        for sid in f.evaluate("[...document.querySelectorAll('.switch.view')].map(l => l.closest('section').id)"):
            f.evaluate(f"document.getElementById('{sid}').scrollIntoView({{behavior:'instant'}})"); pg.wait_for_timeout(300)
            try:
                f.add_style_tag(content=".labels{visibility:hidden}")
                box = f.locator(f"#{sid} .switch.view")
                shots = []
                for k in range(3):
                    if k:
                        box.click(timeout=3000); pg.mouse.move(2, 2)
                    f.evaluate("document.querySelectorAll('.switch.view').forEach(l => (l.style.opacity = 0))"); shots.append(picture(sid))
                    f.evaluate("document.querySelectorAll('.switch.view').forEach(l => (l.style.opacity = ''))")
                note(shots[0] != shots[1] and shots[0] == shots[2], where, f"{size}: #{sid} switch point cloud / solid object changes the picture and back")
            except Exception as e:  # no canvas in this slide, or the switch is covered
                note(False, where, f"{size}: #{sid} switch: {str(e).splitlines()[0]}")
        f.evaluate("document.getElementById('t-ablate').scrollIntoView({behavior:'instant'})"); pg.wait_for_timeout(300)
        try:
            seen = {picture("t-ablate")}
            for _ in range(3):
                f.locator("#t-ablate [data-ev=redraw]").click(timeout=3000); pg.mouse.move(2, 2); seen.add(picture("t-ablate"))
            note(len(seen) == 4, where, f"{size}: 'draw 64 new dots' gives new dots on every click")
        except Exception as e:
            note(False, where, f"{size}: 'draw 64 new dots': {str(e).splitlines()[0]}")
        f.evaluate("document.getElementById('cover').scrollIntoView({behavior:'instant'})"); pg.wait_for_timeout(200)
        f.locator("#cover h1").click(); order = []
        for _ in ids:
            order.append(f.evaluate(cur)[2]); pg.keyboard.press("ArrowDown"); pg.wait_for_timeout(90)
        note(order == ids, where, f"{size}: arrow down visits all {len(ids)} slides in order")
        pg.close()


with sync_playwright() as p:
    b = p.chromium.launch(executable_path=exe, args=["--use-gl=swiftshader", "--enable-unsafe-swiftshader",
                                                     "--ignore-gpu-blocklist"])
    if "--frame" in sys.argv:
        framed(b); b.close()
        sys.exit("\n".join(problems) or 0)
    pg = b.new_page(viewport={"width": 1440, "height": 900}, reduced_motion="reduce")
    pg.on("pageerror", lambda e: problems.append(f"pageerror: {e}"))
    pg.goto("file:///" + html.replace("\\", "/"))
    pg.add_style_tag(content=".switch.view{opacity:0!important}")  # lies over the 3D picture that is compared
    pg.wait_for_timeout(1000)

    def state(sid):
        s = pg.evaluate(f"({STATE})(document.getElementById('{sid}'))")
        stage = pg.query_selector(f"#{sid} .stage canvas")
        if stage:
            pg.evaluate("new Promise(r => requestAnimationFrame(() => requestAnimationFrame(() => requestAnimationFrame(r))))")  # the new picture is drawn
            pg.wait_for_timeout(60)
            s += hashlib.md5(stage.screenshot()).hexdigest()
        return hashlib.md5(s.encode()).hexdigest()

    ids = pg.evaluate("[...document.querySelectorAll('section.sec')].map(s => [s.id, [...s.querySelectorAll('[role=tab]')].map(t => t.innerText)])")
    for sid, tabs in ids:
        pg.evaluate(f"document.getElementById('{sid}').scrollIntoView({{behavior:'instant'}})")
        pg.wait_for_timeout(350)
        for t in range(max(1, len(tabs))):
            if tabs:
                pg.evaluate(f"document.querySelectorAll('#{sid} [role=tab]')[{t}].click()")
                pg.wait_for_timeout(80)
            where = f"#{sid}" + (f" / {tabs[t]}" if tabs else "")
            controls = pg.evaluate(f"({CONTROLS})(document.getElementById('{sid}'))")
            if controls:
                print(where)
            tall = pg.evaluate(f"document.getElementById('{sid}').getBoundingClientRect().height")
            if tall > 905:
                note(False, where, f"section is {tall:.0f} px tall on a 900 px screen")
            for i, (tag, typ, label, eid, case) in enumerate(controls):
                el = f"document.querySelector('#{sid} [data-audit=\"{i}\"]')"
                name = " ".join(label.split()) or eid
                count += 1
                first = []  # switches that build on each other: turn the ones before it on
                if typ == "checkbox" and pg.evaluate(f"{el}.disabled"):
                    first = [f"document.querySelector('#{sid} [data-audit=\"{j}\"]')" for j in range(i) if controls[j][1] == "checkbox"]
                    for x in first:
                        pg.evaluate(f"{x}.click()")
                if tag in ("INPUT", "BUTTON") and pg.evaluate(f"{el}.disabled"):
                    off.append(f"{where}: {name}"); print(f"  off  '{name}' is switched off here")
                    continue
                if tag == "TH" and not case:  # the table redraws itself on every click
                    pg.evaluate(f"({CONTROLS})(document.getElementById('{sid}'))")
                if typ == "range":
                    lo, hi, st, v0 = pg.evaluate(f"(e => [+e.min, +e.max, +e.step || 1, +e.value])({el})")
                    n, seen, stuck = round((hi - lo) / st) + 1, set(), 0
                    for k in range(n):
                        v = lo + k * st
                        pg.evaluate(f"(e => {{ e.value = {v}; e.dispatchEvent(new Event('input', {{bubbles: true}})); }})({el})")
                        stuck += abs(pg.evaluate(f"+{el}.value") - v) > 1e-6
                        seen.add(state(sid))
                    pg.evaluate(f"(e => {{ e.value = {v0}; e.dispatchEvent(new Event('input', {{bubbles: true}})); }})({el})")
                    note(len(seen) == n and not stuck, where, f"slider '{name}': {len(seen)} different views at {n} positions, stuck at {stuck}")
                elif typ == "checkbox":
                    a = state(sid)
                    pg.evaluate(f"{el}.click()"); c = state(sid)
                    pg.evaluate(f"{el}.click()"); d = state(sid)
                    note(a != c and a == d, where, f"switch '{name}': " + ("changes the view and back" if a != c and a == d else f"changes={a != c}, returns={a == d}"))
                    for x in reversed(first):
                        pg.evaluate(f"{x}.click()")
                else:
                    pressed = pg.evaluate(f"{el}.getAttribute('aria-pressed')")
                    if case:  # an example: it may show the setting that is already on, so compare with a changed one
                        pg.evaluate(f"{el}.click()")
                        a = state(sid)
                        taken.setdefault(where, {}).setdefault(a, []).append(name)
                        shown = pg.evaluate(f"(s => {{ const p = s.querySelector('[role=tabpanel]:not([hidden])') || s; return [[...s.querySelectorAll('.say')].find(x => x.getClientRects().length)?.innerText, [...p.querySelectorAll('.take')].map(x => x.innerText).join(' '), [...p.querySelectorAll('.chart svg')].map(v => [...v.querySelectorAll('text')].map(x => x.textContent).join(' ')).join(' / ')]; }})(document.getElementById('{sid}'))")
                        for head, text in zip((f"case '{name}'", "  shows", "  chart"), (shown[0], shown[1], shown[2][:420])):
                            print(f"  {head}: {text}")
                        continue
                    a = state(sid); pg.evaluate(f"{el}.dispatchEvent(new MouseEvent('click', {{bubbles: true}}))"); c = state(sid)
                    note(a != c or pressed == "true", where, f"{'header' if tag == 'TH' else 'button'} '{name}'" + (" (already on)" if a == c else ""))
    print("examples")
    for where, states in taken.items():
        same = [n for n in states.values() if len(n) > 1]
        note(not same, where, f"{sum(map(len, states.values()))} examples in {where}, each with its own view {same or ''}")
    # keyboard: navigation must keep working after a slider, switch or button was used
    print("keyboard")
    cur = "document.querySelector('.sec.is-active').id"

    def goto(sid):
        pg.evaluate(f"document.getElementById('{sid}').scrollIntoView({{behavior:'instant'}})"); pg.wait_for_timeout(250)

    for what, sid, sel, tab in [("a slider", "d-base", "#xt", 0), ("a switch", "check-b", "#cb-sw", 0), ("a button", "d-three", "#three-sets .btn", 0)]:
        goto(sid)
        if tab is not None and pg.query_selector(f"#{sid} [role=tab]"):
            pg.evaluate(f"document.querySelectorAll('#{sid} [role=tab]')[{tab}].click()")
        pg.click(f"#{sid} {sel}" if sid != "d-base" else sel)
        pg.keyboard.press("ArrowDown"); pg.wait_for_timeout(350)
        note(pg.evaluate(cur) != sid, "keyboard", f"arrow down leaves the section after {what} was used")
    goto("d-base"); pg.click("#d-base [role=tab]"); pg.keyboard.press("ArrowRight")
    note(pg.evaluate("document.querySelectorAll('#d-base [role=tab]')[1].getAttribute('aria-selected')") == "true", "keyboard", "arrow right opens the next tab")
    pg.keyboard.press("3")
    note(pg.evaluate("document.querySelectorAll('#d-base [role=tab]')[2].getAttribute('aria-selected')") == "true", "keyboard", "a number opens that tab")
    # links, videos, 3D drag
    bad = pg.evaluate("[...document.querySelectorAll('a[href^=\"#\"]')].filter(a => !document.getElementById(a.getAttribute('href').slice(1))).map(a => a.getAttribute('href'))")
    note(not bad, "links", f"every link inside the page has a target {bad or ''}")
    vids = pg.evaluate("[...document.querySelectorAll('video')].map(v => [v.closest('section').id, v.readyState, v.duration, v.error && v.error.message])")
    for sid, ready, dur, err in vids:
        note(ready >= 2 and dur > 1 and not err, "video", f"video in #{sid}: {dur} s, ready state {ready}")
    goto("cover"); a = state("cover"); pg.keyboard.press("s"); s = state("cover"); pg.keyboard.press("s")
    note(a != s and state("cover") == a, "3D", "key S switches between point cloud and solid object")
    goto("cover"); c = pg.query_selector("#cover canvas").bounding_box(); a = state("cover")
    pg.mouse.move(c["x"] + 200, c["y"] + 200); pg.mouse.down(); pg.mouse.move(c["x"] + 330, c["y"] + 230, steps=6); pg.mouse.up(); pg.wait_for_timeout(1500)
    d = state("cover"); pg.mouse.dblclick(c["x"] + 200, c["y"] + 200); pg.wait_for_timeout(300)
    note(a != d, "3D", "dragging rotates the tool"); note(state("cover") == a, "3D", "double-click resets the view")
    framed(b)
    b.close()
print(f"\n{count} controls operated, {len(off)} switched off, {len(problems)} problems")
print("\n".join(problems))

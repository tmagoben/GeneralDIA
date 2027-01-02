import sys
from pathlib import Path

from playwright.sync_api import sync_playwright

with sync_playwright() as p:
    browser = p.chromium.launch(
        executable_path=str(Path(sys.argv[1]).resolve()),
        args=[
            "--no-sandbox",
            "--disable-gpu",
            "--disable-vulkan",
            "--disable-setuid-sandbox",
            "--disable-dev-shm-usage",
            "--disable-background-networking",
        ],
    )
    for width, h in [(1240, 930), (393, 850), (820, 900)]:
        page = browser.new_page(viewport={"width": width, "height": h})
        errors = []
        page.on("pageerror", lambda e, errors=errors: errors.append(str(e)))
        page.goto(Path("BeH2-dev23.html").resolve().as_uri())
        page.wait_for_function('document.querySelector("#image").naturalWidth===800')
        page.evaluate("document.fonts.ready")
        page.screenshot(path=f"{width}.png", full_page=True)
        assert not errors, errors
        assert page.evaluate("document.documentElement.scrollWidth<=innerWidth")
        page.locator("#play").click()
        page.wait_for_function('Number(document.querySelector("#time").value)>148', timeout=5000)
        page.locator("#play").click()
        page.locator("#time").fill("200")
        assert page.locator("#clock").inner_text() == "5.000 fs"
        for m in [
            "p2",
            "upper_center",
            "lower_center",
            "upper_axis_Ainv",
            "lower_axis_Ainv",
        ]:
            page.locator("#metric").select_option(m)
            for a, ref in [("0", "even"), ("90", "mix"), ("180", "odd")]:
                page.locator("#phase").fill(a)
                assert page.locator("#result").inner_text() == page.locator("#" + ref).inner_text()
        for opt in ["pop", "p2", "p_right", "net_flux_fs"]:
            page.locator("#single").select_option(opt)
        page.locator("#one").click()
        assert 0 < int(page.locator("#time").input_value()) < 200
        page.locator('#jump button[data-frame="71"]').click()
        assert page.locator("#clock").inner_text() == "1.775 fs"
        with page.expect_download() as info:
            page.locator("#save").click()
        assert len(info.value.path().read_text().splitlines()) == 202
        assert not errors, errors
        print(width, "OK")
        page.close()
    browser.close()

from playwright.sync_api import sync_playwright
URL="file:///home/claude/yrbs_ml/web/index.html"
scen={
 "ui_default":{},
 "ui_high":{"sex":"1","age":"5","sleep":"1","social":"8","close":"5","bully":"1","cyber":"1","breakfast":"1","soda":"5","grades":"3"},
 "ui_low":{"sex":"0","sleep":"6","social":"3","close":"1","active":"8","breakfast":"8","fruit":"5","soda":"1","grades":"1"},
}
with sync_playwright() as p:
    b=p.chromium.launch(executable_path="/usr/bin/google-chrome",args=["--no-sandbox"])
    pg=b.new_page(viewport={"width":1200,"height":1000},device_scale_factor=2)
    for name,vals in scen.items():
        pg.goto(URL)
        for k,v in vals.items(): pg.select_option("#"+k,v)
        pg.wait_for_timeout(400)
        pg.screenshot(path=name+".png",clip={"x":0,"y":0,"width":1200,"height":1000})
        print(name, pg.inner_text("#pct"), pg.inner_text("#band"))
    pg.goto(URL); pg.click("summary"); pg.wait_for_timeout(300)
    el=pg.locator(".about"); el.screenshot(path="ui_about.png")
    b.close()

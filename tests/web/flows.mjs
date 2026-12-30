// End-to-end check of the page. node tests/web/flows.mjs <url> [outdir]; ENGINE=webkit for Safari's engine, PLAYWRIGHT=<path to playwright-core>
import { createRequire } from "node:module";
const pw = createRequire(import.meta.url)(process.env.PLAYWRIGHT || "playwright-core");
const [url = "http://localhost:8791/", out = "docs/uat"] = process.argv.slice(2), engine = process.env.ENGINE || "chromium";
const browser = await pw[engine].launch({}); let bad = 0;
const ok = (name, pass, note = "") => { if (!pass) bad++; console.log(`${pass ? "ok  " : "FAIL"} ${name} ${note}`); };
for (const [name, size, extra] of [["desktop", { width: 1280, height: 860 }, {}], ["tablet", { width: 720, height: 1000 }, {}], ["phone", { width: 390, height: 844 }, { hasTouch: true, isMobile: engine === "chromium", deviceScaleFactor: 2 }], ["dark", { width: 1280, height: 860 }, { colorScheme: "dark" }]]) {
  const page = await (await browser.newContext({ viewport: size, ...extra })).newPage(), errors = []; page.on("pageerror", (e) => errors.push(e.message)); page.on("console", (m) => m.type() === "error" && errors.push(m.text())); page.on("response", (r) => r.status() >= 400 && errors.push(`${r.status()} ${r.url()}`));
  await page.goto(url, { waitUntil: "load" }); await page.waitForSelector("#table tbody tr"); await page.waitForFunction(() => document.querySelector("#video").readyState >= 2, null, { timeout: 20000 });
  ok(`${name}: no sideways scroll`, (await page.evaluate(() => document.documentElement.scrollWidth)) <= size.width, await page.evaluate((w) => `${document.documentElement.scrollWidth} ` + [...document.querySelectorAll("body *")].filter((n) => n.getBoundingClientRect().right > w + 1 && !n.closest("pre,.scroll")).slice(0, 6).map((n) => `${n.tagName}.${n.className.baseVal ?? n.className}#${n.id} ${n.textContent.slice(0, 20)}`).join("; "), size.width));
  const t0 = await page.evaluate(() => document.querySelector("#video").currentTime); await page.waitForTimeout(600); ok(`${name}: video plays`, (await page.evaluate(() => document.querySelector("#video").currentTime)) !== t0);
  for (const label of ["Two-arm robot", "Hobby arm", "Handheld gripper", "Lab arm"]) {
    await page.getByRole("button", { name: label }).click(); await page.waitForFunction((l) => [...document.querySelectorAll(".tabs button")].find((b) => b.textContent === l).getAttribute("aria-pressed") === "true", label);
    const before = await page.locator("#explained").textContent(); await page.getByRole("button", { name: "Show the measurement" }).click(); await page.waitForFunction(() => document.querySelector("#verdict").textContent.length > 20);
    const after = await page.locator("#explained").textContent(); ok(`${name}: ${label}`, parseInt(after) >= parseInt(before), `${before} -> ${after}. ${(await page.locator("#verdict").textContent()).slice(0, 90)}`);
  }
  await page.locator("#shift").focus(); await page.keyboard.press("ArrowRight"); ok(`${name}: keyboard moves the log`, (await page.locator("#verdict").textContent()) === "", await page.locator("#shift-text").textContent());
  await page.getByRole("button", { name: "Pause" }).click(); await page.getByRole("button", { name: "Play" }).click(); await page.getByRole("button", { name: "Slow motion" }).click(); ok(`${name}: slow motion`, (await page.evaluate(() => document.querySelector("#video").playbackRate)) === .25);
  await page.locator("#find").fill("unitree"); ok(`${name}: search`, (await page.locator("#table tbody tr").count()) > 5, await page.locator("#count").textContent()); await page.locator("#find").fill(""); await page.getByRole("button", { name: "Show all" }).click(); ok(`${name}: show all`, (await page.locator("#table tbody tr").count()) > 100);
  ok(`${name}: every number is filled in`, await page.evaluate(() => [...document.querySelectorAll("[data-n]")].every((n) => n.textContent && !/undefined|NaN/.test(n.textContent)))); ok(`${name}: no errors`, errors.length === 0, errors.join(" | "));
  await page.reload(); await page.waitForSelector("#table tbody tr"); await page.getByRole("button", { name: "Show the measurement" }).click(); await page.waitForTimeout(1500); await page.evaluate(() => scrollTo(0, 0)); await page.screenshot({ path: `${out}/${engine}-${name}-top.png` }); await page.screenshot({ path: `${out}/${engine}-${name}-full.png`, fullPage: true });
}
await browser.close(); console.log(bad ? `${bad} failed` : "all passed"); process.exit(bad ? 1 : 0);

const assert = require("node:assert/strict");
const fs = require("node:fs");
const vm = require("node:vm");
const test = require("node:test");
const path = require("node:path");

test("projected points render and sort numerically with missing values last", () => {
  const html = fs.readFileSync(path.join(__dirname, "../docs/index.html"), "utf8");
  assert.match(html, /data-col="proj_points" data-type="num"/);
  const script = html.match(/<script>([\s\S]*?)<\/script>/)[1]
    .replace(/loadForecast\(DATA_URL\);\s*loadIndex\(\);/, "");
  const rows = [];
  const tbody = {
    set innerHTML(_) { rows.length = 0; },
    appendChild(row) { rows.push(row.innerHTML); },
  };
  const headers = ["proj_rank", "proj_points"].map(col => ({
    dataset: {col},
    classList: {add() {}, remove() {}},
    addEventListener(_event, handler) { this.click = handler; },
  }));
  const document = {
    getElementById(id) {
      if (id === "table-body") return tbody;
      return {addEventListener() {}};
    },
    querySelectorAll() { return headers; },
    createElement() { return {}; },
  };
  const context = vm.createContext({document, Intl, Date});
  vm.runInContext(script, context);
  vm.runInContext(`allTeams = [
    {team:"Old", proj_rank:1, p_title:0, p_top4:0, p_top6:0, p_relegation:0},
    {team:"Low", proj_rank:2, proj_points:9.5, p_title:0, p_top4:0, p_top6:0, p_relegation:0},
    {team:"High", proj_rank:3, proj_points:100, p_title:0, p_top4:0, p_top6:0, p_relegation:0}
  ]; renderTable();`, context);
  assert.match(rows[0], /<strong>–<\/strong>/);
  headers[1].click();
  assert.match(rows[0], /High/);
  assert.match(rows[0], /<strong>100\.0<\/strong>/);
  assert.match(rows[1], /Low/);
  assert.match(rows[2], /Old/);
  headers[1].click();
  assert.match(rows[0], /Low/);
  assert.match(rows[1], /High/);
  assert.match(rows[2], /Old/);
});

const { test } = require("node:test");
const assert = require("node:assert/strict");
const fs = require("fs");
const path = require("path");

const mainPath = path.join(__dirname, "../src/electron/electron-main.js");
const helperPath = path.join(__dirname, "../src/electron/backend-launch-env.js");

test("desktop transparent proxy preference is opt-in and always explicit", () => {
  const { transparentProxyEnv } = require(helperPath);
  assert.equal(transparentProxyEnv(undefined), "false");
  assert.equal(transparentProxyEnv({}), "false");
  assert.equal(transparentProxyEnv({ transparentProxyEnabled: false }), "false");
  assert.equal(transparentProxyEnv({ transparentProxyEnabled: true }), "true");
  // The toggle stores a boolean. A stray string must not count as on.
  assert.equal(transparentProxyEnv({ transparentProxyEnabled: "true" }), "false");
});

test("backend spawn forwards the stored toggle instead of the Go default", () => {
  const src = fs.readFileSync(mainPath, "utf8");
  const start = src.indexOf("const launchGoBinary");
  const end = src.indexOf("goProcess = spawn");
  assert.ok(start >= 0 && end > start, "launchGoBinary not found");
  const launch = src.slice(start, end);
  assert.ok(
    src.includes('require("./backend-launch-env")'),
    "electron-main.js does not load backend-launch-env.js"
  );
  assert.ok(
    /KIJI_DESKTOP_TRANSPARENT_PROXY\s*=\s*desktopTransparentProxyEnv\(\)/.test(launch),
    "launchGoBinary does not set KIJI_DESKTOP_TRANSPARENT_PROXY from the stored toggle"
  );
  assert.ok(
    !/TRANSPARENT_PROXY_ENABLED\s*=/.test(launch),
    "TRANSPARENT_PROXY_ENABLED=false skips creating the proxy, so the live toggle cannot turn it on"
  );
});

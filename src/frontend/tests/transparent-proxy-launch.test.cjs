const { test } = require("node:test");
const assert = require("node:assert/strict");
const fs = require("fs");
const path = require("path");
const Module = require("node:module");

const mainPath = path.join(__dirname, "../src/electron/electron-main.js");
const handlersPath = path.join(__dirname, "../src/electron/ipc-handlers.js");
const helperPath = path.join(__dirname, "../src/electron/backend-launch-env.js");

test("desktop transparent proxy preference is on unless turned off, and always explicit", () => {
  const { transparentProxyEnv } = require(helperPath);
  assert.equal(transparentProxyEnv(undefined), "true");
  assert.equal(transparentProxyEnv({}), "true");
  assert.equal(transparentProxyEnv({ transparentProxyEnabled: null }), "true");
  assert.equal(transparentProxyEnv({ transparentProxyEnabled: true }), "true");
  assert.equal(transparentProxyEnv({ transparentProxyEnabled: false }), "false");
});

test("the settings toggle shows what the backend is started with", async () => {
  const { transparentProxyEnv } = require(helperPath);
  const handlers = {};
  const electron = {
    app: {},
    shell: {},
    ipcMain: { handle: (channel, handler) => (handlers[channel] = handler) },
  };
  let config = {};
  const load = Module._load;
  Module._load = function (request, ...args) {
    return request === "electron" ? electron : load.call(this, request, ...args);
  };
  try {
    require(handlersPath).registerIpcHandlers({
      readConfig: () => config,
      isTrustedSender: () => true,
    });
  } finally {
    Module._load = load;
  }
  for (const stored of [undefined, null, true, false]) {
    config = { transparentProxyEnabled: stored };
    const shown = await handlers["get-transparent-proxy-enabled"]();
    assert.equal(String(shown), transparentProxyEnv(config), `stored: ${stored}`);
  }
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

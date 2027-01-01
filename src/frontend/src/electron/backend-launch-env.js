"use strict";

// Transparent Proxy preference, forwarded to the Go backend at spawn. On until
// the user turns the switch off: that is how the app has always started, and
// Kiji's setup docs rely on it. The settings toggle uses the same default, so
// it shows what the backend does.
const TRANSPARENT_PROXY_DEFAULT = true;

// Always the string "true" or "false", never omitted, so a value inherited
// from the environment cannot override the stored choice.
function transparentProxyEnv(config) {
  const enabled = config?.transparentProxyEnabled ?? TRANSPARENT_PROXY_DEFAULT;
  return enabled ? "true" : "false";
}

module.exports = { TRANSPARENT_PROXY_DEFAULT, transparentProxyEnv };

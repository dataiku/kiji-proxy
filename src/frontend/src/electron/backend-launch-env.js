"use strict";

// Desktop Transparent Proxy preference forwarded to the Go backend at spawn.
// The settings toggle defaults to off and stores a real boolean. Only an
// explicit true opts in; a missing key, false, or any other value stays off
// so the backend matches the switch. The result is always the string "true"
// or "false" — never omitted — so a value inherited from the environment
// cannot turn interception on.

function transparentProxyEnv(config) {
  return config && config.transparentProxyEnabled === true ? "true" : "false";
}

module.exports = { transparentProxyEnv };

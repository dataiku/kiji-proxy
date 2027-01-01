# kiji-privacy-proxy

## 1.8.0

### Minor Changes

- e0c82f9: Ship the mDeBERTa v6.15-A model and add rule-based detection of emails, payment cards and IBANs
  
  - Ship the mDeBERTa v6.15-A PII model and cut the macOS DMG from 1.9 GB to about 1 GB (#762)
  - Find email addresses, payment cards and IBANs by rule, and speed up short texts with dynamic padding; both are on by default in packaged builds (#761, #762)
  - Mask overlapping matches across their full combined range (#761)
  - Mask PII in OpenAI, Mistral and custom provider messages whose content is an array of parts (#725)
  - Restore PII in Mistral and custom provider streams in transparent proxy mode (#707)
  - Run the Linux packages from any working directory (#768)
  - Run on macOS without `sudo`; starting Kiji with `sudo` there now stops with instructions (#776)
  - Turn the macOS system proxy off when the terminal running Kiji closes (#776)
  - Warn in the settings when an unchecked type turns off a custom pattern (#765)
  - Listen on both `127.0.0.1` and `[::1]` when `KIJI_LISTEN_HOST` is a loopback host (#726, #744)
  - Apply API rate limits per client IP, and add `KIJI_TRUSTED_PROXIES` for servers behind a reverse proxy (#685)
  - Update frontend and backend dependencies (#727, #731, #732, #734)

## 1.7.0

### Minor Changes

- 462b4ba: Ship the multilingual mDeBERTa mix v5 model and add an Indonesian (id) UI locale
  
  - Add the multilingual mDeBERTa mix v5 PII model, trained on a German and English training mix with TPU support (#688, #690)
  - Add an Indonesian (id) UI locale (#684)
  - Mask PII in the Anthropic system prompt and Gemini `systemInstruction` (#675)
  - Stream embedded model files to disk on startup instead of loading them into memory (#692)
  - Drop token offsets that made the detector panic in `finalizeEntity` (#686)
  - Trim unbalanced brackets from detected spans and start a new entity on `I-` tags with a different label (#669, #670)
  - Detect port collisions instead of silently sharing a port (#681)
  - Update frontend and backend dependencies (#676, #679)
  - Get the Linux ONNX Runtime library from the PyPI wheel, since the GitHub release download now returns 404 (#738)

## 1.6.8

### Patch Changes

- d6f516e: Bump electron-builder to 26.18.1 to pick up the macOS code-signing keychain password fix (electron-userland/electron-builder#10167)
- d6f516e: Re-enable the macOS DMG build and Homebrew cask publishing in releases now that electron-builder 26.18.1 fixes CSC_LINK keychain signing

## 1.6.7

### Patch Changes

- b327149: Temporarily stop building the macOS DMG and publishing the Homebrew cask in releases; releases ship the Linux tarball, .deb and Chrome extension only

## 1.6.6

### Patch Changes

- a3b7825: Fix blank window on `make electron`: load the UI from the Go backend instead of the unstarted webpack dev server, which is now used only by `make electron-dev`

## 1.6.5

### Patch Changes

- 987d086: Load PII generator word pools (names, cities, streets, states, countries, company names) from embedded data files and expand them

## 1.6.4

### Patch Changes

- 3c46207: fix build

## 1.6.3

### Patch Changes

- 522c98c: build fix

## 1.6.2

### Patch Changes

- fa31385: Fixed missing sentry js dependency

## 1.6.1

### Patch Changes

- 8eb7bcb: Bump node version on the Linux build

## 1.6.0

### Minor Changes

- 96ac0a5: Added internationalization, sentry reporting is optional, general dependency updates

## 1.5.0

### Minor Changes

- ba62982: Add streaming (SSE) support for coding agents: Claude Code and Codex responses are now streamed through the proxy with PII masking/restoration applied per delta, including tool-call arguments. Streamed requests are also recorded in the dashboard metrics.

## 1.4.1

### Patch Changes

- 935cb58: - Declared the platform-native optional dependencies so the frontend build resolves on Linux and Intel macOS, fixing builds that failed due to missing native optional deps.

## 1.4.0

### Minor Changes

- 2dddbd3: - Reworked the desktop UI and made the UI available in the Linux standalone version.
  - Bumped Electron to ^42.4.0 to fix binary extraction on Node 24.
  - `make electron-dev` now verifies and announces dev-server reuse.

## 1.3.1

### Patch Changes

- aed5ea4: Fix pii settings

## 1.3.0

### Minor Changes

- 24267dc: Allow users to disable specific entities from masking, allow custom regex, added listing of the masked entities

## 1.2.0

### Minor Changes

- c87f2ca: Allow users to disable entities from detection

## 1.1.5

### Patch Changes

- 673323b: Kiji Proxy v1.1.5 adds Unix socket support for the proxy (#505) along with a new pull request template (#441), and refreshes the contributor file (#504). It also bumps several dependencies (modernc.org/sqlite, @babel/core, @typescript-eslint/parser, and webpack-dev-server) and updates the CI container image hashes (#497).

## 1.1.4

### Patch Changes

- 8759d84: fix broken electron build

## 1.1.3

### Patch Changes

- 9cf7247: Fixed homebrew release

## 1.1.2

### Patch Changes

- 7d131c7: Updated release workflow, deb package and homebrew

## 1.1.1

### Patch Changes

- 86a62d6: Updated deb release

## 1.1.0

### Minor Changes

- c1b92c7: Rewrote the OpenAI provider to properly handle structured-output **schema** and response parsing, Persistent PII entity mapping across requests, Log Chrome-extension PII checks to `/logs`, Updated the app downloader

## 1.0.5

### Patch Changes

- 4181b20: Update CORS handling in the proxy path

## 1.0.4

### Patch Changes

- 2cb4e06: Config file path fix, add logo

## 1.0.3

### Patch Changes

- bdbf8c5: fix signing builds

## 1.0.2

### Patch Changes

- 282ab97: Fix macOS quarantine issue so the app launches without being blocked by Gatekeeper after install.

## 1.0.1

### Patch Changes

- 54bfaf2: Bump Go, electron-updater, dompurify, and dev dependencies; pin onnxruntime to 1.24.2

## 1.0.0

### Major Changes

- d3a1fa2: Promote Kiji Privacy Proxy to 1.0.0 (general availability).

## 0.6.1

### Patch Changes

- 84fd07b: fix: correct uri for unquantized model

## 0.6.0

### Minor Changes

- 9d6aae3: New model version, updated chrome extension

## 0.5.4

### Patch Changes

- 3831a7f: Updated chrome extension

## 0.5.3

### Patch Changes

- 816d5b7: Updated Chrome extension with specific urls, updated svg files

## 0.5.2

### Patch Changes

- fd16add: Re-release of recent PII detection fixes: updated base model, corrected BIO labels for multi-word entities, fixed the street name generator, and now show "Unknown" instead of the masked value when an entity label is missing.

## 0.5.1

### Patch Changes

- b19637e: Improve PII detection accuracy and masking reliability: updated the base model, corrected BIO labels for multi-word entities, fixed the street name generator, and now show "Unknown" instead of the masked value when an entity label is missing.
- 0503dae: Updated DMG build

## 0.5.0

### Minor Changes

- 3eb6a12: Change default base model to use RoBERTA

## 0.4.11

### Patch Changes

- d6e6643: fix linux builds

## 0.4.10

### Patch Changes

- dcfb59f: Update dependency management, fix frontend compatibility, and clean up repo links

## 0.4.9

### Patch Changes

- 54943a8: updated release process

## 0.4.8

### Patch Changes

- 4ce8a48: Fixed sheperd bug

## 0.4.7

### Patch Changes

- 7b7cf68: Updated ONNX version for prod
- 7b7cf68: Fix ONNX Runtime initialization error ("Error setting ORT API base: 2") by upgrading native library from 1.23.1 to 1.24.2

  The Go binding `onnxruntime_go v1.26.0` requires ORT API version 24 (= ONNX Runtime 1.24.x), but the build was using ONNX Runtime 1.23.1 (API version 23). This version mismatch caused the runtime initialization to fail with "Error setting ORT API base: 2".

  Changes:

  - Updated all ONNX Runtime library references from 1.23.1 to 1.24.2
  - Pinned `onnxruntime==1.24.2` in pip install commands to prevent version drift
  - Updated CI cache keys to invalidate stale 1.23.1 caches

## 0.4.6

### Patch Changes

- 35ea9b0: New onnx link

## 0.4.5

### Patch Changes

- d3a5e26: ## Features

  - **Configurable confidence threshold** — PII detection confidence threshold is now user-configurable via an Advanced Settings modal, with live save state feedback (#199)
  - **Request/Response UI tabs** — Redesigned the main UI to display request and response data in separate tabs for better readability (#210)
  - **Loading spinner** — Added a loading spinner to the Electron app startup, replacing the blank screen during backend initialization (#201)
  - **Tour persistence** — The onboarding tour state is now stored in config and the tour is blocked until Terms & Conditions are completed (#200)

  ## Bug Fixes

  - **Fix PII count in response** — Corrected the PII entity count displayed for response data (#209)
  - **Fix DMG build** — Resolved DMG packaging issues by adding a custom `remove-locales.js` afterPack script and simplifying the build pipeline (#224)
  - **Fix PII replacement bug** — Addressed a replacement bug in the PII masking flow (part of #199)
  - **Fix code signing** — Replaced broken `--deep` ad-hoc signing with proper inside-out signing for macOS 14+ compatibility
  - **Fix release workflow** — Use draft releases to prevent immutable release errors when parallel workflows upload assets

  ## Improvements

  - **Frontend refactor** — Major refactor of `privacy-proxy-ui.tsx`, extracting logic into dedicated hooks (`useElectronSettings`, `useLogs`, `useMisclassificationReport`, `useProxySubmit`, `useServerHealth`) and utility modules (`logFormatters`, `providerHelpers`) (#202)
  - **Updated branding** — Replaced legacy Yaak branding with Kiji proxy images, icons (SVG + inverted PNG), and updated all references across docs, README, and UI (#207)
  - **Open source notice** — Added NOTICE file with third-party license attributions (#203)
  - **Contributors file** — Added CONTRIBUTORS.md (#212)

  ## Model & Dataset

  - **Updated PII model and dataset** — New quantized ONNX model with updated label mappings and tokenizer; added dataset analysis tooling (`analyze_dataset.py`); improved preprocessing pipeline (#211)

  ## Documentation

  - **HuggingFace integration docs** — New guide for customizing the PII model, including dataset upload/download from HuggingFace Hub (#213)
  - **Updated developer setup** — Added `setup-onnx` command to installation instructions in README (#210)
  - **Model documentation** — Added `docs/README.md` for model training and pipeline (#211)

  ## CI/CD & Infrastructure

  - **Updated GitHub Actions** — Overhauled CI workflows (changesets, release-dmg, release-linux, release-chrome-extension, lint-and-test); added Dependabot config; removed deprecated sign-model workflow (#204)
  - **GitHub Actions dependency bumps** — Bumped 9 GitHub Actions in the github-actions group (#220)
  - **Fixed Go version in CI** — Updated release workflows from Go 1.21 to Go 1.24 to match go.mod requirements

  ## Dependencies

  - `react-shepherd` 6.1.9 → 7.0.0 (#226)
  - `lucide-react` 0.263.1 → 0.574.0 (#214, #227)
  - `@sentry/electron` 7.5.0 → 7.7.1 (#218)
  - `webpack-cli` 5.1.4 → 6.0.1 (#215)
  - `html-webpack-plugin` 5.6.5 → 5.6.6 (#216)
  - Go dependencies group update (4 packages) (#217)
  - Development dependencies group update (17 packages) (#229)

  ## Chores

  - Cleaned up legacy assets, updated `.gitignore`, set Python version, regenerated `uv.lock` (#212)
  - removed stale screenshot

## 0.4.4

### Patch Changes

- bf50cc2: ## Features

  - **Configurable confidence threshold** — PII detection confidence threshold is now user-configurable via an Advanced Settings modal, with live save state feedback (#199)
  - **Request/Response UI tabs** — Redesigned the main UI to display request and response data in separate tabs for better readability (#210)
  - **Loading spinner** — Added a loading spinner to the Electron app startup, replacing the blank screen during backend initialization (#201)
  - **Tour persistence** — The onboarding tour state is now stored in config and the tour is blocked until Terms & Conditions are completed (#200)

  ## Bug Fixes

  - **Fix PII count in response** — Corrected the PII entity count displayed for response data (#209)
  - **Fix DMG build** — Resolved DMG packaging issues by adding a custom `remove-locales.js` afterPack script and simplifying the build pipeline (#224)
  - **Fix PII replacement bug** — Addressed a replacement bug in the PII masking flow (part of #199)

  ## Improvements

  - **Frontend refactor** — Major refactor of `privacy-proxy-ui.tsx`, extracting logic into dedicated hooks (`useElectronSettings`, `useLogs`, `useMisclassificationReport`, `useProxySubmit`, `useServerHealth`) and utility modules (`logFormatters`, `providerHelpers`) (#202)
  - **Updated branding** — Replaced legacy Yaak branding with Kiji proxy images, icons (SVG + inverted PNG), and updated all references across docs, README, and UI (#207)
  - **Open source notice** — Added NOTICE file with third-party license attributions (#203)
  - **Contributors file** — Added CONTRIBUTORS.md (#212)

  ## Model & Dataset

  - **Updated PII model and dataset** — New quantized ONNX model with updated label mappings and tokenizer; added dataset analysis tooling (`analyze_dataset.py`); improved preprocessing pipeline (#211)

  ## Documentation

  - **HuggingFace integration docs** — New guide for customizing the PII model, including dataset upload/download from HuggingFace Hub (#213)
  - **Updated developer setup** — Added `setup-onnx` command to installation instructions in README (#210)
  - **Model documentation** — Added `docs/README.md` for model training and pipeline (#211)

  ## CI/CD & Infrastructure

  - **Updated GitHub Actions** — Overhauled CI workflows (changesets, release-dmg, release-linux, release-chrome-extension, lint-and-test); added Dependabot config; removed deprecated sign-model workflow (#204)
  - **GitHub Actions dependency bumps** — Bumped 9 GitHub Actions in the github-actions group (#220)

  ## Dependencies

  - `react-shepherd` 6.1.9 → 7.0.0 (#226)
  - `lucide-react` 0.263.1 → 0.574.0 (#214, #227)
  - `@sentry/electron` 7.5.0 → 7.7.1 (#218)
  - `webpack-cli` 5.1.4 → 6.0.1 (#215)
  - `html-webpack-plugin` 5.6.5 → 5.6.6 (#216)
  - Go dependencies group update (4 packages) (#217)
  - Development dependencies group update (17 packages) (#229)

  ## Chores

  - Cleaned up legacy assets, updated `.gitignore`, set Python version, regenerated `uv.lock` (#212)
  - removed stale screenshot

## 0.4.3

### Patch Changes

- c73d4a7: ## Features

  - **Configurable confidence threshold** — PII detection confidence threshold is now user-configurable via an Advanced Settings modal, with live save state feedback (#199)
  - **Request/Response UI tabs** — Redesigned the main UI to display request and response data in separate tabs for better readability (#210)
  - **Loading spinner** — Added a loading spinner to the Electron app startup, replacing the blank screen during backend initialization (#201)
  - **Tour persistence** — The onboarding tour state is now stored in config and the tour is blocked until Terms & Conditions are completed (#200)

  ## Bug Fixes

  - **Fix PII count in response** — Corrected the PII entity count displayed for response data (#209)
  - **Fix DMG build** — Resolved DMG packaging issues by adding a custom `remove-locales.js` afterPack script and simplifying the build pipeline (#224)
  - **Fix PII replacement bug** — Addressed a replacement bug in the PII masking flow (part of #199)

  ## Improvements

  - **Frontend refactor** — Major refactor of `privacy-proxy-ui.tsx`, extracting logic into dedicated hooks (`useElectronSettings`, `useLogs`, `useMisclassificationReport`, `useProxySubmit`, `useServerHealth`) and utility modules (`logFormatters`, `providerHelpers`) (#202)
  - **Updated branding** — Replaced legacy Yaak branding with Kiji proxy images, icons (SVG + inverted PNG), and updated all references across docs, README, and UI (#207)
  - **Open source notice** — Added NOTICE file with third-party license attributions (#203)
  - **Contributors file** — Added CONTRIBUTORS.md (#212)

  ## Model & Dataset

  - **Updated PII model and dataset** — New quantized ONNX model with updated label mappings and tokenizer; added dataset analysis tooling (`analyze_dataset.py`); improved preprocessing pipeline (#211)

  ## Documentation

  - **HuggingFace integration docs** — New guide for customizing the PII model, including dataset upload/download from HuggingFace Hub (#213)
  - **Updated developer setup** — Added `setup-onnx` command to installation instructions in README (#210)
  - **Model documentation** — Added `docs/README.md` for model training and pipeline (#211)

  ## CI/CD & Infrastructure

  - **Updated GitHub Actions** — Overhauled CI workflows (changesets, release-dmg, release-linux, release-chrome-extension, lint-and-test); added Dependabot config; removed deprecated sign-model workflow (#204)
  - **GitHub Actions dependency bumps** — Bumped 9 GitHub Actions in the github-actions group (#220)

  ## Dependencies

  - `react-shepherd` 6.1.9 → 7.0.0 (#226)
  - `lucide-react` 0.263.1 → 0.574.0 (#214, #227)
  - `@sentry/electron` 7.5.0 → 7.7.1 (#218)
  - `webpack-cli` 5.1.4 → 6.0.1 (#215)
  - `html-webpack-plugin` 5.6.5 → 5.6.6 (#216)
  - Go dependencies group update (4 packages) (#217)
  - Development dependencies group update (17 packages) (#229)

  ## Chores

  - Cleaned up legacy assets, updated `.gitignore`, set Python version, regenerated `uv.lock` (#212)
  - Removed stale screenshot (#208)

## 0.4.2

### Patch Changes

- 0829d60: Correcting logs for many providers

## 0.4.1

### Patch Changes

- ec0b914: Added product tour

## 0.4.0

### Minor Changes

- e0e6aa4: Namechanges along UI changes and improvments along expansion of settings.

## 0.3.6

### Patch Changes

- 534e539: updated the build process

## 0.3.5

### Patch Changes

- 8ca3e6c: chore: ensure that root depedencies are provided in the ci/cd

## 0.3.4

### Patch Changes

- 0217f9a: Add animation and remove the cache from the ci/cd build
- bccd77a: updated signing process of dmg version

## 0.3.2

### Patch Changes

- 2cf2bc0: Introducing multiple providers

## 0.3.1

### Patch Changes

- 5f997ef: fix and updated proxy setup, updated docs and setup instructions
- 9c8bbb3: Minor proxy tweaks

## 0.3.0

### Minor Changes

- 2b80cfd: Updated terms and conditions

## 0.2.6

### Patch Changes

- 74fa991: Fix for the memory issue and transparent proxy

## 0.2.5

### Patch Changes

- Sync version numbers between root and frontend package.json files

## 0.2.4

### Patch Changes

- e8abb08: API key fix, menu fix

## 0.2.3

### Patch Changes

- 49d090d: updated linux build

## 0.2.2

### Patch Changes

- 94c40f5: Patched build

## 0.2.1

### Patch Changes

- 262db0b: fix of build issue, stalled app

## 0.2.0

### Minor Changes

- 6af54c3: Release includes change to Apache 2.0, mininal terms, transparent proxy with setup instructions, bug reporting, feedback loop

## 0.1.10

### Patch Changes

- 1640ba6: more build updates

## 0.1.9

### Patch Changes

- 4a8a56a: build patch

## 0.1.8

### Patch Changes

- 0ca0a59: New Linux release process

## 0.1.7

### Patch Changes

- 984d333: more build updates

## 0.1.6

### Patch Changes

- 87c1d27: New changeset update
- 14c1e54: updated build scripts
- 85531f0: New release via changelog

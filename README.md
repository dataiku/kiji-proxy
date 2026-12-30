# Dataiku's Kiji Privacy Proxy

<div align="center">
  <img src="src/frontend/assets/kiji_proxy_inverted.png" alt="Kiji Privacy Proxy" width="300">

  <p>
    <a href="https://github.com/dataiku/kiji-proxy/actions/workflows/release.yml"><img src="https://github.com/dataiku/kiji-proxy/actions/workflows/release.yml/badge.svg?event=push" alt="Release"></a>
    <a href="https://github.com/dataiku/kiji-proxy/actions/workflows/lint-and-test.yml"><img src="https://github.com/dataiku/kiji-proxy/actions/workflows/lint-and-test.yml/badge.svg" alt="Lint & Test"></a>
    <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache%20License%202.0-blue" alt="License: Apache 2.0"></a>
    <a href="https://github.com/dataiku/kiji-proxy/stargazers"><img src="https://img.shields.io/github/stars/dataiku/kiji-proxy?style=social" alt="GitHub Stars"></a>
    <a href="https://github.com/dataiku/kiji-proxy/issues"><img src="https://img.shields.io/github/issues/dataiku/kiji-proxy" alt="GitHub Issues"></a>
  </p>

  <p>
    <img src="https://img.shields.io/badge/go-%3E%3D1.25-00ADD8?logo=go" alt="Go Version">
    <img src="https://img.shields.io/badge/node-24.11%2B-339933?logo=node.js&logoColor=white" alt="Node Version">
    <img src="https://img.shields.io/badge/python-%3E%3D3.13-3776AB?logo=python&logoColor=white" alt="Python Version">
    <img src="https://img.shields.io/badge/platform-macOS%20%7C%20Linux-lightgrey" alt="Platform">
  </p>

  <p>
    <img src="https://img.shields.io/badge/privacy-first-green" alt="Privacy First">
    <img src="https://img.shields.io/badge/contributions-welcome-brightgreen" alt="Contributions Welcome">
    <img src="https://img.shields.io/badge/PRs-welcome-brightgreen" alt="PRs Welcome">
  </p>
</div>

**An intelligent privacy layer for AI APIs.** Kiji automatically detects and masks personally identifiable information (PII) in requests to AI services, ensuring your sensitive data never leaves your control.

Built by [575 Lab](https://www.dataiku.com/company/dataiku-for-the-future/open-source/) - Dataiku's Open Source Office.

<div align="center">
  <img src="src/frontend/assets/ui_screencast.gif" alt="Kiji Privacy Proxy UI" height="600">
</div>

---

## 🎯 Why Kiji Privacy Proxy?

When using AI services like OpenAI or Anthropic, sensitive data in your prompts gets sent to external servers. Kiji solves this by:

- **🔒 Automatic PII Protection** - ML-powered detection of 26 PII types (emails, SSNs, credit cards, etc.)
- **🎭 Seamless Masking** - Replaces sensitive data with realistic dummy values before API calls
- **🔄 Transparent Restoration** - Restores original data in responses so your app works normally
- **🎚️ Configurable Masking** - Disable specific entity types or add your own regex rules for domain-specific PII ([details](docs/08-masking-controls.md))
- **🗂️ Review & Delete Mappings** - Inspect every masked value and clear mappings from the app
- **🚀 Zero Code Changes** - Works as a transparent proxy with automatic configuration (PAC) on macOS
- **🌐 Browser-Ready** - Automatic proxy setup for Safari, Chrome - no environment variables needed
- **🧩 Chrome Extension** - Inline PII detection for ChatGPT, Claude, Gemini, and other AI chat sites ([details](docs/06-chrome-extension.md))
- **🏃 Fast Local Inference** - ONNX-optimized model runs locally, no external API calls
- **💻 Easy to Use** - Desktop app for macOS, standalone server for Linux

<div align="center">
  <img src="src/frontend/assets/chrome_extension_screencast.gif" alt="Kiji PII Guard Chrome extension intercepting input on ChatGPT" width="700">
</div>

**Use Cases:**
- Protect customer data when using ChatGPT for customer support
- Sanitize logs before sending to AI for analysis
- Comply with privacy regulations (GDPR, HIPAA, CCPA)
- Prevent accidental data leaks in development/testing

---

## ⚡ Quick Start

### For Users

**macOS (Desktop App):**

Homebrew (recommended):
```bash
brew install --cask dataiku/tap/kiji-privacy-proxy
```

Or download manually:
```bash
# Download the latest DMG from
# https://github.com/dataiku/kiji-proxy/releases
open Kiji-Privacy-Proxy-*.dmg
# Drag to Applications folder
```

**Linux (Standalone Server):**

Debian / Ubuntu (.deb):
```bash
wget https://github.com/dataiku/kiji-proxy/releases/download/vX.Y.Z/kiji-privacy-proxy_X.Y.Z_amd64.deb
sudo dpkg -i kiji-privacy-proxy_X.Y.Z_amd64.deb

# The systemd unit is installed but not enabled by default.
sudo systemctl enable --now kiji-privacy-proxy
# Or run in the foreground:
kiji-proxy
```

Other distros (tarball):
```bash
wget https://github.com/dataiku/kiji-proxy/releases/download/vX.Y.Z/kiji-privacy-proxy-X.Y.Z-linux-amd64.tar.gz
tar -xzf kiji-privacy-proxy-X.Y.Z-linux-amd64.tar.gz
cd kiji-privacy-proxy-X.Y.Z-linux-amd64

./run.sh
```

Unix socket listener (optional):
```bash
PROXY_UNIX_SOCKET_PATH="${XDG_RUNTIME_DIR:-/run/kiji-proxy}/kiji-proxy.sock" kiji-proxy
```

**`PROXY_UNIX_SOCKET_PATH` behavior**

When `PROXY_UNIX_SOCKET_PATH` is set, Kiji listens on the given Unix socket path instead of binding the main HTTP API to `PROXY_PORT`.

- If `PROXY_UNIX_SOCKET_PATH` is unset, Kiji keeps the default TCP listener behavior and binds to `PROXY_PORT`.
- If the socket file already exists, Kiji removes the stale socket before listening.
- The configured path is treated the same as the `UnixSocketPath` config field.
- The proxy creates the socket with permissions `0600`. If broader access is required, the calling process or service wrapper should adjust permissions after startup.

Example:
```bash
PROXY_UNIX_SOCKET_PATH="${XDG_RUNTIME_DIR:-/run/kiji-proxy}/kiji-proxy.sock" kiji-proxy
```

**Test It:**

*macOS (with automatic PAC):*
```bash
# Start with sudo for automatic browser configuration
cd "/Applications/Kiji Privacy Proxy.app/Contents/Resources"
sudo ./kiji-proxy

# Open browser - requests to api.openai.com automatically go through proxy!
# No configuration needed for Safari/Chrome

# For CLI tools, set environment variables:
export OPENAI_API_KEY="sk-..."
export HTTP_PROXY=http://127.0.0.1:8081
export HTTPS_PROXY=http://127.0.0.1:8081

curl https://api.openai.com/v1/chat/completions \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer $OPENAI_API_KEY" \
  -d '{
    "model": "gpt-4",
    "messages": [{"role": "user", "content": "My email is john@example.com"}]
  }'
```

*Linux (manual proxy configuration):*
```bash
# Set environment variables
export OPENAI_API_KEY="sk-..."
export HTTP_PROXY=http://127.0.0.1:8081
export HTTPS_PROXY=http://127.0.0.1:8081

curl https://api.openai.com/v1/chat/completions \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer $OPENAI_API_KEY" \
  -d '{
    "model": "gpt-4",
    "messages": [{"role": "user", "content": "My email is john@example.com"}]
  }'
```

*What happens:*
```bash
# Check logs - "john@example.com" was masked before sending to OpenAI
# Response contains the original email (restored automatically)
```

### For Developers

```bash
# Clone and setup
git clone https://github.com/dataiku/kiji-proxy.git
cd kiji-proxy

# Install dependencies
make electron-install
make setup-onnx

# Run with debugger (VSCode)
# Press F5

# Or run directly
make electron
```

**See full documentation:** [docs/README.md](docs/README.md)

---

## ✨ Key Features

- **26 PII Types Detected** - Email, phone, SSN, credit cards, addresses, URLs, and more
- **ML-Powered** - DistilBERT transformer model with ONNX Runtime ([model](https://huggingface.co/DataikuNLP/kiji-pii-model-onnx), [dataset](https://huggingface.co/datasets/DataikuNLP/kiji-pii-training-data))
- **Configurable Masking** - Disable entity types, tune sensitivity, or add custom regex patterns
- **Mapping Review** - Sortable view of masked values with per-entry and bulk delete
- **Automatic Configuration** - PAC (Proxy Auto-Config) for zero-setup browser integration on macOS
- **Real-Time Processing** - Sub-100ms latency for most requests
- **Thread-Safe** - Handles concurrent requests with isolated mappings
- **Desktop UI** - Native Electron app for macOS with visual request monitoring
- **Production Ready** - Systemd service, Docker support, comprehensive logging
- **Privacy First** - All PII processing happens locally; crash/error telemetry is [opt-in and off by default](docs/05-advanced-topics.md#telemetry--privacy), and never includes your prompts or unmasked text

---

## 📚 Documentation

Complete documentation is available in [docs/README.md](docs/README.md):

- **[Getting Started](docs/01-getting-started.md)** - Installation, configuration, first release
- **[Development Guide](docs/02-development-guide.md)** - Dev setup, debugging, workflows
- **[Building & Deployment](docs/03-building-deployment.md)** - Building from source, production deployment
- **[Release Management](docs/04-release-management.md)** - Versioning, changesets, CI/CD
- **[Advanced Topics](docs/05-advanced-topics.md)** - MITM proxy, model signing, troubleshooting
- **[Chrome Extension](docs/06-chrome-extension.md)** - Building, configuring, and publishing the PII Guard extension
- **[Customizing the PII Model](docs/07-customizing-pii-model.md)** - Training a model with your own entity types
- **[Masking Controls & Review](docs/08-masking-controls.md)** - Disable entity types, custom regex, mapping review
- **[Coding Agents (Codex & Claude Code)](docs/09-coding-agents.md)** - Route terminal coding agents through the proxy

**Quick Links:**
- [Installation Guide](docs/01-getting-started.md#quick-installation)
- [Automatic Proxy Setup (PAC)](docs/05-advanced-topics.md#transparent-proxy--mitm)
- [VSCode Debugging](docs/02-development-guide.md#vscode-debugging)
- [Build for macOS](docs/03-building-deployment.md#building-for-macos)
- [Build for Linux](docs/03-building-deployment.md#building-for-linux)
- [Masking Controls](docs/08-masking-controls.md) - disable entities, custom regex, review mappings
- [Coding Agents Setup](docs/09-coding-agents.md) - Codex & Claude Code via the proxy

---

## 🤗 HuggingFace Models & Data

The PII detection model and training data are published on HuggingFace:

| Resource | Link |
|----------|------|
| Quantized ONNX model | [`DataikuNLP/kiji-pii-model-onnx`](https://huggingface.co/DataikuNLP/kiji-pii-model-onnx) |
| Trained SafeTensors model | [`DataikuNLP/kiji-pii-model`](https://huggingface.co/DataikuNLP/kiji-pii-model) |
| Training dataset | [`DataikuNLP/kiji-pii-training-data`](https://huggingface.co/datasets/DataikuNLP/kiji-pii-training-data) |

You can train your own model or fine-tune the existing one. See [Customizing the PII Model](docs/07-customizing-pii-model.md) for the full workflow.

---

## 🏗️ Architecture

```
┌─────────────────┐    ┌──────────────---───┐        ┌─────────────────┐
│  Your App/CLI   │───►│ Kiji Privacy Proxy │───────►│  Provider API   │
│                 │    │  Forward     :8080 │        │  (Masked Data)  │
│                 │◄───┤  Transparent :8081 │◄───────┤                 │
│  Original Data  │    │  Detect / Mask /   │        │  OpenAI,        │
│                 │    │  Restore           │        │  Anthropic, ... │
└─────────────────┘    └────────────────────┘        └─────────────────┘
```

**What Happens:**
1. Your app sends request to Kiji Privacy Proxy
2. Kiji detects PII using the ML model (plus any custom regex rules) for the entity types you've enabled
3. PII is replaced with dummy data
4. Request forwarded to the provider (OpenAI, Anthropic, Gemini, Mistral) with masked data
5. Response received and PII restored
6. Original-looking response returned to your app

You control which entity types are masked and can review or delete recorded mappings from the app — see [Masking Controls & Review](docs/08-masking-controls.md).

---

## 🤝 Contributing

We welcome contributions! Here's how to help:

1. **Report Issues** - Found a bug? [Open an issue](https://github.com/dataiku/kiji-proxy/issues)
2. **Submit PRs** - See [docs/02-development-guide.md](docs/02-development-guide.md) for dev setup
3. **Improve Docs** - Documentation PRs are always welcome
4. **Share Feedback** - [Start a discussion](https://github.com/dataiku/kiji-proxy/discussions)
5. **Join our Slack** - [Slack Community](https://join.slack.com/t/dataiku-opensource/shared_invite/zt-3o6yq14rp-FTtAHZYhyru~jLZ~S6xPLA)

**Quick Contribution Guide:**
```bash
# 1. Fork and clone
git clone https://github.com/YOUR-USERNAME/kiji-proxy.git

# 2. Create feature branch
git checkout -b feature/my-feature

# 3. Make changes and add changeset
cd src/frontend
npm run changeset

# 4. Test
make test-all
make check

# 5. Submit PR
```

A few things to know before your first PR:
- **Sign the CLA** — our [CLA Assistant bot](.github/workflows/cla.yml) will comment on your first PR with a one-click link to sign Dataiku's [Individual CLA](.github/cla/CLA.md). Required before we can merge.
- **Add yourself to [CONTRIBUTORS.md](CONTRIBUTORS.md)** once your PR is merged — every kind of contribution counts (code, docs, triage, training data).

See [CONTRIBUTING.md](CONTRIBUTING.md) for detailed guidelines.

---

## 💖 Support the Project

If you find Kiji useful, here's how you can support its development:

### ⭐ Star the Repository
Click the ⭐ button at the top of this page - it helps others discover the project!

### 🐛 Report Issues & Request Features
Found a bug or have an idea? [Open an issue](https://github.com/dataiku/kiji-proxy/issues)

### 📝 Contribute Code or Documentation
Pull requests are welcome! See [CONTRIBUTING.md](CONTRIBUTING.md) for guidelines.

### 💬 Spread the Word
- Share on Twitter/LinkedIn
- Write a blog post about your experience
- Present at meetups/conferences

### 🎓 Improve the ML Model
- Contribute training data samples
- Improve PII detection accuracy
- Add support for new PII types

### 📚 Write Tutorials
- Create video tutorials
- Write integration guides
- Share use cases and examples

**Every contribution, big or small, makes a difference!**

---

## 🧪 Development

### Prerequisites

- **Go 1.25+** with CGO enabled
- **Node.js 24.x (24.11.0 or newer)**
- **Python 3.13+**
- **Rust toolchain**

### Quick Setup

```bash
# Install dependencies
make electron-install

# Run with VSCode debugger (F5)
# Or run directly
make electron
```

### Available Commands

```bash
make help              # Show all commands
make electron          # Build and run Electron app
make build-dmg         # Build macOS DMG
make build-linux       # Build Linux tarball
make test-all          # Run all tests
make check             # Code quality checks
```

See [docs/02-development-guide.md](docs/02-development-guide.md) for detailed development guide.

---

## 📦 Releases

Download the latest release from [GitHub Releases](https://github.com/dataiku/kiji-proxy/releases):

- **macOS:** `Kiji-Privacy-Proxy-{version}.dmg` (~400MB)
- **Linux (tarball):** `kiji-privacy-proxy-{version}-linux-amd64.tar.gz` (~150MB)
- **Linux (Debian/Ubuntu):** `kiji-privacy-proxy_{version}_amd64.deb`

**Automated Builds:** CI/CD builds both platforms in parallel on every release tag.

See [docs/04-release-management.md](docs/04-release-management.md) for release process.

---

## 🔒 Security

**Reporting Vulnerabilities:**

**Do not open public issues for security vulnerabilities.**

Email: opensource@dataiku.com (or contact maintainers privately). See [SECURITY.md](SECURITY.md) for what to include.

**Security Features:**
- All processing happens locally
- No external API calls for PII detection
- Optional encrypted storage for mappings
- MITM certificate for local use only

See [docs/05-advanced-topics.md#security-best-practices](docs/05-advanced-topics.md#security-best-practices) for security guidelines.

---

## 📄 License

Copyright (c) 2026 Dataiku SAS

This project is licensed under the Apache 2.0 License - see the [LICENSE](LICENSE) file for details.

---

## 🚀 Contributors

<a href="https://github.com/dataiku/kiji-proxy/graphs/contributors">
  <img src="https://contrib.rocks/image?repo=dataiku/kiji-proxy" />
</a>

---

## 🤝 Project Partners

Kiji is built in collaboration with these partners ([read the announcement](https://www.dataiku.com/stories/blog/kiji-privacy-proxy)):

<div align="center">
  <a href="https://outerbounds.com">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="src/frontend/assets/partners/outerbounds-dark.svg">
      <img src="src/frontend/assets/partners/outerbounds.svg" alt="Outerbounds" height="26">
    </picture>
  </a>&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;
  <a href="https://humansignal.com">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="src/frontend/assets/partners/humansignal-dark.svg">
      <img src="src/frontend/assets/partners/humansignal.svg" alt="HumanSignal" height="36">
    </picture>
  </a>&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;
  <a href="https://doubleword.ai">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="src/frontend/assets/partners/doubleword-dark.png">
      <img src="src/frontend/assets/partners/doubleword.png" alt="Doubleword" height="36">
    </picture>
  </a>
</div>

- **[Outerbounds](https://outerbounds.com)** — ML infrastructure: [Metaflow](https://metaflow.org) orchestrates the model training pipelines
- **[HumanSignal](https://humansignal.com)** — Data labeling: [Label Studio](https://labelstud.io) powers dataset annotation and refinement
- **[Doubleword](https://doubleword.ai)** — Inference platform used to generate the synthetic training data

---

## 🙏 Acknowledgments

- **ONNX Runtime** - Microsoft's cross-platform ML inference engine
- **HuggingFace** - DistilBERT model and tokenizers
- **Electron** - Cross-platform desktop framework
- **Go Community** - Excellent libraries and tools

---

<div align="center">
  <p>
    <strong>Made with ❤️ for privacy-conscious developers</strong>
  </p>
  <p>
    <a href="https://github.com/dataiku/kiji-proxy">GitHub</a> •
    <a href="https://github.com/dataiku/kiji-proxy/issues">Issues</a> •
    <a href="https://github.com/dataiku/kiji-proxy/discussions">Discussions</a> •
    <a href="https://join.slack.com/t/dataiku-opensource/shared_invite/zt-3o6yq14rp-FTtAHZYhyru~jLZ~S6xPLA">Slack</a> •
    <a href="docs/README.md">Documentation</a>
  </p>
</div>

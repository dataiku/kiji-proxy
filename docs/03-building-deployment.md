# Building & Deployment

This comprehensive guide covers building Dataiku's Kiji Privacy Proxy for macOS and Linux platforms, from local development builds to production deployment.

## Table of Contents

- [Overview](#overview)
- [Build Requirements](#build-requirements)
- [Build Architecture](#build-architecture)
- [Building for macOS](#building-for-macos)
- [Building for Linux](#building-for-linux)
- [Build Optimizations](#build-optimizations)
- [Production Deployment](#production-deployment)
- [Troubleshooting](#troubleshooting)

## Overview

Kiji Privacy Proxy can be built for two platforms with different deployment models:

### macOS (DMG Package)
- **Format:** Desktop application with Electron UI
- **Package:** DMG installer (~1GB)
- **Components:** Electron app + Go backend + ML model + libraries
- **User Interface:** Desktop application with web UI

### Linux (Standalone Binary)
- **Format:** Self-contained server binary with embedded web UI
- **Package:** Tarball (`*.tar.gz`, ~900MB) and Debian package
  (`*.deb`, Debian/Ubuntu) with binary and libraries
- **Components:** Go backend + embedded web UI + ML model + libraries
- **User Interface:** Web UI served at http://localhost:8080 (browser; no Electron).
  Set `KIJI_SERVE_UI=false` to run API-only (headless).

Both builds include:
- Go backend (proxy server + PII detection)
- Embedded ML model (`model/quantized/`, mDeBERTa v6.15-A)
- Embedded tokenizer files (complete set)
- ONNX Runtime library
- Static tokenizers library

## Build Requirements

### Common Requirements

- **Go:** 1.25+ with CGO enabled
- **Node.js:** 24.x (24.11.0 or newer)
- **Rust/Cargo:** Latest stable
- **Git LFS:** For model files
- **Disk Space:** 10GB free

### Platform-Specific

**macOS:**
- **Python:** 3.13+ (for ONNX Runtime)
- **Xcode Command Line Tools:** `xcode-select --install`
- **Target OS:** macOS 10.13+

**Linux:**
- **GCC/G++:** `sudo apt-get install build-essential`
- **Standard tools:** make, tar, wget

### Verify Prerequisites

```bash
# Check versions
go version          # >= 1.25
node --version      # 24.x, >= 24.11.0
rustc --version     # >= 1.56
git lfs version     # >= 2.0

# Check CGO
go env CGO_ENABLED  # Should be 1

# Pull the model files and check them against model_manifest.json
git lfs pull
./src/scripts/verify_model.sh
```

### Embedded Model

Packaged builds embed `model/quantized/`, which comes from Git LFS. You don't need a Hugging Face account to build or run Kiji. `make stage-model` checks every file against `model_manifest.json` before copying the model into the build, so an unfetched LFS pointer or mismatched weights stop the build.

At startup, Kiji extracts the model to `model/quantized` in its data directory: `~/Library/Application Support/Kiji Privacy Proxy` on macOS, and `$KIJI_DATA_PATH` or `~/.kiji-proxy` on Linux. With ONNX enabled, a packaged build exits if it can't load its model, and it also uses structured detection and dynamic padding (see [Masking Controls](08-masking-controls.md#onnx-padding)). If you load another model from Settings and it fails, Kiji keeps using the current one.

This doesn't apply when you start the binary with `-config`. That is a development mode, which loads the model and web UI from disk instead of using the embedded ones.

To reproduce the training or review the dataset, see [Reproducing the shipped model](07-customizing-pii-model.md#reproducing-the-shipped-model).

## Build Architecture

### macOS Build Structure

```
┌─────────────────────────────────────────┐
│         macOS DMG Package               │
├─────────────────────────────────────────┤
│  ┌───────────────────────────────────┐  │
│  │   Electron Application (UI)       │  │
│  └───────────────────────────────────┘  │
│                  ↓                       │
│  ┌───────────────────────────────────┐  │
│  │   Go Backend Binary               │  │
│  │   - Embedded Web UI               │  │
│  │   - Embedded ML Model             │  │
│  │   - Embedded Tokenizers           │  │
│  │   - Proxy Server                  │  │
│  │   - PII Detection Engine          │  │
│  └───────────────────────────────────┘  │
│                  ↓                       │
│  ┌───────────────────────────────────┐  │
│  │   Native Libraries                │  │
│  │   - libonnxruntime.dylib          │  │
│  │   - libtokenizers.a (static)      │  │
│  └───────────────────────────────────┘  │
└─────────────────────────────────────────┘
```

### Linux Build Structure

```
┌─────────────────────────────────────────┐
│   Linux Tarball Package                 │
├─────────────────────────────────────────┤
│  bin/kiji-proxy                          │
│    ├── Backend API Server               │
│    ├── Embedded Web UI                  │
│    ├── Embedded ML Model                │
│    ├── Embedded Tokenizers              │
│    ├── Proxy Server                     │
│    └── PII Detection Engine            │
│    (Web UI on :8080)                    │
│                                          │
│  lib/libonnxruntime.so.1.24.2           │
│                                          │
│  run.sh (launcher with LD_LIBRARY_PATH) │
│  README.txt (usage guide)               │
│  kiji-proxy.service (systemd example)   │
└─────────────────────────────────────────┘
```

## Building for macOS

### Quick Build

```bash
# One command to build everything
make build-dmg

# Output: src/frontend/release/Kiji-Privacy-Proxy-{version}.dmg
```

### Step-by-Step Build Process

The `build_dmg.sh` script performs these steps:

**1. Setup Python Environment:**

```bash
# Create virtual environment
python3 -m venv .venv
source .venv/bin/activate

# Install ONNX Runtime
pip install onnxruntime
```

**2. Extract ONNX Runtime Library:**

```bash
# Find library in Python environment
LIB_PATH=$(find .venv -name "libonnxruntime*.dylib" | head -1)

# Copy to build directory
cp "$LIB_PATH" build/libonnxruntime.1.24.2.dylib
```

**3. Build Tokenizers Library:**

```bash
cd build/tokenizers
cargo build --release
cp target/release/libtokenizers.a .
cd ../..
```

**4. Build Frontend:**

```bash
cd src/frontend
npm install
npm run build:electron
cd ../..
```

**5. Prepare Embedded Files:**

```bash
# Copy frontend (UI)
rm -rf src/backend/frontend
mkdir -p src/backend/frontend
cp -r src/frontend/dist src/backend/frontend/

# Check the model files and copy them for embedding
make stage-model
```

**6. Build Go Binary:**

```bash
# Get version from package.json
VERSION=$(cd src/frontend && node -p "require('./package.json').version")

# Build with embedded files
CGO_ENABLED=1 go build \
  -tags embed \
  -ldflags="-X main.version=${VERSION} -s -w -extldflags '-L./build/tokenizers'" \
  -o build/kiji-proxy \
  ./src/backend
```

**7. Package with Electron Builder:**

```bash
cd src/frontend

# Create symlinks (electron-builder fix)
mkdir -p node_modules
ln -sf ../../../node_modules/electron node_modules/electron
ln -sf ../../../node_modules/electron-builder node_modules/electron-builder

# Package
npm run electron:pack

cd ../..
```

**8. Create DMG:**

Uses electron-builder configuration for:
- UDZO compression
- Universal binary (Apple Silicon + Intel)
- Custom background image
- Code signing and notarization (when `CSC_LINK` is set)

**Build Time:** 15-20 minutes (first run), 5-8 minutes (cached)

### Build Flags

```bash
# Development build (fast, with debug symbols)
go build -o kiji-proxy ./src/backend

# Production build (optimized, stripped)
CGO_ENABLED=1 go build \
  -tags embed \
  -ldflags="-X main.version=${VERSION} -s -w" \
  -o kiji-proxy \
  ./src/backend
```

**Flags Explained:**
- `CGO_ENABLED=1` - Enable C library linking
- `-tags embed` - Include embedded files
- `-ldflags="-X main.version=${VERSION}"` - Inject version
- `-s -w` - Strip debug symbols (saves 20-30MB)
- `-extldflags '-L./build/tokenizers'` - Link tokenizers library

### Testing the Build

```bash
# Open DMG
open src/frontend/release/*.dmg

# Install
sudo cp -r "/Volumes/Kiji Privacy Proxy/Kiji Privacy Proxy.app" /Applications/

# Run
open "/Applications/Kiji Privacy Proxy.app"

# Check version
tail -f ~/Library/Logs/kiji-proxy/app.log
# Should show: Starting Kiji Privacy Proxy v{version}
```

## Building for Linux

### Quick Build

```bash
# Build Linux tarball
make build-linux

# Verify build
make verify-linux

# Output: release/linux/kiji-privacy-proxy-{version}-linux-amd64.tar.gz
```

### Step-by-Step Build Process

The `build_linux.sh` script performs these steps:

**1. Build Tokenizers Library:**

```bash
cd build/tokenizers
cargo build --release
cp target/release/libtokenizers.a .
cd ../..
```

**2. Download ONNX Runtime:**

```bash
cd build

# Download the official PyPI wheel if not cached (the microsoft/onnxruntime
# GitHub releases are no longer available)
curl -fLO https://files.pythonhosted.org/packages/ac/62/6f2851cf3237a91bc04cdb35434293a623d4f6369f79836929600da574ba/onnxruntime-1.24.2-cp313-cp313-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl

# Extract the shared library into the build root
unzip -o -j onnxruntime-1.24.2-cp313-cp313-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl onnxruntime/capi/libonnxruntime.so.1.24.2

# Create symlink
ln -sf libonnxruntime.so.1.24.2 libonnxruntime.so

cd ..
```

**3. Prepare Embedded Files:**

```bash
# Build the web UI (plain web build, not :electron) and stage it for embedding.
# Go //go:embed cannot reach ../, so the assets must live under src/backend/.
(cd src/frontend && npm ci && npm run build)
rm -rf src/backend/frontend/dist
mkdir -p src/backend/frontend/dist
cp -r src/frontend/dist/* src/backend/frontend/dist/

# Check the model files and copy them for embedding
make stage-model
```

**Note:** The Linux binary embeds and serves the web UI at http://localhost:8080.
Set `KIJI_SERVE_UI=false` to run API-only (headless).

**4. Build Go Binary:**

```bash
# Get version
VERSION=$(cd src/frontend && node -p "require('./package.json').version")

# Cross-compile for Linux
CGO_ENABLED=1 \
GOOS=linux \
GOARCH=amd64 \
go build \
  -tags embed \
  -ldflags="-X main.version=${VERSION}" \
  -o build/kiji-proxy \
  ./src/backend
```

**5. Create Package Structure:**

```bash
# Create directory
PACKAGE_DIR="release/linux/kiji-privacy-proxy-${VERSION}-linux-amd64"
mkdir -p ${PACKAGE_DIR}/{bin,lib}

# Copy binary
cp build/kiji-proxy ${PACKAGE_DIR}/bin/

# Copy library
cp build/libonnxruntime.so.1.24.2 ${PACKAGE_DIR}/lib/
ln -sf libonnxruntime.so.1.24.2 ${PACKAGE_DIR}/lib/libonnxruntime.so
```

**6. Create Helper Scripts:**

```bash
# run.sh - Launcher script
cat > ${PACKAGE_DIR}/run.sh << 'EOF'
#!/bin/bash
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export LD_LIBRARY_PATH="${SCRIPT_DIR}/lib:${LD_LIBRARY_PATH}"
exec "${SCRIPT_DIR}/bin/kiji-proxy" "$@"
EOF
chmod +x ${PACKAGE_DIR}/run.sh

# README.txt - Usage guide
# kiji-proxy.service - Systemd service
```

**7. Create Tarball:**

```bash
# Create archive
cd release/linux
tar -czf kiji-privacy-proxy-${VERSION}-linux-amd64.tar.gz \
  kiji-privacy-proxy-${VERSION}-linux-amd64/

# Generate checksum
sha256sum kiji-privacy-proxy-${VERSION}-linux-amd64.tar.gz > \
  kiji-privacy-proxy-${VERSION}-linux-amd64.tar.gz.sha256

cd ../..
```

**Build Time:** 8-12 minutes (first run), 3-5 minutes (cached)

### Building the Debian / Ubuntu Package (`.deb`)

The `.deb` is built by `src/scripts/build_deb.sh` using `debhelper` /
`dpkg-buildpackage`. It consumes the staging tree produced by
`build_linux.sh` (no Go/Rust toolchain runs in this step), so the Linux
tarball build must run first.

**Prerequisites (Debian/Ubuntu host):**

```bash
sudo apt-get install -y debhelper devscripts fakeroot dpkg-dev
```

**Build:**

```bash
./src/scripts/build_linux.sh   # produces release/linux/<pkg>-<ver>-linux-amd64/ + tarball
./src/scripts/build_deb.sh     # produces release/linux/kiji-privacy-proxy_<ver>_amd64.deb
```

`build_deb.sh` copies `packaging/debian/` to `./debian` at the project root,
regenerates `debian/changelog` from the project version, runs
`dpkg-buildpackage -b -us -uc` (binary-only, unsigned), moves the resulting
`.deb` + `.buildinfo` + `.changes` into `release/linux/`, generates a
`.sha256`, and removes the staged `debian/` on exit.

**Layout when installed (`dpkg -i`):**

| Path | Source |
|------|--------|
| `/opt/kiji-privacy-proxy/bin/kiji-proxy` | Go binary |
| `/opt/kiji-privacy-proxy/lib/libonnxruntime.so*` | Bundled ONNX Runtime |
| `/usr/bin/kiji-proxy` | Wrapper that sets `LD_LIBRARY_PATH` |
| `/lib/systemd/system/kiji-privacy-proxy.service` | systemd unit (not enabled by default) |

The canonical packaging files live under `packaging/debian/`. Edit them
there; `build_deb.sh` stages a working copy at the project root and cleans
it up on exit.

### Verification

The `verify_linux_build.sh` script checks:

1. ✅ Package structure (bin/, lib/, scripts)
2. ✅ Binary is executable
3. ✅ Binary starts successfully
4. ✅ Embedded files are extracted
5. ✅ All tokenizer files present (6+ files)
6. ✅ Model file present and correct size
7. ✅ Library dependencies satisfied
8. ✅ Binary size appropriate (>50MB)

```bash
make verify-linux

# Output shows checkmarks for each verification step
```

### Testing the Build

```bash
# Extract
cd release/linux
tar -xzf kiji-privacy-proxy-*-linux-amd64.tar.gz
cd kiji-privacy-proxy-*-linux-amd64

# Run
./run.sh

# Test endpoints
curl http://localhost:8080/api/health
curl http://localhost:8080/api/version
```

## Build Optimizations

### Symbol Stripping

Using `-ldflags="-s -w"` reduces binary size by 20-30MB:

```bash
# Without stripping
go build -o kiji-proxy ./src/backend

# With stripping
go build -ldflags="-s -w" -o kiji-proxy ./src/backend
```

- `-s` - Omit symbol table and debug info
- `-w` - Omit DWARF symbol table

### Model Size

The embedded model is a full-precision (FP32) export of about 1.1GB. `model.onnx` holds only the graph, and `model.onnx.data` holds the weights, so always replace both together. Keeping the weights in their own file also roughly halves peak memory compared with a single large `model.onnx`.

### DMG Compression

macOS DMG uses UDZO (zlib) compression:

```json
{
  "compression": "maximum",
  "format": "UDZO"
}
```

### Caching

Both local and CI builds cache:
- Git LFS objects (model files)
- Go modules
- Rust/Cargo dependencies
- ONNX Runtime downloads
- Node modules

## Production Deployment

### Linux Server Deployment

**1. Extract Package:**

```bash
sudo tar -xzf kiji-privacy-proxy-*-linux-amd64.tar.gz -C /opt/
cd /opt/kiji-privacy-proxy-*-linux-amd64
```

**2. Create Service User:**

```bash
sudo useradd -r -s /bin/false kiji
sudo chown -R kiji:kiji /opt/kiji-privacy-proxy-*
```

**3. Configure Environment:**

```bash
sudo tee /etc/kiji-proxy.env << EOF
OPENAI_API_KEY=your-api-key
PROXY_PORT=:8080
LOG_PII_CHANGES=false
EOF

sudo chmod 600 /etc/kiji-proxy.env
```

**4. Install Systemd Service:**

```bash
sudo cp kiji-proxy.service /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable kiji-proxy
sudo systemctl start kiji-proxy
```

**5. Verify:**

```bash
sudo systemctl status kiji-proxy
sudo journalctl -u kiji-proxy -f
curl http://localhost:8080/api/health
```

### Systemd Service Configuration

```ini
[Unit]
Description=Kiji Privacy Proxy
After=network.target

[Service]
Type=simple
User=kiji
Group=kiji
WorkingDirectory=/opt/kiji-privacy-proxy
Environment="LD_LIBRARY_PATH=/opt/kiji-privacy-proxy/lib"
EnvironmentFile=/etc/kiji-proxy.env
ExecStart=/opt/kiji-privacy-proxy/bin/kiji-proxy
Restart=on-failure
RestartSec=5s
StandardOutput=journal
StandardError=journal

[Install]
WantedBy=multi-user.target
```

### Protecting the UI (HTTP Basic Auth)

On a server the web UI exposes the dashboard, PII **mappings**, logs, and settings,
so you usually want it admin-only. Set a username and password and the proxy guards
the UI and admin API with HTTP Basic Auth:

```bash
# add to /etc/kiji-proxy.env
KIJI_BASIC_AUTH_USERNAME=admin
KIJI_BASIC_AUTH_PASSWORD=change-me
# KIJI_BASIC_AUTH_ENABLED=false   # kill switch: force auth off even if creds are set
```

- **Auth turns on automatically** once **both** `KIJI_BASIC_AUTH_USERNAME` and
  `KIJI_BASIC_AUTH_PASSWORD` are set. With neither set (the default) the UI is
  unprotected, so the desktop build and existing setups are unaffected.
- **Protected** (require credentials): the UI (`/`) and the admin/data endpoints
  `/api/mappings`, `/api/mappings/unmask`, `/api/dashboard`, `/api/logs`,
  `/api/stats`, `/api/model/*`, `/api/proxy/*`.
- **Always open** (never challenged): the LLM proxy routes `/v1/*` and `/v1beta/*`
  (so API clients with their own keys keep working), all `/api/pii/*` endpoints, and
  `/api/health` / `/api/version` (for load-balancer probes).
- Set `KIJI_BASIC_AUTH_ENABLED=false` to disable auth even when credentials are
  present (only the literal `true` keeps it on).

### Running Behind a Reverse Proxy (Rate Limits)

The API endpoints `/api/pii/check`, `/api/mappings`, `/api/mappings/unmask`,
`/api/logs`, `/api/stats` and `/api/dashboard` are rate limited per client IP
(10 requests/s, burst 20). Behind an HTTP reverse proxy (nginx, an HTTP load
balancer) every request arrives from the proxy's address, so **all clients share
one budget** unless you tell Kiji which proxies to trust:

```bash
# add to /etc/kiji-proxy.env — IPs or CIDR ranges, comma-separated
KIJI_TRUSTED_PROXIES=127.0.0.1,10.0.0.0/8
```

- When a request comes from a listed proxy, Kiji reads `X-Forwarded-For` right to
  left, skips the trusted hops, and rate-limits on the first address that is not
  a trusted proxy. Entries further left were written by the client and are ignored.
- Requests from any other address never have the header read, so clients cannot
  pick their own rate-limit key. Leave the variable unset (the default) when
  nothing sits in front of Kiji.
- List only your own proxies. A broad range such as `0.0.0.0/0` trusts every
  client and lets them fake their address again.
- An invalid entry stops the server at startup.
- Only list HTTP proxies that write `X-Forwarded-For` themselves. Docker port
  publishing and other layer-4 forwarding (NAT, TCP load balancers) do not add the
  header: either the client IP is preserved and Kiji already keys on it, or every
  request shows a shared gateway address. Do not list such a gateway, since the
  header Kiji would then accept came from the client, not from a proxy.

Your proxy must append the client address, not replace the header with a value
the client sent. For nginx:

```nginx
location / {
    proxy_pass http://127.0.0.1:8080;
    proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
}
```

### Telemetry (Crash & Error Reporting)

Telemetry is **opt-in and off by default**. To send crash/error reports to Sentry
from a server deployment, set:

```bash
# add to /etc/kiji-proxy.env
KIJI_TELEMETRY_ENABLED=true   # only the literal "true" enables it
```

Prompts, request/response bodies, and unmasked input are never sent. See
[Telemetry & Privacy](05-advanced-topics.md#telemetry--privacy) for the full list
of what is and isn't collected.

### Docker Deployment

```dockerfile
FROM ubuntu:22.04

# Install dependencies
RUN apt-get update && \
    apt-get install -y ca-certificates && \
    rm -rf /var/lib/apt/lists/*

# Copy extracted package
COPY kiji-privacy-proxy-*-linux-amd64 /app
WORKDIR /app

# Set library path
ENV LD_LIBRARY_PATH=/app/lib

# Expose port
EXPOSE 8080

# Run
CMD ["./bin/kiji-proxy"]
```

```bash
# Build
docker build -t kiji-proxy:0.1.1 .

# Run
docker run -d \
  --name kiji-proxy \
  -p 8080:8080 \
  -e OPENAI_API_KEY=your-key \
  kiji-proxy:0.1.1
```

### macOS Installation

```bash
# Download DMG
# Open and drag to Applications

# Launch
open "/Applications/Kiji Privacy Proxy.app"
```

## Troubleshooting

### Git LFS Issues

**Problem:** A model file is missing, incomplete or still an LFS pointer

```bash
# Solution: Pull LFS files
git lfs install
git lfs pull

# Check every file against model_manifest.json
./src/scripts/verify_model.sh
```

### ONNX Runtime Not Found

**Problem:** Build fails with "cannot find libonnxruntime"

**macOS:**
```bash
# Reinstall ONNX Runtime
python3 -m venv .venv
source .venv/bin/activate
pip install onnxruntime

# Find and copy
find .venv -name "libonnxruntime*.dylib" -exec cp {} build/ \;
```

**Linux:**
```bash
# Download manually
cd build
curl -fLO https://files.pythonhosted.org/packages/ac/62/6f2851cf3237a91bc04cdb35434293a623d4f6369f79836929600da574ba/onnxruntime-1.24.2-cp313-cp313-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl
unzip -o -j onnxruntime-1.24.2-cp313-cp313-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl onnxruntime/capi/libonnxruntime.so.1.24.2
```

### Tokenizers Build Failed

**Problem:** Rust compilation errors

```bash
# Install/update Rust
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh
rustup update stable

# Clean and rebuild
cd build/tokenizers
cargo clean
cargo build --release
```

### CGO Compilation Errors

**Problem:** CGO disabled or missing compiler

```bash
# Enable CGO
export CGO_ENABLED=1

# Install compiler
# macOS:
xcode-select --install

# Linux:
sudo apt-get install build-essential gcc g++
```

### Electron Build Fails

**Problem:** "Cannot compute electron version"

**Solution:** The build script automatically creates symlinks:

```bash
cd src/frontend
mkdir -p node_modules
ln -sf ../../../node_modules/electron node_modules/electron
ln -sf ../../../node_modules/electron-builder node_modules/electron-builder
```

### Binary Too Small

**Problem:** Binary is under 100MB (missing embedded files)

```bash
# Verify files were copied
ls -la src/backend/frontend/dist/
ls -la src/backend/model/quantized/

# Rebuild with embed tag
CGO_ENABLED=1 go build -tags embed ...

# Check binary size
ls -lh build/kiji-proxy
# Should be about 1.1GB
```

### Runtime Library Not Found (Linux)

**Problem:** `error while loading shared libraries`

```bash
# Use run.sh script
./run.sh

# Or set manually
export LD_LIBRARY_PATH=/path/to/lib:$LD_LIBRARY_PATH
./bin/kiji-proxy

# Or install system-wide
sudo cp lib/libonnxruntime.so.1.24.2 /usr/local/lib/
sudo ldconfig
```

## Size Reference

| Component | Size | Notes |
|-----------|------|-------|
| Go binary (macOS) | ~1.1GB | Embedded UI + model |
| Go binary (Linux) | ~1.1GB | Embedded UI + model |
| libonnxruntime (macOS) | 26MB | Dynamic library |
| libonnxruntime (Linux) | 24MB | Shared library |
| libtokenizers.a | 15MB | Static (in binary) |
| model/quantized/ | ~1.1GB | ML model (Git LFS) |
| Frontend dist | 2-5MB | React bundle |
| **Total DMG** | **~1GB** | macOS package |
| **Total Tarball** | **~900MB** | Linux package |

## Next Steps

- **Release Process:** See [Release Management](04-release-management.md)
- **Advanced Topics:** See [Advanced Topics](05-advanced-topics.md)
- **Troubleshooting:** See [BUILD_TROUBLESHOOTING.md](BUILD_TROUBLESHOOTING.md)

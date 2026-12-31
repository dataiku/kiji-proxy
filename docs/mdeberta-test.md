# Test mDeBERTa v6.15-A locally

This branch is for source builds of the Go backend. It does not replace the
model in packaged desktop releases. Use synthetic messages in an isolated
test environment. The branch includes shared masking and overlap changes
even when the candidate is off. Use main for an unchanged baseline.

## Prepare the private model

Use Python 3.11+ and a Hugging Face account with read access. Ask the owner
for the model repository ID and set MODEL_REPO to it. Keep the destination
outside the checkout. Use a fresh directory each time.

```sh
python3 -m venv .venv-test
. .venv-test/bin/activate
python -m pip install huggingface_hub==0.36.2
hf auth login
export ONNX_MODEL_DIRECTORY="$HOME/.cache/kiji-test/mdeberta-615a"
python src/scripts/prepare_mdeberta.py --repo "${MODEL_REPO:?set MODEL_REPO}" "$ONNX_MODEL_DIRECTORY"
```

Alternatively, replace `--repo "$MODEL_REPO"` with `--snapshot /path/to/package`
for a local package containing artifact-manifest.json and onnx/. The script
checks all 210 files against a pinned inventory before moving them into place.
No training data or Python runtime is needed by the proxy.

## Run a local smoke test

Use the project's Go toolchain, CGO and native tokenizer library. On macOS
with uv installed, from the repository root run

```sh
make setup-tokenizers setup-onnx
export CGO_LDFLAGS="-L$PWD/build/tokenizers"
export ONNXRUNTIME_SHARED_LIBRARY_PATH="$PWD/build/libonnxruntime.1.24.2.dylib"
KIJI_CANDIDATE_TEST_DIR="$ONNX_MODEL_DIRECTORY" go test -count=1 -v -run TestCandidate ./src/backend/pii
```

On Linux, use the matching native libraries and set the runtime path to the
ONNX Runtime 1.24.2 shared object. Confirm TestCandidateInference passes
without a skip. This runs local inference without starting a proxy server.

## Run the development backend

With the same exports and a separate development JSON configuration, run

```sh
KIJI_TEST_MDEBERTA=1 ONNX_DYNAMIC_PADDING=true go run ./src/backend -config /path/to/test-config.json
```

Keep ONNX enabled. The candidate checks every runtime file on startup and
reload, uses CRF decoding at the default 0.25 threshold and adds structured
detection including Japanese postal codes. Check for 53 CRF labels in the
startup log. A repeated postal value may also mask an identical public
reference in the same message. Review Korean and Indonesian addresses
manually. Restart without KIJI_TEST_MDEBERTA and ONNX_MODEL_DIRECTORY to
return to the configured model.

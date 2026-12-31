# Kiji PII v6.15-A release candidate

**Proposed replacement** — The next production build would embed v6.15-A FP32 as its single default CPU model in place of v5. The candidate protected every marked detail in 501 of 504 everyday messages and reduced median message latency. It still missed entire identifiers in 112 of 784 credential and financial challenge messages. This document changes no runtime defaults.

## What was evaluated

One XLM-RoBERTa-large model handles English, French, German, Spanish, Japanese, Korean and Indonesian. It uses the existing 26 PII categories and 53 BIO states. Customer identifiers map to `IDCARDNUM`, so consumers can keep the existing label vocabulary.

The evaluated Go pipeline used the FP32 ONNX export, dynamic sequence lengths, CRF decoding, a 0.25 confidence threshold, deterministic rules and overlap handling. The ONNX graph alone outputs logits. Reproducing the masking results requires the accompanying proxy changes, which are outside this documentation change.

## Privacy and unnecessary masking

Counts below measure messages after masking. Strict exposure means any marked characters survived. Material exposure excludes remnants deemed harmless by the frozen material-v1 rules. Complete exposure means at least one entire marked value survived. These counts overlap.

| Evaluation set | Messages with PII | Strict | Material | Complete |
|---|---:|---:|---:|---:|
| Everyday messages | 504 | 3 | 3 | 1 |
| Focused names | 448 | 1 | 1 | 0 |
| Ordinary conversation | 1,010 | 101 | 101 | 62 |
| Workplace | 1,819 | 61 | 49 | 12 |
| Customer IDs | 378 | 2 | 2 | 0 |
| Financial messages | 420 | 5 | 5 | 3 |
| Credentials and financial identifiers | 784 | 124 | 124 | 112 |

The last row includes complete exposures of 71 one-time codes, 24 recovery codes and 17 bank accounts. The pipeline masked 114 of 224 benign inputs in that challenge, compared with 0 of 84 everyday benign inputs. It also masked 6 of 504 marked benign spans within everyday messages.

The sets combine independent sources, scripted cases and synthetic documents. Some informed earlier model choices. Treat each row as a separate diagnostic. Pooling them would give a misleading estimate of live risk. In particular, short name tests understate the difficulty of names in conversation.

## CPU trade-offs

On a 10-core Apple M5 with 32 GiB RAM and ONNX Runtime 1.24.2, three launches each processed the same 42 messages and 14 documents after five warmups. Serial timings include Go masking and replacement generation, excluding startup, HTTP, storage and providers.

| Measurement | v5 | v6.15-A |
|---|---:|---:|
| Message median / p95 (ms) | 159.88 / 169.32 | 51.83 / 139.61 |
| Document median / p95 (ms) | 163.69 / 173.67 | 167.84 / 286.43 |
| Peak process RSS (MiB) | 3,186 | 1,712 |
| Export size (GiB) | 1.06 | 2.11 |

The v5 detector came from commit `e894963` and used fixed padding. Both runs shared the experimental masking service and structured rules. These figures compare pipeline configurations. The same 452-token document accounted for all three slowest calls. Follow-up profiling attributed about 295 of 298 ms to ONNX inference. Fourteen distinct documents give limited evidence about production tail latency.

## Reproduce the training run

The following Hugging Face links point to the exact revisions used for this run. See the [training dataset](https://huggingface.co/datasets/575-lab/kiji-pii-v6.15-a/tree/a1a88e2efec9506b2905aadbee1631452021b3d5), [training recipe and parent checkpoint](https://huggingface.co/575-lab/kiji-xlmr-large-pii-v6.15-a/blob/9fc10f5f3856bef453e2bbde75e3255f3f401d82/reproduction/README.md) and [verification report](https://huggingface.co/575-lab/kiji-xlmr-large-pii-v6.15-a/blob/9fc10f5f3856bef453e2bbde75e3255f3f401d82/reproduction/verification.json).

If access is restricted, sign in with `hf auth login` using an account that has access to both repositories. Once both repositories are publicly available without access restrictions, you can skip this step.

Run these commands from an empty directory outside the Kiji repository.

```sh
hf download 575-lab/kiji-xlmr-large-pii-v6.15-a \
  --revision 9fc10f5f3856bef453e2bbde75e3255f3f401d82 \
  --include 'reproduction/*' --local-dir kiji-615
cd kiji-615/reproduction
cat README.md
```

Follow the packaged bootstrap, offline training and verification instructions. The run continued from v6.13 using 51,400 replay records and 4,200 targeted examples. Replay includes historical Danish and Dutch records. Validation stayed fixed at 1,600 examples across the seven target languages.

On the same eight-GPU AMD environment, both epochs produced byte-identical checkpoint files at steps 1,738 and 3,476. Both runs selected step 1,738 with validation macro F1 of 0.987996. The selected Safetensors SHA-256 is `24e9305d46044e97b608280169a32171cbf3ff1caf754de84c4b41ca06699533`. This verifies the continuation from v6.13. A fresh dependency installation and earlier training stages remain unverified.

## Proposed embedded model replacement

The detector changes and the model replacement are separate reviews. The first preserves overlapping detections and adds configurable structured rules and dynamic padding. The second replaces v5 in the default production binary and enables dynamic padding for the bundled export. Structured rules remain configurable. The application would run locally without a model download, Hub account or model selection flag.

The raw export exceeds the Go linker's 2 GB data limit. The test build uses a 1.88 GB lossless archive in Git LFS. At first launch Kiji extracts about 2.11 GiB into application data. It verifies the SHA-256 hashes of all 181 files, including external tensors, tokenizer files and CRF parameters, before loading. These checks establish byte integrity. The export has no publisher signature.

### Packaged application checks

On one Apple Silicon Mac, the ad hoc–signed test build took 21–43 seconds to start with an empty cache and 1.4–1.5 seconds with a verified cache. The longer cold start occurred during another embedded test. These times are separate from the masking latencies above.

In 17 synthetic Playground requests, the text displayed as sent matched the text forwarded to the provider. One delivery message in each of the seven languages had all planted contact details masked and restored. A separate support message exposed both a one-time code and a recovery code despite the protection badge. Six Playground counts differed from Activity. These examples check the integrated path and do not estimate production accuracy.

### Before distribution

Confirm redistribution rights before publishing the Git LFS archive or packaged builds. Both contain the full model weights. Review the credential misses, misleading protection indicators, restoration risks and long-document latency. Validate the Linux package and signed macOS release separately, and retain the previous release for rollback.

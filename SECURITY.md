# Security Policy

## Reporting a vulnerability

**Please do not report security vulnerabilities in public GitHub issues, discussions, or pull requests.**

Email **opensource@dataiku.com** instead. If you can, include:

- The Kiji Privacy Proxy version, your operating system, and how you installed it
- What the vulnerability is and what an attacker could do with it
- Steps to reproduce it, or a proof of concept
- Any workaround or fix you know of

Kiji handles sensitive data, so please use made-up data in your report. Do not send real personal information, API keys, or your CA private key, and remove them from any logs you attach.

We'll acknowledge your report and coordinate disclosure with you. Please keep the details private until a fix is available.

## Supported versions

Security fixes are made against the latest release. Before you report a problem, please check whether it still happens in the [latest version](https://github.com/dataiku/kiji-proxy/releases/latest).

## What to report

Examples of problems we'd like to hear about privately:

- Personal information reaching an AI provider because masking can be bypassed
- One user or request receiving another's restored data
- Exposure of stored PII mappings, API keys, or the local CA private key
- Unauthorized access to the proxy or its local API
- Weaknesses in our build, release, or GitHub Actions workflows

The detection model can miss some personal information. If it misses an ordinary example and no security control was bypassed, please open a [bug report](https://github.com/dataiku/kiji-proxy/issues/new/choose) with made-up data.

## Using Kiji securely

See [Security Best Practices](docs/05-advanced-topics.md#security-best-practices) for setup guidance.

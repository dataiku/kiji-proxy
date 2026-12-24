---
"kiji-privacy-proxy": patch
---

Restore masked values in model responses only on word boundaries, so a short dummy such as `Li` is no longer replaced inside ordinary words like `Linux`. Applies to buffered and streamed responses.

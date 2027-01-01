---
"kiji-privacy-proxy": patch
---

Return a Chat Completions body when the client called `/v1/chat/completions` with a reasoning model, and a Responses body when the client called `/v1/responses` with a non-reasoning model. Send `max_completion_tokens` as `max_output_tokens` on that request rewrite.

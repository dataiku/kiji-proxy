---
"kiji-privacy-proxy": minor
---

Ship the mDeBERTa v6.15-A model and add rule-based detection of emails, payment cards and IBANs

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

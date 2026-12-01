---
"kiji-privacy-proxy": minor
---

Ship the multilingual mDeBERTa mix v5 model and add an Indonesian (id) UI locale

- Add the multilingual mDeBERTa mix v5 PII model, trained on a German and English training mix with TPU support (#688, #690)
- Add an Indonesian (id) UI locale (#684)
- Mask PII in the Anthropic system prompt and Gemini `systemInstruction` (#675)
- Stream embedded model files to disk on startup instead of loading them into memory (#692)
- Drop token offsets that made the detector panic in `finalizeEntity` (#686)
- Trim unbalanced brackets from detected spans and start a new entity on `I-` tags with a different label (#669, #670)
- Detect port collisions instead of silently sharing a port (#681)
- Update frontend and backend dependencies (#676, #679)

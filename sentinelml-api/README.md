---
title: SentinelML API
emoji: 🛡️
colorFrom: blue
colorTo: purple
sdk: docker
app_port: 7860
---

# SentinelML API

Inference API for the LSTM autoencoder + GraphSAGE endpoint-security models.

- `GET /health` loaded models, feature order, calibration
- `POST /predict` score one host from 12 raw windows + the current graph
- `GET /replay` recorded trained-model output around the h4 attack
- `POST /policy/dry-run` when each response would trigger for new thresholds
- Interactive docs at `/docs`

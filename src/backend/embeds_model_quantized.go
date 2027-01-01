//go:build embed && !trained
// +build embed,!trained

package main

import "embed"

// Embed the production model from model/quantized: the ONNX graph, its weights
// in model.onnx.data, the tokenizer, the label map and the CRF parameters. This
// is the default for builds with `-tags=embed`. `make stage-model` checks the
// files against model_manifest.json and copies them to
// src/backend/model/quantized/. To embed model/trained instead, build with
// `-tags=embed,trained`.
//
//go:embed model/quantized/*
var modelFiles embed.FS

// embeddedModelDir is where the embedded model files are extracted at startup and
// loaded from, relative to the app data directory.
const embeddedModelDir = "model/quantized"

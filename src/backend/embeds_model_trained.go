//go:build embed && trained
// +build embed,trained

package main

import "embed"

// Embed the full-precision (trained) model variant. Selected by adding
// `-tags=embed,trained` at build time. The build pipeline must stage the model
// files into src/backend/model/trained/ before invoking `go build` (the
// production build_dmg.sh / build_linux.sh scripts only stage the quantized
// variant today).
//
//go:embed model/trained/*
var modelFiles embed.FS

// embeddedModelDir is where the embedded model files are extracted at startup and
// loaded from, relative to the app data directory.
const embeddedModelDir = "model/trained"

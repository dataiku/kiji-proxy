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

// embeddedModelDir is the folder of the model files, relative to the app data
// directory they are extracted into, or to the binary if the package has them there.
const embeddedModelDir = "model/trained"

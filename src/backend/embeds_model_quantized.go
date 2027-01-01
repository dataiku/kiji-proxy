//go:build embed && !trained
// +build embed,!trained

package main

import "embed"

// Embed the INT8-quantized model variant. This is the default for builds with
// `-tags=embed` and matches what the production build scripts (build_dmg.sh /
// build_linux.sh) stage into src/backend/model/quantized/. To embed the
// full-precision variant instead, build with `-tags=embed,trained`.
//
//go:embed model/quantized/*
var modelFiles embed.FS

// embeddedModelDir is the folder of the model files, relative to the app data
// directory they are extracted into, or to the binary if the package has them there.
const embeddedModelDir = "model/quantized"

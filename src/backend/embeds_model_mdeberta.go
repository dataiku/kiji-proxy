//go:build embed && !trained
// +build embed,!trained

package main

import "embed"

// Production builds include all external tensors from the verified export.
//
//go:embed model/mdeberta/*
var modelFiles embed.FS

// embeddedModelDir is the on-disk directory the embedded model files are
// extracted into at startup, and the directory the runtime loads from.
const embeddedModelDir = "model/mdeberta-v615a"
const embeddedMDeBERTa = true

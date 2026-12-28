//go:build unix

package chat

import "io"

// consoleInput is only for Windows. Here keys are read as they come.
type consoleInput struct{ io.Reader }

func newConsoleInput() *consoleInput { return nil }

func (*consoleInput) pause()  {}
func (*consoleInput) resume() {}

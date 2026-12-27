package chat

import (
	"os"

	"golang.org/x/sys/windows"
	"golang.org/x/term"
)

// rawTerminal sends keys as they're typed and lets the console draw. The
// function it returns undoes both.
func rawTerminal() (func(), error) {
	in, out := int(os.Stdin.Fd()), windows.Handle(os.Stdout.Fd())
	if !term.IsTerminal(in) {
		return func() {}, nil
	}
	before, err := term.MakeRaw(in)
	if err != nil {
		return nil, err
	}
	undo := func() { _ = term.Restore(in, before) }
	var mode uint32
	if err := windows.GetConsoleMode(out, &mode); err != nil {
		return undo, nil
	}
	_ = windows.SetConsoleMode(out, mode|windows.ENABLE_PROCESSED_OUTPUT|windows.ENABLE_VIRTUAL_TERMINAL_PROCESSING|windows.DISABLE_NEWLINE_AUTO_RETURN)
	return func() {
		_ = windows.SetConsoleMode(out, mode)
		undo()
	}, nil
}

// Bubble Tea reports the size on Windows, where it comes with the keys.
func watchSize(func()) {}

func (s *screen) cursorRow() (int, bool) {
	if s == nil {
		return 0, false
	}
	s.drain()
	var info windows.ConsoleScreenBufferInfo
	if windows.GetConsoleScreenBufferInfo(windows.Handle(os.Stdout.Fd()), &info) != nil {
		return 0, false
	}
	return int(info.CursorPosition.Y - info.Window.Top), true
}

func suspend() error { return nil } // There's no shell job to come back from.

var endSignals = []os.Signal{os.Interrupt}

func endBy(os.Signal) { os.Exit(1) }

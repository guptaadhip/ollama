package chat

import (
	"bytes"
	"io"
	"slices"
	"strings"
	"sync"
	"time"

	"github.com/charmbracelet/x/ansi"
)

// screen owns the terminal. Finished text goes into the normal scrollback, and
// under it are the rows that still change. One goroutine writes, so a slow
// terminal holds up neither typing nor the answer.
//
// Between frames the cursor rests on the first live row. A narrower window wraps
// the rows under it, and that place stays right even if the window changed before
// a frame made for the old one arrives. Kitty is the exception: it only keeps track
// of the cursor after the last text.
type screen struct {
	out           io.Writer
	kitty, focus  bool   // what the terminal is asked for
	title         string // of the tab
	wake          func() // called when a frame that had to wait can be drawn
	width, height int

	waiting []step   // for the next frame
	atEnd   bool     // where the cursor rests, for kitty
	resting []string // the live rows the cursor rests after
	back    int      // how far it is from the first of them

	live     []string // the live rows on screen
	under    int      // how many older ones are still under the cursor
	unknown  bool     // what's under it isn't known
	settling bool     // the window is changing, maybe faster than the terminal tells
	page     []string // the rows on the full screen
	full     bool
	locate   bool // ask where the cursor is, after the next frame

	mu           sync.Mutex
	written      *sync.Cond
	busy, late   bool // a frame is being written, and another one waits for it
	key          bool // that one shows a key
	timer        bool
	drawn, typed time.Time
	frames       chan []byte
	open         bool
	raw          func() // puts the line settings back
}

// A step comes before the live rows of a frame.
type step struct {
	rows  []string // finished text
	over  int      // rows above the live ones that it replaces
	clear bool     // the screen first
	mode  string   // a sequence that leaves the cursor where it is
	page  int      // 1 opens the full screen, -1 closes it
	wheel bool     // for the full screen. Without it, text can be selected.
}

const (
	frameEvery = 16 * time.Millisecond

	// eraseBelow clears from the cursor's row down. The first row goes on its own:
	// tmux saves the whole screen in its history when it is erased from the top.
	eraseBelow = ansi.EraseEntireLine + ansi.SaveCursor + "\x1b[B\r" + ansi.EraseScreenBelow + ansi.RestoreCursor
	eraseAll   = ansi.EraseEntireScreen + ansi.CursorHomePosition
	askPlace   = "\x1b[18t\x1b[6n" // the size of the window, and where the cursor is
)

func newScreen(out io.Writer, width, height int, wake func()) *screen {
	s := &screen{out: out, width: width, height: height, wake: wake, frames: make(chan []byte, 1)}
	s.written = sync.NewCond(&s.mu)
	go func() {
		for frame := range s.frames {
			_, _ = s.out.Write(frame)
			s.mu.Lock()
			late := s.late
			s.busy, s.late = false, false
			s.written.Broadcast()
			s.mu.Unlock()
			if late {
				go s.wake()
			}
		}
	}()
	return s
}

// ready reports whether to draw now. If not, wake is called when it's time. A
// key doesn't wait for the frame before it, only for the last key.
func (s *screen) ready(typed bool) bool {
	s.mu.Lock()
	defer s.mu.Unlock()
	now := time.Now()
	switch wait := frameEvery - now.Sub(s.drawn); {
	case !s.open:
		return false
	case s.busy:
		s.late, s.key = true, s.key || typed
		return false
	case wait <= 0, (typed || s.key) && now.Sub(s.typed) >= frameEvery:
		if typed || s.key {
			s.typed, s.key = now, false
		}
		return true
	case !s.timer:
		s.timer = true
		time.AfterFunc(wait, func() {
			s.mu.Lock()
			s.timer = false
			s.mu.Unlock()
			s.wake()
		})
	}
	return false
}

// draw hands over a frame: what's waiting, then the live rows. Only call it when
// the screen is ready.
func (s *screen) draw(rows []string) {
	frame := s.frame(rows)
	if len(frame) == 0 {
		return
	}
	s.mu.Lock()
	s.busy, s.drawn = true, time.Now()
	s.mu.Unlock()
	s.frames <- frame
}

func (s *screen) do(steps ...step) { s.waiting = append(s.waiting, steps...) }

func (s *screen) resize(width, height int) {
	s.width, s.height = width, height
	if s.back > 0 {
		s.back = -1
		for _, row := range s.resting {
			s.back += rowHeight(row, width)
		}
	}
	s.lost()
	s.page, s.settling = nil, true
}

// lost is for when something else wrote on the screen or the terminal wrapped it
// again. The next frame starts from empty rows.
func (s *screen) lost() { s.live, s.under, s.unknown = nil, 0, true }

// top moves to the first live row.
func (s *screen) top(b *bytes.Buffer) {
	b.WriteByte('\r')
	if s.back > 0 {
		b.WriteString(ansi.CursorUp(s.back))
		s.back = 0
	}
}

func (s *screen) clear(b *bytes.Buffer) {
	b.WriteString(eraseBelow)
	s.live, s.under, s.unknown = nil, 0, false
}

func (s *screen) frame(rows []string) []byte {
	var b bytes.Buffer
	for _, step := range s.waiting {
		switch {
		case step.page > 0:
			// Live rows left there would wrap if the window gets narrower meanwhile,
			// and push the conversation up.
			s.top(&b)
			b.WriteString(eraseBelow + ansi.SetAltScreenSaveCursorMode + eraseAll)
			if step.wheel {
				b.WriteString(wheelOn)
			}
			if s.kitty { // It has a set of keys for each screen.
				b.WriteString(s.keys(true))
			}
			s.full, s.page = true, nil
		case step.page < 0:
			if s.kitty {
				b.WriteString(s.keys(false))
			}
			b.WriteString(wheelOff + ansi.ResetAltScreenSaveCursorMode)
			s.full = false
			s.lost()
		case step.mode != "":
			b.WriteString(step.mode)
		default:
			s.print(&b, step)
		}
	}
	s.waiting = nil
	if s.full {
		s.drawPage(&b, rows)
	} else {
		s.drawLive(&b, rows)
	}
	if s.locate && !s.full {
		b.WriteString(askPlace)
		s.locate = false
	}
	if b.Len() == 0 {
		return nil
	}
	return slices.Concat([]byte(ansi.SetSynchronizedOutputMode), b.Bytes(), []byte(ansi.ResetSynchronizedOutputMode))
}

func (s *screen) print(b *bytes.Buffer, step step) {
	s.top(b)
	if step.clear {
		b.WriteString(eraseAll)
		s.live, s.under, s.unknown = nil, 0, false
	}
	if step.over > 0 {
		b.WriteString(ansi.CursorUp(step.over))
	}
	if step.over > 0 || s.unknown || s.settling {
		s.clear(b) // A row that wraps where we don't expect it would leave parts of others.
	}
	s.live, s.under = nil, max(s.under, len(s.live))
	for _, row := range step.rows {
		s.put(b, row)
		b.WriteString("\r\n")
		s.under = max(0, s.under-rowHeight(row, s.width))
	}
}

func (s *screen) drawLive(b *bytes.Buffer, rows []string) {
	rows = slices.Clone(rows[max(0, len(rows)-s.height):]) // The cursor can't go back into the scrollback.
	for i, row := range rows {
		rows[i] = strings.TrimRight(row, " ") // Terminals disagree on whether to wrap those too.
	}
	if len(rows) == 0 || s.unknown {
		s.top(b)
	}
	if len(rows) == 0 {
		return
	}
	if s.unknown {
		s.clear(b)
	}
	below := max(s.under, len(s.live))
	at, end := -1, len(rows)-1
	for i, row := range rows {
		if i < len(s.live) && s.live[i] == row && !(i == end && below > len(rows)) {
			continue
		}
		if at < 0 {
			s.top(b)
			b.WriteString(ansi.ResetAutoWrapMode) // The window can be narrower by now.
			at = 0
		}
		b.WriteString("\r" + strings.Repeat("\n", i-at))
		if at = i; i == end && below > len(rows) {
			b.WriteString(eraseBelow)
		}
		s.put(b, ansi.Truncate(row, s.width, ""))
	}
	s.live, s.under = rows, 0
	if at < 0 {
		return
	}
	b.WriteString(ansi.SetAutoWrapMode)
	if !s.atEnd {
		s.back = at
		s.top(b)
		return
	}
	// On the last letter, so it's never clear past the edge of a narrower window.
	b.WriteString(strings.Repeat("\n", end-at) + ansi.CursorHorizontalAbsolute(max(1, ansi.StringWidth(rows[end]))))
	s.resting, s.back = rows, end
}

func (s *screen) drawPage(b *bytes.Buffer, rows []string) {
	rows = rows[:min(len(rows), s.height)]
	for i := range max(len(rows), len(s.page)) {
		row := ""
		if i < len(rows) {
			row = rows[i]
		}
		if i >= len(s.page) || s.page[i] != row {
			b.WriteString(ansi.CursorPosition(1, i+1))
			s.put(b, ansi.Truncate(row, s.width, ""))
		}
	}
	s.page = rows
}

// put writes a row over what was there. Rows that fill the line, or clear the
// rest of it themselves, have nothing left to clear. A tab skips columns, and so
// does a wide letter that wraps, so those rows clear their place first.
func (s *screen) put(b *bytes.Buffer, row string) {
	rows, column := rowSize(row, s.width)
	if rows > 1 {
		b.WriteString(eraseBelow)
	} else if strings.Contains(row, "\t") {
		b.WriteString(ansi.EraseLineRight)
	}
	b.WriteString(row)
	if column < s.width && !isBand(row) {
		b.WriteString(ansi.EraseLineRight)
	}
}

// rowSize is how many rows of the terminal a line takes, and where it ends in
// the last one.
func rowSize(line string, width int) (rows, column int) {
	width = max(1, width)
	if column = ansi.StringWidth(line); column <= width && !strings.Contains(line, "\t") {
		return 1, column
	}
	rows, column = 1, 0
	var state byte
	for line != "" {
		_, cells, n, next := ansi.DecodeSequence(line, state, nil)
		if line[0] == '\t' {
			column = min((column/8+1)*8, width-1)
		} else if column += cells; column > width {
			rows, column = rows+1, cells
		}
		line, state = line[n:], next
	}
	return rows, column
}

// drain waits for the terminal to take the last frame.
func (s *screen) drain() {
	s.mu.Lock()
	defer s.mu.Unlock()
	for s.busy {
		s.written.Wait()
	}
}

// acquire takes the terminal, and release gives it back as it was, for good or
// for a program that needs it.
func (s *screen) acquire() error {
	raw, err := rawTerminal()
	if err != nil {
		return err
	}
	s.mu.Lock()
	s.open, s.raw = true, raw
	s.mu.Unlock()
	s.lost()
	s.back = 0
	s.do(step{mode: "\r" + s.modes(true)})
	return nil
}

func (s *screen) release() {
	s.mu.Lock()
	open := s.open
	s.open = false
	s.mu.Unlock()
	if !open {
		return
	}
	s.drain()
	frame := s.frame(nil)
	if s.full {
		s.do(step{page: -1})
		frame = append(frame, s.frame(nil)...)
	}
	_, _ = s.out.Write(slices.Concat(frame, []byte(eraseBelow+s.modes(false))))
	s.raw()
}

// onPanic gives the terminal back before the program goes down. Defer it.
func (s *screen) onPanic() {
	if r := recover(); r != nil {
		if s != nil {
			s.release()
		}
		panic(r)
	}
}

func (s *screen) modes(on bool) string {
	pick := func(set, reset string) string {
		if on {
			return set
		}
		return reset
	}
	// Some terminals keep a stack of titles. In the others, an empty one brings back
	// their own.
	seq := pick("\x1b[22;0t\x1b]0;"+s.title+"\a", "\x1b]0;\a\x1b[23;0t")
	seq += pick(ansi.HideCursor, ansi.ShowCursor) + pick(ansi.SetBracketedPasteMode, ansi.ResetBracketedPasteMode)
	if s.focus {
		seq += pick(ansi.SetFocusEventMode+"\x1b[?2031h", "\x1b[?2031l"+ansi.ResetFocusEventMode) // And changes between dark and light.
	}
	return seq + s.keys(on)
}

// keys asks for the ones a terminal leaves out by default, such as shift+enter.
func (s *screen) keys(on bool) string {
	switch {
	case s.kitty && on:
		return ansi.PushKittyKeyboard(ansi.KittyDisambiguateEscapeCodes)
	case s.kitty:
		return ansi.PopKittyKeyboard(1)
	case !s.focus:
		return ""
	case on:
		return ansi.SetModifyOtherKeys1
	}
	return ansi.ResetModifyOtherKeys
}

const (
	wheelOn  = ansi.SetButtonEventMouseMode + ansi.SetSgrExtMouseMode
	wheelOff = ansi.ResetSgrExtMouseMode + ansi.ResetButtonEventMouseMode
)

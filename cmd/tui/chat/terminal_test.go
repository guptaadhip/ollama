package chat

import (
	"slices"
	"strconv"
	"strings"
	"unicode/utf8"

	"github.com/charmbracelet/x/ansi"
)

// terminal is just enough of one to test the screen: a grid that wraps, scrolls
// into a history, and wraps its lines again when the window changes.
type terminal struct {
	width, height int
	rows          []termRow // the history, then the screen
	x, y          int       // y counts from the first row of the screen
	full          bool      // the cursor is past the last column
	noWrap        bool
	style         string
	saved         [2]int
	main          *terminal // under the full screen
	modes         map[string]bool
	stack         int // of kitty's keys, on this screen
	rest          string
	places        []placeMsg // the answers about the cursor
	drifts        bool       // the cursor stays put when rows under it push the screen up, as in kitty
	counts        bool       // a cleared cell with a color is part of the line
	pulls         bool       // rows come back from the history when the window grows
}

type termCell struct{ text, style string }

const clearedCell = "+cleared"

// skipped is the last column of a row when a wide letter didn't fit in it.
var skipped = termCell{"", "skipped"}

type termRow struct {
	cells []termCell
	wraps bool // into the next row
}

func newTerminal(width, height int) *terminal {
	t := &terminal{width: width, height: height, modes: map[string]bool{"25": true}}
	for range height {
		t.rows = append(t.rows, t.blank())
	}
	return t
}

func (t *terminal) blank() termRow {
	row := termRow{cells: make([]termCell, t.width)}
	for i := range row.cells {
		row.cells[i].text = " "
	}
	return row
}

func (t *terminal) top() int { return len(t.rows) - t.height }

func (t *terminal) row(y int) *termRow { return &t.rows[t.top()+y] }

func (t *terminal) down() {
	if t.y < t.height-1 {
		t.y++
		return
	}
	t.rows = append(t.rows, t.blank())
	if t.main != nil {
		t.rows = t.rows[1:] // The full screen has no history.
	}
}

func (t *terminal) Write(p []byte) (int, error) {
	text := t.rest + string(p)
	t.rest = ""
	var state byte
	for text != "" {
		seq, width, n, next := ansi.DecodeSequence(text, state, nil)
		if next != ansi.NormalState {
			t.rest = text
			break
		}
		text, state = text[n:], next
		t.do(seq, width)
	}
	return len(p), nil
}

func (t *terminal) do(seq string, width int) {
	switch {
	case seq == "\n":
		t.down()
		t.full = false
	case seq == "\r":
		t.x, t.full = 0, false
	case seq == "\t":
		t.x = min((t.x/8+1)*8, t.width-1)
	case seq == ansi.SaveCursor:
		t.saved = [2]int{t.x, t.y}
	case seq == ansi.RestoreCursor:
		t.x, t.y, t.full = t.saved[0], t.saved[1], false
	case strings.HasPrefix(seq, "\x1b["):
		last := seq[len(seq)-1]
		t.csi(seq[2:len(seq)-1], last)
	case width > 0:
		if t.x+width > t.width || t.full {
			if t.noWrap {
				t.x = t.width - width
			} else {
				if row := t.row(t.y); !t.full {
					row.cells[t.x] = skipped
				}
				t.row(t.y).wraps = true
				t.x = 0
				t.down()
			}
		}
		row := t.row(t.y)
		row.cells[t.x] = termCell{seq, t.style}
		for i := 1; i < width; i++ {
			row.cells[t.x+i] = termCell{"", t.style}
		}
		t.x += width
		if t.full = t.x >= t.width; t.full {
			t.x = t.width - 1
		}
	}
}

func (t *terminal) erase(y, from, to int) {
	row := t.row(y)
	for x := from; x < to; x++ {
		row.cells[x] = termCell{" ", ""}
		if strings.Contains(t.style, "48;") || strings.Contains(t.style, "[7") {
			row.cells[x] = termCell{" ", t.style + clearedCell}
		}
	}
	if from == 0 && to == t.width {
		row.wraps = false // Writing over the row isn't enough, as in tmux.
	}
}

func (t *terminal) csi(args string, final byte) {
	n, _ := strconv.Atoi(args)
	switch final {
	case 'm':
		if t.style += "[" + args; args == "" || args == "0" || args == "0;0" {
			t.style = ""
		}
		return
	case 'A':
		t.y = max(0, t.y-max(1, n))
	case 'B':
		t.y = min(t.height-1, t.y+max(1, n))
	case 'G':
		t.x = min(max(n, 1), t.width) - 1
	case 'H':
		row, column, _ := strings.Cut(args, ";")
		y, _ := strconv.Atoi(row)
		x, _ := strconv.Atoi(column)
		t.y, t.x = min(max(y, 1), t.height)-1, min(max(x, 1), t.width)-1
	case 'K':
		if n == 2 {
			t.erase(t.y, 0, t.width)
		} else {
			t.erase(t.y, t.x, t.width)
		}
		return
	case 'J':
		if t.main == nil && (n == 2 || t.x == 0 && t.y == 0) { // Like tmux.
			for range t.height {
				t.rows = append(t.rows, t.blank())
			}
			return
		}
		t.erase(t.y, t.x, t.width)
		for y := t.y + 1; y < t.height; y++ {
			t.erase(y, 0, t.width)
		}
		return
	case 'n':
		t.places = append(t.places, placeMsg{t.y, t.width, t.height})
		return
	case 'u':
		if args[0] == '>' {
			t.stack++
		} else if args[0] == '<' {
			t.stack--
		}
		return
	case 'h', 'l':
		for _, mode := range strings.Split(strings.TrimPrefix(args, "?"), ";") {
			t.mode(mode, final == 'h')
		}
		return
	default:
		return
	}
	t.full = false
}

func (t *terminal) mode(mode string, on bool) {
	switch mode {
	case "7":
		t.noWrap = !on
	case "1049":
		if on && t.main == nil {
			main := *t
			*t = *newTerminal(t.width, t.height)
			t.main, t.modes = &main, main.modes
		} else if !on && t.main != nil {
			*t = *t.main
		}
		return
	}
	t.modes[mode] = on
}

func (r termRow) text() string {
	var b strings.Builder
	for _, cell := range r.cells {
		b.WriteString(cell.text)
	}
	return b.String()
}

// resize wraps the lines again, and keeps the cursor on the same letter.
func (t *terminal) resize(width, height int) {
	if t.main != nil {
		t.main.resize(width, height)
		main := t.main
		*t = *newTerminal(width, height)
		t.main, t.modes = main, main.modes
		return
	}
	cursor, x := t.top()+t.y, t.x
	var rows []termRow
	at, end, start := 0, 0, 0
	for from := 0; from < len(t.rows); {
		var line []termCell
		to := from
		for {
			row := t.rows[to]
			if to == cursor {
				at, end = len(rows), len(line)+x
			}
			line = append(line, row.cells...)
			if line[len(line)-1] == skipped {
				line = line[:len(line)-1]
			}
			if !row.wraps || to == len(t.rows)-1 {
				break
			}
			to++
		}
		for len(line) > 0 && (line[len(line)-1] == termCell{" ", ""} || !t.counts && strings.HasSuffix(line[len(line)-1].style, clearedCell)) {
			line = line[:len(line)-1]
		}
		if top := len(t.rows) - t.height; top >= from && top <= to {
			start = len(rows)
		}
		mine := cursor >= from && cursor <= to
		if mine {
			at = len(rows) + end/width
		}
		for first := true; first || len(line) > 0; first = false {
			row := termRow{cells: make([]termCell, 0, width)}
			for len(line) > 0 && len(row.cells) < width {
				if len(line) > 1 && line[1].text == "" && len(row.cells) == width-1 {
					row.cells = append(row.cells, skipped)
					break
				}
				row.cells, line = append(row.cells, line[0]), line[1:]
			}
			row.wraps = len(line) > 0
			for len(row.cells) < width {
				row.cells = append(row.cells, termCell{" ", ""})
			}
			rows = append(rows, row)
		}
		from = to + 1
	}
	t.width, t.height = width, height
	if t.pulls {
		start = 0
	}
	// Empty rows under the cursor go first.
	for len(rows)-1 > at && len(rows) > start+height && strings.TrimSpace(rows[len(rows)-1].text()) == "" {
		rows = rows[:len(rows)-1]
	}
	for len(rows) < start+height {
		rows = append(rows, t.blank())
	}
	for len(rows) < height {
		rows = append(rows, t.blank())
	}
	t.rows = rows
	if t.y, t.x, t.full = max(0, at-t.top()), min(end%width, width-1), false; t.drifts && !t.pulls && t.top() > start {
		t.y = min(at-start, height-1)
	}
	t.saved = [2]int{t.x, t.y}
}

// text is the history and the screen, without the empty rows at the end.
func (t *terminal) text() []string {
	var out []string
	for _, row := range t.rows {
		line := row.text()
		if strings.TrimSpace(line) == "" {
			line = ""
		}
		out = append(out, strings.TrimRight(line, " "))
	}
	return trimBlank(out)
}

// looks is the same with colors.
func (t *terminal) looks() []string {
	var out []string
	for _, row := range t.rows {
		var b strings.Builder
		for _, cell := range row.cells {
			if cell.style != "" {
				b.WriteString("<" + strings.TrimSuffix(cell.style, clearedCell) + ">")
			}
			b.WriteString(cell.text)
		}
		out = append(out, strings.TrimRight(b.String(), " "))
	}
	for len(out) > 0 && out[len(out)-1] == "" {
		out = out[:len(out)-1]
	}
	return out
}

func firstDifference(a, b []string) int {
	for i := range max(len(a), len(b)) {
		if i >= len(a) || i >= len(b) || a[i] != b[i] {
			return i
		}
	}
	return -1
}

func around(rows []string, at int) string {
	from := max(0, at-3)
	return strings.Join(slices.Clone(rows[min(from, len(rows)):min(len(rows), at+4)]), "\n")
}

func cutAt(text string, n int) string {
	for n < len(text) && !utf8.RuneStart(text[n]) {
		n++
	}
	return text[:min(n, len(text))]
}

package chat

import (
	"slices"
	"sort"
	"strings"

	"github.com/charmbracelet/x/ansi"
	"github.com/ollama/ollama/cmd/tui"
)

// liveAnswer is an answer while it's written. It comes in parts: a line of text, a
// list item, a line of code, a table. Later words only change the last one, so the
// others are printed, and an update costs the same however long the answer is.
type liveAnswer struct {
	all     strings.Builder
	text    string    // from the last printed part on, which decides the gap after it
	printed int       // the length of that part
	gap     gap       // above what's next
	begun   bool      // there was more than blank lines
	parts   parts     // finds where the last part starts
	kind    partKind  // of the last part
	code    *codeText // the block being written
	inner   liveCode  // code inside a list item
	table   *markdownTable
	tabled  int // how much of text is in the table
	long    longText
}

// above is the space between what's printed and the live rows.
func (r *liveResponse) above() []string {
	if r.apart || r.thinking.all.Len() > 0 {
		return oneRow.rows()
	}
	return r.answer.gap.rows()
}

// hold is the empty rows that keep the prompt where it is when an answer gets
// shorter, as it does when the marks around a word turn out to be bold.
func (m *transcript) hold(rows, most int) []string {
	if m.live.answer.all.Len() == 0 {
		return nil
	}
	rows += m.height + len(m.live.above())
	m.live.reached = max(m.live.reached, rows)
	return make([]string, min(m.live.reached-rows, max(0, most-rows+m.height)))
}

func (a *liveAnswer) add(text string) {
	a.all.WriteString(text)
	if !a.begun {
		text = strings.TrimLeft(text, "\r\n")
		a.begun = text != ""
	}
	a.text += text
}

// from starts over at a part of the text. Clone it, or every part would keep the
// whole text it was cut from.
func (a *liveAnswer) from(text string, printed int) {
	a.text, a.printed = strings.Clone(text), printed
	a.table, a.long = nil, longText{}
}

// commit moves the finished parts of the answer into the conversation.
func (m *transcript) commit(wordWrap bool) {
	for more := true; more; {
		switch {
		case m.live.answer.code != nil:
			more = m.commitCode()
		case wordWrap:
			more = m.commitParts()
		default:
			m.commitLines()
			more = false
		}
	}
}

// commitParts moves every part but the last, and reports whether code starts there.
func (m *transcript) commitParts() bool {
	a := &m.live.answer
	before, start, kind := a.parts.read(a.text)
	a.kind = kind
	if start > a.printed {
		m.addPart(a.text[:a.printed], a.text[a.printed:start])
		last := shorten(a.text[before:start])
		a.parts.moved(start - len(last))
		a.from(last+a.text[start:], len(last))
	}
	fence, rest, whole := strings.Cut(a.text[a.printed:], "\n")
	if !whole || !isFence(fence) {
		return false
	}
	a.code = &codeText{language: markdownCodeFenceLanguage(strings.TrimSpace(fence))}
	a.findGap()
	a.from(rest, 0)
	return true
}

// findGap finds the space above a block of code or a table.
func (a *liveAnswer) findGap() {
	_, a.gap = partRows(tui.TerminalText(a.text[:a.printed]), "```\nx\n```", 80, false, nil)
}

// commitCode moves whole lines of code, and reports whether the block ended.
func (m *transcript) commitCode() bool {
	const afterCode = "```\nx\n```\n" // What comes next only needs to know it follows code.
	a := &m.live.answer
	code, at := a.code, 0
	from := len(code.lines)
	for a.code != nil {
		line, _, whole := strings.Cut(a.text[at:], "\n")
		if !whole {
			break
		}
		at += len(line) + 1
		if isFence(line) {
			a.code = nil
		} else {
			code.add(line)
		}
	}
	m.addCode(code, from)
	if a.code == nil {
		a.parts = parts{}
		a.from(afterCode+a.text[at:], len(afterCode))
		return true
	}
	if at > 0 {
		a.from(a.text[at:], 0)
	}
	return false
}

func (m *transcript) addCode(code *codeText, from int) {
	a, to := &m.live.answer, len(code.lines)
	if code.color() {
		m.faded = true
	}
	if to > from {
		m.addToAnswer(block{rowsOf: func() []string { return hang(code.rows(from, to)) }, gap: a.gap})
		a.gap = noRow
	}
}

// commitLines moves whole lines of an answer that isn't formatted.
func (m *transcript) commitLines() {
	a := &m.live.answer
	text := a.text[a.printed:]
	done := strings.TrimRight(text[:strings.LastIndexByte(text, '\n')+1], "\n")
	if done == "" {
		return
	}
	m.addToAnswer(block{text: strings.Split(tui.TerminalText(done), "\n"), gap: a.gap})
	a.gap, a.parts = noRow, parts{}
	a.from(text[len(done)+1:], 0)
}

// addToAnswer keeps a gap after anything that isn't part of the answer.
func (m *transcript) addToAnswer(b block) {
	if m.live.apart {
		b.gap = oneRow
	}
	m.add(b)
	m.live.apart = false
}

// addPart prints part of an answer the way it looks after the part before it.
func (m *transcript) addPart(before, text string) {
	before, text = tui.TerminalText(before), tui.TerminalText(text)
	width := m.size.width - gutter
	rows, gap := partRows(before, text, width, true, nil)
	if len(rows) == 0 {
		return
	}
	m.addToAnswer(block{make: func(w int) string {
		if rows == nil || w != width {
			rows, _ = partRows(before, text, w, true, nil)
		}
		text := strings.Join(rows, "\n")
		rows = nil // It's printed now. The next time, the colors can be different.
		return text
	}, gap: gap})
}

// shorten cuts what's in the middle of a printed part. The next one only needs to
// know what kind it follows, and looks at it in every frame.
func shorten(part string) string {
	line, rest, _ := strings.Cut(part, "\n")
	if bar, more, _ := strings.Cut(rest, "\n"); strings.Contains(line, "|") && isMarkdownTableSeparator(bar) {
		for row, after, ok := strings.Cut(more, "\n"); ok && strings.Contains(row, "|"); row, after, ok = strings.Cut(more, "\n") {
			more = after
		}
		return line + "\n" + bar + "\n" + more
	}
	const enough = 40
	if len(line) > 2*enough {
		if at := strings.IndexByte(line[enough:], ' '); at > 0 {
			return line[:enough+at] + part[len(line):]
		}
	}
	return part
}

// partRows lays out text and tells how far it is from the part before it. The
// renderer decides that, so it draws both.
func partRows(before, text string, width int, scrollback bool, live *liveCode) (rows []string, above gap) {
	rows = strings.Split(renderAnswer(before+text, width, scrollback, live), "\n")
	printed := trimBlank(strings.Split(renderAnswer(before, width, scrollback, live), "\n"))
	rows = trimBlank(rows[min(len(printed), len(rows)):])
	blank := 0
	for len(rows) > 0 && strings.TrimSpace(rows[0]) == "" {
		rows, blank = rows[1:], blank+1
	}
	switch {
	case len(printed) == 0 || blank == 1:
		return rows, oneRow
	case blank == 0:
		return rows, noRow
	}
	return rows, twoRows
}

func trimBlank(rows []string) []string {
	for len(rows) > 0 && strings.TrimSpace(rows[len(rows)-1]) == "" {
		rows = rows[:len(rows)-1]
	}
	return rows
}

// end moves the rest of the answer, finished or not.
func (m *transcript) end(wordWrap bool) {
	a := &m.live.answer
	m.commit(wordWrap)
	rest := a.text[a.printed:]
	switch {
	case a.code != nil:
		if from := len(a.code.lines); strings.TrimSpace(rest) != "" && !isFence(rest) {
			a.code.add(rest)
			m.addCode(a.code, from)
		}
	case strings.TrimSpace(rest) == "":
	case wordWrap:
		m.addPart(a.text[:a.printed], rest)
	default:
		m.addToAnswer(block{text: strings.Split(tui.TerminalText(strings.TrimRight(rest, "\n")), "\n"), gap: a.gap})
	}
}

// rows lays out the part still being written.
func (a *liveAnswer) rows(width, limit int, wordWrap bool) []string {
	switch {
	case a.code != nil:
		rest := tui.TerminalText(a.text[a.printed:])
		if words := strings.TrimSpace(rest); isFence(rest) || words != "" && strings.HasPrefix("```", words) {
			rest = "" // It will end the code.
		}
		return hang(wrapHighlightedMarkdownCode(a.code.last(rest), max(1, width-1-gutter)))
	case !wordWrap:
		return strings.Split(ansi.Hardwrap(tui.TerminalText(a.text[a.printed:]), width, true), "\n")
	case a.kind == partTable:
		return a.tableRows(width, limit)
	}
	long := &a.long
	if width != long.width {
		*long = longText{width: width}
	}
	rest, before := a.text[a.printed+long.at:], ""
	if long.at == 0 {
		before = tui.TerminalText(a.text[:a.printed])
	}
	rows, gap := a.layOut(before, rest, width)
	if long.at == 0 {
		a.gap = gap
	}
	if a.kind == partText {
		rows = append(slices.Clone(long.rows), long.cut(a, rest, rows, limit)...)
	}
	return rows
}

func (a *liveAnswer) layOut(before, text string, width int) (rows []string, above gap) {
	rows, above = partRows(before, closeMarks(tui.TerminalText(text)), width, false, &a.inner)
	if len(rows) > 0 {
		rows = strings.Split(ansi.Hardwrap(strings.Join(rows, "\n"), width, true), "\n")
	}
	return rows, above
}

func (a *liveAnswer) tableRows(width, limit int) []string {
	if a.table == nil {
		a.table, a.tabled = &markdownTable{}, a.printed
		a.findGap()
	}
	for {
		line, _, whole := strings.Cut(a.text[a.tabled:], "\n")
		if !whole {
			break
		}
		if strings.TrimSpace(line) != "" {
			a.table.add(tui.TerminalText(line))
		}
		a.tabled += len(line) + 1
	}
	return a.table.draw(max(12, width-1), limit)
}

// longText keeps the rows at the top of a paragraph without line breaks, so only
// its end is laid out again.
type longText struct {
	rows  []string // the last of those
	at    int      // how much of the text is in them
	width int
	wait  int // rows until it's worth another try
}

// cut keeps what won't change of rows, and returns the rest.
func (l *longText) cut(a *liveAnswer, text string, rows []string, limit int) []string {
	if len(rows) < 2*limit+l.wait {
		return rows
	}
	lay := func(text string) []string {
		rows, _ := a.layOut("", text, l.width)
		return rows
	}
	// Marks that are still open there would change the rows after it. Then a row
	// further up can still do.
	for n := len(rows) - limit; n > len(rows)-limit-5; n-- {
		next := sort.Search(len(text), func(i int) bool { return len(lay(text[:i])) > n })
		at := strings.LastIndexByte(text[:next], ' ') + 1
		if at > 0 && slices.Equal(lay(text[:at-1]), rows[:n]) && slices.Equal(lay(text[at:]), rows[n:]) {
			l.rows = append(l.rows, rows[:n]...)
			l.rows = slices.Clone(l.rows[max(0, len(l.rows)-limit):])
			l.at, l.wait = l.at+at, 0
			return rows[n:]
		}
	}
	l.wait += limit
	return rows
}

// isFence reports whether a line starts or ends a block of code.
func isFence(line string) bool { return strings.HasPrefix(strings.TrimSpace(line), "```") }

type partKind int

const (
	partNone partKind = iota
	partText          // one line
	partItem          // of a list, with what's nested in it
	partQuote
	partTable
	partCode
	partRule // It only makes space, for what comes after it.
)

// parts finds where an answer can be cut. It reads each line once.
type parts struct {
	kind          partKind
	base, inside  int  // indents of a list item and of what belongs to it
	code          bool // in a block of code
	blank         bool // after a blank line
	header, bar   bool // the line can turn out to be the header of a table, and starts with |
	at            int  // what's read, in whole lines
	before, start int  // of the last two parts
}

// read returns where the last part starts, and the one before it.
func (p *parts) read(text string) (before, start int, kind partKind) {
	for {
		line, _, whole := strings.Cut(text[p.at:], "\n")
		if !whole {
			next := *p
			next.line(line, false)
			return next.before, next.start, next.kind
		}
		p.line(line, true)
		p.at += len(line) + 1
	}
}

func (p *parts) moved(by int) {
	p.at, p.before, p.start = p.at-by, max(0, p.before-by), max(0, p.start-by)
}

func (p *parts) line(line string, whole bool) {
	words := strings.TrimSpace(line)
	if words == "" {
		p.blank = true
		return
	}
	fence := isFence(line)
	switch {
	case p.code:
		p.code = !fence
	case p.kind != partNone && p.goesOn(line, words, whole):
		p.code = fence
	default:
		if p.kind != partNone && p.kind != partRule {
			p.before = p.start
		}
		if p.kind != partNone {
			p.start = p.at
		}
		p.begin(line, words, fence)
	}
	p.blank = false
}

func (p *parts) goesOn(line, words string, whole bool) bool {
	switch p.kind {
	case partItem:
		if item, ok := markdownListItemMatch(line); ok {
			return item.indent > p.base
		}
		return indentOf(line) >= p.inside
	case partQuote:
		return strings.HasPrefix(words, ">")
	case partTable:
		return !p.blank && (strings.Contains(line, "|") || !whole && !p.bar)
	case partText:
		if !p.header || p.blank {
			return false
		}
		if whole && isMarkdownTableSeparator(line) {
			p.kind = partTable
			return true
		}
		return !whole && strings.Trim(words, "|:- ") == ""
	}
	return false
}

func (p *parts) begin(line, words string, fence bool) {
	p.kind, p.code = partText, fence
	p.header, p.bar = strings.Contains(line, "|"), words[0] == '|'
	item, isItem := markdownListItemMatch(line)
	switch {
	case fence:
		p.kind = partCode
	case markdownThematicBreak(words):
		p.kind = partRule
	case strings.HasPrefix(words, ">"):
		p.kind = partQuote
	case isItem:
		p.kind, p.base, p.inside = partItem, item.indent, item.indent+len(item.marker)+1
	}
}

// liveThoughts lays out thinking as it's written, each finished line once.
type liveThoughts struct {
	all   strings.Builder
	rows  []string
	read  int
	width int
}

func (t *liveThoughts) lines(width, limit int) []string {
	if width != t.width {
		t.rows, t.read, t.width = nil, 0, width
	}
	text := t.all.String()
	for {
		line, _, whole := strings.Cut(text[t.read:], "\n")
		if !whole {
			return trimBlank(slices.Concat(t.rows[max(0, len(t.rows)-limit):], wrapThought(line, width)))
		}
		if strings.TrimSpace(line) != "" || len(t.rows) > 0 {
			t.rows = append(t.rows, wrapThought(line, width)...)
		}
		t.read += len(line) + 1
	}
}

package chat

import (
	"slices"
	"strings"

	"github.com/charmbracelet/lipgloss"
	"github.com/charmbracelet/x/ansi"
	"github.com/ollama/ollama/cmd/tui"
)

// liveAnswer is an answer while it's written. What later words can't change
// moves to the scrollback: a line of text, a list item, a line of code, a table.
// Only the last of those is laid out again, so an update costs the same however
// long the answer is.
type liveAnswer struct {
	all     strings.Builder
	text    string // from the last printed part on, which decides the gap after it
	printed int    // the length of that part
	joins   bool   // no gap above what's next
	section bool   // or two rows, for a new part of the answer
	parts   parts
	code    *codeText // the block being written
	inner   liveCode  // code inside a list item
	table   *markdownTable
	tabled  int // how much of text is in the table
}

// above is the space between what's printed and the live rows.
func (r *liveResponse) above() []string {
	apart := r.apart || r.thinking.all.Len() > 0
	if r.answer.joins && !apart {
		return nil
	}
	return (&block{section: r.answer.section && !apart}).above()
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
	a.text += text
}

// from starts over at a part of the text. Clone it, or every part would keep the
// whole text it was cut from.
func (a *liveAnswer) from(text string, printed int) {
	a.text, a.printed = strings.Clone(text), printed
	a.table = nil
}

// commit moves the finished parts of the answer into the conversation.
func (m *transcript) commit(wordWrap bool) {
	a := &m.live.answer
	if a.code == nil && a.printed == 0 && a.parts.kind == partNone && !a.joins {
		a.text = strings.TrimLeft(a.text, "\r\n")
		a.parts = parts{}
	}
	for {
		if a.code != nil {
			if !m.commitCode() {
				return
			}
			continue
		}
		if !wordWrap {
			m.commitLines()
			return
		}
		before, start := a.parts.read(a.text)
		if start > a.printed {
			m.addPart(a.text[:a.printed], a.text[a.printed:start])
			a.parts.moved(before)
			a.from(a.text[before:], start-before)
		}
		fence, rest, whole := strings.Cut(a.text[a.printed:], "\n")
		if !whole || !strings.HasPrefix(strings.TrimSpace(fence), "```") {
			return
		}
		a.code = &codeText{language: markdownCodeFenceLanguage(strings.TrimSpace(fence))}
		a.block()
		a.from(rest, 0)
	}
}

// block finds the space above a block of code or a table.
func (a *liveAnswer) block() {
	_, a.joins, a.section = partRows(tui.TerminalText(a.text[:a.printed]), "```\nx\n```", 80, false, nil)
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
		if strings.HasPrefix(strings.TrimSpace(line), "```") {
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
	if to > from {
		m.addToAnswer(block{rowsOf: func() []string { return hang(code.rows(from, to)) }, joins: a.joins, section: a.section})
		a.joins, a.section = true, false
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
	m.addToAnswer(block{text: strings.Split(tui.TerminalText(done), "\n"), joins: a.joins})
	a.joins, a.section, a.parts = true, false, parts{}
	a.from(text[len(done)+1:], 0)
}

// addToAnswer keeps a gap after anything that isn't part of the answer.
func (m *transcript) addToAnswer(b block) {
	b.joins, b.section = b.joins && !m.live.apart, b.section && !m.live.apart
	m.add(b)
	m.live.apart = false
}

// addPart prints part of an answer the way it looks after what's before it.
func (m *transcript) addPart(before, text string) {
	before, text = tui.TerminalText(before), tui.TerminalText(text)
	rows, joins, section := partRows(before, text, m.size.width, true, nil)
	if len(rows) == 0 {
		return
	}
	m.addToAnswer(block{make: func(width int) string {
		rows, _, _ := partRows(before, text, width, true, nil)
		return strings.Join(rows, "\n")
	}, joins: joins, section: section})
}

func partRows(before, text string, width int, scrollback bool, live *liveCode) (rows []string, joins, section bool) {
	rows = strings.Split(renderAnswer(before+text, width, scrollback, live), "\n")
	above := trimBlank(strings.Split(renderAnswer(before, width, scrollback, live), "\n"))
	rows = trimBlank(rows[min(len(above), len(rows)):])
	gap := 0
	for len(rows) > 0 && strings.TrimSpace(rows[0]) == "" {
		rows, gap = rows[1:], gap+1
	}
	return rows, len(above) > 0 && gap == 0, len(above) > 0 && gap > 1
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
		if from := len(a.code.lines); strings.TrimSpace(rest) != "" && !strings.HasPrefix(strings.TrimSpace(rest), "```") {
			a.code.add(rest)
			m.addCode(a.code, from)
		}
	case strings.TrimSpace(rest) == "":
	case wordWrap:
		m.addPart(a.text[:a.printed], rest)
	default:
		m.addToAnswer(block{text: strings.Split(tui.TerminalText(strings.TrimRight(rest, "\n")), "\n"), joins: a.joins})
	}
}

// rows lays out the part still being written.
func (a *liveAnswer) rows(width, limit int, wordWrap bool) []string {
	if a.code == nil && wordWrap && a.parts.kind == partTable {
		return a.tableRows(width, limit)
	}
	rest := tui.TerminalText(a.text[a.printed:])
	switch {
	case a.code != nil:
		if words := strings.TrimSpace(rest); words != "" && (strings.HasPrefix("```", words) || strings.HasPrefix(words, "```")) {
			rest = "" // It will end the code.
		}
		return hang(wrapHighlightedMarkdownCode(a.code.last(rest), max(1, width-1-gutter)))
	case !wordWrap:
		return strings.Split(ansi.Hardwrap(rest, width, true), "\n")
	}
	rows, joins, section := partRows(tui.TerminalText(a.text[:a.printed]), closeMarks(rest), width, false, &a.inner)
	if a.joins, a.section = joins, section; len(rows) == 0 {
		return nil
	}
	return strings.Split(ansi.Hardwrap(strings.Join(rows, "\n"), width, true), "\n")
}

func (a *liveAnswer) tableRows(width, limit int) []string {
	if a.table == nil {
		a.table, a.tabled = &markdownTable{}, a.printed
		a.block()
	}
	for {
		line, _, whole := strings.Cut(a.text[a.tabled:], "\n")
		if !whole {
			break
		}
		a.table.add(tui.TerminalText(line))
		a.tabled += len(line) + 1
	}
	return a.table.draw(max(12, width-1), limit)
}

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
func (p *parts) read(text string) (before, start int) {
	for {
		line, _, whole := strings.Cut(text[p.at:], "\n")
		if !whole {
			next := *p
			next.line(line, false)
			return next.before, next.start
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
	fence := strings.HasPrefix(words, "```")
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

// codeText is code that's printed as it's written. Every part of the block shares
// it, so a new theme colors all of them once.
type codeText struct {
	language, style string
	lines, colored  []string
}

func (c *codeText) add(line string) {
	c.lines = append(c.lines, strings.ReplaceAll(tui.TerminalText(strings.TrimRight(line, "\r")), "\t", "    "))
}

func (c *codeText) rows(from, to int) []string {
	if style := markdownCodeStyle(); style != c.style {
		c.style, c.colored = style, nil
	}
	if len(c.colored) < len(c.lines) {
		c.colored = append(c.colored, colorFrom(c.language, c.lines, len(c.colored))...)
	}
	return slices.Clone(c.colored[from:to])
}

// last colors the line being written.
func (c *codeText) last(line string) string {
	colored, _ := colorCode(c.language, strings.ReplaceAll(line, "\t", "    "))
	return colored
}

// liveThoughts lays out thinking as it's written, each finished line once.
type liveThoughts struct {
	all   strings.Builder
	rows  []string
	read  int
	width int
	dark  bool
}

func (t *liveThoughts) lines(width, limit int) []string {
	if dark := lipgloss.HasDarkBackground(); width != t.width || dark != t.dark {
		t.rows, t.read, t.width, t.dark = nil, 0, width, dark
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

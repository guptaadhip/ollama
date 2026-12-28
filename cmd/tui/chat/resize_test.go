package chat

import (
	"fmt"
	"math/rand"
	"regexp"
	"strings"
	"testing"

	tea "github.com/charmbracelet/bubbletea"
	"github.com/charmbracelet/lipgloss"
	"github.com/muesli/termenv"
	"github.com/ollama/ollama/agent"
)

var numbered = regexp.MustCompile(`n\d{3}`)

// A window that changes size while an answer is written must not lose, repeat or
// reorder anything in the scrollback.
func TestResizeDuringAnswer(t *testing.T) {
	profile := lipgloss.ColorProfile()
	lipgloss.SetColorProfile(termenv.TrueColor)
	defer lipgloss.SetColorProfile(profile)
	for seed := range int64(150) {
		r := rand.New(rand.NewSource(seed))
		width, height := 50+r.Intn(70), 20+r.Intn(16)
		term := newTerminal(width, height)
		term.pulls = r.Intn(2) == 0
		fmt.Fprint(term, strings.Repeat("shell\r\n", r.Intn(height)))
		m := &chatModel{ctx: t.Context(), layout: newLayout(80, 24), turn: testTurn(t), state: State{
			SessionState: SessionState{Model: "writer"}, Preferences: Preferences{WordWrap: true},
		}}
		m.screen, m.input = newScreen(term, width, height, func() {}), &keyInput{}
		m.screen.open, m.screen.atEnd = true, r.Intn(2) == 0
		term.drifts, term.counts = m.screen.atEnd, !m.screen.atEnd && r.Intn(2) == 0
		m.transcript.wrapsBands = term.counts
		told := tea.WindowSizeMsg{Width: width, Height: height}
		m.measure = func() tea.Msg { return told }
		answers := func() { // from the terminal about its cursor
			for ; len(term.places) > 0; term.places = term.places[1:] {
				if m.input.places.Add(-1) == 0 {
					m.update(term.places[0])
				}
			}
		}
		frame := func() {
			m.draw()
			m.screen.drain()
		}
		m.update(tea.WindowSizeMsg{Width: width, Height: height})
		m.transcript.user("the question")
		frame()
		kind := r.Intn(3)
		var trail []string
		late := 0
		n := 0
		text := ""
		for i := range 150 {
			if text == "" {
				line := fmt.Sprintf("n%03d with %s", n, strings.Repeat("some words ", r.Intn(12)))
				n++
				switch kind {
				case 0:
					text = line + "\n\n"
				case 1:
					text = "- " + line + "\n"
				case 2:
					if text = line + "\n"; n == 1 {
						text = "```\n" + text
					}
				}
			}
			if r.Intn(3) > 0 {
				answers()
			}
			cut := min(len(text), 1+r.Intn(40))
			m.update(streamFrame{delta: agent.Event{Payload: &agent.MessageDelta{Content: text[:cut]}}})
			text = text[cut:]
			if r.Intn(8) == 0 {
				for range 2 { // A redraw that's under way gets there first.
					answers()
					frame()
				}
				w, h := min(max(40, width+r.Intn(61)-30), 130), min(max(20, height+r.Intn(11)-5), 40)
				if seed%3 == 0 && r.Intn(3) == 0 && !m.screen.settling {
					w = 9 + r.Intn(12) // Narrower than the layout goes.
				}
				if liveFits(m, term.width, w, h) {
					width, height = w, h
				}
				term.resize(width, height)
				trail = append(trail, fmt.Sprintf("%d: %dx%d", i, width, height))
				late = 0
				if m.screen.settling && !m.screen.atEnd { // Some terminals tell of the next change a while later.
					late = r.Intn(5)
				}
			}
			if late--; late < 0 && (told.Width != width || told.Height != height) {
				told = tea.WindowSizeMsg{Width: width, Height: height}
				if r.Intn(2) == 0 {
					frame() // before the news of the new size
				}
				m.update(told)
				frame()
			}
			if r.Intn(4) == 0 { // and for a while nothing changed
				m.update(resizedMsg(m.layout))
			}
			frame()
			if told.Width != width || told.Height != height {
				continue // Not everything can be right until the terminal tells.
			}

			all := strings.Join(term.text(), "\n")
			var want []string
			for j := range n {
				want = append(want, fmt.Sprintf("n%03d", j))
			}
			got := numbered.FindAllString(strings.Join(strings.Fields(all), " "), -1)
			tall := len(m.transcript.live.lines)+8 > height
			if len(got) == len(want)-1 && (text != "" || tall) {
				want = want[:len(got)] // The last number is on its way, or over the top of the screen.
			}
			if strings.Join(got, " ") != strings.Join(want, " ") {
				t.Fatalf("seed %d, step %d, kind %d: got %s\n%s\n%s", seed, i, kind, strings.Join(got, " "), strings.Join(trail, "\n"), all)
			}
			if c := strings.Count(strings.Join(strings.Fields(all), ""), "thequestion"); c != 1 {
				t.Fatalf("seed %d, step %d: the question is there %d times\n%s\n%s", seed, i, c, strings.Join(trail, "\n"), all)
			}
		}
	}
}

// liveFits reports whether the live rows still fit when the terminal wraps them
// again. If they don't, it pushes some into the scrollback, where they stay.
func liveFits(m *chatModel, from, width, height int) bool {
	live := block{printed: m.screen.live}
	if m.transcript.wrapsBands {
		live.wide = from
	}
	rows := live.height(width)
	return rows > 0 && rows <= height-4 // It can grow before the program hears of it.
}

// Going back to a message and sending it again can happen between two frames.
func TestReplacedMessageLeavesNothingBehind(t *testing.T) {
	term := newTerminal(60, 30)
	m := &chatModel{ctx: t.Context(), layout: newLayout(60, 30), turn: testTurn(t)}
	m.transcript.size = m.layout
	m.screen, m.input = newScreen(term, 60, 30, func() {}), &keyInput{}
	m.screen.open = true
	m.measure = func() tea.Msg { return nil }
	frame := func() { m.draw(); m.screen.drain() }
	message := func(text string) draft { return draft{input: []rune(text)} }
	m.transcript.add(plain("the header"))
	for _, text := range []string{"first", "second", "third"} {
		m.send(message(text))
		m.transcript.add(plain("answer to " + text))
		frame()
	}
	m.goBack(2)
	m.turn.replacing = &replacement{at: 2, draft: message("third, again")}
	m.back = goingBack{}
	m.composer.reset()
	m.replaceSent()
	frame()
	got := strings.Join(term.text(), "\n")
	for text, want := range map[string]int{"the header": 1, "first": 2, "second": 2, "third": 1, "third, again": 1} {
		if n := strings.Count(got, text); n != want {
			t.Errorf("%q is there %d times, want %d", text, n, want)
		}
	}
	if t.Failed() {
		t.Log(got)
	}
}

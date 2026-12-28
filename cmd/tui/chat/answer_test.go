package chat

import (
	"fmt"
	"math/rand"
	"slices"
	"strings"
	"testing"
	"unicode/utf8"

	"github.com/charmbracelet/lipgloss"
	"github.com/muesli/termenv"
	"github.com/ollama/ollama/agent"
	"github.com/ollama/ollama/api"
)

func sampleAnswer(r *rand.Rand) string {
	words := func(n int) string {
		all := []string{"the", "answer", "**keeps**", "its", "`place`", "while", "_more_", "arrives", "日本語", "👍", "[here](https://ollama.com)", "a*b", "1.5"}
		var out []string
		for range 1 + r.Intn(n) {
			out = append(out, all[r.Intn(len(all))])
		}
		return strings.Join(out, " ")
	}
	var b strings.Builder
	for range 1 + r.Intn(7) {
		switch r.Intn(10) {
		case 0:
			b.WriteString([]string{"## ", "### "}[r.Intn(2)] + words(5) + "\n")
		case 9:
			b.WriteString([]string{"---", "***", "- - -"}[r.Intn(3)] + "\n")
		case 1, 2:
			mark := []string{"-", "*", "1."}[r.Intn(3)]
			for i := range 1 + r.Intn(5) {
				if mark == "1." {
					fmt.Fprintf(&b, "%d. %s\n", i+1, words(18))
				} else {
					b.WriteString(mark + " " + words(18) + "\n")
				}
				switch r.Intn(6) {
				case 0:
					b.WriteString("   - " + words(6) + "\n   - " + words(6) + "\n")
				case 1:
					b.WriteString("\n   " + words(12) + "\n\n")
				case 2:
					b.WriteString("   ```sh\n   echo " + words(3) + "\n\n   ls\n   ```\n")
				case 3:
					b.WriteString("\n")
				}
			}
		case 3, 4:
			b.WriteString("```" + []string{"go", "", "python"}[r.Intn(3)] + "\n")
			for range r.Intn(6) {
				b.WriteString([]string{"func main() {", "\treturn nil // " + words(3), "", "x = \"text\" # note", "}", "- not a list"}[r.Intn(6)] + "\n")
			}
			b.WriteString("end()\n```\n")
		case 5:
			b.WriteString("| Name | " + words(3) + " |\n|---|:-:|\n")
			for range r.Intn(6) {
				b.WriteString("| " + words(3) + " | " + words(9) + " |\n")
			}
		case 6:
			b.WriteString("> " + words(12) + "\n> " + words(4) + "\n")
		default:
			b.WriteString(words(40) + "\n")
			if r.Intn(4) == 0 {
				b.WriteString(words(9) + "\n")
			}
		}
		if r.Intn(4) > 0 {
			b.WriteString("\n")
		}
	}
	return b.String()
}

// gaps is the rows with no gap over two rows high.
func gaps(rows []string) string {
	var out []string
	for _, row := range rows {
		if strings.TrimSpace(stripChatANSI(row)) == "" {
			if n := len(out); n > 1 && out[n-1] == "" && out[n-2] == "" {
				continue
			}
			row = ""
		}
		out = append(out, row)
	}
	return strings.Trim(strings.Join(out, "\n"), "\n")
}

// However an answer arrives, it ends up like one that was there from the start,
// and the prompt under it never moves up on the way.
func TestStreamedAnswerMatchesWholeAnswer(t *testing.T) {
	profile := lipgloss.ColorProfile()
	lipgloss.SetColorProfile(termenv.TrueColor)
	defer lipgloss.SetColorProfile(profile)
	for seed := range int64(300) {
		r := rand.New(rand.NewSource(seed))
		answer := sampleAnswer(r)
		width, wrap := 40+r.Intn(60), r.Intn(8) > 0
		m := chatModel{layout: newLayout(width, 30), turn: testTurn(t), state: State{Preferences: Preferences{WordWrap: wrap}}}
		m.transcript.size = m.layout
		height, last := 0, ""
		for at := 0; at < len(answer); {
			to := min(len(answer), at+1+r.Intn(9))
			m.transcript.event(agent.Event{Payload: &agent.MessageDelta{Content: answer[at:to]}}, m.state)
			at = to
			live := m.frame()
			now := len(live)
			for _, b := range m.transcript.blocks {
				for _, row := range b.printed {
					now += rowHeight(row, width)
				}
			}
			if now < height {
				t.Fatalf("seed %d: the prompt moved up from %d to %d after %q\nbefore:\n%s\nafter:\n%s", seed, height, now, answer[max(0, at-60):at], last, strings.Join(live, "\n"))
			}
			height, last = now, strings.Join(live, "\n")
		}
		m.transcript.flush(m.state)
		got := gaps(m.transcript.all(m.layout.width))

		whole := chatModel{layout: m.layout, state: m.state}
		whole.transcript.size = m.layout
		whole.loadTranscript([]api.Message{{Role: "assistant", Content: answer}})
		if want := gaps(whole.transcript.all(m.layout.width)); got != want {
			a, b := strings.Split(got, "\n"), strings.Split(want, "\n")
			at := firstDifference(a, b)
			t.Fatalf("seed %d, width %d, wrap %v, row %d:\n%s\n\nwant:\n%s\n\nfrom %q", seed, width, wrap, at, around(a, at), around(b, at), answer)
		}
	}
}

// While it's written, an answer looks the way it would if this were all of it.
func TestAnswerIsRightAtEveryStep(t *testing.T) {
	profile := lipgloss.ColorProfile()
	lipgloss.SetColorProfile(termenv.TrueColor)
	defer lipgloss.SetColorProfile(profile)
	for seed := range int64(40) {
		r := rand.New(rand.NewSource(seed))
		answer := sampleAnswer(r)
		m := chatModel{layout: newLayout(150, 200), turn: testTurn(t), state: State{Preferences: Preferences{WordWrap: true}}}
		m.transcript.size = m.layout
		for at := 0; at < len(answer); {
			to := min(len(answer), at+1+r.Intn(9))
			for to < len(answer) && !utf8.RuneStart(answer[to]) {
				to++
			}
			m.transcript.event(agent.Event{Payload: &agent.MessageDelta{Content: answer[at:to]}}, m.state)
			at = to
			m.frame()
			shown := m.transcript.all(m.layout.width)
			if len(m.transcript.live.lines) > 0 {
				shown = slices.Concat(shown, m.transcript.live.above(), hang(m.transcript.live.lines))
			}
			got := stripChatANSI(gaps(shown))
			want := stripChatANSI(gaps(hang(strings.Split(renderAnswer(closeMarks(answer[:at]), m.layout.width-gutter, false, nil), "\n"))))
			if got != want {
				a, b := strings.Split(got, "\n"), strings.Split(want, "\n")
				row := firstDifference(a, b)
				t.Fatalf("seed %d, after %q, row %d:\n%s\n\nwant:\n%s", seed, answer[max(0, at-60):at], row, around(a, row), around(b, row))
			}
		}
	}
}

// Only the end of a paragraph is laid out again, and it still looks the same.
func TestLongParagraph(t *testing.T) {
	for seed := range int64(6) {
		r := rand.New(rand.NewSource(seed))
		words := []string{"the", "answer", "**keeps", "its**", "`place`", "while", "_more_", "arrives", "日本語", "👍", "[here](https://ollama.com)", "a*b", "1.5", "|"}
		m := chatModel{layout: newLayout(40+r.Intn(60), 12), turn: testTurn(t), state: State{Preferences: Preferences{WordWrap: true}}}
		m.transcript.size = m.layout
		var text strings.Builder
		text.WriteString("Text")
		m.transcript.event(agent.Event{Payload: &agent.MessageDelta{Content: "Text"}}, m.state)
		for range 1500 {
			word := " " + words[r.Intn(len(words))]
			text.WriteString(word)
			m.transcript.event(agent.Event{Payload: &agent.MessageDelta{Content: word}}, m.state)
			m.frame()
		}
		got := m.transcript.live.lines
		want := strings.Split(renderAnswer(closeMarks(text.String()), m.layout.width-gutter, false, nil), "\n")
		if len(got) < 12 || !slices.Equal(got[len(got)-12:], want[len(want)-12:]) {
			t.Fatalf("seed %d: %q, want %q", seed, got[max(0, len(got)-12):], want[len(want)-12:])
		}
		if len(got) > 100 {
			t.Fatalf("seed %d: %d rows are kept", seed, len(got))
		}
	}
}

func TestLiveTableFollowsTheTheme(t *testing.T) {
	profile, dark := lipgloss.ColorProfile(), lipgloss.HasDarkBackground()
	lipgloss.SetColorProfile(termenv.TrueColor)
	defer func() { lipgloss.SetColorProfile(profile); lipgloss.SetHasDarkBackground(dark) }()
	rows := func(dark bool) []string {
		lipgloss.SetHasDarkBackground(dark)
		m := chatModel{layout: newLayout(60, 30), turn: testTurn(t), state: State{Preferences: Preferences{WordWrap: true}}}
		m.transcript.size = m.layout
		for _, text := range []string{"| `a` | b |\n|---|---|\n| `c` | d |\n", "| `e` | f |\n"} {
			m.transcript.event(agent.Event{Payload: &agent.MessageDelta{Content: text}}, m.state)
			m.frame()
			lipgloss.SetHasDarkBackground(false)
			m.transcript.recolor()
		}
		return m.transcript.live.lines
	}
	if got, want := rows(true), rows(false); !slices.Equal(got, want) {
		t.Fatalf("kept the old colors: %q, want %q", got, want)
	}
}

// What an update costs depends on the part being written, not on the answer.
func TestLongAnswerKeepsLittle(t *testing.T) {
	for name, line := range map[string]string{
		"text": "A line of the answer.\n", "list": "- An item of the list\n", "loose list": "- An item\n\n",
		"numbers": "1. An item\n   - with another\n", "code": "\treturn nil\n",
	} {
		m := chatModel{layout: newLayout(80, 24), turn: testTurn(t), state: State{Preferences: Preferences{WordWrap: true}}}
		m.transcript.size = m.layout
		if name == "code" {
			line = "```go\n" + strings.Repeat(line, 400)
		} else {
			line = strings.Repeat(line, 400)
		}
		for at := 0; at < len(line); at += 7 {
			m.transcript.event(agent.Event{Payload: &agent.MessageDelta{Content: line[at:min(len(line), at+7)]}}, m.state)
			m.frame()
			m.transcript.take()
			if kept := len(m.transcript.live.answer.text); kept > 100 {
				t.Fatalf("%s: %d bytes are laid out again after %d", name, kept, at)
			}
		}
		if len(m.transcript.live.lines) > 4 {
			t.Errorf("%s: %d live rows", name, len(m.transcript.live.lines))
		}
	}
}

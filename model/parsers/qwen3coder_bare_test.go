package parsers

import (
	"reflect"
	"strings"
	"testing"

	"github.com/ollama/ollama/api"
)

// Replies captured from qwen3-coder (Q6, Ollama 0.40.19) with six tools and a
// system prompt: the model omitted the <tool_call> opener, so the call was
// returned as content. See https://github.com/ollama/ollama/issues/17353
const (
	bareWriteReply  = "<function=write>\n<parameter=path>\ndocs/NOTES.md\n</parameter>\n<parameter=content>\n# Notes\n</parameter>\n</function>\n</tool_call>"
	bareSearchReply = "I'll search for any TODO comments in the src directory to identify potential areas for improvement or attention.\n\n<function=search>\n<parameter=pattern>\nTODO\n</parameter>\n<parameter=path>\nsrc\n</parameter>\n</function>\n</tool_call>"
)

func bareTestTools() []api.Tool {
	str := api.ToolProperty{Type: api.PropertyType{"string"}}
	return []api.Tool{
		tool("write", map[string]api.ToolProperty{"path": str, "content": str}),
		tool("search", map[string]api.ToolProperty{"pattern": str, "path": str}),
		tool("read", map[string]api.ToolProperty{"path": str}),
	}
}

type bareCall struct {
	name string
	args map[string]any
}

// runBare feeds chunks to a fresh parser and returns the content and calls.
func runBare(t *testing.T, chunks []string) (string, []bareCall) {
	t.Helper()
	p := Qwen3CoderParser{}
	p.Init(bareTestTools(), nil, nil)
	var content string
	var calls []bareCall
	for i, c := range chunks {
		out, _, tc, err := p.Add(c, i == len(chunks)-1)
		if err != nil {
			t.Fatalf("Add(%q): %v", c, err)
		}
		content += out
		for _, call := range tc {
			calls = append(calls, bareCall{name: call.Function.Name, args: call.Function.Arguments.ToMap()})
		}
	}
	return content, calls
}

// chars splits s into one chunk per byte, the worst case for streaming.
func chars(s string) []string {
	out := make([]string, len(s))
	for i := range s {
		out[i] = s[i : i+1]
	}
	return out
}

func TestQwen3CoderBareFunction(t *testing.T) {
	write := bareCall{"write", map[string]any{"path": "docs/NOTES.md", "content": "# Notes"}}
	search := bareCall{"search", map[string]any{"pattern": "TODO", "path": "src"}}
	read := func(p string) bareCall { return bareCall{"read", map[string]any{"path": p}} }

	cases := []struct {
		name        string
		input       string
		wantContent string
		wantCalls   []bareCall
	}{
		{"captured write reply", bareWriteReply, "", []bareCall{write}},
		{"captured search reply with prose", bareSearchReply, "I'll search for any TODO comments in the src directory to identify potential areas for improvement or attention.", []bareCall{search}},
		{"no closing tool_call", "<function=read>\n<parameter=path>\na.go\n</parameter>\n</function>", "", []bareCall{read("a.go")}},
		{"two bare calls", "<function=read>\n<parameter=path>\na.go\n</parameter>\n</function>\n<function=read>\n<parameter=path>\nb.go\n</parameter>\n</function>\n</tool_call>", "", []bareCall{read("a.go"), read("b.go")}},
		{"content after the call", "<function=read>\n<parameter=path>\na.go\n</parameter>\n</function>\n</tool_call>\nDone.", "Done.", []bareCall{read("a.go")}},
		{"function close inside a parameter", "<function=write>\n<parameter=path>\nx.md\n</parameter>\n<parameter=content>\nuse </function> to close\n</parameter>\n</function>", "", []bareCall{{"write", map[string]any{"path": "x.md", "content": "use </function> to close"}}}},
		{"wrapped call still works", "<tool_call>\n<function=read>\n<parameter=path>\na.go\n</parameter>\n</function>\n</tool_call>", "", []bareCall{read("a.go")}},
		{"indented opener", "Reading.\n  <function=read>\n<parameter=path>\na.go\n</parameter>\n</function>", "Reading.", []bareCall{read("a.go")}},
	}
	for _, tt := range cases {
		for _, mode := range []string{"whole", "streamed"} {
			t.Run(tt.name+"/"+mode, func(t *testing.T) {
				chunks := []string{tt.input}
				if mode == "streamed" {
					chunks = chars(tt.input)
				}
				content, calls := runBare(t, chunks)
				// Whitespace between a call and later content may arrive after the
				// call is parsed; wrapped calls stream it the same way.
				if strings.TrimSpace(content) != tt.wantContent {
					t.Errorf("content = %q, want %q", content, tt.wantContent)
				}
				if !reflect.DeepEqual(calls, tt.wantCalls) {
					t.Errorf("calls = %#v, want %#v", calls, tt.wantCalls)
				}
			})
		}
	}
}

// Text that is not a bare call must pass through unchanged, and a malformed
// bare block must come back as content rather than an error, so a client can
// still recover it. Wrapped calls keep their strict behaviour.
func TestQwen3CoderBareFunctionPassThrough(t *testing.T) {
	for _, input := range []string{
		"Use the <function=name> syntax to call a tool.",
		"inline <function=read> mention, not at a line start",
		"<function=read>\n<parameter=path>\na.go\n",                 // truncated: no closing tags
		"<function=read>\n<parameter=path>\na.go\n</function>",      // unclosed parameter
		"<function=write><parameter=content>print('ok')</function>", // malformed, as in #18563
	} {
		for _, mode := range []string{"whole", "streamed"} {
			t.Run(mode+"/"+input, func(t *testing.T) {
				chunks := []string{input}
				if mode == "streamed" {
					chunks = chars(input)
				}
				content, calls := runBare(t, chunks)
				if len(calls) != 0 {
					t.Errorf("calls = %#v, want none", calls)
				}
				if content != input {
					t.Errorf("content = %q, want the input unchanged", content)
				}
			})
		}
	}
}

func TestQwen3CoderBareFunctionIndexes(t *testing.T) {
	p := Qwen3CoderParser{}
	p.Init(bareTestTools(), nil, nil)
	_, _, calls, err := p.Add("<function=read>\n<parameter=path>\na\n</parameter>\n</function>\n<tool_call>\n<function=read>\n<parameter=path>\nb\n</parameter>\n</function>\n</tool_call>", true)
	if err != nil {
		t.Fatal(err)
	}
	if len(calls) != 2 || calls[0].Function.Index != 0 || calls[1].Function.Index != 1 {
		t.Fatalf("calls = %#v, want indexes 0 and 1", calls)
	}
}

// Before this change, a second <function> inside one <tool_call> was dropped
// with no error and no content, so no client could recover it.
func TestQwen3CoderSeveralFunctionsInOneToolCall(t *testing.T) {
	read := func(p string) bareCall { return bareCall{"read", map[string]any{"path": p}} }
	two := "<tool_call>\n<function=read>\n<parameter=path>\na\n</parameter>\n</function>\n<function=read>\n<parameter=path>\nb\n</parameter>\n</function>\n</tool_call>"
	for _, mode := range []string{"whole", "streamed"} {
		chunks := []string{two}
		if mode == "streamed" {
			chunks = chars(two)
		}
		content, calls := runBare(t, chunks)
		if content != "" || !reflect.DeepEqual(calls, []bareCall{read("a"), read("b")}) {
			t.Errorf("%s: content=%q calls=%#v", mode, content, calls)
		}
	}

	// Text between the blocks is not a clean split: keep the strict path.
	p := Qwen3CoderParser{}
	p.Init(bareTestTools(), nil, nil)
	_, _, calls, err := p.Add("<tool_call>\n<function=read>\n<parameter=path>\na\n</parameter>\n</function>\nstray\n<function=read>\n<parameter=path>\nb\n</parameter>\n</function>\n</tool_call>", true)
	if err != nil || len(calls) != 1 {
		t.Errorf("non-clean split: calls=%d err=%v, want the single-call path", len(calls), err)
	}
}

package parsers

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"log/slog"
	"regexp"
	"slices"
	"strings"
	"unicode"
	"unicode/utf8"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/logutil"
)

type Gemma4ParserState int

const (
	Gemma4CollectingContent Gemma4ParserState = iota
	Gemma4CollectingThinking
	Gemma4CollectingToolCall
	Gemma4IgnoringPostToolCallNoise
	Gemma4CollectingStructuredOutput // the answer to a request with a format, all of it content
)

const (
	gemma4ThinkingOpenTag  = "<|channel>"
	gemma4ThinkingCloseTag = "<channel|>"
	gemma4ToolCallOpenTag  = "<|tool_call>"
	gemma4ToolCallCloseTag = "<tool_call|>"
	gemma4ToolResponseTag  = "<|tool_response>"
	gemma4StringDelimiter  = `<|"|>`
)

// A letter right after the tag starts a call. Otherwise the tag is just text.
var gemma4ToolCallStartRe = regexp.MustCompile(`<\|tool_call>[A-Za-z_]`)

var (
	gemma4ThoughtStartRe = regexp.MustCompile(regexp.QuoteMeta(gemma4ThinkingOpenTag))
	gemma4ThoughtEndRe   = regexp.MustCompile(regexp.QuoteMeta(gemma4ThinkingCloseTag))
)

type Gemma4Parser struct {
	state                 Gemma4ParserState
	buffer                strings.Builder
	code                  string // where the text so far leaves us, a state in gemma4Code
	last                  byte   // the last character of that text
	tools                 []api.Tool
	untaggedStarts        []string // "call:NAME{" for each tool
	callIndex             int
	hasThinkingSupport    bool
	thinkingEnabled       bool // true when both model supports and user requested thinking
	structured            bool // the request sets a format, so the answer is JSON
	contentPrefill        bool // true when the prompt continues assistant content
	needsChannelNameStrip bool // true when we just entered thinking and need to strip "thought\n"
}

func (p *Gemma4Parser) HasToolSupport() bool {
	return true
}

func (p *Gemma4Parser) HasThinkingSupport() bool {
	return p.hasThinkingSupport
}

func (p *Gemma4Parser) ThinkingClose() []string {
	if p.thinkingEnabled && !p.contentPrefill {
		return []string{gemma4ThinkingCloseTag}
	}
	return nil
}

func (p *Gemma4Parser) PreservedTokens() []string {
	return []string{
		gemma4ThinkingOpenTag,
		gemma4ThinkingCloseTag,
		gemma4ToolCallOpenTag,
		gemma4ToolCallCloseTag,
		gemma4ToolResponseTag,
		gemma4StringDelimiter,
	}
}

func (p *Gemma4Parser) Init(tools []api.Tool, lastMessage *api.Message, thinkValue *api.ThinkValue) []api.Tool {
	p.tools = tools
	p.structured = false
	p.untaggedStarts = nil
	for _, tool := range tools {
		p.untaggedStarts = append(p.untaggedStarts, "call:"+tool.Function.Name+"{")
	}
	p.callIndex = 0

	p.contentPrefill = lastMessage != nil && lastMessage.Role == "assistant" && lastMessage.Content != ""

	p.thinkingEnabled = p.HasThinkingSupport() && (thinkValue != nil && thinkValue.Bool())

	if !p.thinkingEnabled {
		p.state = Gemma4CollectingContent
		return tools
	}

	if lastMessage != nil && lastMessage.Role == "tool" {
		p.state = Gemma4CollectingThinking
		p.needsChannelNameStrip = false
		return tools
	}

	if p.contentPrefill {
		p.state = Gemma4CollectingContent
		return tools
	}

	// When thinking is enabled, start in content mode but we'll switch to
	// thinking when we see <|channel>. The model typically starts with
	// <|channel> immediately when thinking is enabled.
	p.state = Gemma4CollectingContent
	return tools
}

type gemma4Event interface {
	isGemma4Event()
}

type gemma4EventThinkingContent struct {
	content string
}

type gemma4EventContent struct {
	content string
}

// gemma4EventRawToolCall is the text between <|tool_call> and <tool_call|>,
// parsed in Add so a parse error can be returned to the caller.
type gemma4EventRawToolCall struct {
	content string
}

func (gemma4EventThinkingContent) isGemma4Event() {}
func (gemma4EventContent) isGemma4Event()         {}
func (gemma4EventRawToolCall) isGemma4Event()     {}

func (p *Gemma4Parser) Add(s string, done bool) (content string, thinking string, calls []api.ToolCall, err error) {
	p.buffer.WriteString(s)
	events := p.parseEvents(done)

	var toolCalls []api.ToolCall
	var contentSb strings.Builder
	var thinkingSb strings.Builder
	for _, event := range events {
		switch event := event.(type) {
		case gemma4EventRawToolCall:
			toolCall, err := parseGemma4ToolCall(event.content, p.tools)
			if err != nil {
				slog.Warn("gemma4 tool call parsing failed", "error", err)
				logutil.Trace("gemma4 tool call parsing failed", "content", event.content)
				return "", "", nil, err
			}
			toolCalls = append(toolCalls, toolCall)
		case gemma4EventThinkingContent:
			if p.thinkingEnabled {
				thinkingSb.WriteString(event.content)
			}
			// When thinking is disabled, silently discard channel content
		case gemma4EventContent:
			contentSb.WriteString(event.content)
		}
	}

	for i := range toolCalls {
		toolCalls[i].Function.Index = p.callIndex
		p.callIndex++
	}

	return contentSb.String(), thinkingSb.String(), toolCalls, nil
}

func (p *Gemma4Parser) parseEvents(done bool) []gemma4Event {
	var all []gemma4Event

	keepLooping := true
	for keepLooping {
		var events []gemma4Event
		state := p.state
		events, keepLooping = p.eat(done)
		for _, event := range events {
			switch event := event.(type) {
			case gemma4EventContent:
				p.wrote(event.content)
			case gemma4EventThinkingContent:
				p.wrote(event.content)
			}
		}
		if p.state != state {
			p.code, p.last = "", 0
		}
		all = append(all, events...)
	}

	return all
}

// longestOverlap returns the longest overlap between the suffix of bufStr and
// a prefix of any of the given tags.
func longestOverlap(bufStr string, tags ...string) int {
	maxOverlap := 0
	for _, tag := range tags {
		if o := overlap(bufStr, tag); o > maxOverlap {
			maxOverlap = o
		}
	}
	return maxOverlap
}

// SetStructuredOutput tells the parser that the request sets a format. A tag or
// a call in the answer is then part of a JSON string.
func (p *Gemma4Parser) SetStructuredOutput() {
	p.structured = true
	p.untaggedStarts = nil
}

// gemma4Code follows Markdown code through the text. Its states are the rules of
// the same name in gemma4ToolCallGrammar. Each lists the next one after a
// backtick, a line break, a space or tab, a "(" or "*", and anything else.
//
// Every line that starts with "```" opens or closes a block, so that one inside a
// Markdown document doesn't leave the rest of the reply in a block. Inline code
// ends with its line. After most characters a backtick doesn't open it, but
// closes code from an earlier line.
var gemma4Code = map[string][5]string{
	"":   {"b1", "", "", "w", "t0"}, // the start of a line, l in the grammar
	"b1": {"b2", "", "q", "q", "q"},
	"b2": {"b3", "", "w", "w", "t0"},
	"b3": {"b3", "f", "i", "i", "i"}, // a line that opens a block
	"i":  {"t0", "f", "i", "i", "i"},
	"f":  {"g1", "f", "f", "h", "h"}, // the start of a line in a block
	"h":  {"h", "f", "h", "h", "h"},
	"g1": {"g2", "f", "h", "h", "h"},
	"g2": {"g3", "f", "h", "h", "h"},
	"g3": {"g3", "", "w", "w", "t0"}, // a line that closes a block
	"q":  {"t0", "", "q", "q", "q"},  // inline code
	"w":  {"q", "", "w", "w", "t0"},
	"t0": {"t0", "", "w", "w", "t0"},
}

func gemma4CodeAfter(state, s string) string {
	for i := range len(s) {
		c := 4
		switch s[i] {
		case '`':
			c = 0
		case '\n':
			c = 1
		case ' ', '\t':
			c = 2
		case '(', '*':
			c = 3
		}
		state = gemma4Code[state][c]
	}
	return state
}

func (p *Gemma4Parser) wrote(s string) {
	if s != "" {
		p.code, p.last = gemma4CodeAfter(p.code, s), s[len(s)-1]
	}
}

// quoted reports whether a tag after s, the start of the buffer, is in Markdown
// code. gemma4:e4b puts calls there to show what they look like, and gemma4:12b
// the tag that opens a thought.
func (p *Gemma4Parser) quoted(s string) bool {
	switch gemma4CodeAfter(p.code, s) {
	case "b1", "b3", "i", "f", "h", "g1", "g2", "q":
		return true
	}
	return false
}

// mentioned reports whether the text is about the tag or call between before, the
// start of the buffer, and after. The ones gemma4 leaves by mistake have no space,
// quote or markup next to them.
func (p *Gemma4Parser) mentioned(before, after string) bool {
	last := p.last
	if before != "" {
		last = before[len(before)-1]
	}
	if strings.IndexByte(" \t\"'([{<=>|_", last) >= 0 {
		return true
	}
	if after == "" {
		return last == '*'
	}
	return strings.IndexByte(" \t\r\n\"')]}>|_", after[0]) >= 0 || last == '*' && after[0] == '*'
}

// indexUnquoted returns the start of the first tag in s that isn't quoted, or -1.
// s is the start of the buffer.
func (p *Gemma4Parser) indexUnquoted(s string, tag *regexp.Regexp) int {
	for _, at := range tag.FindAllStringIndex(s, -1) {
		if !p.quoted(s[:at[0]]) {
			return at[0]
		}
	}
	return -1
}

// untaggedCall finds a call to one of the tools that has no opening tag, which
// gemma4:12b sometimes writes at the end of a thought. It returns -1 if there is
// none or the text only mentions one. complete is false until the call has ended.
func (p *Gemma4Parser) untaggedCall(s string, done bool) (start int, complete bool) {
	for {
		i := strings.Index(s[start:], "call:")
		if i < 0 {
			return -1, false
		}
		start += i
		named := slices.ContainsFunc(p.untaggedStarts, func(call string) bool { return strings.HasPrefix(s[start:], call) })
		if named && !p.quoted(s[:start]) && !p.mentioned(s[:start], "") && (done || gemma4CallContinues(s[start:])) {
			break
		}
		start++
	}

	end := gemma4ToolCallEnd(s[start:], done)
	if end >= 0 {
		s = s[:start+end]
	}
	call := s[start:]
	// A tag in the text before it comes first.
	if p.indexUnquoted(s, gemma4ToolCallStartRe) >= 0 || strings.Contains(s, gemma4ThinkingOpenTag) || strings.Contains(s, gemma4ThinkingCloseTag) {
		return -1, false
	}
	if end < 0 {
		return start, false
	}
	if _, err := parseGemma4ToolCall(call, p.tools); err != nil {
		return -1, false
	}
	return start, true
}

func (p *Gemma4Parser) eat(done bool) ([]gemma4Event, bool) {
	var events []gemma4Event
	bufStr := p.buffer.String()
	if bufStr == "" {
		return events, false
	}

	pending := 0 // how much of the end may still turn into a tag or a call
	if p.state == Gemma4CollectingContent || p.state == Gemma4CollectingThinking {
		start, complete := p.untaggedCall(bufStr, done)
		if complete {
			// With its tag back, it is a call like any other.
			p.buffer.Reset()
			p.buffer.WriteString(bufStr[:start] + gemma4ToolCallOpenTag + bufStr[start:])
			return events, true
		}
		pending = max(longestOverlap(bufStr, gemma4ThinkingOpenTag, gemma4ThinkingCloseTag, gemma4ToolCallOpenTag), longestOverlap(bufStr, p.untaggedStarts...))
		if start >= 0 {
			pending = len(bufStr) - start
		}
	}

	switch p.state {
	case Gemma4CollectingContent:
		if answer := strings.TrimLeftFunc(bufStr, unicode.IsSpace); p.structured && !strings.HasPrefix(answer, gemma4ThinkingOpenTag) {
			if !done && strings.HasPrefix(gemma4ThinkingOpenTag, answer) {
				return events, false
			}
			p.state = Gemma4CollectingStructuredOutput
			return events, true
		}

		// A channel marker inside a tool argument belongs to the call.
		callAt := p.indexUnquoted(bufStr, gemma4ToolCallStartRe)
		thoughtAt := p.indexUnquoted(bufStr, gemma4ThoughtStartRe)

		// gemma4:e4b can close a thought it never opened. Show a paragraph
		// break instead of the tag, once something follows it.
		for _, at := range gemma4ThoughtEndRe.FindAllStringIndex(bufStr, -1) {
			before, after := bufStr[:at[0]], bufStr[at[1]:]
			if callAt >= 0 && callAt < at[0] || thoughtAt >= 0 && thoughtAt < at[0] || after == "" && !done {
				break
			}
			if !p.quoted(before) && !p.mentioned(before, after) {
				p.buffer.Reset()
				p.buffer.WriteString(strings.TrimRightFunc(before, unicode.IsSpace) + "\n\n" + strings.TrimLeftFunc(after, unicode.IsSpace))
				return events, true
			}
		}

		if thoughtAt >= 0 && (callAt < 0 || thoughtAt < callAt) {
			contentBefore := bufStr[:thoughtAt]
			remaining := bufStr[thoughtAt+len(gemma4ThinkingOpenTag):]

			p.buffer.Reset()
			p.buffer.WriteString(remaining)
			p.state = Gemma4CollectingThinking
			p.needsChannelNameStrip = true

			if contentBefore = strings.TrimRightFunc(contentBefore, unicode.IsSpace); len(contentBefore) > 0 {
				events = append(events, gemma4EventContent{content: contentBefore})
			}
			return events, true
		}

		if callAt >= 0 {
			contentBefore := bufStr[:callAt]
			remaining := bufStr[callAt+len(gemma4ToolCallOpenTag):]

			p.buffer.Reset()
			p.buffer.WriteString(remaining)
			p.state = Gemma4CollectingToolCall

			if contentBefore = strings.TrimRightFunc(contentBefore, unicode.IsSpace); len(contentBefore) > 0 {
				events = append(events, gemma4EventContent{content: contentBefore})
			}
			return events, true
		}

		// Check for partial tag overlap
		if !done {
			if pending > 0 {
				beforePartialTag := bufStr[:len(bufStr)-pending]
				trailingLen := trailingWhitespaceLen(beforePartialTag)
				ambiguousStart := len(beforePartialTag) - trailingLen

				unambiguous := bufStr[:ambiguousStart]
				ambiguous := bufStr[ambiguousStart:]
				p.buffer.Reset()
				p.buffer.WriteString(ambiguous)
				if len(unambiguous) > 0 {
					events = append(events, gemma4EventContent{content: unambiguous})
				}
				return events, false
			}
		}

		// No tags found, emit all content
		p.buffer.Reset()
		if len(bufStr) > 0 {
			events = append(events, gemma4EventContent{content: bufStr})
		}
		return events, false

	case Gemma4CollectingStructuredOutput:
		p.buffer.Reset()
		return append(events, gemma4EventContent{content: bufStr}), false

	case Gemma4CollectingThinking:
		// Strip channel name (e.g., "thought\n") after <|channel>.
		// Gemma 4 format: <|channel>thought\n...content...<channel|>
		// In streaming mode, "thought" and "\n" may arrive in separate chunks.
		if p.needsChannelNameStrip {
			if strings.HasPrefix(bufStr, "thought\n") {
				bufStr = bufStr[len("thought\n"):]
				p.buffer.Reset()
				p.buffer.WriteString(bufStr)
				p.needsChannelNameStrip = false
			} else if !done && (bufStr == "thought" || strings.HasPrefix("thought\n", bufStr)) {
				// Partial match — wait for more data.
				return events, false
			} else {
				// No match (different channel name or no newline) — don't strip.
				p.needsChannelNameStrip = false
			}
		}

		// The reply can open its own thought: truncation dropped the turn that
		// opened this one, or gemma4:12b opened it twice.
		if strings.HasPrefix(bufStr, gemma4ThinkingOpenTag) && !p.quoted("") {
			p.state = Gemma4CollectingContent
			return events, true
		}

		thinking, remaining, ended := strings.Cut(bufStr, gemma4ThinkingCloseTag)
		remaining = strings.TrimLeftFunc(remaining, unicode.IsSpace)
		// A call can start before the thought is closed, and ends it.
		if call := p.indexUnquoted(thinking, gemma4ToolCallStartRe); call >= 0 && !p.structured {
			thinking, remaining, ended = bufStr[:call], bufStr[call:], true
		}
		if ended {
			thinking = strings.TrimRightFunc(thinking, unicode.IsSpace)

			p.buffer.Reset()
			p.buffer.WriteString(remaining)
			p.state = Gemma4CollectingContent

			if len(thinking) > 0 {
				events = append(events, gemma4EventThinkingContent{content: thinking})
			}
			return events, true
		}

		// Check for partial close tag
		if !done {
			if pending > 0 {
				beforePartialTag := bufStr[:len(bufStr)-pending]
				trailingLen := trailingWhitespaceLen(beforePartialTag)
				ambiguousStart := len(beforePartialTag) - trailingLen

				unambiguous := bufStr[:ambiguousStart]
				ambiguous := bufStr[ambiguousStart:]
				p.buffer.Reset()
				p.buffer.WriteString(ambiguous)
				if len(unambiguous) > 0 {
					events = append(events, gemma4EventThinkingContent{content: unambiguous})
				}
				return events, false
			}
		}

		// No close tag, emit thinking content (hold back trailing whitespace)
		if !done {
			whitespaceLen := trailingWhitespaceLen(bufStr)
			ambiguousStart := len(bufStr) - whitespaceLen

			unambiguous := bufStr[:ambiguousStart]
			ambiguous := bufStr[ambiguousStart:]
			p.buffer.Reset()
			p.buffer.WriteString(ambiguous)
			if len(unambiguous) > 0 {
				events = append(events, gemma4EventThinkingContent{content: unambiguous})
			}
		} else {
			p.buffer.Reset()
			if len(bufStr) > 0 {
				events = append(events, gemma4EventThinkingContent{content: bufStr})
			}
		}
		return events, false

	case Gemma4CollectingToolCall:
		if idx := gemma4ToolCallEnd(bufStr, done); idx != -1 {
			// A string the model forgot to close can run into the next call.
			// If the two don't parse as one, end where that call starts.
			if next := strings.Index(bufStr[:idx], gemma4ToolCallOpenTag); next != -1 {
				end := strings.LastIndex(bufStr[:next], gemma4ToolCallCloseTag)
				if _, err := parseGemma4ToolCall(bufStr[:idx], p.tools); err != nil && end != -1 {
					idx = end
				}
			}

			toolCallContent := bufStr[:idx]
			remaining := bufStr[idx+len(gemma4ToolCallCloseTag):]
			remaining = strings.TrimLeftFunc(remaining, unicode.IsSpace)

			p.buffer.Reset()
			p.buffer.WriteString(remaining)
			p.state = Gemma4IgnoringPostToolCallNoise

			events = append(events, gemma4EventRawToolCall{content: toolCallContent})
			return events, true
		}

		// If done, flush any accumulated tool call content even without closing tag.
		// The model may hit a stop token before emitting <tool_call|>.
		if done && len(bufStr) > 0 {
			p.buffer.Reset()
			p.state = Gemma4CollectingContent
			events = append(events, gemma4EventRawToolCall{content: bufStr})
			return events, false
		}

		// Wait for closing tag
		return events, false

	case Gemma4IgnoringPostToolCallNoise:
		// We've observed Gemma 4 occasionally emitting extra <tool_call|> tags
		// after a valid tool call. We suppress those leading control tags in this
		// immediate post-tool-call state so they do not leak into assistant
		// content. The tradeoff is that if the model intentionally begins its next
		// content span with one of those literal strings, we will erroneously
		// treat it as noise and drop it. We also suppress a leading
		// <|tool_response> marker here because the updated upstream parser/template
		// uses it as a post-tool-call boundary.
		bufStr = strings.TrimLeftFunc(bufStr, unicode.IsSpace)
		p.buffer.Reset()
		p.buffer.WriteString(bufStr)

		for {
			switch {
			case strings.HasPrefix(bufStr, gemma4ToolCallCloseTag):
				bufStr = strings.TrimLeftFunc(bufStr[len(gemma4ToolCallCloseTag):], unicode.IsSpace)
			case strings.HasPrefix(bufStr, gemma4ToolResponseTag):
				bufStr = strings.TrimLeftFunc(bufStr[len(gemma4ToolResponseTag):], unicode.IsSpace)
			default:
				p.buffer.Reset()
				p.buffer.WriteString(bufStr)
				goto strippedPostToolCallNoise
			}

			p.buffer.Reset()
			p.buffer.WriteString(bufStr)
		}

	strippedPostToolCallNoise:
		if bufStr == "" {
			return events, false
		}

		if strings.HasPrefix(gemma4ToolCallCloseTag, bufStr) || strings.HasPrefix(gemma4ToolResponseTag, bufStr) {
			if done {
				p.buffer.Reset()
				p.state = Gemma4CollectingContent
			}
			return events, false
		}

		p.state = Gemma4CollectingContent
		return events, true
	}

	return events, false
}

// gemma4CallContinues reports whether text that starts like a call can still turn
// out to be one, so that the rest of a reply that only shows it isn't held back.
func gemma4CallContinues(s string) bool {
	args := strings.IndexByte(s, '{')
	if key := gemma4BareKeyEnd(s, args+1); key < len(s) && s[key] != ':' && s[args+1] != '"' && s[args+1] != '}' {
		return false
	}

	depth := 0
	for i := args; i < len(s); i++ {
		if s[i] == '"' || strings.HasPrefix(s[i:], gemma4StringDelimiter) {
			end := gemma4StringEnd(s, i)
			if end < 0 {
				return true
			}
			i = end - 1
			continue
		}
		switch s[i] {
		case '{', '[':
			depth++
		case '}', ']':
			depth--
		}
		if depth == 0 {
			rest := s[i+1:]
			return strings.HasPrefix(rest, gemma4ToolCallCloseTag) || strings.HasPrefix(gemma4ToolCallCloseTag, rest)
		}
	}
	return true
}

// gemma4ToolCallEnd returns the start of the call's closing tag, or -1 if it
// isn't there yet. A tag inside a string is part of the string, unless the reply
// is done and the string was never closed.
func gemma4ToolCallEnd(s string, done bool) int {
	// Most chunks have no closer yet. Only scan strings once we see one.
	closeAt := strings.Index(s, gemma4ToolCallCloseTag)
	for i := 0; i < closeAt; {
		if s[i] != '"' && !strings.HasPrefix(s[i:], gemma4StringDelimiter) {
			i++
			continue
		}
		i = gemma4StringEnd(s, i)
		if i < 0 {
			if done {
				return closeAt
			}
			return -1
		}
		if i > closeAt {
			next := strings.Index(s[i:], gemma4ToolCallCloseTag)
			if next < 0 {
				return -1
			}
			closeAt = i + next
		}
	}
	return closeAt
}

// parseGemma4ToolCall parses a tool call in Gemma 4 format:
// call:NAME{key:value,key:value}
func parseGemma4ToolCall(content string, tools []api.Tool) (api.ToolCall, error) {
	// Expected format: call:NAME{args}
	if !strings.HasPrefix(content, "call:") {
		return api.ToolCall{}, errors.New("expected 'call:' prefix")
	}
	content = content[len("call:"):]

	// Find the opening brace for args
	braceIdx := strings.Index(content, "{")
	if braceIdx == -1 {
		return api.ToolCall{}, errors.New("expected '{' in tool call")
	}

	toolName := strings.TrimSpace(content[:braceIdx])
	argsStr := content[braceIdx:]

	// Convert Gemma 4 argument format to JSON
	jsonStr := gemma4ArgsToJSON(argsStr)

	var args api.ToolCallFunctionArguments
	if err := json.Unmarshal([]byte(jsonStr), &args); err != nil {
		repairedArgs, repairErr := repairGemma4ToolCallArgs(argsStr, toolName, tools)
		if repairErr != nil {
			return api.ToolCall{}, fmt.Errorf("invalid arguments in call to tool %q: %w", toolName, errors.Join(err, repairErr))
		}
		args = repairedArgs
	}

	return api.ToolCall{
		Function: api.ToolCallFunction{
			Name:      toolName,
			Arguments: args,
		},
	}, nil
}

// gemma4ArgsToJSON converts Gemma 4's custom argument format to valid JSON.
func gemma4ArgsToJSON(s string) string {
	var sb strings.Builder
	sb.Grow(len(s) + 16)

	for i := 0; i < len(s); {
		if end := gemma4StringEnd(s, i); end != -1 {
			if s[i] == '"' {
				sb.WriteString(s[i:end])
			} else {
				quoted, _ := json.Marshal(s[i+len(gemma4StringDelimiter) : end-len(gemma4StringDelimiter)])
				sb.Write(quoted)
			}
			i = end
			continue
		}

		if s[i] != '{' && s[i] != ',' {
			sb.WriteByte(s[i])
			i++
			continue
		}

		sb.WriteByte(s[i])
		i++

		spaceStart := i
		i = gemma4SkipSpace(s, i)
		sb.WriteString(s[spaceStart:i])

		keyEnd := gemma4BareKeyEnd(s, i)
		if keyEnd > i && keyEnd < len(s) && s[keyEnd] == ':' {
			sb.WriteByte('"')
			sb.WriteString(s[i:keyEnd])
			sb.WriteByte('"')
			sb.WriteByte(':')
			i = keyEnd + 1
			continue
		}
	}

	return sb.String()
}

func gemma4BareKeyEnd(s string, start int) int {
	end := start
	for i := start; i < len(s); {
		r, size := utf8.DecodeRuneInString(s[i:])
		if r == ' ' && i > start {
			i += size
			continue
		}
		if r <= ' ' || strings.ContainsRune(",:{}<>[]\"\\", r) {
			break
		}
		i += size
		end = i
	}
	return end
}

// repairGemma4ToolCallArgs is a best-effort repair after strict parsing fails.
// For example, if the model emits an unclosed gemma string as the last value,
// we can repair it by closing it with the gemma string delimiter.
func repairGemma4ToolCallArgs(argsStr, toolName string, tools []api.Tool) (api.ToolCallFunctionArguments, error) {
	for _, candidate := range gemma4RepairCandidates(argsStr, toolName, tools) {
		jsonStr := gemma4ArgsToJSON(candidate)

		var args api.ToolCallFunctionArguments
		if err := json.Unmarshal([]byte(jsonStr), &args); err == nil {
			return args, nil
		}
	}

	return api.ToolCallFunctionArguments{}, errors.New("repair failed to produce valid JSON arguments")
}

func gemma4ToolProperties(toolName string, tools []api.Tool) *api.ToolPropertiesMap {
	for i := range tools {
		if tools[i].Function.Name == toolName {
			return tools[i].Function.Parameters.Properties
		}
	}
	return nil
}

// gemma4RepairCandidates returns the small set of repaired argument strings we
// are willing to try after strict parsing fails. Each candidate still has to
// pass the normal Gemma4-to-JSON conversion and JSON unmarshal before it is used.
func gemma4RepairCandidates(argsStr, toolName string, tools []api.Tool) []string {
	seen := map[string]bool{}
	var candidates []string
	addCandidate := func(candidate string, allowMissingObjectClose bool) {
		original := candidate
		candidate = repairGemma4SingleQuotedValues(candidate)
		candidate = repairGemma4MissingStringDelimiter(candidate)
		if allowMissingObjectClose || candidate != original {
			candidate = repairGemma4MissingObjectClose(candidate)
		}
		if !seen[candidate] {
			candidates = append(candidates, candidate)
			seen[candidate] = true
		}
	}

	addCandidate(argsStr, false)
	addCandidate(repairGemma4MissingBrackets(argsStr), false)
	if raw, ok := repairGemma4RawTerminalStringValue(argsStr, toolName, tools); ok {
		addCandidate(raw, true)
	}

	return candidates
}

// repairGemma4MissingBrackets adds the "}" the model left out when it closes a
// list around an open object, and the "]" it left out when it goes on to the next
// argument:
//
//	{items:[{n:1]}         ->  {items:[{n:1}]}
//	{items:[{n:1},path:2}  ->  {items:[{n:1}],path:2}
func repairGemma4MissingBrackets(s string) string {
	var sb strings.Builder
	var open []byte // the '{' and '[' not yet closed, innermost last
	for i := 0; i < len(s); i++ {
		if end := gemma4StringEnd(s, i); end != -1 {
			sb.WriteString(s[i:end]) // brackets inside a string don't count
			i = end - 1
			continue
		}

		c := s[i]
		if c == ']' && bytes.HasSuffix(open, []byte("[{")) {
			sb.WriteByte('}')
			open = open[:len(open)-1]
		}
		if (c == '}' || c == ',' && gemma4KeyFollows(s, i+1)) && bytes.HasSuffix(open, []byte("{[")) {
			sb.WriteByte(']')
			open = open[:len(open)-1]
		}
		sb.WriteByte(c)

		switch c {
		case '{', '[':
			open = append(open, c)
		case '}', ']':
			open = open[:max(0, len(open)-1)]
		}
	}
	return sb.String()
}

func gemma4KeyFollows(s string, i int) bool {
	i = gemma4SkipSpace(s, i)
	end := gemma4BareKeyEnd(s, i)
	if i < len(s) && s[i] == '"' {
		end = gemma4JSONQuotedStringEnd(s, i)
	}
	return end > i && end < len(s) && s[end] == ':'
}

// gemma4StringEnd returns the index just past the Gemma (<|"|>...<|"|>) or
// JSON ("...") string that starts at s[i], or -1 if none starts there.
func gemma4StringEnd(s string, i int) int {
	if strings.HasPrefix(s[i:], gemma4StringDelimiter) {
		start := i + len(gemma4StringDelimiter)
		if end := strings.Index(s[start:], gemma4StringDelimiter); end != -1 {
			return start + end + len(gemma4StringDelimiter)
		}
		return -1
	}
	if s[i] == '"' {
		return gemma4JSONQuotedStringEnd(s, i)
	}
	return -1
}

// repairGemma4MissingStringDelimiter closes an unbalanced Gemma string marker.
// When the value is immediately followed by the closing braces/brackets of the
// objects and lists around it, the marker is inserted before them.
func repairGemma4MissingStringDelimiter(s string) string {
	if strings.Count(s, gemma4StringDelimiter)%2 == 0 {
		return s
	}

	depth := 0 // objects and lists still open where the last string starts
	for i := 0; i < len(s); i++ {
		if end := gemma4StringEnd(s, i); end != -1 {
			i = end - 1
			continue
		}
		if strings.HasPrefix(s[i:], gemma4StringDelimiter) {
			break
		}
		switch s[i] {
		case '{', '[':
			depth++
		case '}', ']':
			depth--
		}
	}

	insertAt := gemma4TrimRightSpaceIndex(s)
	for ; depth > 0 && insertAt > 0 && (s[insertAt-1] == '}' || s[insertAt-1] == ']'); depth-- {
		insertAt--
	}

	var sb strings.Builder
	sb.Grow(len(s) + len(gemma4StringDelimiter))
	sb.WriteString(s[:insertAt])
	sb.WriteString(gemma4StringDelimiter)
	sb.WriteString(s[insertAt:])
	return sb.String()
}

// repairGemma4MissingObjectClose adds a final object close after another repair
// has made a truncated object plausible. Callers decide when that guardrail is
// satisfied; this helper only performs the mechanical insertion.
func repairGemma4MissingObjectClose(s string) string {
	trimmedStart := strings.TrimLeftFunc(s, unicode.IsSpace)
	if !strings.HasPrefix(trimmedStart, "{") {
		return s
	}

	trimmedEnd := gemma4TrimRightSpaceIndex(s)
	if trimmedEnd > 0 && s[trimmedEnd-1] == '}' {
		return s
	}

	return s[:trimmedEnd] + "}" + s[trimmedEnd:]
}

// repairGemma4SingleQuotedValues converts single-quoted argument values into
// Gemma string-delimited values. It also drops a stray Gemma delimiter that
// sometimes appears immediately after the closing single quote.
func repairGemma4SingleQuotedValues(s string) string {
	var sb strings.Builder
	sb.Grow(len(s))

	for i := 0; i < len(s); {
		if strings.HasPrefix(s[i:], gemma4StringDelimiter) {
			end := strings.Index(s[i+len(gemma4StringDelimiter):], gemma4StringDelimiter)
			if end == -1 {
				sb.WriteString(s[i:])
				break
			}

			end = i + len(gemma4StringDelimiter) + end + len(gemma4StringDelimiter)
			sb.WriteString(s[i:end])
			i = end
			continue
		}

		if s[i] == '"' {
			end := gemma4JSONQuotedStringEnd(s, i)
			if end != -1 {
				sb.WriteString(s[i:end])
				i = end
				continue
			}
		}

		if s[i] != ':' {
			sb.WriteByte(s[i])
			i++
			continue
		}

		sb.WriteByte(s[i])
		i++

		spaceEnd := gemma4SkipSpace(s, i)
		sb.WriteString(s[i:spaceEnd])
		i = spaceEnd
		if i >= len(s) || s[i] != '\'' {
			continue
		}

		value, end, ok := gemma4SingleQuotedValue(s, i)
		if !ok {
			continue
		}

		sb.WriteString(gemma4StringDelimiter)
		sb.WriteString(value)
		sb.WriteString(gemma4StringDelimiter)
		i = end
		if strings.HasPrefix(s[i:], gemma4StringDelimiter) {
			i += len(gemma4StringDelimiter)
		}
	}

	return sb.String()
}

func gemma4SingleQuotedValue(s string, start int) (string, int, bool) {
	var sb strings.Builder
	escaped := false
	for i := start + 1; i < len(s); i++ {
		if s[i] == '\'' && !escaped {
			return sb.String(), i + 1, true
		}

		sb.WriteByte(s[i])
		escaped = s[i] == '\\' && !escaped
		if s[i] != '\\' {
			escaped = false
		}
	}

	return "", start, false
}

// repairGemma4RawTerminalStringValue wraps a raw value in Gemma string
// delimiters only when the tool schema says that argument is a string. This is
// deliberately schema-gated because raw text is otherwise too ambiguous.
func repairGemma4RawTerminalStringValue(argsStr, toolName string, tools []api.Tool) (string, bool) {
	props := gemma4ToolProperties(toolName, tools)
	if props == nil {
		return "", false
	}

	for key, prop := range props.All() {
		if !gemma4PropertyAcceptsString(prop) {
			continue
		}

		if repaired, ok := repairGemma4RawTerminalStringValueForKey(argsStr, key, props); ok {
			return repaired, true
		}
	}

	return "", false
}

func repairGemma4RawTerminalStringValueForKey(s, key string, props *api.ToolPropertiesMap) (string, bool) {
	for searchStart := 0; searchStart < len(s); {
		valueStart, ok := gemma4FindValueStartForKey(s, key, searchStart)
		if !ok {
			return "", false
		}

		valueCheck := gemma4SkipSpace(s, valueStart)
		if valueCheck < len(s) && gemma4ValueStartsStructured(s, valueCheck) {
			searchStart = valueStart
			continue
		}

		valueEnd := gemma4RawStringValueEnd(s, valueStart, props)
		return s[:valueStart] + gemma4StringDelimiter + s[valueStart:valueEnd] + gemma4StringDelimiter + s[valueEnd:], true
	}

	return "", false
}

func gemma4FindValueStartForKey(s, key string, searchStart int) (int, bool) {
	for i := searchStart; i < len(s); i++ {
		if strings.HasPrefix(s[i:], gemma4StringDelimiter) {
			end := strings.Index(s[i+len(gemma4StringDelimiter):], gemma4StringDelimiter)
			if end == -1 {
				return 0, false
			}
			i += len(gemma4StringDelimiter) + end + len(gemma4StringDelimiter) - 1
			continue
		}

		if s[i] == '"' {
			if end := gemma4JSONQuotedStringEnd(s, i); end != -1 {
				i = end - 1
				continue
			}
		}

		if s[i] != '{' && s[i] != ',' {
			continue
		}

		keyStart := gemma4SkipSpace(s, i+1)
		if !strings.HasPrefix(s[keyStart:], key) {
			continue
		}

		colon := gemma4SkipSpace(s, keyStart+len(key))
		if colon < len(s) && s[colon] == ':' {
			return colon + 1, true
		}
	}

	return 0, false
}

func gemma4RawStringValueEnd(s string, start int, props *api.ToolPropertiesMap) int {
	for i := start; i < len(s); i++ {
		if s[i] != ',' {
			continue
		}

		keyStart := gemma4SkipSpace(s, i+1)
		keyEnd := gemma4BareKeyEnd(s, keyStart)
		if keyEnd == keyStart {
			continue
		}

		colon := gemma4SkipSpace(s, keyEnd)
		if colon < len(s) && s[colon] == ':' {
			if _, ok := props.Get(s[keyStart:keyEnd]); ok {
				return i
			}
		}
	}

	end := gemma4TrimRightSpaceIndex(s)
	if end > start && s[end-1] == '}' {
		return end - 1
	}
	return len(s)
}

func gemma4ValueStartsStructured(s string, pos int) bool {
	if pos >= len(s) {
		return false
	}
	if strings.HasPrefix(s[pos:], gemma4StringDelimiter) {
		return true
	}

	switch s[pos] {
	case '\'', '"', '{', '[':
		return true
	}

	return gemma4LooksLikeJSONLiteralStart(s[pos])
}

func gemma4JSONQuotedStringEnd(s string, start int) int {
	escaped := false
	for i := start + 1; i < len(s); i++ {
		if s[i] == '"' && !escaped {
			return i + 1
		}

		escaped = s[i] == '\\' && !escaped
		if s[i] != '\\' {
			escaped = false
		}
	}

	return -1
}

func gemma4SkipSpace(s string, i int) int {
	for i < len(s) {
		r, size := utf8.DecodeRuneInString(s[i:])
		if !unicode.IsSpace(r) {
			return i
		}
		i += size
	}
	return i
}

func gemma4TrimRightSpaceIndex(s string) int {
	i := len(s)
	for i > 0 {
		r, size := utf8.DecodeLastRuneInString(s[:i])
		if !unicode.IsSpace(r) {
			return i
		}
		i -= size
	}
	return i
}

func gemma4PropertyAcceptsString(prop api.ToolProperty) bool {
	for _, typ := range prop.Type {
		if strings.EqualFold(typ, "string") {
			return true
		}
	}

	for _, anyOf := range prop.AnyOf {
		if gemma4PropertyAcceptsString(anyOf) {
			return true
		}
	}

	return false
}

func gemma4LooksLikeJSONLiteralStart(ch byte) bool {
	return ch == '-' || ('0' <= ch && ch <= '9') || ch == 't' || ch == 'f' || ch == 'n'
}

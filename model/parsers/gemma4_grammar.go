package parsers

import (
	"regexp"
	"slices"
	"strconv"
	"strings"
)

// ToolCallGrammar checks the syntax of a call, not which tool or arguments the
// model picks. Thoughts are plain text to it, so it also fits a reply that starts
// inside one, as after a tool result.
func (p *Gemma4Parser) ToolCallGrammar() string {
	if len(p.tools) == 0 {
		return ""
	}
	name := gemma4ToolName
	var keys []string
	for _, tool := range p.tools {
		if n := tool.Function.Name; n != "" && !gemma4ToolNameRe.MatchString(n) {
			name += " | " + strconv.Quote(n)
		}
		for key := range tool.Function.Parameters.Properties.All() {
			keys = append(keys, strconv.Quote(key+":"))
		}
	}
	slices.Sort(keys)

	// An argument's list of objects may end without its "]", but only before
	// another of the tools' arguments. With any key there gemma4:12b writes junk,
	// and before the final "}" gemma4:e4b ends calls early.
	arg := `arg ::= value ("," key arg)?`
	if len(keys) > 0 {
		arg += ` | "[" object ("," " "? object)* "," (` + strings.Join(slices.Compact(keys), " | ") + `) arg`
	}
	return gemma4ToolCallGrammar + arg + "\nname ::= " + name + "\n"
}

// Gemma writes a name bare, up to the "{". gemma4:12b and gemma4:26b sometimes
// write a shell command there, which may never end without a limit. Most APIs
// allow 128 characters. A tool whose own name doesn't fit is listed instead.
const gemma4ToolName = `[^(){}<>"\x00-\x20\x7f]{1,128}`

var gemma4ToolNameRe = regexp.MustCompile("^" + gemma4ToolName + "$")

// Keep the bare key and hex classes inline so their masks can be precomputed.
// Bare keys allow spaces only between characters.
const gemma4KeyChar = `[^:=,{}<>"\\\x5B\x5D\x00-\x20]`

// A bare "<|tool_call>" can appear in prose, but "call" after it has to go on to
// a name. gemma4:e4b sometimes writes "call{", which would show up as text.
// tN, sN and uN track prefixes of the tool opener and string delimiter. Keep
// mismatches directly tail recursive so the previous state can be discarded.
//
// A call in Markdown code is text too, by the rule in Gemma4Parser.quoted. l is
// the start of a line, w follows a space, "(" or "*", and q is inline code. b1 to
// b3 and i are the line that opens a block, f and h are inside it, and g1 to g3
// close it. After "<channel|>", which can end a thought in any of them, and after
// a call without its tag, the text starts over at l.
//
// A list's "]" may also close an object the model left open. gemma4:12b often
// drops that "}" after code that ends in one, and the parser puts it back.
// Keep the list rules unambiguous, or llama.cpp's stacks multiply with nesting.
//
// The open rules let a call end inside a string the model forgot to close, which
// the parser also repairs. Otherwise that string swallows the rest of the reply.
// They go three objects deep, since llama.cpp's stacks grow with every level that
// could be left open.
const gemma4ToolCallGrammar = `root ::= l (call l)*
call ::= "<|tool_call>call:" name (args | open1) "<tool_call|>"
args ::= "{" (key arg)? "}"
object ::= "{" (key value ("," key value)*)? "}"
array ::= "[" "]" | "[" item
item ::= "{" "}" more | "{" key value fields | non-object more
fields ::= "," key value fields | "}" more | "]"
more ::= "," " "? item | "]"
open1 ::= open-key (open-string | open2)
open2 ::= open-key (open-string | open3)
open3 ::= open-key open-string
open-key ::= "{" (key value ",")* key ("[" (value ",")*)?
open-string ::= "<|\"|>" u0
key ::= json-string ":" | ` + gemma4KeyChar + ` ([^:=,{}<>"\\\x5B\x5D\x00-\x1F]* ` + gemma4KeyChar + `)? ":"
value ::= object | non-object
non-object ::= string | json-string | number | array | "true" | "false" | "null"
number ::= "-"? ("0" | [1-9] [0-9]*) ("." [0-9]+)? ([eE] [-+]? [0-9]+)?
json-string ::= "\"" json-text
json-text ::= [^"\\\x00-\x1f] json-text | "\\" ["\\/bfnrt] json-text | "\\u" [0-9a-fA-F] [0-9a-fA-F] [0-9a-fA-F] [0-9a-fA-F] json-text | "\""
string ::= "<|\"|>" s0
s0 ::= [^<] s0 | "<" s1
s1 ::= [^<|] s0 | "<" s1 | "|" s2
s2 ::= [^<"] s0 | "<" s1 | "\"" s3
s3 ::= [^<|] s0 | "<" s1 | "|" s4
s4 ::= [^<>] s0 | "<" s1 | ">"
u0 ::= [^<] u0 | "<" u1 | ""
u1 ::= [^<|] u0 | "<" u1 | "|" u2 | ""
u2 ::= [^<"] u0 | "<" u1 | "\"" u3 | ""
u3 ::= [^<|] u0 | "<" u1 | "|" u4 | ""
u4 ::= [^<>] u0 | "<" u1 | ""
l ::= [^<\x60\t\n (*] t0 | [\t\n ] l | "\x60" b1 | [(*] w | "<" t1 | ""
b1 ::= [^\x60\n] q | "\x60" b2 | "\n" l | "<channel|>" l | ""
b2 ::= [^<\x60\t\n (*] t0 | "\x60" b3 | [\t (*] w | "\n" l | "<" t1 | ""
b3 ::= [^\x60\n] i | "\x60" b3 | "\n" f | "<channel|>" l | ""
i ::= [^\x60\n] i | "\x60" t0 | "\n" f | "<channel|>" l | ""
f ::= [^\x60\t\n ] h | [\t\n ] f | "\x60" g1 | "<channel|>" l | ""
h ::= [^\n] h | "\n" f | "<channel|>" l | ""
g1 ::= [^\x60\n] h | "\x60" g2 | "\n" f | "<channel|>" l | ""
g2 ::= [^\x60\n] h | "\x60" g3 | "\n" f | "<channel|>" l | ""
g3 ::= [^<\x60\t\n (*] t0 | "\x60" g3 | [\t (*] w | "\n" l | "<" t1 | ""
q ::= [^\x60\n] q | "\x60" t0 | "\n" l | "<channel|>" l | ""
w ::= [^<\x60\t\n (*] t0 | "\x60" q | [\t (*] w | "\n" l | "<" t1 | ""
t0 ::= [^<\t\n (*] t0 | [\t (*] w | "\n" l | "<" t1 | ""
t1 ::= [^<|\t\n (*] t0 | "|" t2 | "channel|>" l | "tool_call|>" l | [\t (*] w | "\n" l | "<" t1 | ""
t2 ::= [^<t\t\n (*] t0 | "t" t3 | "channel>" l | [\t (*] w | "\n" l | "<" t1 | ""
t3 ::= [^<o\t\n (*] t0 | "o" t4 | [\t (*] w | "\n" l | "<" t1 | ""
t4 ::= [^<o\t\n (*] t0 | "o" t5 | [\t (*] w | "\n" l | "<" t1 | ""
t5 ::= [^<l\t\n (*] t0 | "l" t6 | [\t (*] w | "\n" l | "<" t1 | ""
t6 ::= [^<_\t\n (*] t0 | "_" t7 | [\t (*] w | "\n" l | "<" t1 | ""
t7 ::= [^<c\t\n (*] t0 | "c" t8 | [\t (*] w | "\n" l | "<" t1 | ""
t8 ::= [^<a\t\n (*] t0 | "a" t9 | [\t (*] w | "\n" l | "<" t1 | ""
t9 ::= [^<l\t\n (*] t0 | "l" t10 | [\t (*] w | "\n" l | "<" t1 | ""
t10 ::= [^<l\t\n (*] t0 | "l" t11 | [\t (*] w | "\n" l | "<" t1 | ""
t11 ::= [^<>\t\n (*] t0 | ">" t12 | [\t (*] w | "\n" l | "<" t1 | ""
t12 ::= [^<c\t\n (*] t0 | "c" t13 | [\t (*] w | "\n" l | "<" t1 | ""
t13 ::= [^<a\t\n (*] t0 | "a" t14 | [\t (*] w | "\n" l | "<" t1 | ""
t14 ::= [^<l\t\n (*] t0 | "l" t15 | [\t (*] w | "\n" l | "<" t1 | ""
t15 ::= [^<l\t\n (*] t0 | [\t (*] w | "\n" l | "<" t1 | ""
`

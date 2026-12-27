# Renderers and parsers

A [renderer](renderer.go) writes the prompt in a model's own format, and a
[parser](../parsers/parsers.go) reads the reply.

## Tool call grammars

A parser can return a grammar from `ToolCallGrammar() string` to keep calls to
valid syntax. It doesn't check the tool or its arguments. Only
[Gemma 4](../parsers/gemma4_grammar.go) has one so far.

The grammar covers the whole reply, including text and thinking. It isn't used
when the request sets `format`. If it fails to load, Ollama logs a warning and
continues without it.

To write one for another model:

- Blocking a mistake doesn't correct it: the model takes its next choice, which
  can be worse. If the parser can repair it, try letting it through on a real
  model.
- Limit the length of a bare tool name. A model can write a shell command there,
  which may never end.
- Return the same grammar for the same tools, so MLX can reuse the compiled one.
- End a repeating rule with itself, as in `s0 ::= [^<] s0`. Anything after that,
  even an empty rule, makes llama.cpp slower with every character.
- Start its other choices with a character too. One that is only another rule, as
  in `s0 ::= [^<] s0 | s1`, makes MLX slower with every token.
- Write an optional space inline, as in `"," " "? key`. In a rule of its own, it
  costs MLX over 10 ms at every comma.
- Test that a rendered call passes the grammar and the parser, as in
  [Gemma 4's tests](../../mlxrunner/toolgrammar_test.go).

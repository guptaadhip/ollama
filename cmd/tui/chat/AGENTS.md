# Interactive `ollama run`

## Tests

Keep regression tests for chat behavior in Go so they run in CI. For changes
that affect what users see or type, also run the terminal suite locally before
pushing. Run these commands from the repository root with Python 3 and tmux
installed.

```sh
go test -mod=readonly -count=1 ./agent/... ./cmd ./cmd/tui/...
out=$(mktemp -d)
echo "$out/screens"
go build -mod=readonly -buildvcs=false -o "$out/ollama" .
python3 -I -B cmd/tui/chat/testdata/streaming "$out/ollama" "$out/screens"
```

The suite uses a temporary home and a loopback model server. It needs no
downloaded models or sign-in. Inspect the relevant `.ansi` captures in
`$out/screens` for clipping, duplicate output and lost drafts.

For bugs that depend on terminal rendering or timing, add a checkpoint to
`testdata/streaming`. Pause the mock response until the expected screen is
visible so the test can catch failures during generation.

## How it draws

Bubble Tea reads keys and runs the event loop, but never draws: `View` is empty.
After every event, `chatModel.Update` asks the screen if it's `ready`, and `draw`
makes one frame:

1. `frame` moves finished text into blocks and returns the live rows, which are
   what can still change: the end of the answer, the prompt and the footer.
2. `transcript.take` returns the steps that come first, such as rows to print
   above the live ones.
3. `screen.draw` turns both into one write, with only the rows that changed.

| File | What it knows |
| --- | --- |
| `frames.go` | When to write. All the locking is here. |
| `screen.go` | What to write, and the quirks of terminals. |
| `position.go` | Which printed rows are still on screen. |
| `answer.go` | Where a streaming answer can be cut, so its start can be printed. |
| `scroll.go` | Printed blocks, and drawing them again after a toggle or a resize. |
| `input_keys*.go` | Keys, pastes and the terminal's answers, per system. |

Keep these true:

- Only `screen` writes to the terminal.
- A printed row that may have scrolled away is never touched. It would be there
  twice.
- An update costs the same however long the answer is.
- While it's written, an answer looks the way it will when it's done.

`terminal_test.go` stands in for a terminal, with the quirks of real ones. The
tests replay random sessions through it. A special case in the renderer needs a
test there that fails without it. For Windows, run a resize test many times at
once. One pass says little.

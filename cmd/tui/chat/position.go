package chat

// position is where the live view is on the screen. The terminal scrolls by
// itself, so this counts rows and errs on the safe side: a row that may have
// scrolled away is never touched. After the window changes size it isn't known
// at all, until the terminal says where its cursor is.
type position struct {
	rows   int // of the live view, as last drawn
	height int // rows above the live view, since the start
	below  int // rows from its start to the end of the screen, or more

	// Since the terminal was last asked:
	since int // rows it moved down
	least int // rows below its start, or more
	down  int // rows from its start to the cursor
}

// moved is for rows printed above the live view, or taken away.
func (p *position) moved(rows int) {
	p.height += rows
	p.since += rows
	p.below, p.least = max(0, p.below-rows), max(0, p.least-rows)
}

func (p *position) drawn(rows int) {
	p.rows, p.below, p.least = rows, max(p.below, rows), max(p.least, rows)
}

// lost is for when nothing above the live view can be touched.
func (p *position) lost(screen int) { p.below = screen }

// cleared is for an empty screen with the live view at the top.
func (p *position) cleared(screen int) { p.below, p.least, p.since = screen, screen, screen }

// asked is when the terminal looks where its cursor is, some rows down the live
// view. Then found has its answer.
func (p *position) asked(down int) { p.since, p.least, p.down = 0, 0, down }

func (p *position) found(row, screen int) { p.below = max(p.least, screen-row+p.down-p.since) }

// room is how many rows above the live view are still on screen.
func (p *position) room(screen int) int { return max(0, screen-p.below) }

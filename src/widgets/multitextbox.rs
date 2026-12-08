//! Multi-line textbox — the chat-compose widget: wrap-aware layout, a real (line, column) caret, vertical growth to a caller-set cap, then internal scroll.
//!
//! A deliberate SIBLING of [`super::textbox::Textbox`], not a mode on it: the single-line box is a horizontal-pan machine (per-char widths, pan-spring, centre-anchored layout) and the multi-line box is a wrap machine (line table, vertical scroll, bottom-anchored growth). One struct doing both was the complexity trap the split avoids. Shared idioms are shared code: the squircle pill cache, the α-mask text clip, the three-layer under() composition, the damage protocol (`last_painted_*` diffing) and the [`crate::host::widget::Widget`] capability surface all match Textbox — a host that speaks to one speaks to both.
//!
//! What the widget does NOT decide: what Enter means. An Enter that reaches [`Key::on_key`] inserts a newline, full stop — the APP intercepts Enter before dispatch when it means "send" (the desktop convention: Enter sends, Shift+Enter reaches the widget; a soft-IME platform routes every Enter here and sends via its button). Keeping the send semantic out of the widget keeps the widget honest about being a text field.

use crate::canvas::PixelRect;
use crate::coord::Coord;
use crate::event::{ElementState, Key as FKey, KeyEvent, ModifiersState, NamedKey};
use crate::host::widget::{next_id, Click, Focus, Hover, Key, PaintCtx, Widget};
use crate::paint::HitId;
use crate::paint::{self, Clip};
use crate::region::Region;
use crate::text::{TextRenderer, TextStyle};
use crate::pixel::{Argb8, Pixel};
use crate::theme;

use super::textbox::{blit_cache_to_target, region_to_pixelrect};

/// One styled range of a [`MultiTextbox`]: `start..end` in CHAR indices, painted `colour`; `dest` = the link destination when the range is a tagged link (an app-detected bare URL carries None — its text IS the destination).
#[derive(Clone, Debug, PartialEq)]
pub struct Span {
    pub start: usize,
    pub end: usize,
    pub colour: u32,
    pub dest: Option<String>,
}

pub struct MultiTextbox<P: Pixel = Argb8> {
    /// Text content as a `Vec<char>` — `'\n'` lives inline (a newline is a character of the text, zero-width, terminating its visual line).
    pub chars: Vec<char>,
    /// Insertion point in `[0, chars.len()]`.
    pub cursor: usize,
    /// Selection anchor (shift+movement / drag) — selection is the `anchor..cursor` char range, either order.
    pub selection_anchor: Option<usize>,
    hit_id: HitId,
    /// Where the last paint showed ([`paint::Shown`]): the hit claim rides it, so the widget claims exactly the pixels it shows on and none it does not.
    shown: paint::Shown,
    focused: bool,
    hovered: bool,
    enabled: bool,
    pub stroke_ru: f32,

    // --- Geometry (centre-anchored rect like every widget; the APP anchors growth by recomputing center_y from a fixed bottom edge after `set_layout`) ---
    pub center_x: Coord,
    pub center_y: Coord,
    pub width: Coord,
    /// CURRENT height — computed by [`Self::set_layout`] from the wrapped line count, clamped to the caller's cap. Read it back for the surrounding layout (the list above yields to it).
    pub height: Coord,
    pub font_size: Coord,
    font: &'static str,
    /// Text-area exclusion from the pill's RIGHT edge (an overlaid send button). Applies to every line — a clean rectangle, not a last-line notch.
    right_inset: Coord,

    // --- Wrap layout (rebuilt by `relayout` on any text / width / font change) ---
    /// Per-char advance widths (`'\n'` = 0).
    widths: Vec<Coord>,
    /// Char index where each VISUAL line begins. Always ≥ 1 entry (`[0]`). Line `i` spans `line_starts[i]..line_end(i)`; a terminating `'\n'` belongs to the line it ends.
    line_starts: Vec<usize>,
    /// Vertical scroll in pixels — 0 = top of content at the top of the box. Clamped by `relayout`/`ensure_cursor_visible`; only meaningful once content exceeds the box.
    scroll_y: Coord,
    /// The pixel x the caret aims to keep across Up/Down moves (standard editor column memory). Cleared by any horizontal move or edit.
    goal_x: Option<Coord>,
    /// STYLED RANGES over `chars` (2026-09-09, live link marks in the compose box): each span paints its char range in its own colour, and may carry a DESTINATION the app reads back at send (a phrase tagged as a link). Spans ride every edit — indices shift with insertions and deletions, a deletion overlapping a span trims it, an emptied span dies — so a tagged phrase survives typing around it.
    spans: Vec<Span>,
    /// Bumped by every mutation of `chars` — the app's change EDGE for re-running its detectors (never a timer, never per frame).
    edit_seq: u64,
    /// LINK LABEL EDIT (2026-09-09): set by `relabel_span` — the next VALID URL char typed at the link's end REPLACES the label (so "passless.org/photon" can become "Photon"); any other char, or a paste, ends the mode.
    relabel_pending: bool,

    // --- Blinkey ---
    pub blinkey_visible: bool,
    pub blinkey_wave_top: bool,

    // --- Caches + damage protocol (the Textbox discipline, verbatim) ---
    pill_cache: Vec<P>,
    pill_cache_w: usize,
    pill_cache_h: usize,
    pill_cache_dirty: bool,
    inner_pill_mask: Vec<u8>,
    text_cache: Vec<P>,
    text_cache_w: usize,
    text_cache_h: usize,
    text_cache_dirty: bool,
    last_painted_bbox: Option<PixelRect>,
    last_painted_focused: bool,
    last_painted_selection: Option<(usize, usize)>,
    last_painted_blinkey_on: bool,
    last_painted_blinkey_bbox: Option<PixelRect>,
}

impl MultiTextbox {
    /// The 8-bit widget; [`MultiTextbox::with_depth`] builds one at another pixel depth.
    /// `new` lives on the 8-bit type alone so `MultiTextbox::new(..)` needs no annotation where nothing else fixes the depth.
    pub fn new(hit_counter: &mut HitId, font_size: Coord, font: &'static str) -> Self {
        Self::with_depth(hit_counter, font_size, font)
    }
}

impl<P: Pixel> MultiTextbox<P> {
    pub fn with_depth(hit_counter: &mut HitId, font_size: Coord, font: &'static str) -> Self {
        Self {
            chars: Vec::new(),
            cursor: 0,
            selection_anchor: None,
            hit_id: next_id(hit_counter),
            shown: paint::Shown::default(),
            focused: false,
            hovered: false,
            enabled: true,
            stroke_ru: 1.0 / (1 << 5) as f32,
            center_x: 0.0,
            center_y: 0.0,
            width: 1.0,
            height: 1.0,
            font_size,
            font,
            right_inset: 0.0,
            widths: Vec::new(),
            line_starts: vec![0],
            scroll_y: 0.0,
            goal_x: None,
            spans: Vec::new(),
            edit_seq: 0,
            relabel_pending: false,
            blinkey_visible: true,
            blinkey_wave_top: true,
            pill_cache: Vec::new(),
            pill_cache_w: 0,
            pill_cache_h: 0,
            pill_cache_dirty: true,
            inner_pill_mask: Vec::new(),
            text_cache: Vec::new(),
            text_cache_w: 0,
            text_cache_h: 0,
            text_cache_dirty: true,
            last_painted_bbox: None,
            last_painted_focused: false,
            last_painted_selection: None,
            last_painted_blinkey_on: false,
            last_painted_blinkey_bbox: None,
        }
    }

    // ---- Metrics ----

    /// Horizontal text inset from the pill edge (both sides).
    pub fn pad_x(&self) -> Coord {
        self.font_size * 0.55
    }
    /// Vertical text inset (top and bottom).
    pub fn pad_y(&self) -> Coord {
        self.font_size * 0.45
    }
    /// One visual line's row height.
    pub fn row_h(&self) -> Coord {
        self.font_size * 1.4
    }
    /// The wrap width text lays out against.
    fn usable_w(&self) -> Coord {
        // WHY/PROOF: width and right_inset are the app's — a wrap width under one glyph would put every char on its own line (or a negative width every char past it).
        (self.width - self.pad_x() * 2.0 - self.right_inset).max(self.font_size)
    }
    /// Total laid-out text height (all lines), independent of the box height.
    pub fn content_h(&self) -> Coord {
        self.line_starts.len() as Coord * self.row_h() + self.pad_y() * 2.0
    }
    pub fn line_count(&self) -> usize {
        self.line_starts.len()
    }

    // ---- Spans ----
    /// Replace the styled ranges. Ranges are clamped to the text; an app-detected set that equals the current one is a no-op (no cache dirt).
    pub fn set_spans(&mut self, spans: Vec<Span>) {
        let n = self.chars.len();
        // WHY/PROOF: the spans are the app's (a link detector run on older text), which can name chars past the end after an edit — a span past n would slice past chars when the line paints.
        let mut clean: Vec<Span> = spans.into_iter().map(|mut s| { s.start = s.start.min(n); s.end = s.end.clamp(s.start, n); s }).filter(|s| s.end > s.start).collect();
        clean.sort_by_key(|s| s.start);
        if clean != self.spans {
            self.spans = clean;
            self.text_cache_dirty = true;
        }
    }

    pub fn spans(&self) -> &[Span] {
        &self.spans
    }

    /// Tag a char range as a link with `dest` (the paste-onto-selection gesture): replaces any span it overlaps.
    pub fn tag_link(&mut self, start: usize, end: usize, dest: String, colour: u32) {
        let n = self.chars.len();
        // WHY/PROOF: the range is the app's, possibly stale against the current text — the slice would panic past n.
        let (start, end) = (start.min(n), end.min(n));
        if end <= start {
            return;
        }
        self.spans.retain(|s| s.end <= start || s.start >= end);
        self.spans.push(Span { start, end, colour, dest: Some(dest) });
        self.spans.sort_by_key(|s| s.start);
        self.text_cache_dirty = true;
    }

    /// The mutation counter — compare against the last value you acted on.
    pub fn edit_seq(&self) -> u64 {
        self.edit_seq
    }

    /// `n` chars were inserted at `at`: a span containing the point grows, one after it slides.
    fn spans_on_insert(&mut self, at: usize, n: usize) {
        for s in self.spans.iter_mut() {
            if s.start >= at {
                s.start += n;
                s.end += n;
            } else if s.end > at {
                s.end += n;
            }
        }
        self.edit_seq += 1;
    }

    /// `start..end` was deleted: spans after it slide back, spans overlapping it lose the overlap, emptied spans die.
    fn spans_on_delete(&mut self, start: usize, end: usize) {
        // Every caller passes start ≤ end (a cursor and the char after it, a clamped replace range, or a selection's lo / hi).
        let n = end - start;
        if n > 0 {
            for s in self.spans.iter_mut() {
                if s.start >= end {
                    s.start -= n;
                    s.end -= n;
                } else if s.end <= start {
                } else {
                    s.start = s.start.min(start);
                    s.end = if s.end >= end { s.end - n } else { start };
                }
            }
            self.spans.retain(|s| s.end > s.start);
        }
        self.edit_seq += 1;
    }

    /// The link being labelled — the caret paints in its colour only while the relabel is pending (the button pressed, the label not yet accepted). An accepted link is ordinary text to the caret.
    pub fn caret_span(&self) -> Option<&Span> {
        if !self.relabel_pending {
            return None;
        }
        self.spans.iter().find(|s| s.dest.is_some() && s.start <= self.cursor && self.cursor <= s.end)
    }

    /// The span a pending relabel is editing: the tagged link the caret (or the selection) sits in.
    fn pending_span_index(&self) -> Option<usize> {
        if !self.relabel_pending {
            return None;
        }
        let lo = self.selection_anchor.map_or(self.cursor, |a| a.min(self.cursor));
        let hi = self.selection_anchor.map_or(self.cursor, |a| a.max(self.cursor));
        self.spans.iter().position(|s| s.dest.is_some() && s.start <= lo && hi <= s.end)
    }

    /// ACCEPT the label as it stands: the selection collapses to the link's end and the caret goes back to plain. Space, a right arrow, a click, any caret move.
    pub fn accept_relabel(&mut self) {
        if !self.relabel_pending {
            return;
        }
        if let Some(i) = self.pending_span_index() {
            if self.selection_range().is_some() {
                self.cursor = self.spans[i].end;
            }
        }
        self.selection_anchor = None;
        self.relabel_pending = false;
        self.text_cache_dirty = true;
    }

    /// REVERT a pending relabel: the label goes back to the plain address it stood for and the link is gone — consent withdrawn. Backspace or Delete on the still-selected label, or Escape.
    pub fn revert_relabel(&mut self, text: &mut TextRenderer) {
        let Some(i) = self.pending_span_index() else { return };
        let (s0, s1) = (self.spans[i].start, self.spans[i].end);
        let url = self.spans[i].dest.clone().unwrap_or_default();
        self.spans.remove(i);
        self.selection_anchor = None;
        self.relabel_pending = false;
        self.replace_char_range(s0, s1, &url, text);
    }

    pub fn relabel_pending(&self) -> bool {
        self.relabel_pending
    }

    /// Turn `start..end` into a tagged link whose VISIBLE text is `label` and whose destination is `dest` (the link button: "https://passless.org/photon/" shows as "passless.org/photon"). The label comes back selected in the link's colour: typing replaces it, whitespace / a right arrow / a click accept it, backspace on the selection reverts to the plain address. This is the ONLY way text becomes a link on its own — nothing is detected or coloured before the press.
    pub fn relabel_span(&mut self, start: usize, end: usize, label: &str, dest: String, colour: u32, text: &mut TextRenderer) {
        let n = self.chars.len();
        // WHY/PROOF: the range is the app's, possibly stale against the current text — the slice would panic past n.
        let (start, end) = (start.min(n), end.min(n));
        if end <= start {
            return;
        }
        self.replace_char_range(start, end, label, text);
        let label_len = label.chars().count();
        self.spans.retain(|s| s.end <= start || s.start >= start + label_len);
        self.spans.push(Span { start, end: start + label_len, colour, dest: Some(dest) });
        self.spans.sort_by_key(|s| s.start);
        // The label is SELECTED: typing replaces it, space / right arrow / a click accept it, backspace reverts it.
        self.selection_anchor = Some(start);
        self.cursor = start + label_len;
        self.relabel_pending = true;
        self.text_cache_dirty = true;
    }

    // ---- Layout ----

    fn measure_char(&self, c: char, text: &mut TextRenderer) -> Coord {
        if c == '\n' {
            return 0.0;
        }
        let style = TextStyle::new(self.font_size, theme::TEXTBOX_TEXT).font(self.font);
        text.measure_text(c.encode_utf8(&mut [0u8; 4]), &style)
    }

    /// Full re-measure + rewrap — geometry/font changes only. EDITS splice `widths` incrementally and call `rewrap` alone: re-measuring the whole buffer per keystroke was O(chars) cosmic-text shapes per key, tens of ms on a real draft (the 2026-08-09 compose lag).
    fn relayout(&mut self, text: &mut TextRenderer) {
        self.widths.clear();
        self.widths.reserve(self.chars.len());
        for i in 0..self.chars.len() {
            let c = self.chars[i];
            let w = self.measure_char(c, text);
            self.widths.push(w);
        }
        self.rewrap();
    }

    /// Rebuild the line table from the EXISTING widths — pure arithmetic, no shaping.
    fn rewrap(&mut self) {
        let max_w = self.usable_w();
        self.line_starts.clear();
        self.line_starts.push(0);
        let mut line_w: Coord = 0.0;
        let mut last_space: Option<usize> = None; // index of the last breakable space in the CURRENT line
        let mut i = 0usize;
        while i < self.chars.len() {
            let c = self.chars[i];
            if c == '\n' {
                self.line_starts.push(i + 1);
                line_w = 0.0;
                last_space = None;
                i += 1;
                continue;
            }
            let w = self.widths[i];
            if line_w + w > max_w && line_w > 0.0 {
                // Overflow: break AFTER the last space when one exists in this line (word wrap), else right here (mid-word).
                let brk = match last_space {
                    Some(sp) if sp + 1 > *self.line_starts.last().unwrap() => sp + 1,
                    _ => i,
                };
                self.line_starts.push(brk);
                line_w = self.widths[brk..=i]
                    .iter()
                    .take(i - brk)
                    .sum::<Coord>()
                    + w;
                last_space = None;
                i += 1;
                continue;
            }
            if c == ' ' {
                last_space = Some(i);
            }
            line_w += w;
            i += 1;
        }
        self.clamp_scroll();
        self.text_cache_dirty = true;
    }

    /// Set geometry for this frame: wrap against `width`, grow to fit the content, cap at `max_h`, anchor the BOTTOM edge at `bottom_y`. The caller reads `.height` back for its own layout. Re-entrant per frame — every step self-diffs, so an unchanged frame costs two float compares.
    pub fn set_layout(
        &mut self,
        center_x: Coord,
        bottom_y: Coord,
        width: Coord,
        max_h: Coord,
        text: &mut TextRenderer,
    ) {
        let width_changed = (self.width - width).abs() > 0.5;
        self.center_x = center_x;
        if width_changed {
            self.width = width;
            self.relayout(text);
            self.pill_cache_dirty = true;
        }
        let min_h = self.row_h() + self.pad_y() * 2.0;
        // WHY/PROOF: max_h is the caller's cap and can sit below one row — f32::clamp panics on min > max; the clamp itself is the grow-to-cap layout, not a guard.
        let new_h = self.content_h().clamp(min_h, max_h.max(min_h));
        if (self.height - new_h).abs() > 0.5 {
            self.height = new_h;
            self.pill_cache_dirty = true;
            self.text_cache_dirty = true;
        }
        let new_cy = bottom_y - self.height * 0.5;
        if (self.center_y - new_cy).abs() > 0.5 {
            self.center_y = new_cy;
        }
        self.clamp_scroll();
    }

    pub fn set_font_size(&mut self, font_size: Coord, text: &mut TextRenderer) {
        if (self.font_size - font_size).abs() > 0.01 {
            self.font_size = font_size;
            self.pill_cache_dirty = true;
            self.relayout(text);
        }
    }

    pub fn set_right_inset(&mut self, inset: Coord) {
        if (self.right_inset - inset).abs() > 0.5 {
            self.right_inset = inset;
            self.pill_cache_dirty = true;
            self.text_cache_dirty = true;
        }
    }

    // ---- Line math ----

    fn line_end(&self, line: usize) -> usize {
        self.line_starts
            .get(line + 1)
            .copied()
            .unwrap_or(self.chars.len())
    }
    /// Chars drawable on `line` — the terminating `'\n'` (if any) is excluded.
    fn line_draw_range(&self, line: usize) -> (usize, usize) {
        let s = self.line_starts[line];
        let mut e = self.line_end(line);
        if e > s && self.chars[e - 1] == '\n' {
            e -= 1;
        }
        (s, e)
    }
    fn line_of(&self, idx: usize) -> usize {
        match self.line_starts.binary_search(&idx) {
            Ok(l) => l,
            Err(ins) => ins - 1,
        }
    }
    fn x_in_line(&self, idx: usize) -> Coord {
        let line = self.line_of(idx);
        let s = self.line_starts[line];
        self.widths[s..idx].iter().sum()
    }
    /// Char index on `line` closest to pixel `x` (line-local, 0 = line's left edge).
    fn index_at_line_x(&self, line: usize, x: Coord) -> usize {
        let (s, e) = self.line_draw_range(line);
        let mut cum = 0.0;
        for i in s..e {
            let w = self.widths[i];
            if x < cum + w * 0.5 {
                return i;
            }
            cum += w;
        }
        e
    }

    /// The box-local top of the text area (first line's top at scroll 0).
    fn inner_top(&self) -> Coord {
        self.pad_y()
    }
    fn inner_h(&self) -> Coord {
        self.height - self.pad_y() * 2.0
    }
    fn clamp_scroll(&mut self) {
        let max = (self.line_starts.len() as Coord * self.row_h() - self.inner_h()).max(0.0);
        // WHY/PROOF: not a guard — the user's wheel and fling push scroll_y against these limits; max floors at 0 (content shorter than the box) so f32::clamp's min ≤ max holds.
        self.scroll_y = self.scroll_y.clamp(0.0, max);
    }
    /// Keep the caret's line inside the visible band.
    fn ensure_cursor_visible(&mut self) {
        let line = self.line_of(self.cursor);
        let line_top = line as Coord * self.row_h();
        let line_bot = line_top + self.row_h();
        if line_top < self.scroll_y {
            self.scroll_y = line_top;
        } else if line_bot > self.scroll_y + self.inner_h() {
            self.scroll_y = line_bot - self.inner_h();
        }
        self.clamp_scroll();
    }

    // ---- Edits (each: mutate → relayout → cursor visible → caches dirty) ----

    pub fn insert_char(&mut self, c: char, text: &mut TextRenderer) {
        if self.relabel_pending {
            if c.is_whitespace() {
                // Whitespace ACCEPTS the label as it stands and lands after the link.
                self.accept_relabel();
            } else if let Some(i) = self.pending_span_index() {
                let (s0, s1) = (self.spans[i].start, self.spans[i].end);
                if self.selection_range() == Some((s0, s1)) {
                    // The selected label is replaced by what the user types; the link keeps its destination.
                    self.chars.drain(s0..s1);
                    self.widths.drain(s0..s1);
                    let w = self.measure_char(c, text);
                    self.chars.insert(s0, c);
                    self.widths.insert(s0, w);
                    let delta = (s1 - s0) as isize - 1;
                    for (j, s) in self.spans.iter_mut().enumerate() {
                        if j != i && s.start >= s1 {
                            s.start = (s.start as isize - delta) as usize;
                            s.end = (s.end as isize - delta) as usize;
                        }
                    }
                    self.spans[i].end = s0 + 1;
                    self.selection_anchor = None;
                    self.cursor = s0 + 1;
                    self.edit_seq += 1;
                    self.goal_x = None;
                    self.text_cache_dirty = true;
                    self.rewrap();
                    self.ensure_cursor_visible();
                    return;
                } else if self.selection_anchor.is_none() && self.cursor == s1 {
                    // Still labelling: a char at the label's end extends the link.
                    let w = self.measure_char(c, text);
                    self.chars.insert(self.cursor, c);
                    self.widths.insert(self.cursor, w);
                    self.spans_on_insert(self.cursor, 1);
                    self.spans[i].end += 1;
                    self.cursor += 1;
                    self.goal_x = None;
                    self.text_cache_dirty = true;
                    self.rewrap();
                    self.ensure_cursor_visible();
                    return;
                } else {
                    self.relabel_pending = false;
                }
            } else {
                self.relabel_pending = false;
            }
        }
        self.delete_selection_internal();
        let w = self.measure_char(c, text);
        self.chars.insert(self.cursor, c);
        self.widths.insert(self.cursor, w);
        // A char at an accepted link's end lands OUTSIDE it (spans_on_insert grows only a span the point is strictly inside): a link's extent is what was consented to.
        self.spans_on_insert(self.cursor, 1);
        self.cursor += 1;
        self.goal_x = None;
        self.rewrap();
        self.ensure_cursor_visible();
    }
    pub fn insert_str(&mut self, s: &str, text: &mut TextRenderer) {
        if let Some(i) = self.pending_span_index() {
            let (s0, s1) = (self.spans[i].start, self.spans[i].end);
            if self.selection_range() == Some((s0, s1)) && !s.is_empty() {
                // Pasting over the selected label: the pasted text becomes the label, the link keeps its destination.
                let dest = self.spans[i].dest.clone();
                let colour = self.spans[i].colour;
                self.selection_anchor = None;
                self.replace_char_range(s0, s1, s, text);
                let end = s0 + s.chars().count();
                self.spans.retain(|sp| sp.end <= s0 || sp.start >= end);
                self.spans.push(Span { start: s0, end, colour, dest });
                self.spans.sort_by_key(|sp| sp.start);
                self.cursor = end;
                self.relabel_pending = true;
                self.text_cache_dirty = true;
                return;
            }
        }
        self.delete_selection_internal();
        self.relabel_pending = false;
        let at = self.cursor;
        for c in s.chars() {
            let w = self.measure_char(c, text);
            self.chars.insert(self.cursor, c);
            self.widths.insert(self.cursor, w);
            self.cursor += 1;
        }
        self.spans_on_insert(at, self.cursor - at);
        self.goal_x = None;
        self.rewrap();
        self.ensure_cursor_visible();
    }
    pub fn backspace(&mut self, text: &mut TextRenderer) {
        if self.label_still_selected() {
            self.revert_relabel(text);
            return;
        }
        if self.has_selection() {
            self.delete_selection_internal();
        } else if self.cursor > 0 {
            self.cursor -= 1;
            self.chars.remove(self.cursor);
            self.widths.remove(self.cursor);
            self.spans_on_delete(self.cursor, self.cursor + 1);
        }
        // An anchor equal to the caret is no selection, but it must not outlive the edit: left behind, it stood one past the shortened text, the next key read it as a selection and drained past the end (the compose crash, 2026-11-06).
        self.selection_anchor = None;
        self.goal_x = None;
        self.rewrap();
        self.ensure_cursor_visible();
    }
    /// Is a pending relabel's label still the whole selection? Backspace / Delete then REVERT rather than delete: the link goes back to the plain address it stood for.
    fn label_still_selected(&self) -> bool {
        self.pending_span_index().is_some_and(|i| self.selection_range() == Some((self.spans[i].start, self.spans[i].end)))
    }
    pub fn delete_forward(&mut self, text: &mut TextRenderer) {
        if self.label_still_selected() {
            self.revert_relabel(text);
            return;
        }
        if self.has_selection() {
            self.delete_selection_internal();
        } else if self.cursor < self.chars.len() {
            self.chars.remove(self.cursor);
            self.widths.remove(self.cursor);
            self.spans_on_delete(self.cursor, self.cursor + 1);
        }
        // The same stale-anchor rule as backspace.
        self.selection_anchor = None;
        self.goal_x = None;
        self.rewrap();
        self.ensure_cursor_visible();
    }
    /// TRUE range replacement (the honest-IME write path — voice dictation rewriting earlier words). Caret lands at the end of the inserted text.
    pub fn replace_char_range(
        &mut self,
        start: usize,
        end: usize,
        s: &str,
        text: &mut TextRenderer,
    ) {
        let n = self.chars.len();
        // WHY/PROOF: replace_char_range is the IME's editor op, whose range can name chars past the end after a racing edit — drain would panic.
        let start = start.min(n);
        let end = end.clamp(start, n);
        self.chars.drain(start..end);
        self.widths.drain(start..end);
        self.spans_on_delete(start, end);
        let mut at = start;
        for c in s.chars() {
            let w = self.measure_char(c, text);
            self.chars.insert(at, c);
            self.widths.insert(at, w);
            at += 1;
        }
        self.spans_on_insert(start, at - start);
        self.cursor = at;
        self.selection_anchor = None;
        self.goal_x = None;
        self.rewrap();
        self.ensure_cursor_visible();
    }

    /// Replace the whole text (spans dropped) and put the cursor at its end — the one writer for a restore, keeping `cursor ≤ chars.len()` and the width and wrap caches in step.
    pub fn set_text(&mut self, s: &str, text: &mut TextRenderer) {
        self.clear();
        self.insert_str(s, text);
    }

    pub fn clear(&mut self) {
        self.chars.clear();
        self.spans.clear();
        self.relabel_pending = false;
        self.edit_seq += 1;
        self.cursor = 0;
        self.selection_anchor = None;
        self.goal_x = None;
        self.scroll_y = 0.0;
        self.line_starts.clear();
        self.line_starts.push(0);
        self.widths.clear();
        self.text_cache_dirty = true;
    }

    // ---- Selection ----

    pub fn has_selection(&self) -> bool {
        self.selection_range().is_some()
    }
    pub fn selection_range(&self) -> Option<(usize, usize)> {
        let a = self.selection_anchor?;
        if a == self.cursor {
            return None;
        }
        Some((a.min(self.cursor), a.max(self.cursor)))
    }
    pub fn select_all(&mut self) {
        self.selection_anchor = Some(0);
        self.cursor = self.chars.len();
        self.text_cache_dirty = true;
    }
    pub fn selected_text(&self) -> Option<String> {
        self.selection_range()
            .map(|(s, e)| self.chars[s..e].iter().collect())
    }
    fn delete_selection_internal(&mut self) {
        if let Some((s, e)) = self.selection_range() {
            self.chars.drain(s..e);
            self.widths.drain(s..e);
            self.spans_on_delete(s, e);
            self.cursor = s;
        }
        self.selection_anchor = None;
    }
    pub fn delete_selection(&mut self, _text: &mut TextRenderer) {
        self.delete_selection_internal();
        self.rewrap();
        self.ensure_cursor_visible();
    }

    // ---- Caret movement ----

    pub fn cursor_left(&mut self) {
        // WHY/PROOF: the user's Left arrow at the start of the text — the caret stays at 0 instead of wrapping to usize::MAX.
        self.cursor = self.cursor.saturating_sub(1);
        self.goal_x = None;
        self.ensure_cursor_visible();
        self.text_cache_dirty = true;
    }
    pub fn cursor_right(&mut self) {
        // WHY/PROOF: the user's Right arrow at the end of the text — the caret stays at the end instead of passing it.
        self.cursor = (self.cursor + 1).min(self.chars.len());
        self.goal_x = None;
        self.ensure_cursor_visible();
        self.text_cache_dirty = true;
    }
    pub fn cursor_home(&mut self) {
        let line = self.line_of(self.cursor);
        self.cursor = self.line_starts[line];
        self.goal_x = None;
        self.ensure_cursor_visible();
        self.text_cache_dirty = true;
    }
    pub fn cursor_end(&mut self) {
        let (_, e) = self.line_draw_range(self.line_of(self.cursor));
        self.cursor = e;
        self.goal_x = None;
        self.ensure_cursor_visible();
        self.text_cache_dirty = true;
    }
    /// Up/Down with column memory: the caret aims for the SAME pixel x on the neighbour line, remembering the goal across consecutive vertical moves (standard editor behaviour — sailing past a short line doesn't lose the column).
    pub fn cursor_vertical(&mut self, down: bool) {
        let line = self.line_of(self.cursor);
        let target_line = if down {
            if line + 1 >= self.line_starts.len() {
                return;
            }
            line + 1
        } else {
            if line == 0 {
                return;
            }
            line - 1
        };
        let x = self.goal_x.unwrap_or_else(|| self.x_in_line(self.cursor));
        self.cursor = self.index_at_line_x(target_line, x);
        self.goal_x = Some(x);
        self.ensure_cursor_visible();
        self.text_cache_dirty = true;
    }

    // ---- Pointer ----

    /// Box-local coords of a viewport point.
    fn to_local(&self, x: Coord, y: Coord) -> (Coord, Coord) {
        (
            x - (self.center_x - self.width * 0.5),
            y - (self.center_y - self.height * 0.5),
        )
    }
    /// Char index nearest a viewport (x, y) — the click/drag caret placement.
    pub fn cursor_index_from_xy(&self, x: Coord, y: Coord) -> usize {
        let (lx, ly) = self.to_local(x, y);
        let line_f = (ly - self.inner_top() + self.scroll_y) / self.row_h();
        // WHY/PROOF: the pointer's y can sit below the last line (or above the first; the f32 → usize cast floors that to 0) — line_starts[line] would panic.
        let line = (line_f as usize).min(self.line_starts.len() - 1);
        self.index_at_line_x(line, lx - self.pad_x())
    }
    /// Press: place the caret, clear the anchor (drag extends from here).
    pub fn pointer_press(&mut self, x: Coord, y: Coord) {
        self.cursor = self.cursor_index_from_xy(x, y);
        self.selection_anchor = None;
        self.goal_x = None;
        self.text_cache_dirty = true;
    }
    /// Drag: extend the selection to the pointer.
    pub fn pointer_drag(&mut self, x: Coord, y: Coord) {
        if self.selection_anchor.is_none() {
            self.selection_anchor = Some(self.cursor);
        }
        self.cursor = self.cursor_index_from_xy(x, y);
        self.text_cache_dirty = true;
    }
    /// Word-select at a char index (double-tap): extends across the probe char's class run — same rule as the single-line box.
    pub fn select_word_at(&mut self, idx: usize) {
        if self.chars.is_empty() {
            return;
        }
        // WHY/PROOF: the double-tap index is the app's (cursor_index_from_xy returns the end of the text past the last char) — chars[idx] would panic.
        let idx = idx.min(self.chars.len() - 1);
        let class = |c: char| -> u8 {
            if c.is_alphanumeric() || c == '_' {
                0
            } else if c.is_whitespace() {
                1
            } else {
                2
            }
        };
        let k = class(self.chars[idx]);
        let mut s = idx;
        while s > 0 && class(self.chars[s - 1]) == k && self.chars[s - 1] != '\n' {
            s -= 1;
        }
        let mut e = idx + 1;
        while e < self.chars.len() && class(self.chars[e]) == k && self.chars[e] != '\n' {
            e += 1;
        }
        self.selection_anchor = Some(s);
        self.cursor = e;
        self.text_cache_dirty = true;
    }
    /// How far the internal band can scroll — zero when every line fits (the wheel then belongs to the pane behind the box).
    pub fn max_scroll(&self) -> Coord {
        (self.line_starts.len() as Coord * self.row_h() - self.inner_h()).max(0.0)
    }

    /// Wheel/fling scroll of the internal band. Returns true when the offset moved.
    pub fn scroll_by(&mut self, dy: Coord) -> bool {
        let before = self.scroll_y;
        self.scroll_y += dy;
        self.clamp_scroll();
        if (self.scroll_y - before).abs() > 0.01 {
            self.text_cache_dirty = true;
            true
        } else {
            false
        }
    }

    // ---- Blinkey / bboxes ----

    /// Flip the blinkey wave between top-bright and bottom-bright, the same rule as the single-line textbox: the caret never goes dark, it alternates ends.
    pub fn flip_blinkey(&mut self) -> bool {
        if !self.focused {
            return false;
        }
        self.blinkey_wave_top = !self.blinkey_wave_top;
        self.blinkey_visible = true;
        true
    }
    /// Viewport-space caret rect (the blinkey band).
    pub fn cursor_bbox(&self) -> Region {
        let line = self.line_of(self.cursor);
        let x = self.center_x - self.width * 0.5
            + self.pad_x()
            + self.x_in_line(self.cursor);
        let y = self.center_y - self.height * 0.5 + self.inner_top()
            + line as Coord * self.row_h()
            - self.scroll_y;
        // Smear width scales with the text (one font_size wide, centred on the caret) — no fixed pixels.
        let w = self.font_size;
        Region::new(x - w * 0.5, y, w, self.row_h())
    }
    pub fn bbox(&self) -> Region {
        Region::new(
            self.center_x - self.width * 0.5,
            self.center_y - self.height * 0.5,
            self.width,
            self.height,
        )
    }
    pub fn glow_bbox(&self) -> Region {
        let pad = self.font_size * 1.2;
        Region::new(
            self.center_x - self.width * 0.5 - pad,
            self.center_y - self.height * 0.5 - pad,
            self.width + pad * 2.0,
            self.height + pad * 2.0,
        )
    }
    pub fn contains(&self, x: Coord, y: Coord) -> bool {
        let (lx, ly) = self.to_local(x, y);
        lx >= 0.0 && lx <= self.width && ly >= 0.0 && ly <= self.height
    }
    pub fn hit_id(&self) -> HitId {
        self.hit_id
    }
    pub fn is_focused(&self) -> bool {
        self.focused
    }
    pub fn set_focused(&mut self, focused: bool) {
        if self.focused != focused {
            self.focused = focused;
            self.blinkey_visible = focused;
        }
    }
    pub fn is_hovered(&self) -> bool {
        self.hovered
    }
    pub fn set_hovered(&mut self, hovered: bool) {
        self.hovered = hovered;
    }
    pub fn set_enabled(&mut self, enabled: bool) {
        self.enabled = enabled;
    }
    pub fn invalidate_cache(&mut self) {
        self.pill_cache_dirty = true;
        self.text_cache_dirty = true;
    }
    pub fn reset_paint_tracking(&mut self) {
        self.last_painted_bbox = None;
        self.last_painted_blinkey_on = false;
        self.last_painted_blinkey_bbox = None;
        self.last_painted_selection = None;
        self.pill_cache_dirty = true;
        self.text_cache_dirty = true;
    }

    // ---- Damage (the Textbox protocol, adapted) ----

    pub fn damage_rect(&self, viewport_w: usize, viewport_h: usize) -> Option<PixelRect> {
        let focus_changed = self.focused != self.last_painted_focused;
        let selection_changed = self.selection_range() != self.last_painted_selection;
        let pill_dirty =
            self.pill_cache_dirty || self.text_cache_dirty || focus_changed || selection_changed;
        let blinkey_want = self.focused && !self.has_selection() && self.blinkey_visible;
        let blinkey_active = blinkey_want || self.last_painted_blinkey_on;
        if self.last_painted_bbox.is_none() {
            return None;
        }
        if !pill_dirty && !blinkey_active {
            return None;
        }
        let mut combined: Option<PixelRect> = None;
        let union_in = |slot: &mut Option<PixelRect>, r: PixelRect| {
            if r.is_empty() {
                return;
            }
            *slot = Some(match *slot {
                Some(c) => c.union(r),
                None => r,
            });
        };
        if pill_dirty {
            let need_glow = focus_changed || self.pill_cache_dirty;
            let cur = if need_glow { self.glow_bbox() } else { self.bbox() };
            union_in(
                &mut combined,
                region_to_pixelrect(cur, viewport_w, viewport_h),
            );
            if let Some(prev) = self.last_painted_bbox {
                union_in(&mut combined, prev);
            }
        }
        if blinkey_want {
            union_in(
                &mut combined,
                region_to_pixelrect(self.cursor_bbox(), viewport_w, viewport_h),
            );
        }
        if self.last_painted_blinkey_on {
            if let Some(prev) = self.last_painted_blinkey_bbox {
                union_in(&mut combined, prev);
            }
        }
        combined.filter(|r| !r.is_empty())
    }

    fn record_painted(&mut self, viewport_w: usize, viewport_h: usize) {
        let rect = region_to_pixelrect(self.bbox(), viewport_w, viewport_h);
        self.last_painted_bbox = if rect.is_empty() { None } else { Some(rect) };
        self.last_painted_focused = self.focused;
        self.last_painted_selection = self.selection_range();
        let blinkey_want = self.focused && !self.has_selection() && self.blinkey_visible;
        self.last_painted_blinkey_on = blinkey_want;
        self.last_painted_blinkey_bbox = if blinkey_want {
            let cur = region_to_pixelrect(self.cursor_bbox(), viewport_w, viewport_h);
            (!cur.is_empty()).then_some(cur)
        } else {
            None
        };
    }

    // ---- Render (pill cache → text cache with per-line draws → three-layer under() blits → blinkey wave) ----

    #[allow(clippy::too_many_arguments)]
    pub fn render_content_into(
        &mut self,
        canvas: &mut crate::canvas::Canvas<P>,
        offset_x: Coord,
        offset_y: Coord,
        text: &mut TextRenderer,
        clip: Option<Clip>,
        hit_map: Option<&mut [HitId]>,
        hit_id: HitId,
    ) {
        let pill_x_target = (self.center_x - self.width * 0.5 - offset_x) as isize;
        let pill_y_target = (self.center_y - self.height * 0.5 - offset_y) as isize;
        let pill_w = self.width as isize;
        let pill_h = self.height as isize;
        if pill_w <= 0 || pill_h <= 0 {
            return;
        }
        let cw = pill_w as usize;
        let ch = pill_h as usize;
        let squirdleyness = paint::SHAPE_POWER;
        let stroke_px = (self.stroke_ru * self.font_size) as isize + 1;
        // Corners come from the TEXT height, never the box height: a multi-line box keeps the corner its one-line self had instead of growing half-height caps. Asymmetric like the window perimeter — TL+BR deep, TR+BL half as deep (Nick 2026-09-09).
        let r_big = (self.font_size * 0.95).min(pill_h as f32 * 0.5).min(pill_w as f32 * 0.5);
        let r_small = r_big * 0.5;
        let outer_radii: paint::CornerRadii = [r_big, r_small, r_big, r_small];
        let inner_radii: paint::CornerRadii = [
            r_big - stroke_px as f32,
            r_small - stroke_px as f32,
            r_big - stroke_px as f32,
            r_small - stroke_px as f32,
        ];

        if self.pill_cache_dirty {
            paint::RASTERIZE_OPS.fetch_add(1, core::sync::atomic::Ordering::Relaxed);
            self.pill_cache.clear();
            self.pill_cache.resize(cw * ch, P::EMPTY);
            self.pill_cache_w = cw;
            self.pill_cache_h = ch;
            let inner_x = stroke_px;
            let inner_y = stroke_px;
            let inner_w = pill_w - 2 * stroke_px;
            let inner_h = pill_h - 2 * stroke_px;
            let mut cache_damage = crate::canvas::Damage::new();
            {
                let mut cache_canvas =
                    crate::canvas::Canvas::new(&mut self.pill_cache, cw, ch, &mut cache_damage);
                if inner_w > 0 && inner_h > 0 {
                    paint::draw_squircle_rrect(
                        &mut cache_canvas,
                        inner_x,
                        inner_y,
                        inner_w,
                        inner_h,
                        theme::TEXTBOX_FILL,
                        inner_radii,
                        squirdleyness,
                    );
                }
            }
            self.inner_pill_mask.clear();
            self.inner_pill_mask.resize(cw * ch, 0);
            for i in 0..(cw * ch) {
                // The mask is bytes at every depth: the top byte of α.
                self.inner_pill_mask[i] = (self.pill_cache[i].alpha() >> (P::DEPTH - 8)) as u8;
            }
            if self.right_inset > 0.0 {
                let cut = (pill_w as Coord - self.right_inset) as usize;
                for y in 0..ch {
                    for x in cut..cw {
                        self.inner_pill_mask[y * cw + x] = 0;
                    }
                }
            }
            {
                let mut cache_canvas =
                    crate::canvas::Canvas::new(&mut self.pill_cache, cw, ch, &mut cache_damage);
                paint::draw_squircle_rrect_two_tone(
                    &mut cache_canvas,
                    0,
                    0,
                    pill_w,
                    pill_h,
                    theme::TEXTBOX_LIGHT_EDGE,
                    theme::TEXTBOX_SHADOW_EDGE,
                    outer_radii,
                    squirdleyness,
                    None,
                    0,
                );
            }
            self.pill_cache_dirty = false;
        }

        if self.selection_range() != self.last_painted_selection {
            self.text_cache_dirty = true;
        }

        if self.text_cache_dirty {
            paint::RASTERIZE_OPS.fetch_add(1, core::sync::atomic::Ordering::Relaxed);
            self.text_cache.clear();
            self.text_cache.resize(cw * ch, P::EMPTY);
            self.text_cache_w = cw;
            self.text_cache_h = ch;
            let local_left = self.pad_x();
            let row_h = self.row_h();
            let sel = self.selection_range();

            // Visible line band under the current scroll — everything else is culled.
            let first_line = ((self.scroll_y / row_h).floor() as usize)
                .min(self.line_starts.len() - 1);
            let last_line = (((self.scroll_y + self.inner_h()) / row_h).ceil() as usize)
                .min(self.line_starts.len() - 1);

            // Per-line draw work precomputed BEFORE the cache borrow (line text, y centre, selection rect) — the borrow of text_cache below can't coexist with &self reads.
            struct LineDraw {
                /// (text, x offset from local_left, colour) per run — a line with no span is one run in the text colour.
                runs: Vec<(String, Coord, u32)>,
                y_center: Coord,
                sel: Option<(Coord, Coord)>,
            }
            let mut draws: Vec<LineDraw> = Vec::with_capacity(last_line + 1 - first_line);
            for line in first_line..=last_line {
                let (ds, de) = self.line_draw_range(line);
                let y_top = self.inner_top() + line as Coord * row_h - self.scroll_y;
                let y_center = y_top + row_h * 0.5;
                let sel_rect = sel.and_then(|(a, b)| {
                    let ls = a.max(ds);
                    let le = b.min(de);
                    if ls >= le {
                        // A selection crossing this line's newline still highlights a token-wide stub past the end, so a selected line break is visible.
                        if a <= de && b > de && self.line_end(line) > de {
                            let x0: Coord =
                                local_left + self.widths[ds..de].iter().sum::<Coord>();
                            return Some((x0, x0 + self.font_size * 0.35));
                        }
                        return None;
                    }
                    let x0: Coord = local_left + self.widths[ds..ls].iter().sum::<Coord>();
                    let x1: Coord = x0 + self.widths[ls..le].iter().sum::<Coord>();
                    Some((x0, x1))
                });
                // Split the line at span edges: each run keeps its own colour and starts at the summed advance of everything before it.
                let mut runs: Vec<(String, Coord, u32)> = Vec::new();
                let mut i = ds;
                while i < de {
                    let span = self.spans.iter().find(|s| s.start <= i && i < s.end);
                    let (run_end, colour) = match span {
                        Some(s) => (s.end.min(de), s.colour),
                        None => (self.spans.iter().filter(|s| s.start > i).map(|s| s.start).min().unwrap_or(de).min(de), theme::TEXTBOX_TEXT),
                    };
                    let x_off: Coord = self.widths[ds..i].iter().sum();
                    runs.push((self.chars[i..run_end].iter().collect(), x_off, colour));
                    i = run_end;
                }
                draws.push(LineDraw { runs, y_center, sel: sel_rect });
            }

            let mut text_damage = crate::canvas::Damage::new();
            let mut text_canvas =
                crate::canvas::Canvas::new(&mut self.text_cache, cw, ch, &mut text_damage);
            let mask_buffer = paint::AlphaMask::new(&self.inner_pill_mask, cw, ch);
            for d in &draws {
                for (s, x_off, colour) in &d.runs {
                    if s.is_empty() {
                        continue;
                    }
                    let run_style = TextStyle::new(self.font_size, *colour).font(self.font);
                    text.draw_text_left(
                        &mut text_canvas,
                        s,
                        local_left + x_off,
                        d.y_center,
                        &run_style,
                        None,
                        Some(&mask_buffer),
                    );
                }
            }
            for d in &draws {
                if let Some((x0, x1)) = d.sel {
                    paint::fill_rect(
                        &mut text_canvas,
                        x0 as isize,
                        (d.y_center - self.font_size * 0.5) as isize,
                        (x1 - x0) as isize,
                        self.font_size as isize,
                        theme::TEXTBOX_SELECTION_BG,
                        None,
                        Some(&mask_buffer),
                    );
                }
            }
            self.text_cache_dirty = false;
        }

        // The hits ride the paint: where the α stood before the caret, the text and the pill, so each claims exactly the pixels it shows on.
        if hit_map.is_some() {
            let reach = crate::widgets::textbox::reach_of(self.bbox(), offset_x, offset_y, canvas.width, canvas.height);
            self.shown.before(canvas.pixels, canvas.width, canvas.height, reach);
        }

        // Blinkey first: THE canonical painter (paint::draw_blinkey), at the caret's (line, x), a layer of light in front of the field, so it goes into the accumulator before the text and the pill land under it.
        // The first cut hand-rolled a wave that read as no cursor at all (field, 2026-08-09); until 2026-11-17 the caret was drawn after the field, in front of the finished pixels and so in front of anything drawn before this box too.
        if self.focused && !self.has_selection() && self.blinkey_visible {
            let cb = self.cursor_bbox();
            // Centre of the smear = left edge + half its (font-scaled) width — tracks cursor_bbox, no magic offset.
            let bx = (cb.x + cb.w * 0.5 - offset_x) as isize;
            let by_top = (cb.y - offset_y) as isize;
            let bh = self.row_h() as usize;
            let buf_w = canvas.width;
            let buf_h = canvas.height;
            if bx >= 7 && (bx as usize) + 7 < buf_w && by_top >= 0 && by_top as usize + bh <= buf_h
            {
                // Inside a tagged link the caret takes the link's colour (darkness bytes → brightness tint), so "am I still typing the link?" is answered by the caret itself.
                let tint = match self.caret_span() {
                    Some(s) => (255 - ((s.colour >> 16) & 0xFF) as u8, 255 - ((s.colour >> 8) & 0xFF) as u8, 255 - (s.colour & 0xFF) as u8),
                    None => (255, 255, 255),
                };
                paint::draw_blinkey_tinted(
                    canvas,
                    bx as usize,
                    by_top as usize,
                    bh,
                    self.blinkey_wave_top,
                    tint,
                );
            }
        }

        blit_cache_to_target(
            &self.text_cache,
            self.text_cache_w,
            self.text_cache_h,
            pill_x_target,
            pill_y_target,
            canvas,
            clip,
        );
        blit_cache_to_target(
            &self.pill_cache,
            self.pill_cache_w,
            self.pill_cache_h,
            pill_x_target,
            pill_y_target,
            canvas,
            clip,
        );

        // Claim where the box showed (caret, text, pill and its anti-aliased rim), none of the pixels already opaque before it, and none something in front claimed.
        if let Some(map) = hit_map {
            self.shown.settle(canvas.pixels);
            self.shown.claim_shape(map, hit_id, crate::widgets::textbox::cache_covers(&self.pill_cache, self.pill_cache_w, self.pill_cache_h, pill_x_target, pill_y_target));
        }

        self.record_painted(canvas.width, canvas.height);
    }
}

impl<P: Pixel> Widget for MultiTextbox<P> {
    fn id(&self) -> HitId {
        self.hit_id
    }
    fn paint(&mut self, _ctx: &mut PaintCtx<'_, '_>) {
        // Same phase-5 note as Textbox: the app drives rendering via render_content_into.
    }
    fn click(&mut self) -> Option<&mut dyn Click> {
        self.enabled.then_some(self as &mut dyn Click)
    }
    fn key(&mut self) -> Option<&mut dyn Key> {
        self.enabled.then_some(self as &mut dyn Key)
    }
    fn focus(&mut self) -> Option<&mut dyn Focus> {
        self.enabled.then_some(self as &mut dyn Focus)
    }
    fn hover(&mut self) -> Option<&mut dyn Hover> {
        self.enabled.then_some(self as &mut dyn Hover)
    }
    fn damage_rect(&self, viewport_w: usize, viewport_h: usize) -> Option<PixelRect> {
        MultiTextbox::damage_rect(self, viewport_w, viewport_h)
    }
    fn is_text_input(&self) -> bool {
        true
    }
}

impl<P: Pixel> Click for MultiTextbox<P> {
    fn on_click(&mut self, x: Coord, y: Coord, _mods: ModifiersState) -> crate::host::EventResponse {
        // A click accepts a pending label where it stands.
        self.relabel_pending = false;
        self.cursor = self.cursor_index_from_xy(x, y);
        self.selection_anchor = None;
        self.goal_x = None;
        self.text_cache_dirty = true;
        crate::host::EventResponse::Handled
    }
}

impl<P: Pixel> Focus for MultiTextbox<P> {
    fn set_focused(&mut self, focused: bool) {
        MultiTextbox::set_focused(self, focused);
    }
    fn focus_bbox(&self) -> Option<PixelRect> {
        let x0 = (self.center_x - self.width * 0.5) as usize;
        let y0 = (self.center_y - self.height * 0.5) as usize;
        let x1 = (self.center_x + self.width * 0.5) as usize;
        let y1 = (self.center_y + self.height * 0.5) as usize;
        Some(PixelRect::new(x0, y0, x1, y1))
    }
}

impl<P: Pixel> Hover for MultiTextbox<P> {
    fn set_hovered(&mut self, hovered: bool) {
        MultiTextbox::set_hovered(self, hovered);
    }
    fn tint_delta(&self) -> u32 {
        if self.is_focused() {
            paint::wrap_sub_rgb(theme::TEXTBOX_ACTIVE, theme::TEXTBOX_FILL)
        } else if self.hovered {
            paint::wrap_sub_rgb(theme::TEXTBOX_HOVER, theme::TEXTBOX_FILL)
        } else {
            0
        }
    }
    fn hover_bbox(&self, viewport_w: usize, viewport_h: usize) -> Option<PixelRect> {
        Some(region_to_pixelrect(self.bbox(), viewport_w, viewport_h))
    }
}

impl<P: Pixel> Key for MultiTextbox<P> {
    fn on_key(
        &mut self,
        kev: &KeyEvent,
        mods: ModifiersState,
        text: &mut TextRenderer,
    ) -> crate::host::EventResponse {
        if kev.state != ElementState::Pressed {
            return crate::host::EventResponse::Pass;
        }
        let shift = mods.shift_key();
        let ctrl = mods.super_key() || mods.control_key();
        let mut changed = false;
        // A caret move accepts a pending label (a right arrow collapses the selection to the link's end — the natural "done"); Escape reverts it.
        if self.relabel_pending {
            match &kev.logical_key {
                FKey::Named(NamedKey::ArrowLeft | NamedKey::ArrowRight | NamedKey::ArrowUp | NamedKey::ArrowDown | NamedKey::Home | NamedKey::End) => self.relabel_pending = false,
                FKey::Named(NamedKey::Escape) => {
                    self.revert_relabel(text);
                    return crate::host::EventResponse::Handled;
                }
                _ => {}
            }
        }
        let start_selection_if_needed = |slf: &mut MultiTextbox<P>| {
            if shift && slf.selection_anchor.is_none() {
                slf.selection_anchor = Some(slf.cursor);
            } else if !shift {
                slf.selection_anchor = None;
            }
        };
        match &kev.logical_key {
            FKey::Named(NamedKey::Backspace) => {
                self.backspace(text);
                changed = true;
            }
            FKey::Named(NamedKey::Delete) => {
                self.delete_forward(text);
                changed = true;
            }
            // Enter that REACHES the widget is a newline, always — "Enter means send" is the app's interception upstream, never this widget's opinion.
            FKey::Named(NamedKey::Enter) => {
                self.insert_char('\n', text);
                changed = true;
            }
            FKey::Named(NamedKey::ArrowLeft) => {
                if !shift {
                    if let Some((start, _)) = self.selection_range() {
                        self.selection_anchor = None;
                        self.cursor = start;
                        self.ensure_cursor_visible();
                        self.text_cache_dirty = true;
                    } else {
                        self.cursor_left();
                    }
                } else {
                    start_selection_if_needed(self);
                    self.cursor_left();
                }
                changed = true;
            }
            FKey::Named(NamedKey::ArrowRight) => {
                if !shift {
                    if let Some((_, end)) = self.selection_range() {
                        self.selection_anchor = None;
                        self.cursor = end;
                        self.ensure_cursor_visible();
                        self.text_cache_dirty = true;
                    } else {
                        self.cursor_right();
                    }
                } else {
                    start_selection_if_needed(self);
                    self.cursor_right();
                }
                changed = true;
            }
            FKey::Named(NamedKey::ArrowUp) => {
                start_selection_if_needed(self);
                self.cursor_vertical(false);
                changed = true;
            }
            FKey::Named(NamedKey::ArrowDown) => {
                start_selection_if_needed(self);
                self.cursor_vertical(true);
                changed = true;
            }
            FKey::Named(NamedKey::Home) => {
                start_selection_if_needed(self);
                self.cursor_home();
                changed = true;
            }
            FKey::Named(NamedKey::End) => {
                start_selection_if_needed(self);
                self.cursor_end();
                changed = true;
            }
            FKey::Character(c) if ctrl && (c == "a" || c == "A") => {
                self.select_all();
                changed = true;
            }
            // Ctrl+Tab types a literal tab — Tab/Shift+Tab are the focus-traversal pair (intercepted upstream), and paste is the other verbatim route.
            FKey::Named(NamedKey::Tab) if ctrl => {
                self.insert_char('\t', text);
                changed = true;
            }
            _ => {
                // Same verbatim rule as Textbox: gated to typing keys (Character + Named Space) so command payloads never insert; everything a typing key carries lands byte-for-byte, control codepoints included.
                if !ctrl
                    && matches!(
                        &kev.logical_key,
                        FKey::Character(_) | FKey::Named(NamedKey::Space)
                    )
                {
                    if let Some(s) = &kev.text {
                        for c in s.chars() {
                            self.insert_char(c, text);
                            changed = true;
                        }
                    }
                }
            }
        }
        if changed {
            crate::host::EventResponse::Handled
        } else {
            crate::host::EventResponse::Pass
        }
    }
}

#[cfg(test)]
mod span_tests {
    use super::*;

    fn boxed() -> MultiTextbox {
        let mut c: HitId = 1;
        MultiTextbox::new(&mut c, 12.0, "Oxanium")
    }

    /// Spans ride edits: an insertion before slides, inside grows, after is untouched; a deletion overlapping trims and an emptied span dies.
    #[test]
    fn spans_follow_insertions_and_deletions() {
        let mut tb = boxed();
        tb.chars = "hello world".chars().collect();
        tb.set_spans(alloc::vec![Span { start: 6, end: 11, colour: 1, dest: Some("https://x".into()) }]);
        tb.spans_on_insert(0, 3); // "abchello world"
        assert_eq!((tb.spans[0].start, tb.spans[0].end), (9, 14));
        tb.spans_on_insert(10, 2); // inside → grows
        assert_eq!((tb.spans[0].start, tb.spans[0].end), (9, 16));
        tb.spans_on_delete(0, 3); // before → slides back
        assert_eq!((tb.spans[0].start, tb.spans[0].end), (6, 13));
        tb.spans_on_delete(10, 13); // tail trimmed
        assert_eq!((tb.spans[0].start, tb.spans[0].end), (6, 10));
        tb.spans_on_delete(6, 10); // emptied → gone
        assert!(tb.spans.is_empty());
        assert_eq!(tb.edit_seq(), 5);
    }

    /// set_spans clamps to the text, drops empties, and is a no-op on equal input; tag_link replaces what it overlaps.
    #[test]
    fn set_and_tag_are_clamped_and_replace_overlaps() {
        let mut tb = boxed();
        tb.chars = "abcdef".chars().collect();
        tb.set_spans(alloc::vec![Span { start: 4, end: 99, colour: 1, dest: None }, Span { start: 2, end: 2, colour: 1, dest: None }]);
        assert_eq!(tb.spans().len(), 1);
        assert_eq!((tb.spans()[0].start, tb.spans()[0].end), (4, 6));
        tb.tag_link(3, 5, "https://y".into(), 2);
        assert_eq!(tb.spans().len(), 1, "the tagged range replaced the overlapping span");
        assert_eq!(tb.spans()[0].dest.as_deref(), Some("https://y"));
    }

    fn typed(tb: &MultiTextbox) -> String {
        tb.chars.iter().collect()
    }

    /// The consent flow: the relabel selects the label, typing replaces it and extends it, whitespace accepts and lands outside, and an accepted link no longer grows.
    #[test]
    fn relabel_selects_then_typing_replaces_and_whitespace_accepts() {
        let mut text = TextRenderer::new();
        let mut tb = boxed();
        tb.chars = "see https://passless.org/photon/ now".chars().collect();
        tb.widths = alloc::vec![1.0; tb.chars.len()];
        tb.relabel_span(4, 32, "passless.org/photon", "https://passless.org/photon/".into(), 7, &mut text);
        assert_eq!(typed(&tb), "see passless.org/photon now");
        assert_eq!(tb.selection_range(), Some((4, 23)), "the label comes back selected");
        assert!(tb.relabel_pending() && tb.caret_span().is_some());
        tb.insert_char('P', &mut text);
        tb.insert_char('h', &mut text);
        assert_eq!(typed(&tb), "see Ph now");
        assert_eq!((tb.spans()[0].start, tb.spans()[0].end), (4, 6));
        assert_eq!(tb.spans()[0].dest.as_deref(), Some("https://passless.org/photon/"));
        tb.insert_char(' ', &mut text);
        assert!(!tb.relabel_pending() && tb.caret_span().is_none(), "whitespace accepted the label");
        assert_eq!((tb.spans()[0].start, tb.spans()[0].end), (4, 6), "the space landed outside the link");
        tb.insert_char('x', &mut text);
        assert_eq!((tb.spans()[0].start, tb.spans()[0].end), (4, 6), "an accepted link does not grow");
    }

    /// Backspace on the still-selected label reverts to the plain address and drops the link; a right arrow accepts instead.
    #[test]
    fn backspace_on_the_selected_label_reverts_and_a_move_accepts() {
        let mut text = TextRenderer::new();
        let mut tb = boxed();
        tb.chars = "https://x.org/".chars().collect();
        tb.widths = alloc::vec![1.0; tb.chars.len()];
        tb.relabel_span(0, 14, "x.org", "https://x.org/".into(), 7, &mut text);
        tb.backspace(&mut text);
        assert_eq!(typed(&tb), "https://x.org/");
        assert!(tb.spans().is_empty() && !tb.relabel_pending());
        tb.relabel_span(0, 14, "x.org", "https://x.org/".into(), 7, &mut text);
        tb.accept_relabel();
        assert_eq!(tb.cursor, 5);
        assert!(tb.selection_range().is_none() && !tb.relabel_pending());
        assert_eq!(tb.spans()[0].dest.as_deref(), Some("https://x.org/"));
    }

    /// THE COMPOSE CRASH (2026-11-06): a click that moves the pointer a hair arms the anchor at the caret, and two backspaces must delete two chars, not drain a selection past the end.
    #[test]
    fn backspace_after_a_jittered_click_never_selects_past_the_text() {
        let mut text = TextRenderer::new();
        let mut tb = boxed();
        tb.set_layout(200.0, 400.0, 300.0, 300.0, &mut text);
        tb.set_text("hello", &mut text);
        tb.cursor = 5;
        tb.selection_anchor = Some(5);
        tb.backspace(&mut text);
        assert_eq!(tb.selection_anchor, None, "the empty anchor dies with the edit");
        tb.backspace(&mut text);
        assert_eq!(typed(&tb), "hel");
    }

    /// Random edit sequences, every public edit: the caret, the anchor, the widths and the line table never pass the text (it found the stale anchor behind the 2026-11-06 compose crash in its 36th round).
    #[test]
    fn random_edits_keep_the_caret_inside_the_text() {
        let mut text = TextRenderer::new();
        let mut seed: u64 = 0x9E37_79B9_7F4A_7C15;
        let mut next = move |n: usize| -> usize {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed % (n.max(1) as u64)) as usize
        };
        for round in 0..20_000usize {
            let mut tb = boxed();
            tb.set_layout(200.0, 400.0, 120.0 + next(200) as Coord, 300.0, &mut text);
            let mut trail: alloc::vec::Vec<alloc::string::String> = alloc::vec::Vec::new();
            for _ in 0..40 {
                let n = tb.chars.len();
                let op = next(24);
                let words = ["hi", "hello!", "a b c", "https://x.org/", "\n", "abc\ndef", ""];
                let w = words[next(words.len())];
                trail.push(alloc::format!("op {} n {} caret {} anchor {:?} w {:?}", op, n, tb.cursor, tb.selection_anchor, w));
                match op {
                    0 => tb.insert_char(['a', ' ', '\n', 'Z'][next(4)], &mut text),
                    1 | 2 => tb.backspace(&mut text),
                    3 => tb.delete_forward(&mut text),
                    4 => tb.select_all(),
                    5 => tb.cursor_left(),
                    6 => tb.cursor_right(),
                    7 => tb.cursor_home(),
                    8 => tb.cursor_end(),
                    9 => tb.cursor_vertical(next(2) == 0),
                    10 => tb.pointer_press(next(400) as Coord, next(800) as Coord),
                    11 => tb.pointer_drag(next(400) as Coord, next(800) as Coord),
                    12 => tb.set_text(w, &mut text),
                    13 => tb.clear(),
                    14 => tb.insert_str(w, &mut text),
                    15 => tb.replace_char_range(next(n + 3), next(n + 3), w, &mut text),
                    16 => tb.select_word_at(next(n + 3)),
                    17 => tb.tag_link(next(n + 3), next(n + 3), "https://y".into(), 1),
                    18 => {
                        let (a, b) = (next(n + 1), next(n + 1));
                        tb.relabel_span(a.min(b), a.max(b), "lab", "https://z".into(), 1, &mut text)
                    }
                    19 => tb.accept_relabel(),
                    20 => tb.revert_relabel(&mut text),
                    21 => tb.delete_selection(&mut text),
                    22 => tb.set_layout(200.0, 400.0, 60.0 + next(300) as Coord, 300.0, &mut text),
                    _ => {
                        let _ = tb.scroll_by(next(200) as Coord - 100.0);
                    }
                }
                let n = tb.chars.len();
                let bad = tb.cursor > n
                    || tb.selection_anchor.is_some_and(|a| a > n)
                    || tb.widths.len() != n
                    || tb.line_starts.iter().any(|&s| s > n);
                if bad {
                    panic!(
                        "round {}: n {} caret {} anchor {:?} widths {} lines {:?}\n{}",
                        round,
                        n,
                        tb.cursor,
                        tb.selection_anchor,
                        tb.widths.len(),
                        tb.line_starts,
                        trail.join("\n")
                    );
                }
            }
        }
    }
}

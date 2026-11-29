//! Pixel-buffer paint primitives. Packed layout is `0xααRRGGBB` (α-byte high, blue low) — top byte is **α (opacity)**, industry-standard direction (`α = 0` transparent, `α = 0xFF` opaque). RGB bytes store darkness (`0 = white`, `255 = black`). See [`crate::pixel`] for the locked convention. All inputs are pixel-space, not RU — convert via [`Viewport::ru_to_px`](crate::Viewport::ru_to_px) before calling.
//!
//! Internal to fluor's render pipeline. Per `## API / Implementation Separation` in AGENT.md, these are not part of the consumer-facing API: future SIMD kernels (NEON, SSE2) will dispatch thru the same entry points without changing call sites in `pane` or `Compositor`.
//!
//! Blend model is α + darkness front-to-back: `dst` is the partial composite already accumulated above (its α-byte = accumulated opacity, RGB = accumulated darkness), `src` is the new layer going behind. Per-pixel early-out fires when `dst >= 0xFF000000` (dst α saturated = opaque) via a single u32 compare. Math thruout is `>> 8` with the `(256 − top_α)` trick — never `/ 255`, never floats in the inner loop. Multi-layer composition is additive on BOTH halves (α adds, darkness adds); the buffer carries the accumulator state across Group boundaries so the early-out chain survives between flatten passes.
//!
//! Every blending primitive accepts an optional [`Clip`] (defaults to full buffer when `None`) and an optional [`AlphaMask`] (full-frame, multiplies into per-pixel alpha for soft clipping — rounded textboxes, squircle pane corners, scroll fades). The clip is resolved once at entry into `(x_min, y_min, x_max, y_max)` loop bounds, so the inner loops carry **zero per-pixel bounds checks** — the math at the entry is the proof. AlphaMask dimensions must equal the buffer's `(buf_w, buf_h)`; mismatches panic per AGENT.md "fail loud."

use crate::canvas::Canvas;
#[cfg(feature = "text")]
use crate::text::TextStyle;
use crate::coord::Coord;

// Submodules — extracted from this file as part of the paint-organisation pass. Each is re-exported flat so existing call sites (`crate::paint::draw_squircle_pill`, etc.) continue to resolve without any caller changes.
pub mod argb8;
pub mod finalize;
pub mod glow;
pub mod noise;
pub mod ring;
pub mod shadow;
pub mod edge;
pub mod shape;
pub mod squircle;
pub use argb8::*;
pub use edge::*;
pub use finalize::*;
pub use glow::*;
pub use noise::*;
pub use shadow::*;
pub use shape::*;
pub use squircle::*;

/// Clipping rectangle in buffer pixel coordinates. `x_end` and `y_end` are exclusive (matches Rust ranges). Construct via [`Clip::new`] or [`Clip::buffer`] for a full-buffer clip.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Clip {
    pub x_start: usize,
    pub y_start: usize,
    pub x_end: usize,
    pub y_end: usize,
}

impl Clip {
    pub const fn new(x_start: usize, y_start: usize, x_end: usize, y_end: usize) -> Self {
        Self {
            x_start,
            y_start,
            x_end,
            y_end,
        }
    }

    /// Full-buffer clip. Equivalent to passing `None` to a primitive.
    pub const fn buffer(buf_w: usize, buf_h: usize) -> Self {
        Self {
            x_start: 0,
            y_start: 0,
            x_end: buf_w,
            y_end: buf_h,
        }
    }

    /// Resolve an optional clip — `None` defaults to the full buffer, and a given clip is cut to the buffer here, once, so no primitive needs its own `.min(buf_w)` / `.min(buf_h)`. Used by every primitive at entry so the rest of the function reads from a single concrete `Clip`.
    #[inline]
    pub fn resolve(opt: Option<Clip>, buf_w: usize, buf_h: usize) -> Self {
        match opt {
            // WHY/PROOF: a caller's clip is the app's damage rect, which can overhang the buffer (a widget straddling the window edge, a stale rect after a shrink) — every primitive indexes the buffer up to x_end and y_end.
            Some(c) => Self { x_start: c.x_start.min(buf_w), y_start: c.y_start.min(buf_h), x_end: c.x_end.min(buf_w), y_end: c.y_end.min(buf_h) },
            None => Self::buffer(buf_w, buf_h),
        }
    }

    /// Intersect a primitive's `i32` bbox with `opt` (resolved against the buffer extent), returning integer pixel bounds suitable for `for` loops. Returns `None` if the intersection is empty (whole primitive is offscreen or fully clipped). Used by every rasterizer's entry path so the clip story is one call: pass `clip` thru, get back either `(x_start, y_start, x_end, y_end)` to iterate or an early-return signal.
    #[inline]
    pub fn intersect_bbox(
        opt: Option<Clip>,
        buf_w: usize,
        buf_h: usize,
        x_min: i32,
        x_max: i32,
        y_min: i32,
        y_max: i32,
    ) -> Option<(usize, usize, usize, usize)> {
        let c = Self::resolve(opt, buf_w, buf_h);
        // WHY/PROOF: the bbox is the primitive's caller-placed geometry, negative or past the buffer whenever it straddles an edge — max(0) before the cast keeps a negative from wrapping to a huge usize, and the clip bounds keep the loops inside the buffer.
        let x_start = (x_min.max(0) as usize).max(c.x_start);
        let y_start = (y_min.max(0) as usize).max(c.y_start);
        let x_end = (x_max.max(0) as usize).min(c.x_end);
        let y_end = (y_max.max(0) as usize).min(c.y_end);
        if x_start >= x_end || y_start >= y_end {
            None
        } else {
            Some((x_start, y_start, x_end, y_end))
        }
    }
}

/// 2D affine transform — a 2×3 matrix laid out as `[a c tx; b d ty]`. Applied to a point `(x, y)` as `(a*x + c*y + tx, b*x + d*y + ty)`. Composes via [`then`](Self::then) (`a.then(b)` = "do `a` first, then `b`"). Used by the text path so glyph contours rotate / scale / skew *before* swash rasterizes them — proper hinting and AA on rotated glyphs, not a post-rotation pixel-shuffle.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Transform {
    pub a: Coord,
    pub b: Coord,
    pub c: Coord,
    pub d: Coord,
    pub tx: Coord,
    pub ty: Coord,
}

impl Transform {
    pub const IDENTITY: Transform = Transform {
        a: 1.0,
        b: 0.0,
        c: 0.0,
        d: 1.0,
        tx: 0.0,
        ty: 0.0,
    };

    #[inline]
    pub const fn new(a: Coord, b: Coord, c: Coord, d: Coord, tx: Coord, ty: Coord) -> Self {
        Self { a, b, c, d, tx, ty }
    }

    #[inline]
    pub fn rotate(radians: Coord) -> Self {
        let (s, co) = crate::math::sin_cos(radians);
        Self {
            a: co,
            b: s,
            c: -s,
            d: co,
            tx: 0.0,
            ty: 0.0,
        }
    }

    #[inline]
    pub fn scale(sx: Coord, sy: Coord) -> Self {
        Self {
            a: sx,
            b: 0.0,
            c: 0.0,
            d: sy,
            tx: 0.0,
            ty: 0.0,
        }
    }

    #[inline]
    pub fn skew(kx: Coord, ky: Coord) -> Self {
        Self {
            a: 1.0,
            b: ky,
            c: kx,
            d: 1.0,
            tx: 0.0,
            ty: 0.0,
        }
    }

    #[inline]
    pub fn translate(tx: Coord, ty: Coord) -> Self {
        Self {
            a: 1.0,
            b: 0.0,
            c: 0.0,
            d: 1.0,
            tx,
            ty,
        }
    }

    /// Compose `self` then `other` (i.e. `other ∘ self` in math notation). The result transform applies `self` to the point first, then `other` to the result.
    #[inline]
    pub fn then(self, other: Self) -> Self {
        Self {
            a: other.a * self.a + other.c * self.b,
            b: other.b * self.a + other.d * self.b,
            c: other.a * self.c + other.c * self.d,
            d: other.b * self.c + other.d * self.d,
            tx: other.a * self.tx + other.c * self.ty + other.tx,
            ty: other.b * self.tx + other.d * self.ty + other.ty,
        }
    }

    /// Apply to a point.
    #[inline]
    pub fn apply(self, x: Coord, y: Coord) -> (Coord, Coord) {
        (
            self.a * x + self.c * y + self.tx,
            self.b * x + self.d * y + self.ty,
        )
    }

    /// Bit-exact identity check. For "approximately identity" use a tolerance compare on the field deltas.
    #[inline]
    pub fn is_identity(self) -> bool {
        self.a == 1.0
            && self.b == 0.0
            && self.c == 0.0
            && self.d == 1.0
            && self.tx == 0.0
            && self.ty == 0.0
    }

    /// Axis-aligned bounding box of the transformed rectangle `[0, w] × [0, h]`. Returns `(min_x, min_y, max_x, max_y)` in transformed coordinates. Used by text rasterizers to compute the clip-clamp range for a transformed glyph.
    pub fn aabb_of_rect(self, w: Coord, h: Coord) -> (Coord, Coord, Coord, Coord) {
        let p0 = self.apply(0.0, 0.0);
        let p1 = self.apply(w, 0.0);
        let p2 = self.apply(0.0, h);
        let p3 = self.apply(w, h);
        let min_x = p0.0.min(p1.0).min(p2.0).min(p3.0);
        let max_x = p0.0.max(p1.0).max(p2.0).max(p3.0);
        let min_y = p0.1.min(p1.1).min(p2.1).min(p3.1);
        let max_y = p0.1.max(p1.1).max(p2.1).max(p3.1);
        (min_x, min_y, max_x, max_y)
    }
}

/// Quantize a continuous rotation angle (radians) into a bin index `0..N` where `N = ceil_to_multiple_of(K, ceil(2π × radius))`. The "1-pixel-arc rule": `radius = font_size_px / 2` makes one bin = one pixel of arc travel at the glyph's outer edge — the perceptual minimum step. Ceiling to a multiple of `K` (typically 8) lands cardinal + octant angles exactly on bin boundaries.
///
/// Use `.floor()` (not `.round()`) for monotonic bin assignment — `rem_euclid` handles negative angles cleanly and `.floor()` is single-uop on aarch64 NEON / x86 SSE4 ROUNDSS, so the legacy "subtract epsilon, use round" workaround is unnecessary.
pub fn quantize_rotation(radians: f32, font_size_px: f32, k: u32) -> u16 {
    let radius = font_size_px * 0.5;
    let raw_divs = crate::math::ceil(core::f32::consts::TAU * radius) as u32;
    let divs = ((raw_divs + k - 1) / k) * k;
    let theta = crate::math::rem_euclid(radians, core::f32::consts::TAU);
    let bin = crate::math::floor(theta / core::f32::consts::TAU * divs as f32) as u32;
    (bin % divs.max(1)) as u16
}

/// Snap a continuous rotation angle to the nearest quantization bin and return the bin's representative angle (in radians, range `[0, 2π)`). Same quantization grid as [`quantize_rotation`]. Use this when constructing a [`Transform`] for text that should benefit from the rasterized-glyph cache: animated rotation that varies continuously per frame would miss the cache every frame; pre-snapping to bins makes consecutive frames within the same bin cache-hit.
pub fn snap_rotation(radians: f32, font_size_px: f32, k: u32) -> f32 {
    let radius = font_size_px * 0.5;
    let raw_divs = crate::math::ceil(core::f32::consts::TAU * radius) as u32;
    let divs = ((raw_divs + k - 1) / k) * k;
    if divs == 0 {
        return 0.0;
    }
    let step = core::f32::consts::TAU / divs as f32;
    let theta = crate::math::rem_euclid(radians, core::f32::consts::TAU);
    crate::math::floor(theta / step) * step
}

/// Per-pixel alpha mask sized to the framebuffer. Multiplies into rendered alpha for soft clipping (textbox shapes, squircle pane corners, scroll fades). Carries its dimensions so primitives can panic on mismatch (per AGENT.md: init bugs fail loud, not silently render garbage).
pub struct AlphaMask<'a> {
    pub pixels: &'a [u8],
    pub width: usize,
    pub height: usize,
}

impl<'a> AlphaMask<'a> {
    /// Construct an alpha mask. Panics if `pixels.len() != width * height`.
    pub fn new(pixels: &'a [u8], width: usize, height: usize) -> Self {
        assert_eq!(
            pixels.len(),
            width * height,
            "AlphaMask: pixels.len() ({}) != width * height ({} * {} = {})",
            pixels.len(),
            width,
            height,
            width * height,
        );
        Self {
            pixels,
            width,
            height,
        }
    }
}

/// Assert mask dimensions match buffer; panic with a descriptive message if not. Per AGENT.md a mask attached to the wrong buffer is an initialization bug — fail loud.
#[inline]
pub(crate) fn assert_mask_matches_buffer(mask: &AlphaMask, buf_w: usize, buf_h: usize) {
    assert!(
        mask.width == buf_w && mask.height == buf_h,
        "AlphaMask dimensions {}×{} don't match buffer {}×{}",
        mask.width,
        mask.height,
        buf_w,
        buf_h,
    );
}

/// Per-pixel hit-test ID type. `u16` gives 65 535 registerable interactive zones — enough for "every list row is a hit zone" patterns without revisiting. Cost vs `u8` at 4 K is +8 MB on a ~100 MB+ render-state footprint, which is well inside the engineering budget for "never have to think about it again." Lives in `paint` because every hit-stamping rasterizer is here; [`crate::host::chrome`] and [`crate::host::app::HitRegistry`] re-export and consume.
pub type HitId = u16;

/// Reserved "no widget here" ID. Always 0 — registrations start at 1 so the value cannot collide.
pub const HIT_NONE: HitId = 0;

/// Reserved id for a front surface that takes no click of its own but hides whatever is behind it (an open dropdown's frame round its rows).
/// It claims wherever its surface shows, translucent or not, like any id; no widget answers to it, and the overlay table never reaches it, so it is never tinted.
/// The allocator ([`crate::host::widget::next_id`]) never hands it out.
pub const HIT_BLOCK: HitId = HitId::MAX;

/// A frame's hit map: a [`HitId`] a pixel of a `w × h` frame, row y at `y * w`, read and written as a slice of them (it derefs to one, so every rasterizer that takes `&mut [HitId]` takes it as it is).
/// Its memory is its own, or lent: a run of someone else's memory, named by a base, a stride and the frame's origin in it (ferros docs/HITMAP.md "The plane is the map", owner 2026-11-28: "no memcopy"), so the frame's claims land where that someone reads them and nothing is copied after.
/// The desktop and Android hosts never lend it; the ferros host lends it the display's hit plane when the display gave one, the plane not shown while a frame claims and the plane shown between frames.
/// While lent, its own memory is where a frame's claims go when they are to be written nowhere (the ferros host's hit channel off while a finger is down or a glide runs): nobody reads it then.
#[derive(Default)]
pub struct HitMap {
    own: alloc::vec::Vec<HitId>,
    w: usize,
    h: usize,
    /// The lent run's pixel 0 (the frame's origin in it) as an address, 0 while the map is its own memory.
    /// An address and not a pointer, so a map moves between threads as a `Vec` does; only `lend`'s caller makes it one, under that call's contract.
    lent: usize,
}

impl HitMap {
    /// A `w × h` map in its own memory, every pixel [`HIT_NONE`].
    pub fn new(w: usize, h: usize) -> Self {
        Self { own: alloc::vec![HIT_NONE; w * h], w, h, lent: 0 }
    }

    /// Its width and height.
    pub fn size(&self) -> (usize, usize) {
        (self.w, self.h)
    }

    /// Its own memory at a new size, what it held kept where the index still reaches and [`HIT_NONE`] where it grew, as a `Vec` resizes.
    /// A lend made for another size ends (its run was laid out for the old one): the lender lends again at the new size or the map stays its own.
    pub fn resize(&mut self, w: usize, h: usize) {
        if (w, h) != (self.w, self.h) {
            self.lent = 0;
        }
        self.own.resize(w * h, HIT_NONE);
        (self.w, self.h) = (w, h);
    }

    /// The map lent a run of someone else's memory: pixel (x, y) of the frame at `base + origin + y * stride + x`.
    /// Every rasterizer indexes a hit map as `y * w + x`, the frame's own width, so a run whose stride is not the frame's width cannot be lent (false, the map stays as it was): a frame as wide as the run's rows is what is lent (the ferros host's frame as wide as the panel).
    /// # Safety
    /// `[base + origin, base + origin + stride * h)` is writable memory of `HitId`s that nothing else in this process reads or writes thru a Rust reference while it stays lent (until the next `lend`, [`Self::own`] or a resize to another size).
    pub unsafe fn lend(&mut self, base: *mut HitId, stride: usize, origin: usize) -> bool {
        if stride != self.w {
            return false;
        }
        self.lent = unsafe { base.add(origin) } as usize;
        true
    }

    /// The map back in its own memory.
    pub fn own(&mut self) {
        self.lent = 0;
    }

    /// Whether it is lent now.
    pub fn is_lent(&self) -> bool {
        self.lent != 0
    }
}

impl core::ops::Deref for HitMap {
    type Target = [HitId];
    fn deref(&self) -> &[HitId] {
        if self.lent == 0 {
            return &self.own;
        }
        // SAFETY: `lend`'s contract: w × h ids from the lent address (its stride is w), read by nothing else while lent.
        unsafe { core::slice::from_raw_parts(self.lent as *const HitId, self.w * self.h) }
    }
}

impl core::ops::DerefMut for HitMap {
    fn deref_mut(&mut self) -> &mut [HitId] {
        if self.lent == 0 {
            return &mut self.own;
        }
        // SAFETY: as `deref`, and `&mut self` makes this the one reference thru the map.
        unsafe { core::slice::from_raw_parts_mut(self.lent as *mut HitId, self.w * self.h) }
    }
}

#[cfg(test)]
mod hit_map_tests {
    use super::*;

    /// A lent map's claims land in the lent run at the frame's origin, rows a stride apart, and nothing lands in its own memory; back in its own memory it reads what it held there.
    /// A run whose rows are not the frame's width is refused, and a resize to another size ends the lend.
    #[test]
    fn a_lent_map_claims_into_the_run() {
        let (w, h) = (8usize, 4usize);
        let mut map = HitMap::new(w, h);
        claim_hits(&mut map[0..w], 3);
        // A run two frames' rows taller, the frame one row down in it.
        let mut run = alloc::vec![HIT_NONE; w * (h + 2)];
        assert!(!unsafe { map.lend(run.as_mut_ptr(), w + 1, w) }, "a stride other than the frame's width");
        assert!(!map.is_lent());
        assert!(unsafe { map.lend(run.as_mut_ptr(), w, w) });
        assert!(map.is_lent() && map[0] == HIT_NONE, "the lent map reads the run, not its own memory");
        claim_hits(&mut map[w..2 * w], 7);
        claim_hit(&mut map[0], 9);
        map.own();
        assert_eq!(map[0], 3, "its own memory kept what it held");
        assert!(map[w..2 * w].iter().all(|&i| i == HIT_NONE), "no claim landed in its own memory");
        assert_eq!(run[w], 9, "the claim at (0, 0) landed at the origin");
        assert!(run[2 * w..3 * w].iter().all(|&i| i == 7), "row 1 landed one stride past the origin");
        assert!(unsafe { map.lend(run.as_mut_ptr(), w, w) });
        map.resize(w, h);
        assert!(map.is_lent(), "a resize to the same size keeps the lend");
        map.resize(w, h + 1);
        assert!(!map.is_lent() && map.len() == w * (h + 1), "a resize to another size ends it");
    }
}

/// Claim one hit-map pixel for `id`: the hit map's half of front to back (AGENT.md, "Compositing: Front to Back").
/// The frontmost thing claims its pixels first and a pixel already claimed is never written again, so whatever is frontmost on screen takes the click, exactly as the pixel kernels' opaque early-out keeps the front pixel.
/// The map starts the frame empty over what is redrawn: the host clears it ([`clear_hits`]) where it clears the scratch.
/// One compare and a select, no branch on the store.
/// This form trusts the caller that the layer shows at the pixel; a layer that draws as it claims takes [`claim_if_shown`].
#[inline(always)]
pub fn claim_hit(slot: &mut HitId, id: HitId) {
    let held = *slot;
    *slot = if held == HIT_NONE { id } else { held };
}

/// Start a frame's hits over `rect` of a `w × h` hit map: last frame's claims there are cleared, so this frame's front-to-back claims settle every pixel afresh.
/// The host does it, where it clears the scratch and over the same rects, so the hit map starts every frame empty exactly as the pixels do and no app clears it (or forgets to: until 2026-11-26 apps did, and the ones that did not kept their first frames' claims, which a resize then read at the new width, scattered over the wrong pixels).
/// Outside the damage the map keeps last frame's claims, as the frame keeps last frame's pixels.
pub fn clear_hits(map: &mut [HitId], w: usize, h: usize, rect: crate::canvas::PixelRect) {
    // WHY/PROOF: the rect is the frame's damage, which may overhang the map (`DamageRects::cut` cuts it the same way); the fill would index past it.
    let (x0, x1) = (rect.x0.min(w), rect.x1.min(w));
    for y in rect.y0.min(h)..rect.y1.min(h) {
        map[y * w + x0..y * w + x1].fill(HIT_NONE);
    }
}

/// A scroll's move of a `w × h` hit map: the rows inside `rect` move by `dy`, so a scrolled pane's hit zones travel with its pixels, and only the exposed band waits for the frame's claims.
/// The host runs it with the scratch's own move ([`scroll_copy_rect`]), before [`clear_hits`], as it moves the scratch before clearing it.
pub fn scroll_hits(map: &mut [HitId], w: usize, h: usize, rect: crate::canvas::PixelRect, dy: i32) {
    // WHY/PROOF: rect is the app's scroll hint, which can overhang the hit map — the row copies would index past it.
    let (x0, x1, y0, y1) = (rect.x0.min(w), rect.x1.min(w), rect.y0.min(h), rect.y1.min(h));
    if dy == 0 || x1 <= x0 || y1 <= y0 {
        return;
    }
    let n = dy.unsigned_abs() as usize;
    if n >= y1 - y0 {
        return;
    }
    // WHY/PROOF that order cannot matter: the move runs before the frame's first claim, so what it overwrites is last frame's settled claims, each replaced by the claim of the pixel that scrolled there.
    let span = x1 - x0;
    if dy > 0 {
        for dst in (y0 + n..y1).rev() {
            let s = (dst - n) * w + x0;
            map.copy_within(s..s + span, dst * w + x0);
        }
    } else {
        for dst in y0..y1 - n {
            let s = (dst + n) * w + x0;
            map.copy_within(s..s + span, dst * w + x0);
        }
    }
}

/// [`claim_hit`] over a run of pixels; branch free, so the compiler widens it.
#[inline]
pub fn claim_hits(run: &mut [HitId], id: HitId) {
    for slot in run {
        claim_hit(slot, id);
    }
}

/// Claim one hit-map pixel for `id` where a layer SHOWS: the accumulator's α rose from `before` to `after` as the layer went under it.
/// It rises exactly when the layer's own coverage there is above zero and what was in front had not already made the pixel opaque, so the hit walk stops where the pixel walk stops (the opaque early-out), a fully transparent pixel of the layer claims nothing, and its anti-aliased fringe and its own glow claim for it.
/// The owner (2026-11-17): "if it's showing on screen, it NEEDS to be hitting the hitmap, if it's already opaque and won't show? SKIP!"
#[inline(always)]
pub fn claim_if_shown(slot: &mut HitId, id: HitId, before: u32, after: u32) {
    let held = *slot;
    *slot = if held == HIT_NONE && after > before { id } else { held };
}

/// Where a widget drawn with primitives that take no hit map shows, and where it was still open to show: the canvas's α over its reach, taken before it draws and compared after.
/// `before`, draw the widget (every primitive of it, its glow included), `settle`, then claim.
/// A widget claims its declared tap shape (a pill, a row, a box and its label's box, a slider's band) at every pixel that was not already opaque before it drew, and beyond that shape every pixel it showed on (its anti-aliased edge, its glow), each unless something in front claimed first ([`claim_hit`]).
/// What shows decides who is in front, not the outline (the owner, 2026-11-17): the gaps between a label's letters are the label's, a pixel already opaque before the widget is not.
/// A widget keeps one and reuses its allocation frame after frame; a settled mask also lets a widget claim later than it drew ([`crate::widgets::Button::stamp_hit_into`]).
#[derive(Default)]
pub struct Shown {
    /// The reach, cut to the canvas.
    rect: crate::canvas::PixelRect,
    /// The canvas width the reach indexes into.
    width: usize,
    /// Each reach pixel's α before the widget drew; after `settle`, bit 0 set where the widget showed (the α rose) and bit 1 where the pixel was still open (not opaque) before it.
    alpha: alloc::vec::Vec<u32>,
}

/// [`Shown`]'s settled bit: the widget raised the α here.
const SHOWED: u32 = 1;
/// [`Shown`]'s settled bit: the pixel was not opaque before the widget drew.
const OPEN: u32 = 2;

impl Shown {
    /// Record the α over `reach` (canvas pixels, cut to the canvas here) before the widget draws.
    pub fn before<P: Pixel>(&mut self, pixels: &[P], width: usize, height: usize, reach: crate::canvas::PixelRect) {
        // WHY/PROOF: the reach is the widget's layout, which runs past the canvas when it scrolls off an edge; the reads below would index outside the canvas.
        let r = crate::canvas::PixelRect::new(reach.x0.min(width), reach.y0.min(height), reach.x1.min(width), reach.y1.min(height));
        // A reach cut away entirely (or handed in empty) is held as the zero rect, so its width and height below are plain differences of ordered ends.
        let r = if r.is_empty() { crate::canvas::PixelRect::empty() } else { r };
        let (w, h) = (r.x1 - r.x0, r.y1 - r.y0);
        self.rect = r;
        self.width = width;
        self.alpha.clear();
        self.alpha.reserve(w * h);
        for y in r.y0..r.y0 + h {
            self.alpha.extend(pixels[y * width + r.x0..y * width + r.x0 + w].iter().map(|p| p.alpha()));
        }
    }

    /// After the widget drew: mark each reach pixel whose α rose, and each that was open before it.
    pub fn settle<P: Pixel>(&mut self, pixels: &[P]) {
        // The rect is the zero rect or ordered (`before`), so this is a plain difference; an empty reach has no rows, and chunks_exact of width 0 would panic.
        let w = self.rect.x1 - self.rect.x0;
        if w == 0 {
            return;
        }
        for (row, before) in self.alpha.chunks_exact_mut(w).enumerate() {
            let base = (self.rect.y0 + row) * self.width + self.rect.x0;
            for (b, p) in before.iter_mut().zip(&pixels[base..base + w]) {
                *b = (p.alpha() > *b) as u32 * SHOWED | (*b < P::ONE) as u32 * OPEN;
            }
        }
    }

    /// Claim `id` wherever the settled widget showed (nothing of a declared shape): a layer whose shape is just what it draws, a glow, a wash.
    pub fn claim(&self, map: &mut [HitId], id: HitId) {
        self.claim_with(map, |_, _, showed, _| if showed { id } else { HIT_NONE });
    }

    /// Claim `id` over the widget's declared tap shape (`in_shape`, canvas coordinates) wherever the pixel was open before it drew, and wherever else it showed.
    pub fn claim_shape(&self, map: &mut [HitId], id: HitId, in_shape: impl Fn(usize, usize) -> bool) {
        self.claim_with(map, |x, y, showed, open| if showed || (open && in_shape(x, y)) { id } else { HIT_NONE });
    }

    /// The general claim: `pick(x, y, showed, open)` names the id a pixel claims (HIT_NONE for none), for a widget whose parts answer to different ids (a popup's rows and its frame).
    pub fn claim_with(&self, map: &mut [HitId], pick: impl Fn(usize, usize, bool, bool) -> HitId) {
        let w = self.rect.x1 - self.rect.x0;
        // An empty reach has no rows; chunks_exact of width 0 would panic.
        if w == 0 {
            return;
        }
        for (row, bits) in self.alpha.chunks_exact(w).enumerate() {
            let y = self.rect.y0 + row;
            let base = y * self.width + self.rect.x0;
            for (dx, (&b, slot)) in bits.iter().zip(&mut map[base..base + w]).enumerate() {
                claim_hit(slot, pick(self.rect.x0 + dx, y, b & SHOWED != 0, b & OPEN != 0));
            }
        }
    }

    /// The canvas width this mask was taken at (a later claim must index the same map).
    pub fn width(&self) -> usize {
        self.width
    }
}

/// The canvas rect of a signed layout box `[x0, x1) × [y0, y1)`, cut to a `w × h` canvas.
/// WHY/PROOF: the box is a widget's layout, negative or past the canvas while it scrolls off an edge; the casts would wrap.
pub fn reach_rect(x0: isize, y0: isize, x1: isize, y1: isize, w: usize, h: usize) -> crate::canvas::PixelRect {
    let cut = |v: isize, m: usize| (v.max(0) as usize).min(m);
    crate::canvas::PixelRect::new(cut(x0, w), cut(y0, h), cut(x1, w), cut(y1, h))
}

/// Compose `src` underneath `dst` where `src` is in *pre-composed* α + darkness form (the result of a chain of `under()` writes starting from empty — so `src.dark` is already attenuated by `src.α`). Unlike [`flatten`] with `BlendMode::Normal`, this kernel scales src's contribution by `(256 − dst.α)` only, NOT by `(256 − dst.α) × src.α`, avoiding the second premult that would dim every AA pixel.
///
/// Use case: blit a cached widget layer (built by repeated `under()` from empty) onto a target buffer — every Stack layer, Group composite and chrome layer is one.
pub fn flatten_premult<P: Pixel>(dst: &mut [P], src: &[P]) {
    let n = dst.len();
    if n == 0 {
        return;
    }
    const CHUNK: usize = 4096;
    let src = &src[..n];
    crate::par::par_chunks(&mut dst[..n], CHUNK, |off, chunk| flatten_premult_chunk(chunk, &src[off..off + chunk.len()]));
}

/// One run of [`flatten_premult`], sequential: the widgets' cache blit composes a row at a time thru it.
#[inline]
pub(crate) fn flatten_premult_chunk<P: Pixel>(dst: &mut [P], src: &[P]) {
    let n = dst.len();
    for i in 0..n {
        let d = dst[i];
        let d_a = d.alpha();
        if d_a == P::ONE {
            continue;
        }
        let s = src[i];
        let factor = P::ONE + 1 - d_a;
        let [s_r, s_g, s_b] = s.channels();
        let [d_r, d_g, d_b] = d.channels();
        let new_a = d_a + ((factor * s.alpha()) >> P::DEPTH);
        let new_r = d_r + ((factor * s_r) >> P::DEPTH);
        let new_g = d_g + ((factor * s_g) >> P::DEPTH);
        let new_b = d_b + ((factor * s_b) >> P::DEPTH);
        dst[i] = P::from_channels(new_a, [new_r, new_g, new_b]);
    }
}

/// [`flatten_premult`] in any blend mode: `src` a composite (its darkness premultiplied by its α) composed under `dst` thru [`Blend::under_premult`](crate::pixel::Blend::under_premult), the same operator as [`flatten`]'s with the bottom's α kept inside its darkness. Normal takes [`flatten_premult`]'s kernel (the same arithmetic); the other modes run per pixel with Rayon chunking, as [`flatten`]'s do.
pub fn flatten_premult_mode<P: Pixel>(dst: &mut [P], src: &[P], mode: BlendMode) {
    if mode == BlendMode::Normal {
        return flatten_premult(dst, src);
    }
    let n = dst.len();
    if n == 0 {
        return;
    }
    const CHUNK: usize = 4096;
    let src = &src[..n];
    crate::par::par_chunks(&mut dst[..n], CHUNK, |off, chunk| {
        let src_chunk = &src[off..off + chunk.len()];
        for i in 0..chunk.len() {
            chunk[i] = chunk[i].under_premult(src_chunk[i], mode);
        }
    });
}

pub use crate::pixel::BlendMode;
use crate::pixel::Pixel;

/// Flatten `src` underneath `dst` across the whole slice, pixel-by-pixel, via [`Blend::under`](crate::pixel::Blend::under). `dst` is the partial composite already accumulated above (its α-byte = accumulated opacity); `src` is the new layer going behind. Per-pixel early-out fires when `dst.α == 0xFF`. Both slices must be the same length (a shorter `src` panics: a size mismatch is a bug upstream, never something to paper over).
///
/// For `BlendMode::Normal` (the 99% case) the kernel runs the depth's chunk hook ([`Pixel::under_chunk_normal`]: 8-wide SIMD for Argb8) + Rayon parallelism. Other modes fall back to scalar per-pixel with Rayon row-chunking still applied — the math just stays in the scalar [`Blend::under`](crate::pixel::Blend::under) kernel.
#[inline]
pub fn flatten<P: Pixel>(dst: &mut [P], src: &[P], mode: BlendMode) {
    let n = dst.len();
    if n == 0 {
        return;
    }
    let dst = &mut dst[..n];
    let src = &src[..n];
    const CHUNK: usize = 4096;
    if mode == BlendMode::Normal {
        crate::par::par_chunks(dst, CHUNK, |off, chunk| {
            let src_chunk = &src[off..off + chunk.len()];
            P::under_chunk_normal(chunk, src_chunk);
        });
    } else {
        crate::par::par_chunks(dst, CHUNK, |off, chunk| {
            let src_chunk = &src[off..off + chunk.len()];
            for i in 0..chunk.len() {
                chunk[i] = chunk[i].under(src_chunk[i], mode);
            }
        });
    }
}

/// Intersect a caller-supplied `(x, y, w, h)` rect (in pixels, top-left origin, may be negative or extend off-clip) with a `Clip`. Returns `(x_min, y_min, x_max, y_max)` in `usize`, all guaranteed in-bounds for `pixels[y * buf_w + x]` indexing **as long as the supplied `Clip` is itself within the buffer**. Returns an empty range (x_min >= x_max or y_min >= y_max) if the rect lies entirely outside the clip.
///
/// **Rule 0 — WHY/PROOF/PREVENTS:** rect coords are external inputs (caller can pass a pane dragged off the window edge). WHY: compositor semantics demand "draw the intersection with the clip." PROOF without it: a negative `x as usize` wraps to a huge value, indexing past the pixel slice panics. PREVENTS: panic on partial-offscreen rects, which is a normal use case. The clip happens once per rect; inner loops trust the math.
#[inline]
fn clip_rect(
    clip: Clip,
    x: isize,
    y: isize,
    rect_w: isize,
    rect_h: isize,
) -> (usize, usize, usize, usize) {
    // Negative isize → huge usize after cast; .min(clip.x_end) clamps it down. .max(clip.x_start) ensures we never index before the clip's left edge.
    let x_end = x + rect_w;
    let y_end = y + rect_h;
    let x_min = if x < 0 {
        clip.x_start
    } else {
        (x as usize).clamp(clip.x_start, clip.x_end)
    };
    let y_min = if y < 0 {
        clip.y_start
    } else {
        (y as usize).clamp(clip.y_start, clip.y_end)
    };
    let x_max = if x_end < 0 {
        clip.x_start
    } else {
        (x_end as usize).clamp(clip.x_start, clip.x_end)
    };
    let y_max = if y_end < 0 {
        clip.y_start
    } else {
        (y_end as usize).clamp(clip.y_start, clip.y_end)
    };
    (x_min, y_min, x_max, y_max)
}

/// Fill a rectangle by under-blending `colour` into the buffer — the single rect paint primitive.
///
/// Per-pixel: `pixels[idx] = pixels[idx].under(effective_colour, BlendMode::Normal)`. The dst-opaque early-out fires automatically where a topmost paint has already claimed the pixel (`dst.α == 0xFF`), so the topmost-first doctrine is honored without callers having to think about z-order.
///
/// **Hairline convention:** a `0` width or height means "1 pixel thick" along that axis — pass `rect_h = 0` for a horizontal hairline, `rect_w = 0` for a vertical one, both `0` for a single-pixel dot. This lets callers draw rules/dividers without inventing a thickness; for a thicker line pass the real pixel count. (Negative dimensions stay a no-op.)
///
/// `mask: Some(&AlphaMask)` multiplies each pixel's mask alpha into `colour`'s opacity (`effective_opacity = colour_opacity * mask_alpha >> 8`) — used for shaped textbox interiors, scroll fades, etc. `mask: None` skips that math entirely.
pub fn fill_rect<P: Pixel>(
    canvas: &mut Canvas<P>,
    x: isize,
    y: isize,
    rect_w: isize,
    rect_h: isize,
    colour: u32,
    clip: Option<Clip>,
    mask: Option<&AlphaMask>,
) {
    // 0 → 1-pixel hairline along that axis (both 0 = single-pixel dot). Coerce before clipping so the rect always covers at least one pixel line.
    let rect_w = if rect_w == 0 { 1 } else { rect_w };
    let rect_h = if rect_h == 0 { 1 } else { rect_h };
    let buf_w = canvas.width;
    let buf_h = canvas.height;
    let clip = Clip::resolve(clip, buf_w, buf_h);
    if let Some(m) = mask {
        assert_mask_matches_buffer(m, buf_w, buf_h);
    }
    let (x_min, y_min, x_max, y_max) = clip_rect(clip, x, y, rect_w, rect_h);
    canvas.damage.add_bounds(x_min, y_min, x_max, y_max);
    let colour = P::from_g2t8(colour);
    let pixels: &mut [P] = canvas.pixels;
    match mask {
        None => {
            for row in y_min..y_max {
                let base = row * buf_w;
                for col in x_min..x_max {
                    let idx = base + col;
                    pixels[idx] = pixels[idx].under(colour, BlendMode::Normal);
                }
            }
        }
        Some(m) => {
            // Mask convention matches `TextRenderer::render_buffer_u32`: `effective_α = colour_α × mask_α / 255` (opacity multiplies). Mask=0 → pixel fully clipped; mask=255 → colour passes thru at full α. The previous implementation here used `colour_opacity = 255 - α`, which inverted the semantics — for an opaque colour (α=0xFF) the mask was multiplied by zero and had no effect, so masks were silently ineffective on solid fills.
            let colour_alpha = colour.alpha();
            let colour_rgb = colour.rgb();
            for row in y_min..y_max {
                let base = row * buf_w;
                for col in x_min..x_max {
                    let idx = base + col;
                    let mask_a = m.pixels[idx] as u32;
                    // Floor `>> 8` with the +1 weight bump instead of `/ 255` (house convention, paint.rs module doc): mask 255 → +1 → ×256 passes colour_α thru EXACTLY, mask 0 → ×1 floors to 0, everything between lands within 1 LSB of the exact 255-division — and the shift is far cheaper than the division in this per-pixel loop.
                    // The `>> 8` is the mask's own depth (an AlphaMask is bytes at every pixel depth), so α keeps the pixel's.
                    let effective_alpha = (colour_alpha * (mask_a + 1)) >> 8;
                    if effective_alpha == 0 {
                        continue;
                    }
                    let masked = colour_rgb.with_alpha(effective_alpha);
                    pixels[idx] = pixels[idx].under(masked, BlendMode::Normal);
                }
            }
        }
    }
}

/// Stroke (outline) an axis-aligned rectangle. Draws four filled rect strips along the edges via [`fill_rect`]; corners are not joined separately because at 90° angles the strips meet cleanly.
pub fn stroke_rect<P: Pixel>(
    canvas: &mut Canvas<P>,
    x: isize,
    y: isize,
    rect_w: isize,
    rect_h: isize,
    stroke: isize,
    colour: u32,
    clip: Option<Clip>,
    mask: Option<&AlphaMask>,
) {
    if stroke <= 0 || rect_w <= 0 || rect_h <= 0 {
        return;
    }
    let inner_h = rect_h - 2 * stroke;
    let edges: [(isize, isize, isize, isize); 4] = [
        (x, y, rect_w, stroke),                             // top
        (x, y + rect_h - stroke, rect_w, stroke),           // bottom
        (x, y + stroke, stroke, inner_h),                   // left
        (x + rect_w - stroke, y + stroke, stroke, inner_h), // right
    ];
    // Damage accumulates via the four fill_rect calls, each reporting its own clipped bbox.
    for &(ex, ey, ew, eh) in &edges {
        fill_rect(canvas, ex, ey, ew, eh, colour, clip, mask);
    }
}


/// Debug toggle that lets the `[]p` chord skip the boundary premultiply at runtime — A/B the Linux premult fix without recompiling. Stays `false` by default.
pub static DEBUG_SKIP_PREMULT: core::sync::atomic::AtomicBool =
    core::sync::atomic::AtomicBool::new(false);

/// Debug cycle bound to the `[]a` chord. Three states (rotate each press): `0` = off (normal boundary conversion), `1` = α-as-grayscale (replace each pixel with `(final_α, final_α, final_α, 0xFF)` — inspect alpha distribution), `2` = force-opaque (force every pixel's α to 255 and pass the visible RGB thru unmodified — inspect what the kernel produced BEFORE the clip mask + premultiply trimmed it).
pub static DEBUG_SHOW_ALPHA: core::sync::atomic::AtomicU8 = core::sync::atomic::AtomicU8::new(0);
pub const DEBUG_SHOW_ALPHA_OFF: u8 = 0;
pub const DEBUG_SHOW_ALPHA_GRAYSCALE: u8 = 1;
pub const DEBUG_SHOW_ALPHA_FORCE_OPAQUE: u8 = 2;

/// Debug toggle bound to the `[]h` chord. When set, `finalize_into_screen` routes thru the FORCE_OPAQUE debug branch (XOR darkness → visible RGB, ignore clip_mask trim, force α=0xFF, skip premult) so the per-id colours the consumer paints into scratch land in `persistent_screen` exactly as written — no AA edges, no corner cutouts, no shadow boost on the perimeter. The host additionally skips `paint_shadow` while this is on so the band outside the window doesn't disturb the hit-id view at the chrome edge.
pub static DEBUG_SHOW_HITMASK: core::sync::atomic::AtomicBool =
    core::sync::atomic::AtomicBool::new(false);

/// Debug toggle bound to the `[]d` chord (Decay). When set, the host saturating-subtracts 1 from every persistent_screen pixel's RGB at the top of each frame (before finalize) and self-requests a continuous redraw chain. Fresh pixels written by finalize / overlay land at full brightness; pixels that aren't repainted fade visibly toward black. Used to verify the incremental left/right opaque-scan finalize is actually copying the regions it should — anything that doesn't get touched on a given frame visibly decays.
pub static DEBUG_SHOW_FADE: core::sync::atomic::AtomicBool =
    core::sync::atomic::AtomicBool::new(false);

/// Debug toggle bound to the `[]b` chord. When set, the **incremental** finalize path saturating-adds 16 to the blue byte of every pixel inside the per-row `[l, r)` opaque-scan range, AFTER the chunk dispatch writes the post-XOR visible-RGB pixel. Makes exactly the pixels the incremental scan touches each frame glow blue — full_repaint frames are deliberately NOT tinted because a uniform interior wash on every focus change / resize / drag release would drown out the actual diagnostic signal (which is "what does the incremental scan land on?"). Pairs naturally with `DEBUG_SHOW_FADE` (the blue stack reaches equilibrium where incremental finalize hits often, decays elsewhere).
pub static DEBUG_SHOW_OPAQUE_SCAN: core::sync::atomic::AtomicBool =
    core::sync::atomic::AtomicBool::new(false);

/// OPAQUE BACKDROP (Nick 2026-09-09: "on fullscreen/android, blank with no border… whatever the buffer colour is, black"). When set, finalize hands the OS an α=255 frame: the premultiplied RGB it already computed IS the colour composited over black, so every partly-transparent pixel — the background field, the AA rims, anything the app left thin — lands on black instead of whatever the compositor keeps behind the surface. Flipped by the chrome's full-edge mode (maximized / Android), where there is no desktop to see thru to. Not a debug toggle.
pub static OPAQUE_BACKDROP: core::sync::atomic::AtomicBool =
    core::sync::atomic::AtomicBool::new(false);

/// Debug toggle that suppresses chrome layer rasterization (perimeter hairline + future controls + title) so consumers can see the background / panes / textbox underneath without chrome on top. Bound to the `[]c` chord. The clip_mask is still carved at the boundary, so the window-shape trim remains visible. Stays `false` by default.
pub static DEBUG_SKIP_CHROME: core::sync::atomic::AtomicBool =
    core::sync::atomic::AtomicBool::new(false);

/// Debug toggle that suppresses ONLY the controls strip (curves + hairlines + glyphs + dividers + strip-bg fill) while keeping the window perimeter intact. Bound to the `[]l` chord (controLs). Useful for isolating perimeter rendering from controls rendering. Stays `false` by default.
pub static DEBUG_SKIP_CONTROLS: core::sync::atomic::AtomicBool =
    core::sync::atomic::AtomicBool::new(false);

/// Debug toggle that overlays a one-line diagnostic strip across the bottom of the window showing live render-pipeline stats: composite-FPS (= `1.0 / composite_time`, NOT the vsync-capped frame rate) and the cumulative frame counter. Bound to the `[]f` chord. The composite-FPS is the actual headroom — a 144 Hz display showing "1240 FPS" means each composite took ~0.8 ms, leaving 6.1 ms of slack against vsync. `false` by default. Counter bumped by primitives that perform genuine *rasterize* work (geometric paint, glyph shaping, etc.) — NOT by blits/copies/tint applications. The host reads-and-resets this with `.swap(0, ...)` after `app.render` to decide whether to call `DebugStats::record_rasterize` or only `record_present`. Lets the F (frame) counter climb on hover-only frames while R (rasterize) stays put.
pub static RASTERIZE_OPS: core::sync::atomic::AtomicU64 = core::sync::atomic::AtomicU64::new(0);

pub static DEBUG_SHOW_FPS: core::sync::atomic::AtomicBool =
    core::sync::atomic::AtomicBool::new(false);

/// Debug toggle that overlays a 1-px magenta hairline around the damage rect the host repaints this frame. Bound to the `[]w` chord ("Where"). Drawn directly into the platform back buffer AFTER `persistent_screen` has been copied in, BEFORE `present()`. The outline never enters `persistent_screen`, never flows thru finalize, and never survives more than one frame — so toggling it on/off needs no full-repaint promotion and there is no stale-bbox state to carry between frames. `false` by default.
pub static DEBUG_SHOW_DAMAGE: core::sync::atomic::AtomicBool =
    core::sync::atomic::AtomicBool::new(false);

/// Overlay a chord-hint panel listing the consumer's debug shortcuts. Painted while the consumer's debug chord is armed so users discover bindings without consulting docs. `hints` is `(chord_label, description)` pairs. `span` is the viewport's effective span (`2wh/(w+h)`) — all sizes derive from it so the panel scales with the user's zoom.
///
/// Topmost-first: text glyphs paint first; the semi-opaque panel background fills the gaps behind them.
#[cfg(feature = "text")]
pub fn draw_chord_hint<P: Pixel>(
    canvas: &mut Canvas<P>,
    text: &mut crate::text::TextRenderer,
    hints: &[(&str, &str)],
    span: Coord,
) {
    if hints.is_empty() || canvas.width < 200 || canvas.height < 120 {
        return;
    }
    // RU-coherent typography. `font_size = span × 0.014` lands at ~14 px at span ≈ 1000, ~28 px at 2000, etc. Vertical rhythm + padding follow as ratios of the font size so the panel scales as one unit. No pixel floor — span already scales with the viewport, and a hardcoded minimum would break resolution independence (and desync from photon's matching bbox math).
    let font_size = span * 0.014;
    let header_size = font_size * 1.18;
    let line_h = font_size * 1.55;
    let pad = font_size * 1.25;

    let line_count = hints.len() as f32 + 1.5;
    let panel_h = line_count * line_h + pad * 2.0;
    // A span fraction — the old `.clamp(font_size*22, font_size*36)` was a dead no-op (span*0.45 always sits in [0.308span, 0.504span] since font_size = span*0.014). No clamp, no pixels; photon's matching bbox math uses the identical expression.
    let panel_w = span * 0.45;

    let cx = canvas.width as f32 * 0.5;
    let cy = canvas.height as f32 * 0.4;
    let panel_y = cy - panel_h * 0.5;

    let title_colour = pack_argb(255, 255, 255, 0xFF);
    let body_colour = pack_argb(220, 220, 220, 0xFF);

    text.draw_text_center(canvas, "Debug chord — [ + ] then …", cx, panel_y + pad + header_size * 0.5, &TextStyle::new(header_size, title_colour).weight(500), None, None);

    for (i, (chord, desc)) in hints.iter().enumerate() {
        let line_y = panel_y + pad + header_size + line_h * (i as f32 + 0.5) + font_size * 0.5;
        let line = alloc::format!("{}  —  {}", chord, desc);
        text.draw_text_center(canvas, &line, cx, line_y, &TextStyle::new(font_size, body_colour), None, None);
    }

    // Panel background fills behind the glyphs (text rows already occupied; bar's under() only lands on the gaps).
    let bg = pack_argb(0, 0, 0, 0xD8);
    draw_rect(canvas, cx, cy, panel_w, panel_h, bg, None);
}

/// Live diagnostic counters owned by the host's render loop and read by [`draw_debug_strip`]. All fields are simple POD; the host updates them every frame when [`DEBUG_SHOW_FPS`] is on and the helper renders them as a single line of text into the bottom-of-window scratch region before the boundary pass runs.
#[derive(Clone, Copy, Debug, Default)]
pub struct DebugStats {
    /// Raw work time of the most recent frame, per stage, in seconds. NOT smoothed — each value is exactly the last measurement so SIMD/Rayon toggles produce immediately legible swings. FPS shown in the strip is `1.0 / stage_secs` per stage and `1.0 / sum` for total.
    pub app_secs: f32,
    pub fill_secs: f32,
    pub finalize_secs: f32,
    pub shadow_secs: f32,
    /// Frames presented to the OS since start — includes "frame-only" updates (tint diff, cursor blink) that did no rasterization. Wraps at `u64::MAX`.
    pub frame_count: u64,
    /// Frames where actual rasterization work happened. Diverges from `frame_count` once dirty-tracking lands and lets the host skip rasterize on hover-only / tint-only updates.
    pub rasterize_count: u64,
    /// Fraction (`0.0..=1.0`) of the rasterizable area touched by the most recent rasterize. `1.0` = full repaint; smaller values appear once damage-clipped partial rasterization is wired. Held verbatim from the last `record_rasterize` call.
    pub last_rasterize_pct: f32,
    /// Fraction (`0.0..=1.0`) of the viewport area covered by this frame's `damage_clip` — what the host actually cleared + asked the app to repaint. Updated EVERY frame (on present), so it reflects the live per-frame damage even when `last_rasterize_pct` is sticky from the last full rasterize. Drops on hover/focus frames where damage is just the textbox bbox.
    pub last_damage_pct: f32,
}

impl DebugStats {
    /// Bump `frame_count` only — for frames that present without rasterizing (cursor blink off-frame, tint-diff-only hover update once dirty tracking lands). No stage timings updated; the strip continues to show whatever the last rasterize recorded. `damage_pct` updates every present so the live damage area shows even when no rasterize fired.
    #[inline]
    pub fn record_present(&mut self, damage_pct: f32) {
        self.frame_count += 1;
        self.last_damage_pct = damage_pct;
    }

    /// Store this rasterize's stage times, bump `rasterize_count`, and record the fraction of the rasterizable area that was touched. Pass `pct = 1.0` for a full repaint; once damage-clipped rasterization is wired, pass `damage_area / full_area`.
    #[inline]
    pub fn record_rasterize(&mut self, app: f32, fill: f32, finalize: f32, shadow: f32, pct: f32) {
        self.app_secs = app;
        self.fill_secs = fill;
        self.finalize_secs = finalize;
        self.shadow_secs = shadow;
        self.rasterize_count += 1;
        self.last_rasterize_pct = pct;
    }

    /// Shorthand for the current "every frame is a full rasterize" world — bumps both counters and stores timings with `pct = 1.0`. Replace per-call with `record_rasterize` + `record_present` once dirty tracking can drop the rasterize on tint-only updates.
    #[inline]
    pub fn record_frame(&mut self, app: f32, fill: f32, finalize: f32, shadow: f32) {
        self.record_rasterize(app, fill, finalize, shadow, 1.0);
        self.record_present(1.0);
    }

    #[inline]
    pub fn total_secs(&self) -> f32 {
        self.app_secs + self.fill_secs + self.finalize_secs + self.shadow_secs
    }
}

/// Rasterize a one-line diagnostic strip showing the live stats in [`DebugStats`]. Gated by [`DEBUG_SHOW_FPS`]: the host should check that flag before calling.
/// It paints α + darkness into the host's own staging buffer, and the host lays that in front of the frame's pixels as it converts them: the strip is the frontmost layer, and what is under its translucent bar shows thru.
///
/// The strip is `~24` pixels tall, semi-opaque black background, bright green monospace text (terminal-style for readability against any underlying content). Positioned at the very bottom of `pixels`; clipped to the buffer if the window is too short to fit the strip (returns early in that case — diagnostic, not load-bearing).
///
/// `strip_y` is the canvas-relative row where the strip's top edge lands. Callers can pass any value that fits inside the canvas (`strip_y + DEBUG_STRIP_H ≤ canvas.height`); the host typically points the canvas at a dedicated `DEBUG_STRIP_H`-tall staging buffer with `strip_y = 0` so the strip never touches the app's scratch.
#[cfg(feature = "text")]
pub fn draw_debug_strip<P: Pixel>(
    canvas: &mut Canvas<P>,
    text: &mut crate::text::TextRenderer,
    stats: &DebugStats,
    strip_y: usize,
) {
    const FONT_SIZE: f32 = 13.0;
    let width = canvas.width;
    let height = canvas.height;
    if width == 0 || height < strip_y + DEBUG_STRIP_H {
        return;
    }

    let app_ms = stats.app_secs * 1000.0;
    let fill_ms = stats.fill_secs * 1000.0;
    let fin_ms = stats.finalize_secs * 1000.0;
    let shadow_ms = stats.shadow_secs * 1000.0;
    let total_ms = stats.total_secs() * 1000.0;

    let damage_pct = stats.last_damage_pct * 100.0;
    let stats_line = alloc::format!(
        "app {app_ms:>6.3} ms  fill {fill_ms:>6.3} ms  fin {fin_ms:>6.3} ms  shdw {shadow_ms:>6.3} ms    tot {total_ms:>6.3} ms    F {:>7} R {:>7} ({damage_pct:>5.1}%)",
        stats.frame_count,
        stats.rasterize_count,
    );

    // Topmost-first ordering: text glyphs paint FIRST so the bar's under() writes are rejected by the glyph pixels, leaving the green characters visible against the black. If the bar were painted first it would fill all strip pixels opaque and every glyph would be eaten.
    let fg = pack_argb(80, 255, 120, 0xFF);
    let text_cy = strip_y as f32 + DEBUG_STRIP_H as f32 * 0.5;
    text.draw_text_center(canvas, &stats_line, width as f32 * 0.5, text_cy, &TextStyle::new(FONT_SIZE, fg).font("monospace"), None, None);

    // Bar fills behind the glyphs (topmost-first: text rows already occupied, bar's under() only lands on the gaps).
    let bg = pack_argb(0, 0, 0, 0xE0);
    draw_rect(
        canvas,
        width as Coord * 0.5,
        strip_y as Coord + DEBUG_STRIP_H as Coord * 0.5,
        width as Coord,
        DEBUG_STRIP_H as Coord,
        bg,
        None,
    );
}

/// Height in pixels of the [`draw_debug_strip`] band — the consumer / host uses it to size the staging buffer and pick the screen-space y position.
#[cfg(feature = "text")]
pub const DEBUG_STRIP_H: usize = 24;



/// The blinkey (the text caret): a vertical wave of white light at column `bx`, `height` tall from row `by`, brightest toward its top (`top_bright`) or its bottom, smeared seven pixels either side at half the light per step.
/// Bounds contract: `bx ≥ 7`, `bx + 7 < canvas.width` and `by + height ≤ canvas.height`, which every caller checks; the smear indexes the buffer directly.
pub fn draw_blinkey<P: Pixel>(canvas: &mut Canvas<P>, bx: usize, by: usize, height: usize, top_bright: bool) {
    draw_blinkey_tinted(canvas, bx, by, height, top_bright, (255, 255, 255));
}

// PROOF that the caret's α stays within ONE: its peak light, (8/9)(16/9) × CURSOR_BRIGHTNESS of 255, is under the code of white's brightest channel, and α is that light ÷ that code.
const _: () = {
    let w = crate::theme::WHITE;
    let (r, g, b) = ((w >> 16) & 0xFF, (w >> 8) & 0xFF, w & 0xFF);
    let least = if r < g && r < b { r } else if g < b { g } else { b };
    assert!(crate::theme::CURSOR_BRIGHTNESS * (128. / 81.) < (255 - least) as f32);
};

/// The blinkey in a COLOUR: the same brightness wave, scaled per channel by `tint` (255 = the full wave, 0 = that channel stays dark). White tint = the plain blinkey; a link-purple caret is (160, 80, 255). Same bounds contract as [`draw_blinkey`].
///
/// The caret is a layer of light in FRONT of the field it sits in: a glow of white's colour (the theme's WHITE, channel by channel) at a falling α, `α = light ÷ the code of white's brightest channel` (so over black that channel shows exactly `light`, and over white the caret shows white), each channel's light `α × its white code ÷ ONE × tint ÷ 255`.
/// It goes into the accumulator at its place in the front-to-back order, under whatever is already there (`pixel.under_premult(caret)`): the callers draw it BEFORE the text and the field it sits in, which then land under it, and anything drawn in front of the textbox (a popup over it) stays in front of the caret.
/// Until 2026-11-07 the caret subtracted its light from the finished darkness (drawn last, painter's order), floored at white: a pixel already brighter than white kept its light, and on a translucent pixel the caret added no coverage of its own.
/// Until 2026-11-17 it was still drawn after the field, in front of the finished pixels (`caret.under_premult(pixel)`), which put it in front of everything drawn before the textbox too.
pub fn draw_blinkey_tinted<P: Pixel>(canvas: &mut Canvas<P>, bx: usize, by: usize, height: usize, top_bright: bool, tint: (u8, u8, u8)) {
    let buf_w = canvas.width;
    // Damage: ±7 horizontal spread × `height` vertical band. Caller's bounds invariant (bx ≥ 7, bx < buf_w-7) guarantees this stays in-buffer.
    canvas.damage.add_bounds(bx - 7, by, bx + 8, by + height);
    let pixels: &mut [P] = canvas.pixels;
    let half = height / 2;
    // White's codes (light) in this depth, channel by channel: the caret's colour at full light; its α is measured on the brightest.
    let white_code = P::from_g2t8(crate::theme::WHITE).channels().map(|d| P::ONE - d);
    let brightest = white_code[0].max(white_code[1]).max(white_code[2]);
    // The wave is authored on the 8-bit scale (CURSOR_BRIGHTNESS); ONE / 255 is exactly 1 at 8 bits and carries the wave's fraction to 16. Each row's light is rounded to the nearest code (truncated, the 8-bit caret came out up to two steps darker than the 16-bit one once its α floored too).
    let to_depth = P::ONE as f32 / 255.;
    for y in by..by + height {
        let idx = y * buf_w + bx;
        let t = (y - by - half) as isize as f32 / half as f32;
        let wave = if top_bright {
            (1.0 - t * t) * (1.0 - t) * (1.0 - t) * crate::theme::CURSOR_BRIGHTNESS
        } else {
            (1.0 - t * t) * (1.0 + t) * (1.0 + t) * crate::theme::CURSOR_BRIGHTNESS
        };
        let w = (wave * to_depth + 0.5) as u32;
        for dx in -7i32..=7 {
            let k = w >> dx.unsigned_abs();
            // α = light ÷ the brightest white code, rounded, at most ONE by the const PROOF above; each channel's light is α's share of its white code × tint, rounded once (u64: the product passes 2³² at 16 bits), at most α, so its darkness α − light stays in 0..=α.
            let a = (k * P::ONE + (brightest >> 1)) / brightest;
            let tints = [tint.0, tint.1, tint.2];
            let light: [u32; 3] = core::array::from_fn(|c| ((a as u64 * white_code[c] as u64 * tints[c] as u64 + (P::ONE as u64 * 255 >> 1)) / (P::ONE as u64 * 255)) as u32);
            let caret = P::from_channels(a, light.map(|l| a - l));
            let p = &mut pixels[(idx as isize + dx as isize) as usize];
            *p = p.under_premult(caret, BlendMode::Normal);
        }
    }
}


/// Fill a circle with a 1-pixel-wide AA edge ring. Center `(cx, cy)` and `radius` are in pixels; `colour` is straight-alpha ARGB (the AA coverage modulates the supplied alpha, so a translucent fill stays translucent at the edge). Optional `mask` multiplies into the per-pixel alpha for soft clipping.
///
/// AA via gradient-magnitude (no sqrt): for a pixel at squared distance `d²`, coverage is `(r_outer² - d²) / (r_outer² - r_inner²)` where `r_outer = radius` and `r_inner = radius - 1`. Gives a smooth 0→1 ramp across one pixel of edge.
pub fn circle_filled<P: Pixel>(
    canvas: &mut Canvas<P>,
    cx: isize,
    cy: isize,
    radius: isize,
    colour: u32,
    clip: Option<Clip>,
    mask: Option<&AlphaMask>,
) {
    let buf_w = canvas.width;
    let buf_h = canvas.height;
    if radius <= 0 {
        return;
    }
    // Damage = bbox of the circle clipped to buffer + caller clip.
    {
        let c = Clip::resolve(clip, buf_w, buf_h);
        // WHY/PROOF: the centre is the caller's layout position, off the buffer whenever the circle straddles an edge — a negative bound would wrap to a huge usize in the damage rect.
        let x0 = (cx - radius).max(c.x_start as isize) as usize;
        let y0 = (cy - radius).max(c.y_start as isize) as usize;
        let x1 = (cx + radius + 1).min(c.x_end as isize).max(0) as usize;
        let y1 = (cy + radius + 1).min(c.y_end as isize).max(0) as usize;
        canvas.damage.add_bounds(x0, y0, x1, y1);
    }
    let pixels: &mut [P] = canvas.pixels;
    let clip = Clip::resolve(clip, buf_w, buf_h);
    if let Some(m) = mask {
        assert_mask_matches_buffer(m, buf_w, buf_h);
    }
    let r_outer = radius;
    let r_outer2 = r_outer * r_outer;
    let r_inner = radius - 1;
    let r_inner2 = r_inner * r_inner;
    let edge_range = r_outer2 - r_inner2;

    // Circle's bounding box, clipped. Side length is 2r + 1 (inclusive on both ends).
    let (x_min, y_min, x_max, y_max) = clip_rect(
        clip,
        cx - r_outer,
        cy - r_outer,
        2 * r_outer + 1,
        2 * r_outer + 1,
    );

    // α + darkness: the α field IS opacity; use directly. RGB darkness intact.
    let colour = P::from_g2t8(colour);
    let fg_opacity = colour.alpha();
    let colour_rgb = colour.rgb();

    for py in y_min..y_max {
        let dy = py as isize - cy;
        let dy2 = dy * dy;
        let base = py * buf_w;
        for px in x_min..x_max {
            let dx = px as isize - cx;
            let dist2 = dx * dx + dy2;
            if dist2 > r_outer2 {
                continue;
            }
            // Coverage in the depth's own fixed point, `1 << DEPTH` = whole pixel (256 at 8 bits).
            let coverage: u32 = if dist2 <= r_inner2 {
                1 << P::DEPTH
            } else {
                (((r_outer2 - dist2) << P::DEPTH) / edge_range) as u32
            };
            let scaled_opacity = (fg_opacity * coverage) >> P::DEPTH;
            let idx = base + px;
            // The mask is bytes at every depth, so its `>> 8` stays.
            let final_opacity = match mask {
                Some(m) => (scaled_opacity * m.pixels[idx] as u32) >> 8,
                None => scaled_opacity,
            };
            let scaled_colour = colour_rgb.with_alpha(final_opacity);
            pixels[idx] = pixels[idx].under(scaled_colour, BlendMode::Normal);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pixel::{Argb8, Blend};

    #[test]
    fn pack_unpack_round_trip() {
        let cases = [
            (0, 0, 0, 0),
            (255, 255, 255, 255),
            (12, 34, 56, 78),
            (200, 100, 50, 200),
        ];
        for &(r, g, b, a) in &cases {
            let p = pack_argb(r, g, b, a);
            assert_eq!(unpack_argb(p), (r, g, b, a));
        }
    }

    #[test]
    fn pack_layout_stores_alpha_in_top_byte() {
        // α + darkness storage: α = 0x12 in the top byte, RGB stored as darkness (255 − channel). pack_argb(0xAB, 0xCD, 0xEF, 0x12) → α=0x12, dark=(0x54, 0x32, 0x10).
        assert_eq!(pack_argb(0xAB, 0xCD, 0xEF, 0x12), 0x12_54_32_10);
    }

    #[test]
    fn under_fully_transparent_top_yields_bottom_within_one_lsb() {
        // Canonical empty top (α=0, dark=0 → 0x00000000) over opaque bottom → result visible ≈ bottom with ≤1 LSB drift from the >>8 truncation.
        let top = pack_argb(255, 255, 255, 0);
        let bottom = pack_argb(100, 150, 200, 255);
        let result = top.under(bottom, BlendMode::Normal);
        let (r, g, b, _) = unpack_argb(result);
        assert!((r as i32 - 100).abs() <= 1, "r got {}", r);
        assert!((g as i32 - 150).abs() <= 1, "g got {}", g);
        assert!((b as i32 - 200).abs() <= 1, "b got {}", b);
    }

    #[test]
    fn under_opaque_top_returns_top_exact() {
        // top with α=0xFF (opaque) — early-out returns top unchanged regardless of bottom.
        let top = pack_argb(50, 80, 110, 255);
        let bottom = pack_argb(100, 150, 200, 255);
        let result = top.under(bottom, BlendMode::Normal);
        assert_eq!(result, top);
        let (r, g, b, _) = unpack_argb(result);
        assert_eq!((r, g, b), (50, 80, 110));
    }

    /// The blinkey is light in front of the field it sits in, at both depths: it goes into an empty accumulator first and the field lands under it, so over opaque black it brightens and stays opaque, over white it stays white (to a code), and with nothing under it it is a layer of its own, white at its α.
    /// Until 2026-11-07 it subtracted from the darkness already there: an empty buffer stayed empty.
    /// Something already opaque when the caret arrives (drawn in front of the textbox) stays in front of it, untouched.
    #[test]
    fn blinkey_is_light_in_front() {
        fn run<P: Pixel>() {
            let (w, h) = (24usize, 16usize);
            let white = P::from_g2t8(crate::theme::WHITE);
            let white_dark = white.channels();
            for (fill, name) in [(P::from_channels(P::ONE, [P::ONE; 3]), "black"), (white, "white"), (P::EMPTY, "empty")] {
                let mut buf = vec![P::EMPTY; w * h];
                let mut damage = crate::canvas::Damage::new();
                draw_blinkey(&mut crate::canvas::Canvas::new(&mut buf, w, h, &mut damage), 12, 0, h, true);
                for p in buf.iter_mut() {
                    *p = p.under_premult(fill, BlendMode::Normal);
                }
                assert!(buf.iter().any(|&p| p != fill), "{name}: the caret drew nothing");
                for p in buf {
                    let (a, d) = (p.alpha(), p.channels());
                    assert!(d.iter().all(|&c| c <= a), "{name}: {p:?} darkness past α");
                    match name {
                        "black" => assert_eq!(a, P::ONE, "{name}: {p:?}"),
                        "white" => assert!(a == P::ONE && (0..3).all(|c| d[c].abs_diff(white_dark[c]) <= 1), "{name}: {p:?}"),
                        // The caret's own colour, white, premultiplied: darkness = α × white's darkness ÷ ONE, to a code.
                        _ => assert!((0..3).all(|c| d[c].abs_diff(a * white_dark[c] / P::ONE) <= 1), "{name}: {p:?}"),
                    }
                }
            }
            let front = P::from_channels(P::ONE, [P::ONE; 3]);
            let mut buf = vec![front; w * h];
            let mut damage = crate::canvas::Damage::new();
            draw_blinkey(&mut crate::canvas::Canvas::new(&mut buf, w, h, &mut damage), 12, 0, h, true);
            assert!(buf.iter().all(|&p| p == front), "the caret came out in front of what was drawn before it");
        }
        run::<Argb8>();
        run::<crate::pixel::G2t16>();
    }

    #[test]
    fn stroke_rect_only_touches_edges() {
        // Buffer starts fully transparent (α=0, dark=0 → 0x00000000) — the canonical empty state for under-blend painting.
        let mut buf = vec![0u32; 10 * 10];
        let mut damage = crate::canvas::Damage::new();
        let mut canvas = crate::canvas::Canvas::new(&mut buf, 10, 10, &mut damage);
        stroke_rect(
            &mut canvas,
            2,
            2,
            6,
            6,
            1,
            pack_argb(255, 0, 0, 255),
            None,
            None,
        );
        // Interior of the rect — never touched, stays empty.
        assert_eq!(buf[5 * 10 + 5], 0);
        let (r, _, _, _) = unpack_argb(buf[2 * 10 + 2]);
        assert!(r > 240, "top-left stroke pixel r={}", r);
        // Outside the rect — untouched, stays empty.
        assert_eq!(buf[1 * 10 + 1], 0);
    }

    #[test]
    fn circle_filled_center_is_colour() {
        let mut buf = vec![0u32; 16 * 16];
        let mut damage = crate::canvas::Damage::new();
        let mut canvas = crate::canvas::Canvas::new(&mut buf, 16, 16, &mut damage);
        circle_filled(&mut canvas, 8, 8, 5, pack_argb(255, 0, 0, 255), None, None);
        let (r, g, b, _) = unpack_argb(buf[8 * 16 + 8]);
        assert!(
            r > 240 && g < 16 && b < 16,
            "center = ({}, {}, {})",
            r,
            g,
            b
        );
        // Corner outside the circle — untouched, stays empty.
        assert_eq!(buf[0], 0);
    }

    #[test]
    fn circle_filled_clips_partial_offscreen() {
        let mut buf = vec![0u32; 8 * 8];
        let mut damage = crate::canvas::Damage::new();
        let mut canvas = crate::canvas::Canvas::new(&mut buf, 8, 8, &mut damage);
        circle_filled(
            &mut canvas,
            -2,
            -2,
            4,
            pack_argb(255, 255, 255, 255),
            None,
            None,
        );
        let (r, _, _, _) = unpack_argb(buf[0]);
        assert!(r > 200, "buf[0] r={}", r);
    }

    #[test]
    fn under_half_top_blends_with_opaque_bottom() {
        // Half-α white top (α=128, visible white) over opaque black bottom. Porter-Duff over: 1 − (1−0.5)×1 = 1.0 α, visible ≈ 0.5×white + 0.5×black = mid-gray (~128 per channel).
        let top = pack_argb(255, 255, 255, 128);
        let bottom = pack_argb(0, 0, 0, 255);
        let result = top.under(bottom, BlendMode::Normal);
        let (r, g, b, _) = unpack_argb(result);
        assert!((r as i32 - 128).abs() <= 2, "r got {}", r);
        assert!((g as i32 - 128).abs() <= 2, "g got {}", g);
        assert!((b as i32 - 128).abs() <= 2, "b got {}", b);
    }

    #[test]
    fn fill_rect_full_buffer() {
        // Buffer starts EMPTY (α=0, dark=0). Paint opaque visible RGB(0x11,0x22,0x33) under it. Result: ~opaque colour (1-LSB drift per channel from the >>8 normalization).
        let mut buf = vec![0u32; 4 * 4];
        let mut damage = crate::canvas::Damage::new();
        let mut canvas = crate::canvas::Canvas::new(&mut buf, 4, 4, &mut damage);
        // Visible (0x11, 0x22, 0x33) with α=0xFF → α + darkness = α=0xFF, dark=(0xEE, 0xDD, 0xCC).
        fill_rect(
            &mut canvas,
            0,
            0,
            4,
            4,
            pack_argb(0x11, 0x22, 0x33, 0xFF),
            None,
            None,
        );
        for &p in &buf {
            assert_eq!(p >> 24, 0xFF, "pixel α should be 0xFF (opaque): {p:#x}");
            // Darkness of visible 0x11 is 0xEE; minus 1-LSB drift.
            assert!(((p >> 16) & 0xFF) >= 0xEC);
        }
    }

    #[test]
    fn fill_rect_partial() {
        let mut buf = vec![0u32; 4 * 4];
        let mut damage = crate::canvas::Damage::new();
        let mut canvas = crate::canvas::Canvas::new(&mut buf, 4, 4, &mut damage);
        fill_rect(
            &mut canvas,
            1,
            1,
            2,
            2,
            pack_argb(0xAA, 0xBB, 0xCC, 0xFF),
            None,
            None,
        );
        for y in 0..4usize {
            for x in 0..4usize {
                let p = buf[y * 4 + x];
                let inside = x >= 1 && x < 3 && y >= 1 && y < 3;
                if inside {
                    assert_eq!(
                        p >> 24,
                        0xFF,
                        "inside pixel ({x},{y}) should be opaque: {p:#x}"
                    );
                } else {
                    assert_eq!(p, 0, "outside pixel ({x},{y}) untouched, got {p:#x}");
                }
            }
        }
    }

    #[test]
    fn fill_rect_clips_negative_origin() {
        let mut buf = vec![0u32; 4 * 4];
        let mut damage = crate::canvas::Damage::new();
        let mut canvas = crate::canvas::Canvas::new(&mut buf, 4, 4, &mut damage);
        fill_rect(
            &mut canvas,
            -2,
            -2,
            4,
            4,
            pack_argb(0xFF, 0xFF, 0xFE, 0xFF),
            None,
            None,
        );
        for y in 0..4usize {
            for x in 0..4usize {
                let p = buf[y * 4 + x];
                let inside = x < 2 && y < 2;
                if inside {
                    assert_eq!(
                        p >> 24,
                        0xFF,
                        "inside pixel ({x},{y}) should be opaque: {p:#x}"
                    );
                } else {
                    assert_eq!(p, 0, "outside pixel ({x},{y}) untouched");
                }
            }
        }
    }

    #[test]
    fn fill_rect_fully_offscreen_is_noop() {
        let mut buf = vec![0u32; 4 * 4];
        let mut damage = crate::canvas::Damage::new();
        let mut canvas = crate::canvas::Canvas::new(&mut buf, 4, 4, &mut damage);
        fill_rect(
            &mut canvas,
            100,
            100,
            5,
            5,
            pack_argb(0, 0, 0, 0xFF),
            None,
            None,
        );
        assert!(buf.iter().all(|&p| p == 0));
        let mut damage2 = crate::canvas::Damage::new();
        let mut canvas2 = crate::canvas::Canvas::new(&mut buf, 4, 4, &mut damage2);
        fill_rect(
            &mut canvas2,
            -10,
            -10,
            5,
            5,
            pack_argb(0, 0, 0, 0xFF),
            None,
            None,
        );
        assert!(buf.iter().all(|&p| p == 0));
    }

    #[test]
    fn fill_rect_transparent_src_into_opaque_dst_is_noop() {
        // Dst is opaque (α=0xFF). Under doctrine: dst-opaque early-out fires for every pixel. Src never read.
        let mut buf = vec![pack_argb(50, 60, 70, 255); 4 * 4];
        let mut damage = crate::canvas::Damage::new();
        let mut canvas = crate::canvas::Canvas::new(&mut buf, 4, 4, &mut damage);
        fill_rect(&mut canvas, 0, 0, 4, 4, pack_argb(255, 0, 0, 0), None, None);
        // Buffer unchanged — every pixel was opaque dst, every under call early-out'd.
        assert!(buf.iter().all(|&p| p == pack_argb(50, 60, 70, 255)));
    }

    #[test]
    fn transform_identity_round_trip() {
        let p = Transform::IDENTITY.apply(3.0, 5.0);
        assert_eq!(p, (3.0, 5.0));
        assert!(Transform::IDENTITY.is_identity());
        let composed = Transform::IDENTITY.then(Transform::IDENTITY);
        assert!(composed.is_identity());
    }

    #[test]
    fn transform_rotate_quarter_turn_maps_x_to_y() {
        // 90° rotation: (1, 0) → (0, 1).
        let r = Transform::rotate(core::f32::consts::FRAC_PI_2);
        let (x, y) = r.apply(1.0, 0.0);
        assert!(x.abs() < 1e-6, "x = {}", x);
        assert!((y - 1.0).abs() < 1e-6, "y = {}", y);
    }

    #[test]
    fn transform_compose_translate_then_rotate() {
        // translate(1,0) then rotate(90°): point (0,0) → (1,0) → (0,1).
        let t =
            Transform::translate(1.0, 0.0).then(Transform::rotate(core::f32::consts::FRAC_PI_2));
        let (x, y) = t.apply(0.0, 0.0);
        assert!(x.abs() < 1e-6 && (y - 1.0).abs() < 1e-6);
    }

    #[test]
    fn transform_aabb_of_rotated_unit_square() {
        // Unit square rotated 45° → bbox is a 1.414×1.414 square centered at origin's diagonal.
        let r = Transform::rotate(core::f32::consts::FRAC_PI_4);
        let (min_x, min_y, max_x, max_y) = r.aabb_of_rect(1.0, 1.0);
        let w = max_x - min_x;
        let h = max_y - min_y;
        assert!((w - core::f32::consts::SQRT_2).abs() < 1e-5, "w = {}", w);
        assert!((h - core::f32::consts::SQRT_2).abs() < 1e-5, "h = {}", h);
    }

    #[test]
    fn quantize_rotation_landings_for_k8() {
        // 10 px font: ceil(π × 10) = 32 (already a multiple of 8). Cardinal angles must land on bins 0, 8, 16, 24.
        let n = 32u16;
        assert_eq!(quantize_rotation(0.0, 10.0, 8), 0);
        assert_eq!(quantize_rotation(core::f32::consts::FRAC_PI_2, 10.0, 8), 8);
        assert_eq!(quantize_rotation(core::f32::consts::PI, 10.0, 8), 16);
        assert_eq!(quantize_rotation(core::f32::consts::PI * 1.5, 10.0, 8), 24);
        // Octant: 45° → bin 4, 135° → 12, etc.
        assert_eq!(quantize_rotation(core::f32::consts::FRAC_PI_4, 10.0, 8), 4);
        // Wrap-around: 2π == 0.
        assert_eq!(quantize_rotation(core::f32::consts::TAU, 10.0, 8), 0);
        // Negative angles wrap correctly via rem_euclid.
        assert_eq!(
            quantize_rotation(-core::f32::consts::FRAC_PI_2, 10.0, 8),
            n - 8
        );
    }

    #[test]
    fn quantize_rotation_scales_with_font_size() {
        // Bigger font → more divisions.
        let small = {
            let raw = crate::math::ceil(core::f32::consts::TAU * 10.0 * 0.5) as u32;
            ((raw + 7) / 8) * 8
        };
        let big = {
            let raw = crate::math::ceil(core::f32::consts::TAU * 100.0 * 0.5) as u32;
            ((raw + 7) / 8) * 8
        };
        assert!(big > small);
        // 100 px font: ceil(π × 100) = 315, ceil to multiple of 8 = 320.
        assert_eq!(big, 320);
        // 10 px font: ceil(π × 10) = 32.
        assert_eq!(small, 32);
    }
}

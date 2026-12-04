//! The ferros display's working values from a fluor scratch buffer: the present the ferros host runs, at either pixel depth.
//! The display composes 16-bit surfaces (`Px` u64: R, G, B in bits 0, 16 and 32 as gamma 2 with white at 2¹⁴; bit 63 = see-through), so every depth's present ends in the same place: each channel's `g2t` code to `16384 × atanh(code / 2ⁿ)`, VSF's decode at the bucket's bottom (light = atanh(code / 2ⁿ)², and gamma 2 is its root).
//! A pixel's α composites it over black in darkness space: fluor's darkness is premultiplied (`under` deposits darkness × α, so darkness ≤ α), what is still transparent is white until something is put under it, and black under it adds darkness `top − α`; so the visible code is `α − darkness`. (Until 2026-11-07 the darkness was taken as straight, `(top − darkness) × α`, right only where α is whole: every translucent edge came out too bright.)
//! At 16 bits the display reads the pixels as fluor drew them (owner, 2026-10-29: fluor the one compositor, passed straight through): the window is shown with format `G2T16` (op 22's last byte) and the display decodes each pixel itself (ferros payloads/display `working`, the composite and table below), so the 16-bit present is a copy. The 8-bit present still converts here.

//! A display that bakes (ferros COMPOSITOR.md "Baked", 2026-11-12) takes a third format, `BAKED`, made by `Bake` from the display's op 65. Since 2026-12-04 (ferros COMPOSITOR.md "The present": every app renders working values, the display's present stage makes the panel's codes once a frame) fluor's own frames are never baked: they go in the depth's own format above. `Bake` stays for an app that writes its own frame baked (`FluorApp::present_baked`, `own_baked`: Lumis, Mahere) and for a layered window's layers; a display from 2026-12-04 answers op 65 with the identity (each channel's g2t code itself), so what they make is their working values passed thru. It goes once those apps show G2t16 themselves.

use crate::pixel::{Argb8, G2t16, Pixel};

/// The display's see-through bit: a pixel the window does not cover, so whatever is behind it shows.
pub const SEE_THROUGH: u64 = 1 << 63;

/// The surface format of pixels already in the panel's codes (ferros `window::BAKED`).
pub const BAKED: u8 = 2;

/// A pixel depth the ferros display can be fed: one scratch row into a row of the surface, in the format the window is shown with.
pub trait PanelPixel: Pixel {
    /// The surface format op 22 names (ferros `window::WORKING` 0, `window::G2T16` 1) when the display does not bake.
    const FORMAT: u8;
    /// A pixel this depth bakes from α 0 carries the see-through bit ([`SEE_THROUGH`]): what is behind it shows. At 8 bits a pixel bakes opaque (over black), so a layer of that depth would hide every layer behind it.
    const SEES_THROUGH: bool;
    /// `dst[i]` from `src[i]`; the slices are the same length.
    fn to_panel(src: &[Self], dst: &mut [u64]);
    /// `dst[i]` from `src[i]` baked (`BAKED`): each channel's code over black, α − darkness, its light by `bake`'s table, then the panel's matrix and code (`Bake::row`). The transparency in bits 49-62 (Q14), exactly the see-through bit where α is 0, as the display's own decode of a fluor surface has it.
    fn to_baked(src: &[Self], dst: &mut [u64], bake: &Bake);
}

/// Whether a frame must be drawn whole: the first, one the host asked for (back in front), or the first after the app started or stopped baking its own frame into the surface (`FluorApp::bakes_own`): while it baked, the scratch was neither cleared nor drawn, so its pixels outside a partial damage are stale, and the surface holds the app's frame rather than the scratch's (a scroll would move it as though it were); and since fluor's own frames are not baked (2026-12-04) the two are in different formats, so the first frame either way writes the whole surface in its own.
pub(crate) fn whole_frame(first: bool, asked: bool, baked_last: bool, bakes_now: bool) -> bool {
    first || asked || baked_last != bakes_now
}

/// The rects a `w × h` frame draws: the whole frame when it must be (`whole_frame`), else the app's own, cut at the frame.
/// The app naming none (`FluorApp::damage_rect`'s `None`: nothing changed since the last frame) draws nothing, as on the desktop host.
/// Until 2026-11-21 the ferros host drew the whole frame there, so every wake with nothing to show (a pong, a beacon, a history page that held nothing new) was a whole frame: about four a second on the Pro, screen off, nobody touching it.
pub(crate) fn frame_rects(forced: bool, app: Option<crate::canvas::DamageRects>, w: usize, h: usize) -> crate::canvas::DamageRects {
    let whole = crate::canvas::DamageRects::one(crate::canvas::PixelRect::new(0, 0, w, h));
    match (forced, app) {
        (true, _) => whole,
        (false, Some(d)) => d.cut(w, h),
        (false, None) => crate::canvas::DamageRects::EMPTY,
    }
}

/// The hit ids written at rest (ferros docs/HITMAP.md "The plane is the map, written at rest", owner 2026-11-28: "no hitmap needs drawn whilst a finger is down ... Same with glide to stop"): which of the display's two hit planes a frame writes, what it must draw to write it whole, and what each plane lags. Pure bookkeeping, kept apart from the ferros host's syscalls so it is tested on every host.
/// A frame writes ids into the plane not shown only at rest: no finger down and no scroll in the frame (a glide is a run of scroll frames with no finger down), unless they are wanted now (a second finger on a stale map, the display's ask). A frame that writes none claims into memory nobody reads, and what it changed is owed to both planes.
/// No id is ever copied: a plane catches up by being drawn, the frame that writes it drawing what it owes as well as the app's own damage, so each plane comes out as a whole frame's claims would leave it.
#[derive(Clone, Copy, Debug)]
pub(crate) struct HitRest {
    /// Per plane, the box of the frame where its ids lag the frame's pixels: frames that wrote no ids, and what the other plane's writes changed since its own last.
    pub(crate) owed: [crate::canvas::PixelRect; 2],
    /// The plane shown misses ids of a frame drawn since it was written: a down that lands now finds it stale.
    pub(crate) stale: bool,
}

impl HitRest {
    /// Two planes that hold nothing yet (the display clears them before it gives them): both owe the whole `w × h` frame, and the map is stale until the first frame at rest.
    pub(crate) fn new(w: usize, h: usize) -> Self {
        let whole = crate::canvas::PixelRect::new(0, 0, w, h);
        Self { owed: [whole; 2], stale: true }
    }

    /// The plane this frame writes ids into, `shown` being the one the display shows now: the other, when nothing moves in the frame (`fingers` down, a `scrolled` frame) or the ids are `wanted` now and it does not scroll (a plane that is two frames behind cannot be moved by a scroll: it is drawn instead, at the next frame that does not scroll); None for a frame that writes none.
    pub(crate) fn writes(&self, shown: usize, fingers: bool, scrolled: bool, wanted: bool) -> Option<usize> {
        (!scrolled && (!fingers || wanted)).then_some(1 - shown)
    }

    /// The rects the frame draws: the app's (`app`, cut at the `w × h` frame), and with a plane to write, what that plane owes as well, as one box with them (overlapping rects would be drawn twice).
    pub(crate) fn rects(&self, into: Option<usize>, app: crate::canvas::DamageRects, w: usize, h: usize) -> crate::canvas::DamageRects {
        match into {
            Some(b) if !self.owed[b].is_empty() => crate::canvas::DamageRects::one(app.bbox().union(self.owed[b])).cut(w, h),
            _ => app,
        }
    }

    /// The frame drawn: `app` the box of the app's own damage, `changed` everything its pixels changed (its rects, and a scroll's pane). A plane written is whole, and the other owes what the app changed; with none written both owe what changed, and the plane shown is stale.
    pub(crate) fn drawn(&mut self, into: Option<usize>, app: crate::canvas::PixelRect, changed: crate::canvas::PixelRect) {
        match into {
            Some(b) => {
                self.owed[b] = crate::canvas::PixelRect::empty();
                self.owed[1 - b] = self.owed[1 - b].union(app);
                self.stale = false;
            }
            None => {
                for o in self.owed.iter_mut() {
                    *o = o.union(changed);
                }
                self.stale = true;
            }
        }
    }
}

/// The app scale set while a window is behind: only the ru from before the first set is held, so the app hears the whole change once, in front, as one factor (the ferros host's `set_zoom` and `set_behind`).
#[derive(Default)]
pub(crate) struct OwedZoom {
    before: Option<crate::Coord>,
}

impl OwedZoom {
    /// A set behind, with the ru the viewport had before it: the first one's is kept, the later ones' are passed over.
    pub(crate) fn hold(&mut self, ru_before: crate::Coord) {
        self.before.get_or_insert(ru_before);
    }

    /// In front again: the factor from the ru before the first set behind to the ru now, once; None when nothing was set behind.
    pub(crate) fn take(&mut self, ru_now: crate::Coord) -> Option<crate::Coord> {
        self.before.take().map(|before| ru_now / before)
    }
}

/// The bake a ferros display's `BAKED` surface is made with (display op 65, ferros_sys `window::bake`): per channel of a working value v (VSF RGB, gamma 2, white at 1), the light l = tanh²(k·v); the panel's light p = m·l (its rows the panel's red, green and blue); its code p^g × 65472 in Q16, held at the field's ends. A fluor code c (g2t, light atanh(c / 2ⁿ)²) is the working value atanh(c / 2ⁿ), so its light is tanh²(k · atanh(c / 2¹⁶)): one table over every 16-bit code (an 8-bit code is its 16-bit `c × 2⁸`). The panel's part is the display's own NEON kernels (ferros payloads/display neon.rs `matrix8`, `code16`, odt.rs `odt_tables`), carried here: fluor does not depend on ferros.
#[cfg_attr(not(target_arch = "aarch64"), allow(dead_code))]
pub struct Bake {
    /// The display's generation of this bake: a brightness change moves it (the window's event `EV_BAKE`).
    pub generation: u32,
    pub k: f32,
    pub m: [[f32; 3]; 3],
    pub g: f32,
    /// Every 16-bit g2t code's light, f16 bits, the E peak at 2¹⁴.
    light: alloc::vec::Vec<u16>,
    /// The panel's tables (the display's `Odt` less its working-value light): the gains + K as f16 bits, and the code's per-exponent scale and per-mantissa nudge and slope.
    c0: [u16; 8],
    c1: [u16; 8],
    nudge_hi: [u8; 64],
    nudge_lo: [u8; 64],
    slope: [u8; 64],
    scale_hi: [u8; 32],
    scale_lo: [u8; 32],
}

/// f32 to f16 bits, rounded to nearest even; the subnormals and past the range as IEEE has them. Portable: built once a bake.
fn f16(x: f32) -> u16 {
    let b = x.to_bits();
    let sign = (b >> 16 & 0x8000) as u16;
    let e = (b >> 23 & 0xFF) as i32 - 127 + 15;
    let m = b & 0x7F_FFFF;
    if e >= 31 {
        return sign | 0x7C00;
    }
    if e <= 0 {
        // Subnormal (or zero): the mantissa with its hidden bit, shifted down, rounded.
        if e < -10 {
            return sign;
        }
        let m = m | 0x80_0000;
        let s = (14 - e) as u32;
        let r = (m >> s) + ((m >> (s - 1)) & 1);
        return sign | r as u16;
    }
    let r = (e as u32) << 10 | m >> 13;
    // Round to nearest, ties to even; a carry into the exponent is the next binade, exactly.
    let rest = m & 0x1FFF;
    let r = r + (rest > 0x1000 || (rest == 0x1000 && r & 1 == 1)) as u32;
    sign | r as u16
}

impl Bake {
    /// From the display's op 65 reply: [0][generation u32][k f32][m 9 × f32][g f32], little-endian. None for anything else (a display without the op answers otherwise).
    pub fn from_reply(r: &[u8]) -> Option<Bake> {
        if r.len() < 49 || r[0] != 0 {
            return None;
        }
        let f = |i: usize| f32::from_le_bytes([r[i], r[i + 1], r[i + 2], r[i + 3]]);
        Some(Bake::new(u32::from_le_bytes([r[1], r[2], r[3], r[4]]), f(5), core::array::from_fn(|i| core::array::from_fn(|j| f(9 + 4 * (3 * i + j)))), f(45)))
    }

    /// The tables for these parameters (about 65536 tanh and atanh: a few ms, once a bake).
    pub fn new(generation: u32, k: f32, m: [[f32; 3]; 3], g: f32) -> Bake {
        let light = (0..1u32 << 16)
            .map(|c| {
                let t = libm::tanh(k as f64 * libm::atanh(c as f64 * (1. / 65536.)));
                f16((t * t * 16384.) as f32)
            })
            .collect();
        let gains: [f32; 3] = core::array::from_fn(|r| m[r][0] + m[r][1] + m[r][2]);
        let kk = |r: usize, c: usize| m[r][c] - if r == c { gains[r] } else { 0. };
        let c0 = [gains[0], gains[1], gains[2], kk(0, 0), kk(0, 2), kk(1, 0), kk(1, 2), kk(2, 0)].map(f16);
        let c1 = [kk(2, 2), 0., 0., 0., 0., 0., 0., 0.].map(f16);
        let pow = |x: f32, p: f32| libm::exp2f(p * libm::log2f(x));
        let nudge = |i: usize| (pow(1. + i as f32 / 64., g) * 32768. + 0.5) as u32;
        let (mut nudge_hi, mut nudge_lo, mut slope) = ([0u8; 64], [0u8; 64], [0u8; 64]);
        for i in 0..64 {
            let n = nudge(i);
            nudge_hi[i] = (n >> 8) as u8;
            nudge_lo[i] = n as u8;
            slope[i] = (nudge(i + 1) - n) as u8;
        }
        let (mut scale_hi, mut scale_lo) = ([0u8; 32], [0u8; 32]);
        for e in 1..32 {
            let s = if e < 30 { (2. * 16368. * pow(2., (e as f32 - 29.) * g) + 0.5) as u32 } else { 65535 };
            scale_hi[e] = (s >> 8) as u8;
            scale_lo[e] = s as u8;
        }
        Bake { generation, k, m, g, light, c0, c1, nudge_hi, nudge_lo, slope, scale_hi, scale_lo }
    }

    /// `dst.len()` pixels, pixel i given by `px(i)` as its channels' 16-bit g2t codes over black (red first) and its fourth lane (bits 48-63): the light by the table, then the panel's matrix and code, 16 at a time.
    pub fn row(&self, px: impl Fn(usize) -> ([u16; 3], u16), dst: &mut [u64]) {
        let n = dst.len();
        let mut x = 0;
        while x < n {
            let k = (n - x).min(16);
            let (mut l, mut a) = ([0u16; 48], [0u16; 16]);
            for j in 0..k {
                let (c, a3) = px(x + j);
                l[j] = self.light[c[0] as usize];
                l[16 + j] = self.light[c[1] as usize];
                l[32 + j] = self.light[c[2] as usize];
                a[j] = a3;
            }
            let mut out = [0u64; 16];
            self.sixteen(&l, &a, &mut out);
            dst[x..x + k].copy_from_slice(&out[..k]);
            x += k;
        }
    }

    /// 16 pixels' lights (f16 bits: red, green, blue sixteen each) to baked pixels with their fourth lanes `a`.
    #[cfg(target_arch = "aarch64")]
    fn sixteen(&self, l: &[u16; 48], a: &[u16; 16], out: &mut [u64; 16]) {
        use core::arch::aarch64::*;
        unsafe {
            let v = |i: usize| vld1q_u16(l.as_ptr().add(8 * i));
            let (c0, c1) = (vld1q_u16(self.c0.as_ptr()), vld1q_u16(self.c1.as_ptr()));
            let (r0, g0, b0) = matrix8(c0, c1, v(0), v(2), v(4));
            let (r1, g1, b1) = matrix8(c0, c1, v(1), v(3), v(5));
            let t = Code {
                nudge_hi: vld1q_u8_x4(self.nudge_hi.as_ptr()),
                nudge_lo: vld1q_u8_x4(self.nudge_lo.as_ptr()),
                slope: vld1q_u8_x4(self.slope.as_ptr()),
                scale_hi: vld1q_u8_x2(self.scale_hi.as_ptr()),
                scale_lo: vld1q_u8_x2(self.scale_lo.as_ptr()),
            };
            let (cr, cg, cb) = (code16(&t, r0, r1), code16(&t, g0, g1), code16(&t, b0, b1));
            // ×4 into Q16, saturating: a light past the panel's peak (a colour beyond its primaries) codes past 16383, and is the top rather than a carry into a dark code (the display's `bake_store`).
            let q = |c: uint16x8_t| vqshlq_n_u16::<2>(c);
            vst4q_u16(out.as_mut_ptr() as *mut u16, uint16x8x4_t(q(cr.0), q(cg.0), q(cb.0), vld1q_u16(a.as_ptr())));
            vst4q_u16((out.as_mut_ptr() as *mut u16).add(32), uint16x8x4_t(q(cr.1), q(cg.1), q(cb.1), vld1q_u16(a.as_ptr().add(8))));
        }
    }

    /// The same in plain f32 where there is no NEON (the host's tests): the lights from their f16 bits, the matrix, the code p^g × 65472, the cast holding it at the field's ends.
    #[cfg(not(target_arch = "aarch64"))]
    fn sixteen(&self, l: &[u16; 48], a: &[u16; 16], out: &mut [u64; 16]) {
        let from16 = |h: u16| {
            let (s, e, m) = (h >> 15, (h >> 10 & 31) as i32, (h & 1023) as f32);
            let v = if e == 0 { m * libm::exp2f(-24.) } else { (1. + m / 1024.) * libm::exp2f((e - 15) as f32) };
            if s == 1 { -v } else { v }
        };
        for j in 0..16 {
            let lj = [from16(l[j]), from16(l[16 + j]), from16(l[32 + j])].map(|v| v * (1. / 16384.));
            let ch = |r: usize| {
                let p = self.m[r][0] * lj[0] + self.m[r][1] * lj[1] + self.m[r][2] * lj[2];
                // A negative light (outside the panel's gamut) has no power: NaN, which the cast makes 0, as the NEON tables do.
                (libm::exp2f(self.g * libm::log2f(p)) * 65472.) as u16 as u64
            };
            out[j] = ch(0) | ch(1) << 16 | ch(2) << 32 | (a[j] as u64) << 48;
        }
    }
}

/// The panel's code tables as registers (the display's `Odt`, its code part).
#[cfg(target_arch = "aarch64")]
struct Code {
    nudge_hi: core::arch::aarch64::uint8x16x4_t,
    nudge_lo: core::arch::aarch64::uint8x16x4_t,
    slope: core::arch::aarch64::uint8x16x4_t,
    scale_hi: core::arch::aarch64::uint8x16x2_t,
    scale_lo: core::arch::aarch64::uint8x16x2_t,
}

/// Eight pixels' light thru the panel's matrix as gains + K (f16, by asm: Rust's f16 is unstable): p = g∘l + K_R·(l_R − l_G) + K_B·(l_B − l_G). The display's `matrix8`.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn matrix8(c0: core::arch::aarch64::uint16x8_t, c1: core::arch::aarch64::uint16x8_t, lr: core::arch::aarch64::uint16x8_t, lg: core::arch::aarch64::uint16x8_t, lb: core::arch::aarch64::uint16x8_t) -> (core::arch::aarch64::uint16x8_t, core::arch::aarch64::uint16x8_t, core::arch::aarch64::uint16x8_t) {
    unsafe {
        let (pr, pg, pb);
        core::arch::asm!(
            "fsub {dr:v}.8h, {lr:v}.8h, {lg:v}.8h",
            "fsub {db:v}.8h, {lb:v}.8h, {lg:v}.8h",
            "fmul {pr:v}.8h, {lr:v}.8h, {c0:v}.h[0]",
            "fmul {pg:v}.8h, {lg:v}.8h, {c0:v}.h[1]",
            "fmul {pb:v}.8h, {lb:v}.8h, {c0:v}.h[2]",
            "fmla {pr:v}.8h, {dr:v}.8h, {c0:v}.h[3]",
            "fmla {pg:v}.8h, {dr:v}.8h, {c0:v}.h[5]",
            "fmla {pb:v}.8h, {dr:v}.8h, {c0:v}.h[7]",
            "fmla {pr:v}.8h, {db:v}.8h, {c0:v}.h[4]",
            "fmla {pg:v}.8h, {db:v}.8h, {c0:v}.h[6]",
            "fmla {pb:v}.8h, {db:v}.8h, {c1:v}.h[0]",
            lr = in(vreg) lr, lg = in(vreg) lg, lb = in(vreg) lb,
            c0 = in(vreg_low16) c0, c1 = in(vreg_low16) c1,
            dr = out(vreg) _, db = out(vreg) _,
            pr = out(vreg) pr, pg = out(vreg) pg, pb = out(vreg) pb,
            options(pure, nomem, nostack),
        );
        (pr, pg, pb)
    }
}

/// 16 panel lights (f16 bits, two halves) to their Q4 10-bit codes (the display's `code16`): the exponent picks the code at its octave's foot, the top six mantissa bits the nudge across the octave and its slope, interpolated on the low four; a negative light's sign puts its exponent index past the table, which answers 0.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn code16(o: &Code, a: core::arch::aarch64::uint16x8_t, b: core::arch::aarch64::uint16x8_t) -> (core::arch::aarch64::uint16x8_t, core::arch::aarch64::uint16x8_t) {
    use core::arch::aarch64::*;
    unsafe {
        let (a8, b8) = (vreinterpretq_u8_u16(a), vreinterpretq_u8_u16(b));
        let (hi, lo) = (vuzp2q_u8(a8, b8), vuzp1q_u8(a8, b8));
        let e = vshrq_n_u8::<2>(hi);
        let m6 = vandq_u8(vsliq_n_u8::<4>(vshrq_n_u8::<4>(lo), hi), vdupq_n_u8(63));
        let m4 = vandq_u8(lo, vdupq_n_u8(15));
        let (nh, nl, sl) = (vqtbl4q_u8(o.nudge_hi, m6), vqtbl4q_u8(o.nudge_lo, m6), vqtbl4q_u8(o.slope, m6));
        let (sh, sl2) = (vqtbl2q_u8(o.scale_hi, e), vqtbl2q_u8(o.scale_lo, e));
        let f0 = vrsraq_n_u16::<4>(vreinterpretq_u16_u8(vzip1q_u8(nl, nh)), vmull_u8(vget_low_u8(sl), vget_low_u8(m4)));
        let f1 = vrsraq_n_u16::<4>(vreinterpretq_u16_u8(vzip2q_u8(nl, nh)), vmull_high_u8(sl, m4));
        let (s0, s1) = (vreinterpretq_u16_u8(vzip1q_u8(sl2, sh)), vreinterpretq_u16_u8(vzip2q_u8(sl2, sh)));
        let c = |f: uint16x8_t, s: uint16x8_t| vrshrn_high_n_u32::<16>(vrshrn_n_u32::<16>(vmull_u16(vget_low_u16(f), vget_low_u16(s))), vmull_high_u16(f, s));
        (c(f0, s0), c(f1, s1))
    }
}

/// 8-bit `g2t` code to the display's gamma-2 Q14 working value: `16384 × atanh(c / 256)`.
fn q14_from_g2t8() -> &'static [u16; 256] {
    static TABLE: std::sync::OnceLock<[u16; 256]> = std::sync::OnceLock::new();
    TABLE.get_or_init(|| {
        let mut t = [0u16; 256];
        for (c, v) in t.iter_mut().enumerate() {
            *v = (16384.0 * libm::atanhf(c as f32 / 256.0) + 0.5) as u16;
        }
        t
    })
}

impl PanelPixel for Argb8 {
    const FORMAT: u8 = 0;
    const SEES_THROUGH: bool = false;
    /// The 8-bit present: the visible code over black, `α − darkness` (no subtraction can underflow: fluor's own buffer, where `under` keeps darkness ≤ α), thru the 256-entry table. A transparent pixel is black (no see-through bit at this depth).
    fn to_panel(src: &[Self], dst: &mut [u64]) {
        let lut = q14_from_g2t8();
        for (d, &px) in dst.iter_mut().zip(src.iter()) {
            let a = px.alpha();
            let [r, g, b] = px.channels().map(|c| a - c);
            *d = lut[r as usize] as u64 | (lut[g as usize] as u64) << 16 | (lut[b as usize] as u64) << 32;
        }
    }
    /// Baked: the visible code over black as `to_panel` has it, at its 16-bit code (`c × 2⁸`, the same light); opaque, as at this depth always.
    fn to_baked(src: &[Self], dst: &mut [u64], bake: &Bake) {
        bake.row(
            |i| {
                let px = src[i];
                let a = px.alpha();
                (px.channels().map(|c| ((a - c) << 8) as u16), 0)
            },
            dst,
        );
    }
}

impl PanelPixel for G2t16 {
    const FORMAT: u8 = 1;
    const SEES_THROUGH: bool = true;
    /// The pixels as drawn: the display decodes them (`G2T16`).
    fn to_panel(src: &[Self], dst: &mut [u64]) {
        dst.copy_from_slice(src);
    }
    /// Baked: each channel's code over black, α − darkness (no subtraction can underflow: fluor's own buffer, where `under` keeps darkness ≤ α); the transparency (16384 − α / 4) in bits 49-62, which where α is 0 is exactly the see-through bit.
    fn to_baked(src: &[Self], dst: &mut [u64], bake: &Bake) {
        bake.row(
            |i| {
                let px = src[i];
                let a = px.alpha();
                (px.channels().map(|c| (a - c) as u16), ((16384 - (a >> 2)) << 1) as u16)
            },
            dst,
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The hit planes written at rest (`HitRest`) come out whole with no copy: after every frame that writes ids the plane it names holds exactly what the frame's ids are, through frames with a finger down, scroll frames (a glide), ids wanted with fingers down, and the frames at rest between them; and no frame writes ids while it scrolls, or while a finger is down unless they are wanted.
    /// The frame's ids change only where its pixels do (the app's rects and a scroll's pane), as the claims follow the pixels.
    #[test]
    fn hit_planes_written_at_rest_are_whole() {
        use crate::canvas::{DamageRects, PixelRect};
        let (w, h) = (16usize, 12usize);
        let mut seed = 0x2545_F491_4F6C_DD1Du64;
        let mut next = move |n: usize| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed % n as u64) as usize
        };
        let mut truth = alloc::vec![0u16; w * h];
        let mut planes = [alloc::vec![0u16; w * h], alloc::vec![0u16; w * h]];
        let mut shown = 0usize;
        let mut rest = HitRest::new(w, h);
        let (mut written, mut skipped) = (0, 0);
        for t in 1..(1u16 << 11) {
            let fingers = next(3) == 0;
            let wanted = next(8) == 0;
            // The app's damage: a random rect, or none (a pass with nothing of the app's, where only owed ids can make a frame).
            let app = if next(4) == 0 {
                PixelRect::empty()
            } else {
                let (x0, y0) = (next(w), next(h));
                PixelRect::new(x0, y0, x0 + 1 + next(w - x0), y0 + 1 + next(h - y0))
            };
            let scrolled = !app.is_empty() && next(3) == 0;
            let pane = if scrolled { PixelRect::new(0, 2, w, h - 2) } else { PixelRect::empty() };
            // As the ferros host's draw: a pass draws when the app is dirty, or ids are owed at rest or wanted.
            if app.is_empty() && !(rest.stale && (!fingers || wanted)) {
                skipped += 1;
                continue;
            }
            let into = rest.writes(shown, fingers, scrolled, wanted);
            assert!(into.is_none() || (!scrolled && (!fingers || wanted)), "ids written while moving at frame {t}");
            let rects = rest.rects(into, DamageRects::one(app), w, h);
            if rects.as_slice().is_empty() {
                skipped += 1;
                continue;
            }
            // The frame's ids change where its pixels do: the app's rect and the scrolled pane.
            let moved = app.union(pane);
            for y in moved.y0..moved.y1 {
                truth[y * w + moved.x0..y * w + moved.x1].fill(t);
            }
            let changed = rects.bbox().union(pane);
            // The frame's claims: cleared over its rects, then claimed there, into the plane it writes (or into memory nobody reads).
            if let Some(b) = into {
                for r in rects.as_slice() {
                    for y in r.y0..r.y1 {
                        for x in r.x0..r.x1 {
                            planes[b][y * w + x] = truth[y * w + x];
                        }
                    }
                }
            }
            rest.drawn(into, app, changed);
            if let Some(b) = into {
                shown = b;
                written += 1;
                assert_eq!(planes[shown], truth, "the plane written at frame {t} is not whole");
            }
            if !rest.stale {
                assert_eq!(planes[shown], truth, "the plane shown at frame {t} is said current but is not");
            }
        }
        assert!(written > 1 << 6 && skipped > 1 << 4, "the walk took too few of each kind: {written} written, {skipped} skipped");
    }

    /// 16-bit `g2t` code to the display's gamma-2 Q14 working value: `16384 × atanh(c / 65536)`, every code, 128 KiB built once: the display's own `G2T16_Q14`, kept here as the reference its decode is held to.
    /// The display's channel stops at 65535 (4.0, 16× white light); codes above `tanh(4) × 2¹⁶` (65 457 up, 22× to 34.7× white) saturate there.
    fn q14_from_g2t16() -> &'static [u16] {
        static TABLE: std::sync::OnceLock<alloc::vec::Vec<u16>> = std::sync::OnceLock::new();
        TABLE.get_or_init(|| {
            (0..1u32 << 16)
                .map(|c| {
                    let v = 16384.0 * libm::atanh(c as f64 / 65536.0) + 0.5;
                    // WHY/PROOF: the display's channel is 16 bits (4.0); the top 79 codes decode past it (atanh(65535/65536) × 2¹⁴ ≈ 90 850), and the `as u16` cast would saturate them anyway — the min names the ceiling the plan set ("saturating at the surface's 4.0") instead of leaving it to the cast.
                    v.min(65535.) as u16
                })
                .collect()
        })
    }

    /// The display's decode of a G2t16 pixel (ferros payloads/display `working`), the contract a G2T16 window is shown under: each channel's visible code over black, α less its (premultiplied) darkness, thru the table, and α 0 see-through.
    fn display_working(p: G2t16) -> u64 {
        let (lut, a) = (q14_from_g2t16(), p.alpha());
        if a == 0 {
            return SEE_THROUGH;
        }
        let [r, g, b] = p.channels().map(|c| a - c);
        lut[r as usize] as u64 | (lut[g as usize] as u64) << 16 | (lut[b as usize] as u64) << 32
    }

    /// The 16-bit table is the 8-bit one at every 8-bit code's own 16-bit code (`c × 2⁸`, the same light), and rises to the display's ceiling.
    #[test]
    fn the_tables_agree_on_the_same_light() {
        let (t8, t16) = (q14_from_g2t8(), q14_from_g2t16());
        for c in 0..256usize {
            assert!(t16[c << 8].abs_diff(t8[c]) <= 1, "code {c}: {} vs {}", t16[c << 8], t8[c]);
        }
        assert_eq!(t16[0], 0);
        assert_eq!(t16[0xFFFF], 0xFFFF);
        assert!(t16.windows(2).all(|w| w[0] <= w[1]), "monotone");
        // Diffuse white (light 1) is code 194.97 of 256: its bucket's bottom decodes to atanh(194/256) = 0.9915, just under 2¹⁴, at both depths, and the 16-bit code for light 1 itself (tanh(1) × 2¹⁶ = 49912) is 2¹⁴ to the step.
        assert_eq!(t16[194 << 8], t8[194]);
        assert!(t16[49912].abs_diff(16384) <= 1, "{}", t16[49912]);
    }

    /// A translucent pixel decodes as its light over black: black laid at half α by `under` stays black (the straight-darkness decode showed it as a grey of code 2¹⁴), and white at half α is half of white's code.
    #[test]
    fn translucent_decodes_over_black() {
        use crate::pixel::{Blend, BlendMode};
        let half = 1 << 15;
        let black = G2t16::EMPTY.under(u64::MAX.with_alpha(half), BlendMode::Normal);
        assert_eq!(display_working(black) & 0xFFFF, q14_from_g2t16()[1] as u64);
        let white = G2t16::EMPTY.under(G2t16::OPAQUE.with_alpha(half), BlendMode::Normal);
        assert_eq!(display_working(white) & 0xFFFF, q14_from_g2t16()[half as usize] as u64);
    }

    /// The same opaque colour reaches the display alike at both depths (the 8-bit present against the display's 16-bit decode), and an empty 16-bit pixel is see-through.
    #[test]
    fn both_depths_present_alike() {
        let colours: [u32; 4] = [crate::theme::WHITE, crate::theme::BUTTON_FILL, crate::theme::TEXTBOX_SELECTION_BG, 0xFF00_0000];
        for c in colours {
            let (mut d8, mut d16) = ([0u64; 1], [0u64; 1]);
            Argb8::to_panel(&[c], &mut d8);
            d16[0] = display_working(G2t16::from_g2t8(c));
            for sh in [0, 16, 32] {
                let (v8, v16) = ((d8[0] >> sh) & 0xFFFF, (d16[0] >> sh) & 0xFFFF);
                assert!(v8.abs_diff(v16) <= 1, "{c:08x} channel at {sh}: {v8} vs {v16}");
            }
        }
        assert_eq!(display_working(G2t16::EMPTY), SEE_THROUGH);
        // And the 16-bit present hands the pixels over as drawn.
        let mut d = [0u64; 1];
        G2t16::to_panel(&[G2t16::from_g2t8(colours[1])], &mut d);
        assert_eq!(d[0], G2t16::from_g2t8(colours[1]));
    }

    /// husky's ODT (ferros payloads/display odt.rs `ODT_HUSKY`) and its gamma, at a white about a ninth of the E peak (k as the display has it there).
    fn husky_bake() -> Bake {
        let m = [[1.359550, -0.372458, 0.012909], [-0.098444, 0.863965, -0.026116], [0.001826, -0.001101, 0.816481]];
        Bake::new(7, libm::atanhf(libm::sqrtf(0.113)), m, 1. / 2.19)
    }

    /// The bake's code for a g2t code over black, worked out whole in f64: l = tanh²(k · atanh(c / 2¹⁶)), p = m · l, p^g × 65472.
    fn baked_f64(b: &Bake, c: [u16; 3]) -> [f64; 3] {
        let l = c.map(|c| libm::tanh(b.k as f64 * libm::atanh(c as f64 / 65536.)).powi(2));
        core::array::from_fn(|r| {
            let p: f64 = (0..3).map(|j| b.m[r][j] as f64 * l[j]).sum();
            if p > 0. { p.powf(b.g as f64) * 65472. } else { 0. }
        })
    }

    /// Opaque pixels bake to their formula within a few hundredths of a code of the 8-bit link (16 of 65536; the table is f16), black to black, at both depths alike.
    #[test]
    fn bake_matches_its_formula() {
        let b = husky_bake();
        let cases: [[u16; 3]; 6] = [[0, 0, 0], [49912, 49912, 49912], [65280, 0, 0], [0, 65280, 0], [12800, 25600, 51200], [256, 512, 1024]];
        for c in cases {
            let px = G2t16::from_channels(65535, c.map(|v| 65535 - v as u32));
            let mut d = [0u64; 1];
            G2t16::to_baked(&[px], &mut d, &b);
            let want = baked_f64(&b, c);
            for (ch, w) in want.iter().enumerate() {
                let got = (d[0] >> (16 * ch) & 0xFFFF) as f64;
                assert!((got - w.min(65535.)).abs() <= 16. + w * (1. / 512.), "{c:?} channel {ch}: {got} vs {w}");
            }
            // The transparency of an opaque pixel: one Q14 step (α is 65535, 16384 − 16383).
            assert_eq!(d[0] >> 48, 2, "{c:?}");
        }
        let mut z = [0u64; 1];
        G2t16::to_baked(&[G2t16::from_channels(65535, [65535; 3])], &mut z, &b);
        assert_eq!(z[0] & 0xFFFF_FFFF_FFFF, 0, "black");
    }

    /// An empty 16-bit pixel bakes to exactly the see-through bit, with no light; an 8-bit pixel bakes as its 16-bit code would.
    #[test]
    fn bake_see_through_and_depths() {
        let b = husky_bake();
        let mut d = [0u64; 1];
        G2t16::to_baked(&[G2t16::EMPTY], &mut d, &b);
        assert_eq!(d[0], SEE_THROUGH);
        for c in [crate::theme::WHITE, crate::theme::BUTTON_FILL, crate::theme::TEXTBOX_SELECTION_BG] {
            let (mut d8, mut d16) = ([0u64; 1], [0u64; 1]);
            Argb8::to_baked(&[c], &mut d8, &b);
            G2t16::to_baked(&[G2t16::from_g2t8(c)], &mut d16, &b);
            for sh in [0, 16, 32] {
                let (v8, v16) = ((d8[0] >> sh) & 0xFFFF, (d16[0] >> sh) & 0xFFFF);
                assert!(v8.abs_diff(v16) <= 64, "{c:08x} channel at {sh}: {v8} vs {v16}");
            }
        }
    }

    /// The display's op 65 reply round trips.
    #[test]
    fn bake_from_reply() {
        let b = husky_bake();
        let mut r = [0u8; 49];
        r[1..5].copy_from_slice(&b.generation.to_le_bytes());
        r[5..9].copy_from_slice(&b.k.to_le_bytes());
        for (i, v) in b.m.iter().flatten().enumerate() {
            r[9 + 4 * i..13 + 4 * i].copy_from_slice(&v.to_le_bytes());
        }
        r[45..49].copy_from_slice(&b.g.to_le_bytes());
        let c = Bake::from_reply(&r).expect("a reply");
        assert_eq!((c.generation, c.k, c.m, c.g), (b.generation, b.k, b.m, b.g));
        r[0] = 1;
        assert!(Bake::from_reply(&r).is_none());
    }

    /// The portable f16 against known bit patterns: 1, 2^14, the smallest normal, a subnormal, past the range.
    #[test]
    fn f16_bits() {
        assert_eq!(f16(1.), 0x3C00);
        assert_eq!(f16(16384.), 0x7400);
        assert_eq!(f16(libm::exp2f(-14.)), 0x0400);
        assert_eq!(f16(libm::exp2f(-24.)), 0x0001);
        assert_eq!(f16(1e9), 0x7C00);
        assert_eq!(f16(0.), 0);
    }

    /// An app that bakes its own opaque frame (`FluorApp::present_baked`) hands `Bake::row` each pixel's codes over black and the opaque lane (2: the transparency 16384 − 65535 / 4, shifted to bits 49-62): exactly what the host's bake of the same frame as opaque G2t16 pixels gives, every code and lane bit for bit.
    #[test]
    fn baking_codes_equals_baking_the_opaque_frame() {
        let bake = Bake::new(1, 1.25, [[0.9, 0.08, 0.02], [0.05, 0.9, 0.05], [0.01, 0.07, 0.92]], 1. / 2.19);
        let mut seed = 0x9E37_79B9_7F4A_7C15u64;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        // Odd lengths: the 16-pixel blocks' tail too.
        for n in [1usize, 15, 16, 17, 333] {
            let codes: alloc::vec::Vec<[u16; 3]> = (0..n).map(|_| [next() as u16, next() as u16, next() as u16]).collect();
            let frame: alloc::vec::Vec<G2t16> = codes.iter().map(|c| G2t16::from_channels(G2t16::ONE, c.map(|c| G2t16::ONE - c as u32))).collect();
            let (mut host, mut app) = (alloc::vec![0u64; n], alloc::vec![0u64; n]);
            G2t16::to_baked(&frame, &mut host, &bake);
            bake.row(|i| (codes[i], 2), &mut app);
            assert_eq!(host, app, "{n} pixels");
        }
    }

    /// The frame after an app stops baking its own frame is drawn whole; so are the first and one the host asks for; otherwise the app's damage stands.
    #[test]
    fn the_first_frame_after_the_app_baked_is_whole() {
        assert!(whole_frame(true, false, false, false));
        assert!(whole_frame(false, true, false, false));
        assert!(whole_frame(false, false, true, false), "baking stopped: the scratch is stale");
        assert!(!whole_frame(false, false, true, true), "still baking: the app writes its own damage");
        assert!(whole_frame(false, false, false, true), "baking starts: the surface holds the scratch's own format, so the first baked frame is whole");
        assert!(!whole_frame(false, false, false, false));
    }

    /// A wake whose app names no damage draws nothing; a forced frame is whole whatever the app says; the app's own rects are cut at the frame.
    #[test]
    fn a_wake_with_nothing_changed_draws_nothing() {
        use crate::canvas::{DamageRects, PixelRect};
        let (w, h) = (1 << 7, 1 << 6);
        assert!(frame_rects(false, None, w, h).as_slice().is_empty(), "nothing changed: no frame");
        assert_eq!(frame_rects(true, None, w, h).bbox(), PixelRect::new(0, 0, w, h));
        let ring = PixelRect::new(1 << 3, 1 << 3, 1 << 4, 1 << 4);
        assert_eq!(frame_rects(true, Some(DamageRects::one(ring)), w, h).bbox(), PixelRect::new(0, 0, w, h), "forced wins over the app's rects");
        assert_eq!(frame_rects(false, Some(DamageRects::one(ring)), w, h).as_slice(), &[ring]);
        let over = PixelRect::new(w - 1, h - 1, w + (1 << 3), h + (1 << 3));
        assert_eq!(frame_rects(false, Some(DamageRects::one(over)), w, h).as_slice(), &[PixelRect::new(w - 1, h - 1, w, h)]);
    }

    /// Scale steps set behind are held as one change: in front, the app hears the factor from the scale before the first step to the last, once, and nothing when no step came.
    #[test]
    fn a_scale_set_behind_reaches_the_app_once_in_front() {
        let mut owed = OwedZoom::default();
        assert_eq!(owed.take(1.), None, "nothing set behind: nothing to tell");
        let steps = [1., 1.25, 1.5, 2.];
        for w in steps.windows(2) {
            owed.hold(w[0]);
        }
        assert_eq!(owed.take(*steps.last().unwrap()), Some(2.), "the first step's ru to the last's");
        assert_eq!(owed.take(2.), None, "told once");
    }
}

#![cfg_attr(not(feature = "std"), no_std)]
//! Fluor — first-principles GUI compositor library.
//!
//! Named for fluorite (the mineral that gave us "fluorescence" — glows on a band nothing else occupies) and *fluere* (Latin: to flow — "liquid stone"). Hard substrate of chrome + paint shared across consumers, fluid center-origin coordinates that scale with the viewport.
//!
//! Every mainstream layout system is pixel-anchored: Android `dp`, CSS `px`, WPF DIPs, iOS `pt`, Flutter `dp` — all scale factors on a fixed physical reference. Even CSS `vmin` (the closest "viewport-relative" unit) uses `min(w, h)` and inherits a discontinuity at the diagonal. Fluor uses **harmonic-mean span** `2wh/(w+h)` as its scaling base, with the origin at the viewport center and `+y` down. That combination — center-origin + harmonic-mean unit + default convention (not opt-in) — appears to be unoccupied territory among compositors and toolkits.
//!
//! Built to deduplicate the chrome / paint code currently duplicated across photon, rhe, and mandelbrot-exploder, and to be the eventual compositor for ferros.
//!
//! Compositing is front to back thru one kernel, [`pixel::Blend::under`], over α + darkness pixels at two depths ([`pixel::Pixel`]: [`pixel::Argb8`] at 8 bits a field, [`pixel::G2t16`] at 16); every kernel, [`Group`], the widgets and the chrome are generic over the depth, 8-bit unless named.
//!
//! Hosts are features, none of them a default: `host-winit` (Linux, Windows, macOS), `host-android`, `host-ferros`. An app implements `host::app::FluorApp` once and the host in use drives it. Without `std` the crate is `no_std` with `alloc`. `text` (default) brings the text renderer and the widgets.

extern crate alloc;

pub mod canvas;
pub mod coord;
pub mod event;
pub mod geom;
pub mod group;
pub mod host;
pub mod layout;
pub(crate) mod math;
pub mod paint;
pub(crate) mod par;
pub mod pixel;
pub mod region;
#[cfg(feature = "simd")]
pub(crate) mod simd;
pub mod stack;
pub mod theme;

// Golden scenes hashed byte for byte, the bar the pixel-depth refactor holds to; x86_64 only because the recorded values take some AA from rsqrtss (see the module).
#[cfg(all(test, target_arch = "x86_64"))]
mod golden;

// The source gate: the 8-bit pixel layout written by hand stays in the files that are 8-bit on purpose.
#[cfg(all(test, feature = "std"))]
mod gate;

#[cfg(feature = "text")]
pub mod text;
#[cfg(feature = "text")]
pub mod packs;

// Widgets (Textbox, Button) speak fluor-native event types ([`crate::event`]) and so compile on every host with `text` enabled. Whichever host is driving (host-winit on desktop, host-android on Android) translates platform input to fluor events at the boundary.
#[cfg(feature = "text")]
pub mod widgets;

// The hit map front to back with the pixels: every overlap's click goes to the frontmost.
#[cfg(all(test, feature = "text"))]
mod hit_order;

pub use coord::Coord;
pub use geom::Viewport;
pub use group::Group;
pub use paint::BlendMode;
pub use pixel::Argb8;
pub use region::Region;

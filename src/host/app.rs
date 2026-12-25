//! `FluorApp` trait + entry point for consumer-driven desktop apps.
//!
//! Consumers implement [`FluorApp`] and pass the impl to [`run_app`]. The host opens a window, runs the event loop, presents the buffer, and dispatches events thru the trait. All visible content (chrome, widgets, panes) is the consumer's responsibility — the host owns no domain state.
//!
//! Compose [`super::chrome_widget::DefaultChrome`] for the borderless window frame, [`crate::widgets::Textbox`] / [`crate::widgets::BlinkTimer`] for the textbox + blinking-cursor pattern, [`crate::Group`] for sub-viewport composite caching. The [`Context`] struct exposes the host's shared resources (viewport, text renderer, window handle, modifier state) to the consumer for the duration of each callback.
//!
//! The desktop entry point is [`run_app`] (feature `host-winit`); the Android and ferros hosts have their own shells (`host::android`, `host::ferros`) driving the same trait.

use super::WindowHandle;
use crate::coord::Coord;
use crate::event::{CursorIcon as FCursorIcon, Event as FEvent, ModifiersState as FModifiersState};
use crate::geom::Viewport;
use crate::text::TextRenderer;
use std::time::Instant;
#[cfg(feature = "host-winit")]
use crate::paint::Finalize;
#[cfg(feature = "host-winit")]
use crate::pixel::Pixel;
// FluorApp::set_event_proxy takes a fluor-native `Arc<dyn WakeSender<Self::UserEvent>>`. Concrete winit machinery (ApplicationHandler, EventLoop, EventLoopProxy, WindowAttributes, etc.) only enters via the desktop_shell sub-module below, behind the host-winit feature gate.

#[cfg(feature = "host-winit")]
use super::chrome::ResizeEdge;
#[cfg(feature = "host-winit")]
use super::winit_compat;
#[cfg(feature = "host-winit")]
use std::sync::Arc;
#[cfg(feature = "host-winit")]
use winit::application::ApplicationHandler;
#[cfg(feature = "host-winit")]
use winit::error::EventLoopError;
#[cfg(feature = "host-winit")]
use winit::event::{ElementState, MouseButton, MouseScrollDelta, WindowEvent};
#[cfg(feature = "host-winit")]
use winit::event_loop::{ActiveEventLoop, EventLoop};
#[cfg(feature = "host-winit")]
use winit::keyboard::ModifiersState;
#[cfg(feature = "host-winit")]
use winit::window::{Window, WindowAttributes, WindowId};

/// X11-only XShape helpers — direct XCB calls that winit doesn't expose. Currently houses [`x11_atomic::set_input_region`] (window-shape input clipping) and [`x11_atomic::set_bounding_region`] (the window's silhouette as the paint shape when no compositor runs); historically also held an atomic-geometry helper that's gone now. The `x11_atomic` name is retained because the (single) remaining helper still operates on an XCB connection independent of winit's, which is the property the name actually tracks.
#[cfg(all(feature = "host-winit", target_os = "linux"))]
mod x11_atomic {
    use std::sync::OnceLock;
    use winit::raw_window_handle::{HasWindowHandle, RawWindowHandle};
    use x11rb::connection::Connection;
    use x11rb::rust_connection::RustConnection;

    /// Lazily-opened XCB connection, shared across all atomic-geometry calls. Independent of the connection winit holds internally (which we can't access) — the X server doesn't care which client sends the ConfigureRequest as long as we name the right window ID.
    fn conn() -> Option<&'static RustConnection> {
        static CONN: OnceLock<Option<RustConnection>> = OnceLock::new();
        CONN.get_or_init(|| x11rb::connect(None).ok().map(|(c, _screen)| c))
            .as_ref()
    }

    /// The pointer's ROOT-screen position (X11 only): where the operator actually is, which the monitor list cannot tell us when the operator sits on a capture-only virtual display (a remote-desktop vmon beyond every xrandr output, 2026-09-10).
    pub fn global_pointer() -> Option<(i32, i32)> {
        use x11rb::protocol::xproto::ConnectionExt as _;
        let c = conn()?;
        let root = c.setup().roots.first()?.root;
        let r = c.query_pointer(root).ok()?.reply().ok()?;
        Some((r.root_x as i32, r.root_y as i32))
    }

    /// Restrict the window's INPUT region to the given screen-space rectangle. Clicks outside this rect pass thru to whatever window is behind us. Used by the fullscreen-compositor architecture: our OS surface covers the whole screen but the visible window is just a sub-rect, so we tell X11 "I'm only hittable inside that sub-rect" — the rest is mouse-transparent. Call once per `window_rect` change (initial creation, drag-to-move, resize-drag, monitor change).
    ///
    /// The rect is in window-relative coordinates (= surface-local coords when the OS window is fullscreen at its monitor's origin). Negative offsets get clamped to 0 since XShape rectangles must be unsigned. A zero `w` or `h` sends an EMPTY rectangle list, which makes the window fully click-thru — X11's SET with no rectangles yields an empty input region. Returns `true` if the call was sent successfully, `false` if the window isn't X11 or the connection failed.
    pub fn set_input_region(
        window: &winit::window::Window,
        x: i32,
        y: i32,
        w: u32,
        h: u32,
    ) -> bool {
        use x11rb::protocol::shape::{ConnectionExt as _, SK, SO};
        use x11rb::protocol::xproto::{ClipOrdering, Rectangle};

        let Ok(handle) = window.window_handle() else {
            return false;
        };
        let xid = match handle.as_raw() {
            RawWindowHandle::Xcb(h) => h.window.get(),
            RawWindowHandle::Xlib(h) => h.window as u32,
            _ => return false,
        };
        let Some(conn) = conn() else {
            return false;
        };
        // Empty rect → empty rectangle list → the whole window is mouse-transparent (used when the visible window doesn't intersect this surface at all).
        let rect = Rectangle {
            // WHY/PROOF: the window rect is the OS window's, and XShape's rectangle carries i16 / u16 fields — an off-screen or giant window would wrap the cast into a wrong input region.
            x: x.max(0).min(i16::MAX as i32) as i16,
            y: y.max(0).min(i16::MAX as i32) as i16,
            width: w.min(u16::MAX as u32) as u16,
            height: h.min(u16::MAX as u32) as u16,
        };
        let rects: &[Rectangle] = if w == 0 || h == 0 {
            &[]
        } else {
            std::slice::from_ref(&rect)
        };
        if conn
            .shape_rectangles(SO::SET, SK::INPUT, ClipOrdering::UNSORTED, xid, 0, 0, rects)
            .is_err()
        {
            return false;
        }
        let _ = conn.flush();
        true
    }

    /// Whether a compositing manager owns `_NET_WM_CM_S0` (EWMH). Without one (XFCE with compositing off) an ARGB window's α is ignored and every transparent pixel of our desktop-spanning surface shows as opaque black. `None` when the connection fails.
    /// The atom is interned once; each call is one round trip for the selection owner, so a compositor started or stopped mid-session is seen on the next shape change.
    fn compositor_running() -> Option<bool> {
        use x11rb::protocol::xproto::ConnectionExt as _;
        static ATOM: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
        let c = conn()?;
        let atom = match ATOM.get() {
            Some(a) => *a,
            None => {
                let a = c.intern_atom(false, b"_NET_WM_CM_S0").ok()?.reply().ok()?.atom;
                *ATOM.get_or_init(|| a)
            }
        };
        let owner = c.get_selection_owner(atom).ok()?.reply().ok()?.owner;
        Some(owner != 0)
    }

    /// Set the window's BOUNDING shape to the window's silhouette when no compositor runs, so the X server paints nothing outside it — the desktop shows thru where the transparent surface would otherwise be opaque black, rounded corners included.
    /// `rects` are surface-local `(x, y, w, h)` rectangles: one per run of identical rows of the carved clip mask, so a squircle corner is a stack of row strips and the straight middle one rectangle; empty = nothing painted on this surface.
    /// Without a compositor nothing can blend, so the curve is hard-edged (a pixel at least half covered is in); with a compositor the shape is removed and α draws the soft edge as before. Returns `true` if the request was sent.
    pub fn set_bounding_region(window: &winit::window::Window, rects: &[(i32, i32, u32, u32)]) -> bool {
        use x11rb::protocol::shape::{ConnectionExt as _, SK, SO};
        use x11rb::protocol::xproto::{ClipOrdering, Rectangle};

        let Ok(handle) = window.window_handle() else {
            return false;
        };
        let xid = match handle.as_raw() {
            RawWindowHandle::Xcb(h) => h.window.get(),
            RawWindowHandle::Xlib(h) => h.window as u32,
            _ => return false,
        };
        let Some(conn) = conn() else {
            return false;
        };
        let sent = if compositor_running() == Some(false) {
            let xr: Vec<Rectangle> = rects
                .iter()
                .map(|&(x, y, w, h)| Rectangle {
                    // WHY/PROOF: XShape rectangles carry i16 x/y and u16 width/height; a window dragged far past a surface edge can sit outside i16, and a wrapped cast would put its shape on the wrong side of the screen.
                    x: x.clamp(i16::MIN as i32, i16::MAX as i32) as i16,
                    y: y.clamp(i16::MIN as i32, i16::MAX as i32) as i16,
                    width: w.min(u16::MAX as u32) as u16,
                    height: h.min(u16::MAX as u32) as u16,
                })
                .collect();
            conn.shape_rectangles(SO::SET, SK::BOUNDING, ClipOrdering::Y_SORTED, xid, 0, 0, &xr).is_ok()
        } else {
            // Pixmap NONE removes the bounding shape.
            conn.shape_mask(SO::SET, SK::BOUNDING, xid, 0, 0, x11rb::NONE).is_ok()
        };
        let _ = conn.flush();
        sent
    }

    /// The window's silhouette as row-run rectangles, read off the carved clip mask (`clip`, `win_w × win_h`, 255 inside, 0 cut, AA values on the curve): per row the span from the first to the last pixel at least half covered, consecutive rows with the same span merged into one rectangle.
    /// The clip is the raster pass for this surface, already at its backing scale and blitted 1:1 at (`ox`, `oy`), so the rectangles are that offset and nothing else.
    pub fn silhouette_rects(clip: &[u8], win_w: usize, win_h: usize, ox: i32, oy: i32) -> Vec<(i32, i32, u32, u32)> {
        let mut out = Vec::new();
        let mut push = |y0: usize, y1: usize, span: Option<(usize, usize)>| {
            if let Some((x0, x1)) = span {
                out.push((ox + x0 as i32, oy + y0 as i32, (x1 - x0) as u32, (y1 - y0) as u32));
            }
        };
        // A row with no pixel half covered has no span (None) and adds nothing to the shape.
        let mut run: Option<(usize, Option<(usize, usize)>)> = None;
        for r in 0..win_h {
            let row = &clip[r * win_w..(r + 1) * win_w];
            let span = row.iter().position(|&a| a >= 1 << 7).map(|x0| (x0, row.iter().rposition(|&a| a >= 1 << 7).unwrap() + 1));
            match run {
                Some((_, s)) if s == span => {}
                Some((y0, s)) => {
                    push(y0, r, s);
                    run = Some((r, span));
                }
                None => run = Some((r, span)),
            }
        }
        if let Some((y0, s)) = run {
            push(y0, win_h, s);
        }
        out
    }

    /// Tell the compositor to NEVER unredirect this window (`_NET_WM_BYPASS_COMPOSITOR = 2`). Mutter/KWin fast-path a window that exactly covers a monitor by bypassing compositing — and an unredirected window loses its alpha channel, so every transparent pixel of our monitor-sized surface renders OPAQUE BLACK (observed: the taskbar strip going black "on occasion"). The hint is advisory but honoured by both major compositors; set once per surface at creation.
    pub fn set_never_bypass_compositor(window: &winit::window::Window) -> bool {
        use x11rb::protocol::xproto::{AtomEnum, ConnectionExt as _, PropMode};
        use x11rb::wrapper::ConnectionExt as _;

        let Ok(handle) = window.window_handle() else {
            return false;
        };
        let xid = match handle.as_raw() {
            RawWindowHandle::Xcb(h) => h.window.get(),
            RawWindowHandle::Xlib(h) => h.window as u32,
            _ => return false,
        };
        let Some(conn) = conn() else {
            return false;
        };
        let Some(atom) = conn
            .intern_atom(false, b"_NET_WM_BYPASS_COMPOSITOR")
            .ok()
            .and_then(|c| c.reply().ok())
            .map(|r| r.atom)
        else {
            return false;
        };
        // EWMH values: 0 = no preference, 1 = request bypass, 2 = request NO bypass — we need 2.
        let ok = conn
            .change_property32(PropMode::REPLACE, xid, atom, AtomEnum::CARDINAL, &[2u32])
            .is_ok();
        let _ = conn.flush();
        ok
    }

    /// Ask the WM to keep this window OUT of the taskbar and pager via an EWMH `_NET_WM_STATE` client message carrying `_NET_WM_STATE_SKIP_TASKBAR` + `_NET_WM_STATE_SKIP_PAGER` (action add when `skip`, remove otherwise). Sent on every non-anchor monitor surface so alt-tab and the taskbar show ONE entry for the app instead of one per monitor. Returns `true` if the message was sent; `false` if the window isn't X11 or the connection failed (a WM that ignores the hint just shows extra entries — cosmetic, not fatal).
    // Unused since Linux moved to ONE desktop-spanning surface (there are no secondary surfaces to
    // hide from the taskbar any more). Kept because it is the correct call the moment per-monitor
    // surfaces return here — and it documents the EWMH dance.
    #[allow(dead_code)]
    pub fn set_skip_taskbar(window: &winit::window::Window, skip: bool) -> bool {
        use x11rb::protocol::xproto::{ClientMessageEvent, ConnectionExt as _, EventMask};

        let Ok(handle) = window.window_handle() else {
            return false;
        };
        let xid = match handle.as_raw() {
            RawWindowHandle::Xcb(h) => h.window.get(),
            RawWindowHandle::Xlib(h) => h.window as u32,
            _ => return false,
        };
        let Some(conn) = conn() else {
            return false;
        };
        let Some(root) = conn.setup().roots.first().map(|s| s.root) else {
            return false;
        };
        let intern = |name: &[u8]| {
            conn.intern_atom(false, name)
                .ok()
                .and_then(|c| c.reply().ok())
                .map(|r| r.atom)
        };
        let (Some(state), Some(skip_taskbar), Some(skip_pager)) = (
            intern(b"_NET_WM_STATE"),
            intern(b"_NET_WM_STATE_SKIP_TASKBAR"),
            intern(b"_NET_WM_STATE_SKIP_PAGER"),
        ) else {
            return false;
        };
        // _NET_WM_STATE action codes: 0 = remove, 1 = add. data.l[3] = 1 marks the source as a normal application per EWMH.
        let action: u32 = if skip { 1 } else { 0 };
        let ev = ClientMessageEvent::new(32, xid, state, [action, skip_taskbar, skip_pager, 1, 0]);
        if conn
            .send_event(
                false,
                root,
                EventMask::SUBSTRUCTURE_REDIRECT | EventMask::SUBSTRUCTURE_NOTIFY,
                ev,
            )
            .is_err()
        {
            return false;
        }
        let _ = conn.flush();
        true
    }

    /// Ask the X server to report screen-layout changes — RandR
    /// `SCREEN_CHANGE | CRTC_CHANGE | OUTPUT_CHANGE` on the root. Called once at startup. Linux runs
    /// ONE surface spanning every monitor, so a layout change invalidates that span: a monitor
    /// hotplug, or the fgtw host resizing its own framebuffer to follow a remote viewer's window
    /// (which repeats throughout a session, not just at connect). Returns `false` off X11.
    pub fn watch_screen_changes() -> bool {
        use x11rb::protocol::randr::{ConnectionExt as _, NotifyMask};
        use x11rb::protocol::xproto::{ChangeWindowAttributesAux, ConnectionExt as _, EventMask};
        let Some(conn) = conn() else { return false };
        let Some(root) = conn.setup().roots.first().map(|s| s.root) else {
            return false;
        };
        let ok = conn
            .randr_select_input(
                root,
                NotifyMask::SCREEN_CHANGE | NotifyMask::CRTC_CHANGE | NotifyMask::OUTPUT_CHANGE,
            )
            .is_ok();
        // The work area changes on its own clock: the window manager rewrites `_NET_WORKAREA` once it has laid its panels out on the new screen, after the RandR change, so a layout rebuilt at the RandR event read the OLD work area (Nick 2026-11-27: a maximized window kept the old resolution's size). Its property change is the second signal.
        if let Some(atom) = conn.intern_atom(false, b"_NET_WORKAREA").ok().and_then(|c| c.reply().ok()).map(|r| r.atom) {
            let _ = WORKAREA_ATOM.set(atom);
            let _ = conn.change_window_attributes(root, &ChangeWindowAttributesAux::new().event_mask(EventMask::PROPERTY_CHANGE));
        }
        let _ = conn.flush();
        ok
    }

    /// `_NET_WORKAREA`'s atom, interned once by [`watch_screen_changes`], for [`drain`] to pick its change out of every root property change (the active window's among them, on each focus change).
    static WORKAREA_ATOM: std::sync::OnceLock<u32> = std::sync::OnceLock::new();

    /// The active monitors as RandR reports them right now (`RRGetMonitors`), primary first, as `(x, y, w, h)`.
    /// Asked on fluor's own connection, the one that just saw the change: winit caches its monitor list and drops the cache only when ITS connection processes the same event, so reading winit here could return the old layout and the rebuild would wrongly decide nothing moved.
    /// None off X11, without RandR 1.5, or with no active monitor; the caller falls back to winit's list.
    pub fn monitor_layout() -> Option<Vec<(i32, i32, u32, u32)>> {
        use x11rb::protocol::randr::ConnectionExt as _;
        let conn = conn()?;
        let root = conn.setup().roots.first()?.root;
        let reply = conn.randr_get_monitors(root, true).ok()?.reply().ok()?;
        let mut mons: Vec<(bool, (i32, i32, u32, u32))> = reply
            .monitors
            .iter()
            .filter(|m| m.width > 0 && m.height > 0)
            .map(|m| (m.primary, (m.x as i32, m.y as i32, m.width as u32, m.height as u32)))
            .collect();
        // Stable: the primary first, the rest in the server's order — the same ordering rule `resumed` applies to winit's list.
        mons.sort_by_key(|(primary, _)| !*primary);
        let out: Vec<(i32, i32, u32, u32)> = mons.into_iter().map(|(_, r)| r).collect();
        (!out.is_empty()).then_some(out)
    }

    /// Ask for raw key events on the root at X Input 2.2. From 2.1 on the server delivers raw events to every client that selected them REGARDLESS of grabs, which is the point: the desktop's move-to-monitor chord is grabbed by the window manager, so neither the window's own key events nor winit's raw ones (measured 2026-10-28: winit saw Super's press but only the RELEASES of Shift and the arrow) ever carry it. Called once at startup. Returns `false` off X11 or without XI 2.1.
    pub fn watch_raw_keys() -> bool {
        use x11rb::protocol::xinput::{ConnectionExt as _, Device, EventMask, XIEventMask};
        let Some(conn) = conn() else { return false };
        let Some(root) = conn.setup().roots.first().map(|s| s.root) else {
            return false;
        };
        let Some(v) = conn.xinput_xi_query_version(2, 2).ok().and_then(|c| c.reply().ok()) else {
            return false;
        };
        if v.major_version < 2 || (v.major_version == 2 && v.minor_version < 1) {
            return false;
        }
        let mask = EventMask { deviceid: Device::ALL_MASTER.into(), mask: vec![(XIEventMask::RAW_KEY_PRESS | XIEventMask::RAW_KEY_RELEASE).into()] };
        let ok = conn.xinput_xi_select_events(root, &[mask]).is_ok();
        let _ = conn.flush();
        ok
    }

    /// Is `window` the window manager's active window (EWMH `_NET_ACTIVE_WINDOW` on the root)? Unlike the window's own focus, this does not change while the WM holds a key grab.
    pub fn is_active(window: &winit::window::Window) -> bool {
        use x11rb::protocol::xproto::{AtomEnum, ConnectionExt as _};
        let Ok(handle) = window.window_handle() else {
            return false;
        };
        let xid = match handle.as_raw() {
            RawWindowHandle::Xcb(h) => h.window.get(),
            RawWindowHandle::Xlib(h) => h.window as u32,
            _ => return false,
        };
        let Some(conn) = conn() else { return false };
        let Some(root) = conn.setup().roots.first().map(|s| s.root) else {
            return false;
        };
        let Some(atom) = conn.intern_atom(false, b"_NET_ACTIVE_WINDOW").ok().and_then(|c| c.reply().ok()).map(|r| r.atom) else {
            return false;
        };
        let Some(reply) = conn.get_property(false, root, atom, AtomEnum::WINDOW, 0, 1).ok().and_then(|c| c.reply().ok()) else {
            return false;
        };
        reply.value32().and_then(|mut v| v.next()) == Some(xid)
    }

    /// What one drain of fluor's own X queue found: whether a RandR layout change arrived, and the raw keys in order as (X keycode, pressed).
    pub struct Drained {
        pub screen_changed: bool,
        /// The window manager rewrote `_NET_WORKAREA`: the panels moved, or settled on a new screen.
        pub work_area_changed: bool,
        pub keys: Vec<(u32, bool)>,
    }

    /// Drain queued X events: RandR layout changes and raw keys. NON-BLOCKING: it empties a queue
    /// that is already there rather than asking the server anything, so calling it once per
    /// event-loop cycle costs nothing while nothing happens — no timer, no polling.
    pub fn drain() -> Drained {
        use x11rb::protocol::Event;
        let mut d = Drained { screen_changed: false, work_area_changed: false, keys: Vec::new() };
        let Some(conn) = conn() else { return d };
        while let Ok(Some(ev)) = conn.poll_for_event() {
            match ev {
                Event::RandrScreenChangeNotify(_) | Event::RandrNotify(_) => d.screen_changed = true,
                Event::PropertyNotify(p) if WORKAREA_ATOM.get() == Some(&p.atom) => d.work_area_changed = true,
                Event::XinputRawKeyPress(k) => d.keys.push((k.detail, true)),
                Event::XinputRawKeyRelease(k) => d.keys.push((k.detail, false)),
                _ => {}
            }
        }
        d
    }

    /// The desktop work area `(x, y, w, h)` — the monitor minus space reserved by panels /
    /// taskbars — read from the root window's EWMH `_NET_WORKAREA` property. Used to place the visible window so its bottom edge (the chrome status band) doesn't slide under a taskbar. `_NET_WORKAREA` holds `[x, y, w, h]` per virtual desktop; we take the first
    /// (current/default desktop). Returns `None` if not X11, the atom is unset (no EWMH WM),
    /// or the read fails — caller falls back to the full monitor.
    pub fn work_area() -> Option<(i32, i32, u32, u32)> {
        use x11rb::protocol::xproto::{AtomEnum, ConnectionExt as _};
        let conn = conn()?;
        let root = conn.setup().roots.first()?.root;
        let atom = conn
            .intern_atom(false, b"_NET_WORKAREA")
            .ok()?
            .reply()
            .ok()?
            .atom;
        if atom == 0 {
            return None;
        }
        let reply = conn
            .get_property(false, root, atom, AtomEnum::CARDINAL, 0, 4)
            .ok()?
            .reply()
            .ok()?;
        let mut vals = reply.value32()?;
        let x = vals.next()? as i32;
        let y = vals.next()? as i32;
        let w = vals.next()?;
        let h = vals.next()?;
        if w == 0 || h == 0 {
            None
        } else {
            Some((x, y, w, h))
        }
    }
}

/// Windows work-area query — `SystemParametersInfo(SPI_GETWORKAREA)` gives the primary monitor's work rect (full screen minus the taskbar), in virtual-screen pixels.
#[cfg(all(feature = "host-winit", target_os = "windows"))]
fn work_area_windows() -> Option<(i32, i32, u32, u32)> {
    use windows::Win32::Foundation::RECT;
    use windows::Win32::UI::WindowsAndMessaging::{
        SystemParametersInfoW, SPI_GETWORKAREA, SYSTEM_PARAMETERS_INFO_UPDATE_FLAGS,
    };
    let mut r = RECT::default();
    let ok = unsafe {
        SystemParametersInfoW(
            SPI_GETWORKAREA,
            0,
            Some(&mut r as *mut RECT as *mut core::ffi::c_void),
            SYSTEM_PARAMETERS_INFO_UPDATE_FLAGS(0),
        )
    };
    if ok.is_err() {
        return None;
    }
    // WHY/PROOF: the RECT is what Win32 reports, inverted on a minimized or mid-teardown window — the cast would wrap a negative extent to about 4 billion.
    let w = (r.right - r.left).max(0) as u32;
    let h = (r.bottom - r.top).max(0) as u32;
    if w == 0 || h == 0 {
        None
    } else {
        Some((r.left, r.top, w, h))
    }
}

/// macOS work-area query — the matching `NSScreen`'s `visibleFrame` (full frame minus the menu bar + Dock), per monitor.
/// `origin`/`size` are the monitor's GLOBAL point rect in winit's top-left-origin convention; NSScreen frames are global POINTS with a bottom-left origin whose flip reference is the primary screen (`screens[0]`) height, so we flip each candidate frame and match it against the requested rect within a small epsilon (frames are integral in practice; the epsilon absorbs f64 noise).
/// Returns the visible frame as a GLOBAL top-left-origin point rect, or `None` when no screen matches (caller falls back to the full monitor rect).
#[cfg(all(feature = "host-winit", target_os = "macos"))]
fn work_area_macos(origin: (i32, i32), size: (u32, u32)) -> Option<(i32, i32, u32, u32)> {
    use objc2_app_kit::NSScreen;
    // The menu bar and Dock auto-hide for us, so nothing is reserved on any screen and the work area
    // is the full monitor. `None` is how this function says exactly that — the caller falls back to
    // the monitor rect. Short-circuited rather than measured because `visibleFrame` still reports the
    // strip whenever the bar happens to be showing, which includes the whole of startup before the
    // app is first active; a caller that asked in that window got its geometry poisoned for the
    // process. See `macos_presentation`.
    if super::macos_presentation::nothing_reserved() {
        return None;
    }
    let mtm = objc2::MainThreadMarker::new()?;
    let screens = NSScreen::screens(mtm);
    let primary_h = screens.iter().next()?.frame().size.height;
    const EPS: f64 = 1.5;
    for screen in screens.iter() {
        let f = screen.frame();
        let top_y = primary_h - (f.origin.y + f.size.height);
        if (f.origin.x - origin.0 as f64).abs() > EPS
            || (top_y - origin.1 as f64).abs() > EPS
            || (f.size.width - size.0 as f64).abs() > EPS
            || (f.size.height - size.1 as f64).abs() > EPS
        {
            continue;
        }
        let vf = screen.visibleFrame();
        let wa_x = vf.origin.x.round() as i32;
        let wa_y = (primary_h - (vf.origin.y + vf.size.height)).round() as i32;
        let wa_w = vf.size.width.round() as u32;
        let wa_h = vf.size.height.round() as u32;
        if wa_w == 0 || wa_h == 0 {
            return None;
        }
        return Some((wa_x, wa_y, wa_w, wa_h));
    }
    None
}

/// Intersect two `(x, y, w, h)` rects in global desktop units; `None` when they don't overlap.
#[cfg(feature = "host-winit")]
fn intersect_rect(
    a: (i32, i32, u32, u32),
    b: (i32, i32, u32, u32),
) -> Option<(i32, i32, u32, u32)> {
    let x0 = a.0.max(b.0);
    let y0 = a.1.max(b.1);
    let x1 = (a.0 + a.2 as i32).min(b.0 + b.2 as i32);
    let y1 = (a.1 + a.3 as i32).min(b.1 + b.3 as i32);
    if x0 < x1 && y0 < y1 {
        Some((x0, y0, (x1 - x0) as u32, (y1 - y0) as u32))
    } else {
        None
    }
}

/// A `MonitorHandle`'s geometry as a [`MonitorRect`] in GLOBAL desktop units — points on macOS
/// (winit derives physical FROM the point layout, so dividing back is exact), physical px
/// everywhere else. Same convention [`DesktopShell::create_monitor_surface`] uses.
#[cfg(feature = "host-winit")]
fn monitor_rect_of(monitor: &winit::monitor::MonitorHandle) -> MonitorRect {
    let scale = monitor.scale_factor();
    #[cfg(target_os = "macos")]
    let (origin, size) = (
        (
            ((monitor.position().x as f64) / scale).round() as i32,
            ((monitor.position().y as f64) / scale).round() as i32,
        ),
        (
            // WHY/PROOF: winit reports 0×0 for a monitor mid-unplug, and a fractional scale can round a 1-px side to 0 — a zero-sized surface panics the buffer setup.
            ((monitor.size().width as f64) / scale).round().max(1.0) as u32,
            ((monitor.size().height as f64) / scale).round().max(1.0) as u32,
        ),
    );
    #[cfg(not(target_os = "macos"))]
    let (origin, size) = {
        let _ = scale;
        (
            // WHY/PROOF: winit reports 0×0 for a monitor mid-unplug — a zero-sized surface panics the buffer setup.
            (monitor.position().x, monitor.position().y),
            (monitor.size().width.max(1), monitor.size().height.max(1)),
        )
    };
    MonitorRect { origin, size, work_area: monitor_work_area(origin, size) }
}

/// Per-monitor work area `(x, y, w, h)` in GLOBAL desktop units — the monitor rect at `origin`/`size` minus space reserved by panels / taskbars / the menu bar + Dock. The platform queries are GLOBAL (X11 `_NET_WORKAREA` is per-virtual-desktop, Windows `SPI_GETWORKAREA` is the primary monitor in virtual-screen coords), so we intersect the global work area with this monitor's rect; per-strut per-monitor refinement is a phase-D note. Falls back to the full monitor rect on Wayland (no client-side work-area query), when the rects don't overlap, and anywhere the query is unavailable.
#[cfg(feature = "host-winit")]
fn monitor_work_area(origin: (i32, i32), size: (u32, u32)) -> (i32, i32, u32, u32) {
    let mon_rect = (origin.0, origin.1, size.0, size.1);
    #[cfg(target_os = "linux")]
    {
        // Wayland has no EWMH root window; `work_area()` returns None there and we fall back.
        return x11_atomic::work_area()
            .and_then(|wa| intersect_rect(wa, mon_rect))
            .unwrap_or(mon_rect);
    }
    #[cfg(target_os = "windows")]
    {
        return work_area_windows()
            .and_then(|wa| intersect_rect(wa, mon_rect))
            .unwrap_or(mon_rect);
    }
    #[cfg(target_os = "macos")]
    {
        // The macOS query matches the NSScreen by GLOBAL point rect and returns a GLOBAL point rect already; intersect defensively like the other platforms.
        return work_area_macos(origin, size)
            .and_then(|wa| intersect_rect(wa, mon_rect))
            .unwrap_or(mon_rect);
    }
    #[cfg(not(any(target_os = "linux", target_os = "windows", target_os = "macos")))]
    {
        mon_rect
    }
}

/// Where nothing of the system's covers the app's frame ([`FluorApp::on_safe_area`]; ferros WINDOWS.md "Drawn under the controls", owner 2026-11-12: "Should we draw under the controls?", then "Agreed. Build it!"): a circle, in pixels of the app's frame, and which halves of the frame outside it the system holds.
/// On ferros the frame fills the glass and the system's controls float in front of its corners: the console's circles at the top (gone in full screen) and the helm's wedges at the bottom (always touched there, drawn or not), so the circle is the app's room for its own buttons and text, and the corners show its pixels under the controls.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SafeArea {
    /// The circle's centre, pixels of the app's frame from its top-left corner (the centre may lie past the frame's middle, and the circle past its sides).
    pub cx: Coord,
    pub cy: Coord,
    /// The circle's radius, pixels.
    pub r: Coord,
    /// The frame outside the circle above its centre is the system's.
    pub top: bool,
    /// The frame outside the circle below its centre is the system's.
    pub bottom: bool,
}

impl SafeArea {
    /// Whether the frame's point (x, y) is the app's to put a control at: inside the circle, or outside it on a half the system leaves alone.
    pub fn contains(&self, x: Coord, y: Coord) -> bool {
        let (dx, dy) = (x - self.cx, y - self.cy);
        let held = if y < self.cy { self.top } else { self.bottom };
        dx * dx + dy * dy <= self.r * self.r || !held
    }
}


/// Per-callback access to host-owned shared resources. Re-borrowed for each call into the trait — the consumer can keep references for the duration of the call but not across calls.
pub struct Context<'a> {
    /// Current viewport in physical pixels.
    pub viewport: Viewport,
    /// Shared font system + glyph caches. Initialized lazily by the host on first window creation; passed by mutable reference because cache insertion and font loading require mutation.
    pub text: &'a mut TextRenderer,
    /// Window-shape clip mask, one byte per pixel, same dimensions as the present buffer. Default fill is `255` (fully visible — finalize_for_os multiplies by 255 ≈ no change). Consumers with a rounded window (e.g. `DefaultChrome`) carve the corner cutouts here once per resize; the boundary's [`crate::paint::finalize_for_os`] multiplies it into each pixel's α to trim the OS handoff. Decoupled from the present-buffer RGB so internal layer compositing stays opaque-or-empty and never deals with partial-α drift.
    pub clip_mask: &'a mut [u8],
    /// Frame-level damage accumulator owned by the host. Consumers paint into Canvas instances backed by this accumulator (`Canvas::new(target, w, h, ctx.damage)`); every rasterizer reports its painted bbox into it. The host reads it after `app.render` to know exactly what changed this frame — drives the optional damage-rect outline overlay today and (eventually) damage-clipped composite + present.
    pub damage: &'a mut crate::canvas::Damage,
    /// The damage clip the host computed for THIS frame, derived from `app.damage_rect(...)` before render. Consumers should thread this thru every flatten / blit / glow call as the `clip` parameter so they only touch pixels inside the dirty region. Defaults to the full viewport (legacy apps that don't override `FluorApp::damage_rect` get the current full-redraw behavior).
    pub damage_clip: crate::canvas::PixelRect,
    /// The frame's damage as the rects the host cleared and will present (`damage_clip` is their bounding box): what the app may draw this frame, and nothing outside them ([`FluorApp::damage_rects`]). Read it thru [`Context::damage_rects`]: empty here means `damage_clip` alone. Several only when the app named several and the host takes them apart (ferros and Android do; the desktop host takes their bounding box as the one rect).
    pub damage_rects: crate::canvas::DamageRects,
    /// The app's scroll hint ([`FluorApp::scroll_hint`]) as the host applied it this frame: the frame outside `damage_rects` holds last frame's pixels moved by it.
    /// None when the host moved nothing, so the frame outside the damage is last frame's as it was (outside a render, always None).
    /// An app that armed a hint reads here whether it was taken, not the damage's shape: a hint's frame may name rects whose box is the whole frame (a scrolling pane with fixed bands above and below it to draw again), and the host still moves the pane.
    pub scroll: Option<(crate::canvas::PixelRect, i32)>,
    /// App-facing window handle. `WindowHandle` is intentionally minimal — only `request_redraw` lives there because it's the only window operation real apps invoke from the trait surface. Cursor / drag / maximize / minimize flow thru [`EventResponse`] variants instead, so the host's window state stays the single source of truth.
    pub window: &'a dyn WindowHandle,
    /// Latest tracked modifier state (shift / ctrl / alt / super) in fluor-native form. Hosts translate from platform input (winit `ModifiersState`, Android JNI mod-key flags) before constructing this.
    pub modifiers: FModifiersState,
    /// Last known cursor position in viewport pixels (host-tracked across all events).
    pub cursor_x: Coord,
    pub cursor_y: Coord,
    /// `true` if the host's `window_rect` is currently in the screen-sized "maximized" state set by [`EventResponse::ToggleMaximized`]. Consumers consult this so chrome can switch to full-edge mode (no corner cutouts, no perimeter hairline, no drop shadow) — the shadow/hairline are screen edges anyway, the WM can't show them, and AA on a corner that's flush with the screen is wasted work.
    pub is_maximized: bool,
    /// The visible window's top-left corner in screen coordinates (the fullscreen-compositor `window_rect` origin). Lets consumers screen-anchor content across origin-moving operations — a left/top edge resize shifts the origin, and content that should stay put on screen (an image canvas, a document) compensates by the origin delta. Bottom/right resizes and pure renders leave it unchanged. Android: always (0, 0) — the surface IS the window.
    pub window_origin: (i32, i32),
    /// The hit id currently held DOWN under the pointer and eligible to fire on release — the host's [`crate::host::pointer::PointerArbiter`] state, surfaced so the app can paint that element in its "held" colour (see [`crate::theme::BUTTON_HELD`]). `HIT_NONE` when nothing is pressed, or when a press has been dragged off its target. Consult it in `render` for custom hit-stamped elements; widget trees get it applied automatically via [`crate::host::widget::apply_pressed`].
    pub pressed_hit: crate::paint::HitId,
    /// What a host whose display composes the window's layers takes from the frame in place of pixels ([`Context::lay_noise`], [`Context::lay_chrome`]; ferros docs/GPU-COMPOSE.md 3.2).
    /// None on every host that lays them into the frame: the desktop, Android, and ferros under a display without the layers feature.
    pub layers: Option<&'a mut Layers>,
}

/// The layers a frame hands over instead of drawing them into its target (ferros docs/GPU-COMPOSE.md 3.1): the noise as parameters, the chrome in a frame of its own.
/// The host owns it and lends it to the render ([`Context::layers`]); the app never names it, only calls [`Context::lay_noise`] and [`Context::lay_chrome`], which draw into the target wherever it is absent.
pub struct Layers {
    /// The noise the frame laid: kept from frame to frame, since a frame that lays none leaves on the screen the noise laid before it, as a host that draws it keeps last frame's pixels outside the damage.
    pub noise: Option<crate::paint::NoiseLayer>,
    /// The chrome layer's frame: a `Vec<P>` of the app's depth, the frame's size, empty wherever the chrome is not.
    chrome: alloc::boxed::Box<dyn core::any::Any + Send>,
    /// Where the chrome layer may hold anything: every box [`Context::lay_chrome`] wrote into it, together (outside it the layer has always been empty).
    pub chrome_box: crate::canvas::PixelRect,
}

impl Layers {
    /// For a `w × h` frame of depth `P`, nothing laid yet.
    pub fn new<P: crate::pixel::Pixel>(w: usize, h: usize) -> Self {
        Self { noise: None, chrome: alloc::boxed::Box::new(alloc::vec![P::EMPTY; w * h]), chrome_box: crate::canvas::PixelRect::empty() }
    }

    /// The chrome layer's frame.
    /// A depth other than the one it was made for is the host's bug, and panics.
    pub fn chrome<P: crate::pixel::Pixel>(&mut self) -> &mut [P] {
        self.chrome.downcast_mut::<alloc::vec::Vec<P>>().expect("the chrome layer is made at the app's depth")
    }
}

/// The app's damage this frame ([`FluorApp::damage_rects`]): None when it changed nothing (its count 0), else its rects, the empty ones left out.
pub fn app_damage<P: crate::pixel::Pixel, A: FluorApp<P> + ?Sized>(app: &mut A, viewport: Viewport) -> Option<crate::canvas::DamageRects> {
    let mut out = [crate::canvas::PixelRect::empty(); crate::canvas::DAMAGE_RECTS];
    let n = app.damage_rects(viewport, &mut out);
    (n != 0).then(|| crate::canvas::DamageRects::from_slice(&out[..n]))
}

impl Context<'_> {
    /// The rects the app may draw this frame: `damage_rects`, or `damage_clip` alone where the host named none (every context made outside a render).
    pub fn damage_rects(&self) -> &[crate::canvas::PixelRect] {
        match self.damage_rects.as_slice() {
            [] => core::slice::from_ref(&self.damage_clip),
            r => r,
        }
    }

    /// The frame's rects as a value of their own ([`Self::damage_rects`]), so a canvas may borrow the context's damage while they are walked.
    fn rects(&self) -> crate::canvas::DamageRects {
        match self.damage_rects.as_slice() {
            [] => crate::canvas::DamageRects::one(self.damage_clip),
            _ => self.damage_rects,
        }
    }

    /// THE NOISE, the last thing of the frame and under everything in it (ferros docs/GPU-COMPOSE.md 3.2, `ctx.lay_noise`).
    /// Laid under `target` over each of the frame's rects inside its clip ([`crate::paint::NoiseLayer::lay_over`]: over each rect the pixels [`crate::paint::noise_under`] lays there); handed to the host as parameters instead where the display composes layers ([`Self::layers`]), which then generates it under the window.
    pub fn lay_noise<P: crate::pixel::Pixel>(&mut self, target: &mut [P], noise: crate::paint::NoiseLayer) {
        if let Some(l) = self.layers.as_deref_mut() {
            l.noise = Some(noise);
            return;
        }
        let (w, h) = (self.viewport.width_px as usize, self.viewport.height_px as usize);
        let rects = self.rects();
        noise.lay_over(&mut crate::canvas::Canvas::new(target, w, h, self.damage), rects.as_slice());
    }

    /// THE CHROME LAYER, put in where the frame has drawn only what is in front of it (ferros docs/GPU-COMPOSE.md 3.2, `ctx.lay_chrome`): over each of the frame's rects, its pixels under `target` and its hits claimed ([`crate::host::chrome_widget::DefaultChrome::lay_into`]).
    /// Where the display composes layers ([`Self::layers`]) it goes into a layer of its own instead, shown in front of the app's.
    #[cfg(feature = "icon")]
    pub fn lay_chrome<P: crate::pixel::Pixel>(&mut self, target: &mut [P], chrome: &mut crate::host::chrome_widget::DefaultChrome<P>) {
        let (w, h) = (self.viewport.width_px as usize, self.viewport.height_px as usize);
        let rects = self.rects();
        match self.layers.as_deref_mut() {
            None => {
                chrome.lay_into(target, w, h, rects.as_slice(), None);
            }
            Some(l) => {
                let wrote = chrome.lay_into(target, w, h, rects.as_slice(), Some(l.chrome::<P>()));
                l.chrome_box = l.chrome_box.union(wrote);
            }
        }
    }
}

pub use super::event_response::EventResponse;

/// What a consumer implements to drive the desktop host.
///
/// `P` is the pixel depth the app renders at, 8-bit unless named: an app implementing `FluorApp` (= `FluorApp<Argb8>`) renders at 8 bits on every host, one implementing `FluorApp<G2t16>` at 16 — the desktop and Android present it thru [`crate::paint::Finalize`] (dithered to the 8-bit surfaces, straight into Android's 10-bit one), ferros hands it to the display as drawn.
/// The hosts take the depth from the app's impl.
pub trait FluorApp<P: crate::pixel::Pixel = crate::pixel::Argb8> {
    /// Custom user-event payload for cross-thread wake-up. Background tasks (network, file I/O, async ceremonies) clone the `Arc<dyn WakeSender<Self::UserEvent>>` from [`Self::set_event_proxy`] and call `proxy.send(payload)` to wake the host; the host dispatches the payload back thru [`Self::on_user_event`] on the UI thread. Apps that don't need cross-thread wake-up declare `type UserEvent = ();` and skip the two methods.
    type UserEvent: 'static + Send;

    /// Initial window title. Default is empty; override or call `ctx.window.set_title(...)` from `init` if you want it set later.
    fn title(&self) -> &str {
        ""
    }

    /// Should this app's surface cover the system menu bar?
    ///
    /// Only meaningful on macOS, where the menu bar is drawn above ordinary windows and therefore
    /// eats a strip off a monitor-sized surface — for a remote-desktop viewer, a strip off the
    /// pixels it streams. Returning `true` asks AppKit to auto-hide the menu bar and Dock while the
    /// app is active; both return on a mouse-to-edge gesture, and nothing is permanently disabled.
    /// Other platforms already cover the screen and ignore this.
    ///
    /// Default `false`: an ordinary windowed app must not take the menu bar away from the user.
    fn covers_menu_bar(&self) -> bool {
        false
    }

    /// The app's native menu-bar spec, read ONCE at window creation and built into a real OS menu
    /// (macOS `NSMenu`; other platforms ignore it for now). Choosing an [`super::menu::MenuItem::Action`]
    /// delivers its `id` back via [`crate::event::Event::MenuItem`]. Default: no menu. Keep it
    /// static for now — the host builds it once and doesn't yet rebuild on the fly.
    fn menu(&self) -> alloc::vec::Vec<super::menu::MenuItem> {
        alloc::vec::Vec::new()
    }

    /// The app's macOS Dock-icon menu, read ONCE at startup. Same [`super::menu::MenuItem`] spec and
    /// the same [`crate::event::Event::MenuItem`] delivery as [`Self::menu`]; AppKit stacks these
    /// entries above the stock Options / Show All Windows / Hide / Quit. Ignored off macOS.
    ///
    /// Default: empty. An app that returns true from [`Self::covers_menu_bar`] wants this — hiding
    /// the menu bar hides that app's own menus with it, because on macOS they are the same strip —
    /// and `self.menu()` is usually the right thing to return.
    fn dock_menu(&self) -> alloc::vec::Vec<super::menu::MenuItem> {
        alloc::vec::Vec::new()
    }

    /// The app-identity icon for the OS window (taskbar / alt-tab / title bar). The host applies it at window creation so the OS-level icon matches the in-chrome orb — apps that hold a [`DefaultChrome`] typically return `self.chrome.app_icon.as_ref()`.
    ///
    /// **Platform reach.** This drives winit's `set_window_icon`, which only takes effect on
    /// **Windows and X11**. On **Wayland** the icon is sourced from a `.desktop` file matched by `app_id`, and on **macOS** from the `.app` bundle's `.icns` — both are build-time packaging, not a runtime call, so this hook is a no-op there. Returns `None` by default (no OS icon set).
    #[cfg(feature = "icon")]
    fn window_icon(&self) -> Option<&crate::host::icon::Icon> {
        None
    }

    /// Hand off the host's wake-sender ONCE, before [`Self::init`], so the app can clone it for background threads. host-winit wraps `winit::event_loop::EventLoopProxy`; host-android wraps a JNI callback (or a [`super::NoopWakeSender`] when the app doesn't use cross-thread wake-ups). A typical implementer stashes the `Arc` in its own field and clone-and-ships it to spawned tasks. Default no-op for apps that don't need cross-thread wake-up.
    fn set_event_proxy(&mut self, proxy: alloc::sync::Arc<dyn super::WakeSender<Self::UserEvent>>) {
        let _ = proxy;
    }

    /// One-shot setup after the window exists. Allocate Groups, widgets, initial geometry. The viewport in `ctx` is the actual physical size the host opened.
    fn init(&mut self, ctx: &mut Context);

    /// The window resized. Resize internal Groups / widget bboxes to match.
    fn on_resize(&mut self, width: u32, height: u32, ctx: &mut Context);

    /// The USER zoomed: `factor` = new `ru` ÷ old `ru` (>1 in, <1 out), `(anchor_x, anchor_y)` = the window-relative pass-0 pixel the zoom should hold still — the cursor while it's inside the window, else the window centre. Fires BEFORE the `on_resize` that carries the new `ru`, and ONLY for user zooms (Ctrl/Cmd chords, wheel, pinch): a restored zoom setting and a mixed-DPI raster-pass viewport swap both change `ru` without landing here, so an app can scale its scroll offsets about the anchor without a boot-time or per-pass double application. Default: nothing — an app with no scrollable content has nothing to anchor.
    fn on_zoom(&mut self, factor: f32, anchor_x: Coord, anchor_y: Coord, ctx: &mut Context) {
        let _ = (factor, anchor_x, anchor_y, ctx);
    }

    /// The `ru` was SET from outside the app (a platform's scale preference changed: ferros's app scale, preference 14, followed by the ferros host's `FerrosShell::set_zoom`): no gesture, so nothing is under a finger and no point need hold still.
    /// `factor` = new `ru` ÷ old `ru`; fires before the `on_resize` that carries it.
    /// Default: as a pinch step about the frame's centre ([`Self::on_zoom`]), so an app that never heard of it behaves as before; an app whose panes rest where they are (photon) relayouts them at rest instead.
    fn on_zoom_set(&mut self, factor: f32, ctx: &mut Context) {
        let (w, h) = (ctx.viewport.width_px as Coord, ctx.viewport.height_px as Coord);
        self.on_zoom(factor, w * 0.5, h * 0.5, ctx);
    }

    /// A pinch that zoomed has ended (its fingers lifted): the edge to keep the zoom on, as the desktop's modifier release is for its chords. Called by the ferros host (2026-11-16); Android's pinch end still reaches an app thru its own JNI (photon's `take_scale_ended`) until its host calls this too. Default: nothing.
    fn on_zoom_end(&mut self, ctx: &mut Context) {
        let _ = ctx;
    }

    /// Does the app claim the zoom gesture for itself right now (a fullscreen image viewer scaling its content)? When true the host leaves the viewport's `ru` untouched and still delivers `on_zoom` with the raw gesture factor — the app owns the whole transform, so a pinch or Ctrl+wheel zooms the picture and never the UI under it. Default: false — zoom changes the viewport.
    fn owns_zoom_gesture(&self) -> bool {
        false
    }

    /// The app's folded OS focus flipped (focused = any surface focused). Fires once per change — the natural durability edge for "the user looked away". Default: ignored.
    fn on_focus_changed(&mut self, focused: bool) {
        let _ = focused;
    }

    /// The visible window's rect SETTLED after a user gesture — drag-move release or resize-drag end, never while maximized (a maximized rect is a mode, not a placement). GLOBAL desktop units: the exact currency [`take_window_geometry_request`](Self::take_window_geometry_request) restores. The geometry-persistence edge. Default: ignored.
    fn on_window_rect_changed(&mut self, x: i32, y: i32, w: u32, h: u32) {
        let _ = (x, y, w, h);
    }

    /// Window event from the host. Consumer returns an [`EventResponse`] telling the host what to do next. Events are fluor-native [`crate::event::Event`] values — hosts translate platform input at the boundary.
    fn on_event(&mut self, event: &FEvent, ctx: &mut Context) -> EventResponse;

    /// A clickable element was ACTIVATED — the pointer went down on `hit_id` and released over the same `hit_id`, with no drag-off in between (the press-hold-release model, arbitrated by [`crate::host::pointer::PointerArbiter`]). This is where apps fire the *action* for their custom hit-stamped elements, and dispatch release-activated widgets via [`crate::host::widget::dispatch_release`]. Raw press/release still arrive via [`Self::on_event`] for press-time concerns (focus, cursor placement, drag-select, window drag); actions belong here so a mis-touch dragged off before release fires nothing. `(x, y)` is the release position in viewport pixels. Default no-op ([`EventResponse::Pass`]) — apps opt in; those that don't keep whatever they do in `on_event` unchanged.
    fn on_activate(
        &mut self,
        hit_id: crate::paint::HitId,
        x: Coord,
        y: Coord,
        mods: FModifiersState,
        ctx: &mut Context,
    ) -> EventResponse {
        let _ = (hit_id, x, y, mods, ctx);
        EventResponse::Pass
    }

    /// Damage region this app will repaint this frame. Returns `None` if no widget state changed since the last frame — host can persist scratch as-is and skip render entirely. Returns `Some(rect)` to declare the union of all dirty widget bboxes (each widget's `prev ∪ current` from `widget.damage_rect(...)`); host clears scratch in that rect and threads it thru `ctx.damage_clip` so the consumer's render call clips every flatten / blit to it.
    ///
    /// Default impl returns `Some(full viewport)` — safe fallback that preserves today's full-redraw behavior. Apps opt into differential rendering by overriding this to union their widget damage rects.
    ///
    /// Takes `Viewport` directly (not `Context`) so the host can call it without holding the text-renderer borrow that `Context` carries.
    ///
    /// `&mut self` so an app can union widget damage by walking its own widget tree (which yields `&mut dyn Widget`) — the walk only reads each widget's `damage_rect`, but the tree-walk currency is `&mut`. Nothing is mutated.
    fn damage_rect(&mut self, viewport: Viewport) -> Option<crate::canvas::PixelRect> {
        let w = viewport.width_px as usize;
        let h = viewport.height_px as usize;
        Some(crate::canvas::PixelRect::new(0, 0, w, h))
    }

    /// [`Self::damage_rect`] as up to [`crate::canvas::DAMAGE_RECTS`] disjoint rects in `out`, how many returned (0: nothing changed, as `damage_rect`'s `None`). The host clears each, hands them to `render` in `ctx.damage_rects` (with their bounding box as `ctx.damage_clip`) and presents each; an app that names several draws inside them alone, since a host that takes them apart neither clears nor presents what lies between them (2026-11-17, the Pro: a scroll's exposed band and the orb's overlay at the pane's other end made one box of 16 % of the frame for a 20-row move).
    /// The default is `damage_rect`'s one rect, and every app that names one is unchanged.
    fn damage_rects(&mut self, viewport: Viewport, out: &mut [crate::canvas::PixelRect; crate::canvas::DAMAGE_RECTS]) -> usize {
        match self.damage_rect(viewport) {
            Some(r) => {
                out[0] = r;
                1
            }
            None => 0,
        }
    }

    /// Nothing of the scratch outside the frame's damage is ever read by this app, its render included (it draws only inside the damage, never reading a pixel to compose with outside it), so a host whose present keeps its own copy of the frame (ferros: the surface, moved by the scroll hint itself) may leave the scratch outside the damage stale: a scroll frame's move of the scratch is then skipped (ferros, 2026-11-17: one of the two 30 MB moves of Photon's scroll frame on the Pro, 7 to 8 ms). False (the default): the scratch is moved as always.
    fn scratch_unread_outside_damage(&self) -> bool {
        false
    }

    /// Optional scroll-copy hint for THIS frame: `(rect, dy)` declaring that the contents of `rect` (viewport pixels) translated RIGIDLY by `dy` viewport pixels since the last frame — positive `dy` = moved down. When present and this is NOT a full repaint, the host `memmove`s that region of `persistent_screen` by `dy` (scaled to backing pixels) BEFORE finalize, so the only pixels that get redrawn are the freshly-exposed band the app reports through [`Self::damage_rect`] — a scroll becomes a copy plus a sliver instead of a whole-pane redraw.
    ///
    /// Contract the app must honour for this to be correct: (1) `rect` contains ONLY content that translated rigidly — pin nothing inside it that stayed put or animated independently (put those outside `rect`, or list them in `damage_rect` so they repaint); (2) `damage_rect` this frame covers the `|dy|`-tall exposed band inside `rect` (plus anything else that changed); (3) `dy` is an integer count of viewport pixels that matches how far the content actually moved — the host snaps to backing pixels, so drive the content from an integer-quantised scroll offset to avoid sub-pixel drift accumulating in the un-repainted bulk.
    ///
    /// Default `None`: no scroll-copy; `damage_rect` alone drives a normal (possibly full) repaint.
    fn scroll_hint(&mut self, _viewport: Viewport) -> Option<(crate::canvas::PixelRect, i32)> {
        None
    }

    /// Per-frame paint into the host's CPU present buffer. Flatten owned Groups onto `target`. The damage clip computed pre-render is in `ctx.damage_clip`; thread it thru every flatten / blit / glow call to skip pixels outside the dirty region.
    fn render(&mut self, target: &mut [P], ctx: &mut Context);

    /// A frame the app made itself, whole, in place of `render` (ferros: a layer its GPU kernel drew, chrome included, in the layer arena): true when it did, and [`Self::own_frame`] then holds it until the next call. A host that knows the hook (ferros's) then neither clears nor renders the scratch, and presents the own frame instead. False (the default): `render` as always.
    fn render_own(&mut self, _ctx: &mut Context) -> bool {
        false
    }

    /// The frame [`Self::render_own`] made, a whole viewport in the host's own pixels, which the host presents; `None` (the default) when the app put it where the host would have (ferros: a GPU kernel wrote the app's surface itself), and the host presents nothing.
    fn own_frame(&self) -> Option<&[P]> {
        None
    }

    /// Where [`Self::render_own`]'s frame is when the app drew it into a surface of its own rather than the host's (ferros: the other buffer of a mailbox, GPU-KISTS.md 1.4, the base of that surface as the app's own `dma` of it): the host shows that buffer, and the show answers once the display has taken it, so the buffer shown before it is the app's to draw into again. `None` (the default): the host's own surface, as always.
    fn own_surface(&self) -> Option<u64> {
        None
    }

    /// The part of [`Self::own_surface`]'s frame that differs from the frame shown before it (in viewport pixels), which the host's show names as changed so the display composes that part alone (ferros, 2026-11-22: Lumis's camera screen showed its whole surface as changed for every counter's tick, about 27 shows a second at about 20 ms of the display's each, and the display's render thread held the X3 at 100 % until it throttled). `None` (the default): the whole frame, as always. An empty rect: nothing changed, and the frame is not shown again (ferros 2026-12-22: Mahere's still frame drawn in strips, each a show of the unchanged window).
    fn own_changed(&self) -> Option<crate::canvas::PixelRect> {
        None
    }

    /// The frame [`Self::render_own`] put in a surface itself is already in the ferros display's own codes (`BAKED`: the host's [`crate::host::panel::Bake`], which the ferros host hands out as `host::ferros::bake`), so the window is shown that way and the display only dithers it. False (the default): the frame is in the host's pixel depth's own format.
    fn own_baked(&self) -> bool {
        false
    }

    /// The app writes its changed rects straight into the surface in the ferros display's baked codes ([`Self::present_baked`]), so when the display bakes the host neither clears nor renders the scratch nor bakes it: one pass instead of four, for an app whose frame is its own whole buffer (Lumis's camera frame). Asked each frame; false (the default) keeps the scratch path.
    #[cfg(all(feature = "host-ferros", target_os = "ferros"))]
    fn bakes_own(&self) -> bool {
        false
    }

    /// One changed rect of the frame into the surface, baked ([`crate::host::panel::Bake`], the display's own: `Bake::row` gives the codes the host's bake of a scratch row gives): `rows` holds the rect's rows of the surface, `stride` pixels apart, the rect's columns at `fx + rect.x0 .. fx + rect.x1`. Called only after [`Self::bakes_own`] said yes this frame and the display bakes; every pixel of the rect must be written (nothing lies under it).
    #[cfg(all(feature = "host-ferros", target_os = "ferros"))]
    fn present_baked(&mut self, _rect: crate::canvas::PixelRect, _rows: &mut [u64], _stride: usize, _fx: usize, _bake: &crate::host::panel::Bake) {}

    /// No pixel of the app's frame is see-through: a host that composes windows (ferros's display) never reads what the window covers. False (the default).
    fn opaque(&self) -> bool {
        false
    }

    /// The app's colour is absolute: a host that adapts windows to the room (ferros's display since 2026-12-04, its ambient and paper modes) shows this one thru identity instead, so a camera's preview, a picture or a video keeps its own white while the windows around it follow the room (ferros_sys `window::ABSOLUTE`, the mode byte's bit 5). False (the default); asked each frame, so an app can answer by its screen.
    fn absolute(&self) -> bool {
        false
    }

    /// Draw on fluor's GPU (macOS always presents thru wgpu; Linux with fluor's `gpu` feature): `Some` asks for a device with these features and limits, made once, on the adapter that presents to the window, before [`Self::init`]. `None` (the default) keeps Linux on softbuffer and gives macOS a plain device.
    #[cfg(fluor_gpu)]
    fn gpu_request(&self, _adapter: &wgpu::Adapter) -> Option<super::gpu::GpuRequest> {
        None
    }

    /// fluor's device is made (after [`Self::gpu_request`], before [`Self::init`]): the app keeps a clone to draw on it.
    #[cfg(fluor_gpu)]
    fn gpu_ready(&mut self, _gpu: &super::gpu::Gpu) {}

    /// The app's picture under the chrome this frame, drawn on fluor's device and submitted by the end of [`Self::render`], the size of the pass-0 viewport: fluor's present lays it under the chrome inside the window's clip mask, so `render` paints only what goes over it (the scratch transparent elsewhere). Asked once per frame, right after the pass-0 render; the presents in between (the drag fast path, an OS expose) lay the last one under, at the window's place. Default: none.
    #[cfg(fluor_gpu)]
    fn under_layer(&mut self) -> Option<super::gpu::UnderLayer> {
        None
    }

    /// Per-hit-id overlay delta table for THIS frame. The host runs one walk over `hit_test_map()` after finalize+shadow; for each pixel `i`, if `current[id] != last_applied[id]`, it wrap-adds the prior delta back and wrap-subs the current delta in `persistent_screen` (visible-RGB space). Apps return a slice where entry `[id]` is the visible-RGB delta to apply to pixels marked with that hit id this frame (e.g. the hover tint when a button is hovered, zero otherwise). Length must equal `registry.next_id` (= 1 + number of registered hit zones); IDs past the slice are treated as zero-delta. Default impl: empty slice (no overlay tints, no allocations).
    ///
    /// Takes `&mut self` so apps can build the table by walking their [`crate::host::widget::Container`] (which threads `&mut dyn Widget` thru `visit`) — see [`crate::host::widget::build_overlay_deltas`] for the canonical one-liner implementation.
    fn overlay_deltas(&mut self) -> Vec<u32> {
        Vec::new()
    }

    /// Per-hit-id bbox table for THIS frame, PARALLEL to [`Self::overlay_deltas`] — entry `[id]` is the pixel bbox of that widget, or `None`.
    /// Lets the host bound the overlay tint scan to each hovered widget's rect instead of scanning the whole window every frame (the tint only touches pixels where `hit_map == id` inside the rect).
    /// `None` entries (and the default empty slice) fall back to a full-window scan for those ids — correct, just slower.
    /// Build via [`crate::host::widget::build_overlay_bboxes`].
    fn overlay_bboxes(
        &mut self,
        _viewport_w: usize,
        _viewport_h: usize,
    ) -> Vec<Option<crate::canvas::PixelRect>> {
        Vec::new()
    }

    /// The consumer's hit-test map, handed to the host: `Some((map, win_w, win_h))` where `map.len() >= win_w * win_h` (one [`crate::paint::HitId`] per pixel). With a [`super::chrome_widget::DefaultChrome`] it is `Some(self.chrome.hit_map_mut())`.
    /// The host owns its frame boundary as it owns the scratch's: before every `render` it moves the map with the frame's scroll and clears it over the frame's damage ([`crate::paint::scroll_hits`], [`crate::paint::clear_hits`]), so the map starts each frame empty and `render` only claims, front to back. An app never clears or moves it. Between frames the host reads it for the pointer and the hover overlay.
    /// Default `None` = no hit map: no clicks routed by pixel, no hover overlay.
    fn hit_test_map(&mut self) -> Option<(&mut [crate::paint::HitId], usize, usize)> {
        None
    }

    /// The same map as [`Self::hit_test_map`], as the [`crate::paint::HitMap`] holding it, for a host that has somewhere else for the frame's claims to land: the ferros host lends it the display's hit plane (ferros docs/HITMAP.md "The plane is the map"), so the display reads the app's ids with no copy. With a [`super::chrome_widget::DefaultChrome`] it is `Some(self.chrome.hit_map())`.
    /// While it is lent the ferros host writes ids at rest only (no finger down, no scroll): the frames in between claim into the map's own memory, which nobody reads, and between frames the map is the plane shown, so the app reads what the display reads.
    /// Default `None`: the host keeps to [`Self::hit_test_map`], the app's own memory, as every host did before.
    fn hit_map(&mut self) -> Option<&mut crate::paint::HitMap> {
        None
    }

    /// Does the host keep its built-in zoom chords — Ctrl/Cmd + `=` `+` `-` `0` and Ctrl/Cmd +
    /// scroll? Default yes, which is right for an app whose content fluor itself scales.
    ///
    /// Return `false` when the app must see every chord the user types. A remote-desktop viewer is
    /// the clear case: it forwards keys to another machine, so a swallowed Ctrl+`-` is a keystroke
    /// the remote never receives — the user presses "zoom out" in the guest's editor and nothing
    /// happens anywhere, because the host quietly zoomed its own window instead. Intercepting
    /// input on behalf of an app that wants none of it is the host overstepping; this lets the app
    /// say so. Everything else (window chrome, the title bar, non-chord keys) is unaffected.
    fn builtin_zoom_chords(&self) -> bool {
        true
    }

    /// Cursor icon at `(x, y)` in viewport pixel coords. Called whenever the cursor moves. Returns a fluor-native [`crate::event::CursorIcon`]; the host translates to its platform's cursor type before calling `set_cursor` on the OS window.
    fn cursor_for(&self, x: Coord, y: Coord, ctx: &Context) -> FCursorIcon;

    /// When to wake up next (animation timers, blinks). `None` = wait for input only. The host calls this once per `about_to_wait` cycle and feeds it into `ControlFlow::WaitUntil`.
    ///
    /// Returning an instant that is already due means "wake me every frame" — the usual way to
    /// drive an animation. The host FLOORS such a deadline one frame into the future: a real
    /// animator still runs at ~vsync, while a condition that never clears degrades to a bounded
    /// frame rate instead of spinning the event loop as fast as the CPU allows. Deadlines in the
    /// future are honoured exactly, so short timers keep their schedule.
    fn wake_at(&self) -> Option<Instant> {
        None
    }

    /// Called once per `about_to_wait` cycle (after the host's own platform polling). Drive time-based state here — blink timers, animation tweens, drag-scroll. Return `true` if state changed and a redraw is needed; the host will call `request_redraw` for you.
    /// One-shot ABSOLUTE zoom request — e.g. a restored per-device zoom setting. Polled by the host each idle pass BEFORE tick; `Some(ru)` applies exactly like a user zoom (clamped, full repaint, `on_resize` propagation) and the app must return it at most once (take semantics). Default: never.
    fn take_zoom_request(&mut self) -> Option<f32> {
        None
    }

    /// One-shot window-geometry restore — `(outer x, outer y, inner w, inner h)` in physical pixels, the same convention [`WindowHandle::outer_position`]/[`inner_size`](WindowHandle::inner_size) report for saving. Polled beside the zoom request; the host applies the size always but the POSITION only when the point still lands on a live monitor (a saved spot on an unplugged screen must not strand the window off-desktop). Take semantics like the zoom.
    fn take_window_geometry_request(&mut self) -> Option<(i32, i32, u32, u32)> {
        None
    }

    fn tick(&mut self, ctx: &mut Context) -> bool {
        let _ = ctx;
        false
    }

    /// User-event payload arrived from a background thread via [`EventLoopProxy::send_event`]. Typical use: a network task completed, an avatar download finished, a key-ceremony hit a milestone — the task sends the appropriate variant; this method routes it to the right state-machine handler and (usually) calls `ctx.window.request_redraw()` to repaint with the new state. The returned [`EventResponse`] goes thru the same host dispatch as `on_event`'s — so a background trigger can drive window-state changes (chiefly `ShowWindow` for a second-launch handoff). Default `Pass` for apps that declared `type UserEvent = ()`.
    fn on_user_event(&mut self, event: Self::UserEvent, ctx: &mut Context) -> EventResponse {
        let _ = (event, ctx);
        EventResponse::Pass
    }

    /// Whether the window should be created INVISIBLE — the resident/background launch (`--background`-style flags): the app boots, network comes up, but no surface shows until an explicit [`EventResponse::ShowWindow`]. Consulted once at window creation. Default `false` (normal visible launch).
    fn start_hidden(&self) -> bool {
        false
    }

    /// The window is being closed — by the OS (`WindowEvent::CloseRequested`: Alt-F4, taskbar close) or by the app's own chrome close button ([`EventResponse::Close`]). Return `true` to stay RESIDENT: the host hides the window (`set_visible(false)`) and the process keeps running — network, timers, everything — until an [`EventResponse::ShowWindow`] surfaces it again. Return `false` (the default) for the normal exit. The app is the policy owner: track your own hidden state here, and its end in [`Self::on_window_shown`].
    fn on_close_requested(&mut self) -> bool {
        false
    }

    /// The host just made the window visible again: an [`EventResponse::ShowWindow`] or [`EventResponse::Raise`], or a macOS Dock click (which reaches the application, never the app's event handlers).
    /// The counterpart of the hide that [`Self::on_close_requested`] asked for — fires on every such surfacing, hidden before or not, so an app's visible flag can simply follow it.
    /// Default: ignored.
    fn on_window_shown(&mut self) {}

    /// Initial visible-window size when the app first opens, given the monitor dimensions in pixels. Default returns half the monitor in each axis (the conventional "open at a reasonable fraction of the display, centred" desktop convention) — apps with strong aspect-ratio opinions (Photon's portrait launch window, fixed-aspect editors) override. Return `(width, height)`; the host clamps each to ≥ 1 and centres the window on the monitor.
    fn initial_size(&self, monitor: (u32, u32)) -> (u32, u32) {
        (monitor.0 / 2, monitor.1 / 2)
    }

    /// Whether the currently-focused widget wants the soft keyboard up. Polled by the Android host after each input event so the Activity can raise/dismiss the IME. `Some(true)` = the host should show the keyboard, `Some(false)` = hide, `None` = no change. Default `None` for apps that don't have text input. Desktop hosts ignore this — IME shows whenever a text field is focused on most desktop platforms anyway.
    ///
    /// `&mut self` so apps can implement "show on transition" via a one-shot pending flag that this call clears — repeated polls without a focus change return `None` and the Activity doesn't churn the IME.
    fn wants_keyboard(&mut self) -> Option<bool> {
        None
    }

    /// The soft keyboard's place changed: `rows` of the app's frame, counted up from its bottom, are under the keyboard now (0: no keyboard). The frame never resizes for it; an app keeps what is being typed into above those rows (scrolls the focused field into view, lifts a bottom-anchored compose bar). Told by the ferros host as the system keyboard comes, moves and goes (ferros WINDOWS.md "The keyboard"). Default: ignored.
    fn on_keyboard_inset(&mut self, rows: u32) {
        let _ = rows;
    }

    /// The frame's safe area changed: where nothing of the system's covers the app (a [`SafeArea`]), so it keeps its own buttons and text there. The frame reaches the glass's edge and the system's controls float in front of its corners; the rest of the frame is still drawn, under them. Told by the ferros host when the window first shows and as its full screen turns (ferros WINDOWS.md "Drawn under the controls"); the keyboard is [`Self::on_keyboard_inset`]'s, apart from it. Other hosts never call it: there the whole frame is the app's. Default: ignored.
    fn on_safe_area(&mut self, area: SafeArea) {
        let _ = area;
    }

    /// HONEST IME EDITOR, read half: the focused textbox's full text + cursor (in CHARS — the host converts to UTF-16). The Android host mirrors this to the InputConnection so `getTextBeforeCursor`-style queries answer TRUTHFULLY — Google voice typing reads the field back continuously and aborts mid-sentence against an editor that claims to be empty. Default: no editor (`None`).
    fn ime_editor_state(&mut self) -> Option<(alloc::string::String, usize)> {
        None
    }

    /// HONEST IME EDITOR, write half: replace char range `[start, end)` of the focused textbox with `s` (cursor lands after the insertion). This is how commitText / setComposingText / setComposingRegion / deleteSurroundingText express themselves as TRUE range edits instead of backspace-replay at the cursor. Default: no-op.
    fn ime_replace_chars(&mut self, _start: usize, _end: usize, _s: &str, _text: &mut TextRenderer) {}

    /// One-shot: the app cleared its text field programmatically (e.g. sent a message), so the Android host should `InputMethodManager.restartInput` to reset the IME's stale composing buffer — otherwise a predictive keyboard re-materialises the just-sent text on the next keystroke. Default `false` (no-op); drained per poll like [`FluorApp::wants_keyboard`].
    fn wants_input_reset(&mut self) -> bool {
        false
    }
}

/// Run the desktop host until the window closes. Builds an `EventLoop` typed on `A::UserEvent` so background-thread wake-ups via the WakeSender route thru [`FluorApp::on_user_event`]. The proxy is created up-front, wrapped in a [`winit_compat::WinitWakeSender`], and handed to the app via [`FluorApp::set_event_proxy`] BEFORE the event loop starts, so apps can clone-and-ship the Arc to background tasks during their own constructor or [`FluorApp::init`].
/// The app renders at the depth its `FluorApp` impl names (`P`, inferred from it); the present takes it to the 8-bit window surfaces ([`crate::paint::Finalize`]).
#[cfg(feature = "host-winit")]
pub fn run_app<P: Finalize, A: FluorApp<P> + 'static>(app: A) -> Result<(), EventLoopError> {
    run_app_recoverable(app).1
}

/// Like [`run_app`] but the app SURVIVES the loop: on return the caller gets it back alongside the verdict — `Err` means the loop died out from under a living app (the X-death class: winit's x11rb dispatch error exits the loop with a code instead of killing the process), and the caller may keep running it display-free (photon's headless lifeline, docs/headless-lifeline.md there).
#[cfg(feature = "host-winit")]
pub fn run_app_recoverable<P: Finalize, A: FluorApp<P> + 'static>(
    mut app: A,
) -> (A, Result<(), EventLoopError>) {
    let mut builder = EventLoop::<A::UserEvent>::with_user_event();
    // X11 FIRST on Linux whenever an X display exists (XWayland on a Wayland desktop included): fluor composites into one transparent spanning surface, and only X11 gives it the click-thru input region (XShape) and a buffer that is always the last frame. Under native Wayland the whole spanning surface took the pointer and the drag shifted stale buffers (Emma's Arch laptop, 2026-10-25). Native Wayland remains the fallback when no X display is offered.
    #[cfg(target_os = "linux")]
    if std::env::var_os("DISPLAY").is_some_and(|d| !d.is_empty()) {
        use winit::platform::x11::EventLoopBuilderExtX11;
        builder.with_x11();
    }
    let event_loop = match builder.build() {
        Ok(l) => l,
        Err(e) => return (app, Err(e)),
    };
    let proxy = event_loop.create_proxy();
    let wake: alloc::sync::Arc<dyn super::WakeSender<A::UserEvent>> =
        alloc::sync::Arc::new(winit_compat::WinitWakeSender::new(proxy));
    app.set_event_proxy(wake);
    let mut shell = DesktopShell::new(app);
    let res = event_loop.run_app(&mut shell);
    (shell.into_app(), res)
}

// ============================================================================ Everything below this point is `host-winit`-only — DesktopShell + winit event loop. AndroidShell lives at [`crate::host::android::shell`]. ============================================================================

/// Visible-window placement inside the fullscreen compositor surfaces. fluor runs fullscreen transparent OS windows owning each display — the "window" the consumer paints into is a sub-rect at `(x, y)` with `(w, h)` pixels. `(x, y, w, h)` are GLOBAL virtual-desktop units (winit's monitor-position space); each surface blits the window at `(x, y) − surface.origin`, so on a single monitor at origin (0, 0) these are numerically the old screen-space coords. WindowRect is mutated by drag-to-move (changes `x, y`) and resize-drag (changes `w, h`); both are in-buffer operations that don't touch the OS window geometry.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg(feature = "host-winit")]
struct WindowRect {
    x: i32,
    y: i32,
    w: u32,
    h: u32,
}

/// Damage-clipped fill(0) — wipes only the `rect` sub-region of `scratch` (viewport-flat slice, row-major width `win_w`). Replaces a full-buffer `fill(0)` so pixels outside the damage rect persist between frames. Each row inside the rect uses the SIMD-friendly slice `fill(0)` so the per-row cost is the same as the full-buffer call, just over fewer rows.
#[cfg(feature = "host-winit")]
fn clear_scratch_rect<P: Pixel>(scratch: &mut [P], win_w: usize, rect: crate::canvas::PixelRect) {
    if rect.is_empty() {
        return;
    }
    // WHY/PROOF: win_w is the OS window's width, 0 while minimized, and rect is the app's damage rect, which can overhang the scratch — the division and the row fills would panic.
    let win_h = scratch.len() / win_w.max(1);
    let y0 = rect.y0.min(win_h);
    let y1 = rect.y1.min(win_h);
    let x0 = rect.x0.min(win_w);
    let x1 = rect.x1.min(win_w);
    if x0 >= x1 || y0 >= y1 {
        return;
    }
    for y in y0..y1 {
        let row_base = y * win_w;
        scratch[row_base + x0..row_base + x1].fill(P::EMPTY);
    }
}

/// One per-monitor OS surface in the fullscreen-compositor model — a fullscreen borderless transparent window pinned to its monitor, plus the per-surface presentation state.
/// Phase A holds exactly ONE of these (the primary monitor); the multi-monitor phases spawn one per output and route events by `WindowId`.
/// A connected monitor's geometry in GLOBAL desktop units, tracked independently of the OS
/// surfaces. On macOS/Windows there is one surface per monitor so the two lists line up; on Linux
/// ONE surface spans the entire desktop (Mutter-family WMs refuse to leave per-monitor windows on
/// their monitors — see `resumed`), so monitor geometry has to live somewhere other than `surfaces`.
#[cfg(feature = "host-winit")]
#[derive(Clone, Copy, Debug)]
struct MonitorRect {
    origin: (i32, i32),
    size: (u32, u32),
    work_area: (i32, i32, u32, u32),
}

#[cfg(feature = "host-winit")]
struct MonitorSurface {
    /// The fullscreen borderless transparent OS window covering this monitor.
    window: Arc<Window>,
    /// The winit monitor this surface is pinned to; geometry refreshes (rotation, hotplug) re-read from here.
    #[allow(dead_code)]
    monitor: winit::monitor::MonitorHandle,
    /// This monitor's top-left corner in virtual-desktop units — physical px on X11/Windows, POINTS on macOS (recovered as winit's physical position ÷ scale, which is exact because winit derives the physical values FROM the native point layout by multiplying).
    origin: (i32, i32),
    /// This monitor's size in desktop units (= the OS surface buffer size on X11/Windows; points on macOS, backing buffer = `backing()`).
    size: (u32, u32),
    /// The monitor scale factor as reported by winit.
    scale: f64,
    /// Surface backing pixels per desktop unit — 1.0 on X11/Windows (physical-pixel desktop), the monitor scale on macOS (point desktop).
    pixel_ratio: f64,
    /// This monitor's work area `(x, y, w, h)` in GLOBAL desktop units — the monitor minus panels/taskbars, via [`monitor_work_area`].
    work_area: (i32, i32, u32, u32),
    /// The GPU present for this surface (macOS always; Linux with the `gpu` feature when the app asked for fluor's device — softbuffer otherwise).
    #[cfg(fluor_gpu)]
    presenter: Option<super::gpu::Presenter>,
    /// softbuffer surface for this window (Linux/X11, Redox); `None` on Windows which presents via UpdateLayeredWindow directly, and on Linux when the GPU presents.
    #[cfg(not(target_os = "macos"))]
    surface: Option<softbuffer::Surface<Arc<Window>, Arc<Window>>>,
    /// Persistent surface-sized pixel buffer, owned by us. Survives across frames so post-finalize overlays (hover/focus tint diffs, blinkey) can mutate just a few pixels each frame without re-running finalize for the whole window. The platform's softbuffer / wgpu back buffer may rotate or arrive stale; we always memcpy this over it just before `present()` so the platform buffer's prior state doesn't matter. Resized when the surface size changes.
    persistent_screen: Vec<u32>,
    /// `false` until the first `WindowEvent::Resized` (or creation-at-known-size) confirms the OS surface is allocated at real geometry — painting before that positions chrome against a stale rect.
    surface_ready: bool,
    /// The window doesn't currently intersect this surface — present nothing, accept no input.
    dormant: bool,
    /// This surface's OS window has keyboard focus; the shell's `is_focused` is the any() fold over all surfaces.
    focused: bool,
    /// One-shot per-surface full-repaint request — set when the window enters this surface (phase B) so its first composite refills the buffer; cleared by `composite_and_present`.
    needs_full_blit: bool,
    /// Last input region pushed to the OS for this surface, in surface-local desktop units, `(0, 0, 0, 0)` meaning fully click-thru. Used by [`DesktopShell::push_input_region`] to dedupe the XShape call (and the macOS `set_cursor_hittest` equivalent).
    last_input_region: (i32, i32, u32, u32),
    /// Last BOUNDING shape sent for this surface (Linux, no compositor): the window's silhouette as row-run rectangles in surface-local backing pixels, read off the carved clip mask after each composite. `None` until the first send; deduped so an unchanged silhouette costs nothing.
    #[cfg(target_os = "linux")]
    last_bounding: Option<Vec<(i32, i32, u32, u32)>>,
}

#[cfg(feature = "host-winit")]
impl MonitorSurface {
    /// Backing-pixel dimensions of this surface's present buffers: desktop units × `pixel_ratio`, rounded. On X11/Windows `pixel_ratio` is 1.0 so this IS `size`; on macOS `size` is points and this is the Retina backing buffer. Rounding convention for ALL unit→backing conversions in this file: multiply by the ratio, then `.round()` (ties away from zero).
    fn backing(&self) -> (usize, usize) {
        (
            // WHY/PROOF: size and pixel_ratio are the OS's, and a 0-px side (minimized, mid-unplug) would size a zero-length present buffer.
            ((self.size.0 as f64) * self.pixel_ratio).round().max(1.0) as usize,
            ((self.size.1 as f64) * self.pixel_ratio).round().max(1.0) as usize,
        )
    }

    /// Part of the persistent buffer changed (backing pixels): the GPU present uploads it. Nothing to track for the CPU presents, which copy the buffer whole.
    #[allow(unused_variables)]
    fn mark(&mut self, x0: i32, y0: i32, x1: i32, y1: i32) {
        #[cfg(fluor_gpu)]
        if let Some(p) = self.presenter.as_mut() {
            p.mark(x0, y0, x1, y1);
        }
    }

    /// This monitor's rect in GLOBAL desktop units, in the tuple shape [`intersect_rect`] speaks.
    fn rect(&self) -> (i32, i32, u32, u32) {
        (self.origin.0, self.origin.1, self.size.0, self.size.1)
    }
}

/// Dual-raster gate for mixed-DPI straddles (phase C). `true` = while the window straddles a surface whose scale differs from `window_scale`, the app is re-rendered once per extra scale (full repaint at that density) so BOTH halves are native-crisp. `false` = the documented perf escape hatch: every surface composites from the home pass — still pixel-correct on X11/Windows (every pass shares the window dims there, the far half just rasterizes at home density), but on macOS pass dims differ per scale so the far half would blit at the wrong size; flip this off only for X11 perf triage.
#[cfg(feature = "host-winit")]
const STRADDLE_DUAL_RASTER: bool = true;

/// One rasterization pass at a specific monitor scale (phase C). Pass 0 is the shell's own `viewport` + `scratch` + `clip_mask` trio at `window_scale`; a `RasterPass` exists ONLY for an involved surface whose scale differs mid-straddle (deduped by scale, dropped when the straddle ends).
/// Pass geometry: on X11/Windows desktop units are physical px, so every pass shares the window dims and the density difference enters purely thru `viewport.ru` (= user ru × pass scale ÷ `window_scale`). On macOS desktop units are POINTS, so pass dims = points × pass scale and `ru` stays the bare user zoom — fluor's layout is span-relative, so the scaled dims already carry the density and the two passes lay out identically at different pixel counts.
#[cfg(feature = "host-winit")]
struct RasterPass<P: Pixel> {
    scale: f64,
    viewport: Viewport,
    scratch: Vec<P>,
    clip_mask: Vec<u8>,
}

/// The host's adapter — owns platform handles + the consumer's `App`, dispatches events thru the trait. Not user-facing; constructed by [`run_app`].
///
/// **Compositor architecture.** The OS window is fullscreen borderless transparent — fluor owns the entire screen buffer. The consumer paints into a window-sized scratch buffer (sized to `viewport` = `window_rect.w × window_rect.h`); the host then blits that scratch into the screen buffer at the `window_rect` offset. Pixels outside the window stay α=0 so the OS compositor shows whatever's behind us. Click-thru is via a per-resize input-region call (set later, see step 2 of the fullscreen-compositor pivot) so clicks outside `window_rect` route to whatever's underneath.
#[cfg(feature = "host-winit")]
struct DesktopShell<A: FluorApp<P>, P: Finalize> {
    app: A,
    /// Per-monitor OS surfaces. Phase A: exactly one entry (the primary monitor), created in `resumed`; empty until then.
    // Empty until `resumed` creates the first OS window and shrinks on a monitor unplug, so every lookup by `home` or a surface index goes thru get() (WHY/PROOF: the OS decides when surfaces exist).
    surfaces: Vec<MonitorSurface>,
    /// Every connected monitor's geometry, PRIMARY FIRST. Distinct from `surfaces` because Linux
    /// runs a single desktop-spanning surface: this is the only place that still knows where one
    /// monitor ends and the next begins (maximize, move-to-monitor, initial centring).
    monitors: Vec<MonitorRect>,
    /// The window size actually CHOSEN — the app's `initial_size`, or whatever the user last
    /// resized to — as opposed to whatever currently fits. A geometry change that shrinks the
    /// desktop clamps the window down; without remembering the intent, a screen that shrinks and
    /// grows back (the fgtw host resolution tracking a remote viewer's window, which cycles all
    /// session) would ratchet the window smaller every time and never restore it. `(0, 0)` = unset.
    desired_size: (u32, u32),
    /// Index of the surface that owns tick/render/maximize — the surface the window (mostly) lives on; re-elected by [`Self::update_home`] on every `window_rect` mutation.
    home: usize,
    /// Index of the taskbar-visible surface (the one that keeps title + icon + alt-tab presence); every other surface is skip-taskbar'd at creation.
    anchor: usize,
    /// The monitor scale the window geometry was last rebased to (phase-C DPI model). Set to the home surface's scale at creation; re-anchored by [`Self::settle_rebase`] at settle points (drag release, maximize, home ScaleFactorChanged).
    window_scale: f64,
    /// PASS-0 consumer-visible viewport — sized to the window's pixel dims at `window_scale` density (= `window_rect.w × h` on X11/Windows, `window_rect` points × `window_scale` on macOS), NOT the screen. Together with `scratch` + `clip_mask` this trio IS raster pass 0; `extra_passes` holds the straddle-only passes at other scales.
    viewport: Viewport,
    /// Where the visible window lives, in GLOBAL virtual-desktop units (winit's monitor-position space; physical px on X11/Windows, points on macOS). Driven by drag-to-move + resize-drag; on a single monitor at origin (0, 0) these are numerically the old screen-buffer coords.
    window_rect: WindowRect,
    /// Pass-0 window-sized scratch buffer. The consumer renders into this (at viewport dimensions); the host runs `finalize_for_os` on it with the window-space clip mask, then blits row-by-row into each involved surface's buffer at `(window_rect.xy − surface.origin) × pixel_ratio`. Resized on `window_rect` size change.
    scratch: Vec<P>,
    /// Straddle-only raster passes at scales other than `window_scale` (phase C) — see [`RasterPass`]. Empty except while the window straddles a differing-scale surface with [`STRADDLE_DUAL_RASTER`] on.
    extra_passes: Vec<RasterPass<P>>,

    // --- Shared resources ---
    text: Option<TextRenderer>,
    /// Window-shape clip mask, one byte α per pixel. Sized to `viewport` (= window-space, NOT screen-space). The consumer carves shape into it (rounded corner cutouts etc.); `finalize_for_os` multiplies it into each pixel's α at the scratch-buffer boundary before the host blits to screen. Default `255` (fully visible) means a consumer that doesn't touch it gets a rectangular window.
    clip_mask: Vec<u8>,
    /// Last known cursor position in GLOBAL virtual-desktop units — surface-local position + that surface's origin, updated on every `CursorMoved`. On a single monitor at origin (0, 0) these equal the old screen-space values.
    cursor_x: Coord,
    cursor_y: Coord,
    modifiers: ModifiersState,

    // --- Self-driven resize tracking. fluor owns the input side of the resize-drag loop on every platform: on edge-press we capture start geometry; on cursor-move we compute the new target geometry and push it to the OS via request_inner_size + set_outer_position. The OS confirms via Resized events which trigger the actual surface resize + paint — keeping buffer size == window size always, eliminating X11 PutImage mismatch smear. Replaces the WM-driven drag_resize_window path AND the macOS NSEvent polling hack with one unified flow.
    is_dragging_resize: bool,
    resize_edge: ResizeEdge,
    drag_start_size: (u32, u32),
    drag_start_window_pos: (i32, i32),
    drag_start_cursor_screen_pos: (i32, i32),

    // --- Drag-to-move tracking. In the fullscreen-compositor architecture the OS window is fullscreen and `window.drag_window()` doesn't move anything — we move our internal `window_rect` inside the screen buffer instead. On press we capture the cursor's screen position + window_rect origin; on cursor-move we update window_rect.x/y by the delta. The actual screen-buffer shift happens at vsync (RedrawRequested) via paint::shift_screen_wrap — skipping consumer render + finalize + shadow entirely during the drag. On drag release, a request_redraw kicks off a clean full re-render that overwrites the wrap artefacts.
    is_dragging_move: bool,
    /// Press-hold-release + drag-off-cancel arbiter (shared with the Android host). Fed the hit id under the cursor at each mouse down / move / up; gates action dispatch to a validated release and surfaces the currently-held id for the "held" colour. See [`crate::host::pointer`].
    pointer: crate::host::pointer::PointerArbiter,
    /// Click hit a drag-eligible area; a CursorMoved past the OS drag threshold commits the move-drag (1:1 tracking from the press point) and cancels the press's pending activation. Set on `EventResponse::StartWindowDrag`; cleared on mouse release. A click with zero motion never commits because the commit lives in the CursorMoved arm, so click-without-drag stays free of wrap-shift artefacts.
    move_drag_armed: bool,
    drag_move_anchor_screen: (i32, i32),
    drag_move_rect_start: (i32, i32),
    /// Last window_rect (x, y, w, h) that was actually painted, in GLOBAL virtual-desktop units like `window_rect` itself. Set after every render_frame; consulted at drag-move vsync ticks to compute the (dx, dy) delta to feed into `shift_screen_wrap`. Without this we'd have no way to know "how much did the window move since the last frame" because the cursor anchor describes total drag distance, not per-frame increment.
    last_painted_rect: WindowRect,
    /// Saved `window_rect` (GLOBAL virtual-desktop units) from BEFORE the last `EventResponse::ToggleMaximized` set us work-area-sized. `Some` ⇒ we're currently in the maximized state and the next toggle restores from here; `None` ⇒ we're at user-sized and the next toggle saves+grows. Drag-to-move while maximized currently drags the screen-sized rect (weird but harmless); a future iteration could auto-unmaximize on drag like most WMs.
    saved_rect_for_maximize: Option<WindowRect>,

    /// Tracks `WindowEvent::Focused` folded over every surface (any() of `MonitorSurface::focused`) so the drop shadow can dim when the window is inactive — focused windows cast a stronger shadow (`SHADOW_SEED_FOCUSED`), unfocused ones use a quarter-strength shadow (`SHADOW_SEED_UNFOCUSED`).
    is_focused: bool,
    /// The display is dark (macOS: asleep, or the session is not the active one — host/macos_screen.rs). Folded into `is_focused`: screen off reads as the app losing focus (Nick 2026-10-15).
    display_asleep: bool,
    /// The modifiers held as raw (X Input 2.2) key events report them, one bit each: Super left, Super right, Shift left, Shift right. Raw because the desktop's move-to-monitor chord is grabbed by the window manager, so the window's own key events never see it (see `raw_key`).
    #[cfg(target_os = "linux")]
    raw_mods: u8,

    /// Live render-pipeline counters. Updated every `render_frame` call (composite-time EMA + frame counter); rendered to a bottom-of-window debug strip when [`paint::DEBUG_SHOW_FPS`] is set via the `[]f` chord.
    debug_stats: crate::paint::DebugStats,

    /// Frame-level damage accumulator. Reset at the top of each `render_frame`; passed to the consumer via [`Context::damage`]; read back after consumer render to drive damage-clipped composite and the [`paint::DEBUG_SHOW_DAMAGE`] outline overlay.
    pending_damage: crate::canvas::Damage,
    /// FPS strip active state from the previous frame. When it toggles `true → false`, this frame's damage_clip must include the strip bbox so the just-vanished strip pixels get cleared from scratch (and propagated into persistent_screen via finalize). Tracked instead of a generic `prev_damage_clip` union to avoid sticky viewport-sized damage on hover frames after any prior full repaint.
    last_strip_active: bool,
    /// Set by any event that destroys the chrome perimeter + shadow band content in the surfaces' `persistent_screen` buffers: drag release, resize, zoom, focus change. Consumed once per `render_frame` to switch from incremental mode to full-repaint mode (wipe the involved surfaces' buffers, finalize copies every pixel, paint_shadow runs once into the fresh band). Replaces every prior geometric-equality check on `damage_clip`.
    pending_full_repaint: bool,
    /// Linux: a size the window manager imposed on the spanning surface that we already pushed back on once (see handle_surface_resized); cleared by every layout rebuild.
    /// The same size imposed a second time is adopted, so a WM that insists can never start a resize loop.
    #[cfg(target_os = "linux")]
    span_pushed_back: Option<(u32, u32)>,
    /// The position the window manager last imposed on Linux's spanning surface, and when fluor moved it back. Muffin puts the desktop-wide surface at the origin of the monitor it decides the window lives on — at launch the one under the pointer, and again later at moments of its own — so the app drew one monitor-width off, its controls and close button off-screen (2026-11-04). Every such move is answered by moving back; only the same position imposed again within a second is adopted, so an insistent WM cannot start a loop.
    #[cfg(target_os = "linux")]
    span_moved_back: Option<((i32, i32), std::time::Instant)>,
    /// When the host started, and when the visible window last changed monitor — what tells a window manager's move of the spanning surface apart from a request: one in the first moments is its placement of a new window, one right after fluor's own move-to-monitor is the WM acting on the same Super+Shift+Arrow ([`Self::handle_surface_moved`]).
    #[cfg(target_os = "linux")]
    started: std::time::Instant,
    last_monitor_move: Option<std::time::Instant>,
    /// macOS: whether WE hid the OS pointer with `NSCursor.hide` (counted, so it must be balanced by exactly one `unhide`). winit's `set_cursor_visible(false)` is a cursor RECT with an invisible cursor, which AppKit only honours on a key window whose rects it consults — on this click-thru, multi-surface compositor the arrow simply stayed (field 2026-09-20: "a normal teeny tiny one" beside the painted shape). Hiding the pointer process-wide is what a viewer painting the host's cursor actually wants, and it is undone the moment the app asks for any other icon or the pointer leaves.
    #[cfg(target_os = "macos")]
    os_cursor_hidden: bool,
    /// Frames of extra self-driven redraw to pump after a surface wakes (cross-monitor move / window
    /// entering a dormant surface). A freshly-reconfigured macOS `CAMetalLayer`, newly attached to a
    /// window just shown on a different display, routinely doesn't display its FIRST presented
    /// drawable — it needs a vsync cycle or two. On a live video feed later frames cover for that,
    /// but on a static screen no further redraws arrive and the one undisplayed frame stays black
    /// (the "move to the other monitor → solid black, stays black" field report). Set on wake,
    /// decremented each home `RedrawRequested`, each tick re-requesting a redraw so the reconfigured
    /// layer gets several presents of the (already-correct) persistent_screen regardless of input.
    wake_pump: u8,
    /// Which hit-ids the overlay wrote to persistent_screen LAST frame. Used so a transition (an id that was tinted, no longer is) still gets its pixels rewritten from scratch this frame to clear the prior tint. No tint magnitude is kept — the overlay just reads scratch and conditionally subtracts the current frame's delta. Re-sized to match the consumer's `overlay_deltas().len()` each frame (extended with `false` if the app registered new IDs since last frame; shrunk only on a full repaint). Cleared whenever `persistent_screen` is wiped.
    last_overlay_active: Vec<bool>,
    /// Last-seen value of `paint::DEBUG_SHOW_HITMASK`. When this differs from the current atomic value at the top of `render_frame`, we promote to a full repaint so the new finalize behavior (FORCE_OPAQUE-style scalar debug path / no shadow) lands across the whole window in one frame.
    last_hitmask: bool,
    /// Last-seen value of `paint::DEBUG_SHOW_ALPHA`. Same transition logic as `last_hitmask` — toggling alpha-viz changes finalize's debug branch, which requires a full repaint to refresh persistent_screen.
    last_alpha_mode: u8,
    /// Last-seen value of `paint::DEBUG_SHOW_OPAQUE_SCAN`. Same transition logic as `last_hitmask` — toggling the opaque-scan tint changes what finalize stamps into persistent_screen (every interior pixel gains +16 blue while on; goes back to clean copy while off), so the next frame must be a full_repaint to wash the entire silhouette interior in one shot rather than only the next incidentally-damaged sub-rect.
    last_opaque_scan: bool,
    /// Dedicated staging buffer for the FPS strip (debug), at the frame's depth.
    /// Sized to `win_w × DEBUG_STRIP_H` lazily on first use; the strip rasterizes here in α + darkness, then goes in front of the frame's own pixels as it is converted into persistent_screen.
    /// Kept entirely separate from the app's scratch so the strip never contaminates the consumer's render path.
    strip_buf: Vec<P>,
    /// macOS click-thru: true when we've told the OS to ignore mouse events for this window (cursor is over a transparent area). A global NSEvent monitor polls cursor position to detect re-entry.
    #[cfg(target_os = "macos")]
    hittest_off: bool,
    #[cfg(target_os = "macos")]
    hittest_monitor: Option<super::macos_hittest::HittestMonitor>,
    /// fluor's GPU, made with the first surface (see [`FluorApp::gpu_request`]); `None` on Linux when the app did not ask or no adapter presents.
    #[cfg(fluor_gpu)]
    gpu: Option<super::gpu::Gpu>,
    /// The device was tried for (made or not): Linux asks the app once.
    #[cfg(fluor_gpu)]
    gpu_tried: bool,
    /// The app's layer from the last pass-0 render ([`FluorApp::under_layer`]).
    #[cfg(fluor_gpu)]
    under: Option<super::gpu::UnderLayer>,
}

#[cfg(feature = "host-winit")]
impl<A: FluorApp<P>, P: Finalize> DesktopShell<A, P> {
    /// Hand the app back after the loop ends — the recoverable-run contract (surfaces and their dead window handles drop here).
    fn into_app(self) -> A {
        self.app
    }

    fn new(app: A) -> Self {
        Self {
            app,
            surfaces: Vec::new(),
            monitors: Vec::new(),
            desired_size: (0, 0),
            home: 0,
            anchor: 0,
            window_scale: 1.0,
            viewport: Viewport::new(1, 1),
            window_rect: WindowRect {
                x: 0,
                y: 0,
                w: 1,
                h: 1,
            },
            scratch: Vec::new(),
            extra_passes: Vec::new(),
            text: None,
            clip_mask: Vec::new(),
            cursor_x: 0.0,
            cursor_y: 0.0,
            modifiers: ModifiersState::empty(),
            is_dragging_resize: false,
            resize_edge: ResizeEdge::None,
            drag_start_size: (0, 0),
            drag_start_window_pos: (0, 0),
            drag_start_cursor_screen_pos: (0, 0),
            is_dragging_move: false,
            pointer: crate::host::pointer::PointerArbiter::new(),
            move_drag_armed: false,
            drag_move_anchor_screen: (0, 0),
            drag_move_rect_start: (0, 0),
            last_painted_rect: WindowRect {
                x: 0,
                y: 0,
                w: 1,
                h: 1,
            },
            is_focused: true,
            display_asleep: false,
            #[cfg(target_os = "linux")]
            raw_mods: 0,
            debug_stats: crate::paint::DebugStats::default(),
            pending_damage: crate::canvas::Damage::new(),
            last_strip_active: false,
            pending_full_repaint: true,
            #[cfg(target_os = "linux")]
            span_pushed_back: None,
            #[cfg(target_os = "linux")]
            span_moved_back: None,
            #[cfg(target_os = "linux")]
            started: std::time::Instant::now(),
            last_monitor_move: None,
            #[cfg(target_os = "macos")]
            os_cursor_hidden: false,
            wake_pump: 0,
            last_hitmask: false,
            last_alpha_mode: 0,
            last_opaque_scan: false,
            strip_buf: Vec::new(),
            last_overlay_active: Vec::new(),
            saved_rect_for_maximize: None,
            #[cfg(target_os = "macos")]
            hittest_off: false,
            #[cfg(target_os = "macos")]
            hittest_monitor: None,
            #[cfg(fluor_gpu)]
            gpu: None,
            #[cfg(fluor_gpu)]
            gpu_tried: false,
            #[cfg(fluor_gpu)]
            under: None,
        }
    }

    /// The home surface's window handle, cloned — the drop-in replacement for the old single `self.window` Option (empty surfaces vec pre-`resumed` maps to `None`).
    fn home_window(&self) -> Option<Arc<Window>> {
        self.surfaces.get(self.home).map(|s| s.window.clone())
    }

    /// Which surface owns this `WindowId` — linear scan, the vec is at most one-per-monitor small.
    fn surface_for_window(&self, id: WindowId) -> Option<usize> {
        self.surfaces.iter().position(|s| s.window.id() == id)
    }

    /// Pass-0 pixels per desktop unit — `window_scale` on macOS (desktop units are points, the app rasterizes at points × scale), 1.0 everywhere else (desktop units ARE physical pixels).
    fn unit_to_px(&self) -> Coord {
        #[cfg(target_os = "macos")]
        {
            self.window_scale as Coord
        }
        #[cfg(not(target_os = "macos"))]
        {
            1.0
        }
    }

    /// The cursor in WINDOW-RELATIVE pass-0 pixels — the coordinate space every `Context` and hit-map lookup speaks: (global desktop-unit cursor − window_rect origin) × [`Self::unit_to_px`]. On X11/Windows the multiplier is 1 so this is literally the old subtraction.
    fn win_cursor_px(&self) -> (Coord, Coord) {
        let k = self.unit_to_px();
        (
            (self.cursor_x - self.window_rect.x as Coord) * k,
            (self.cursor_y - self.window_rect.y as Coord) * k,
        )
    }

    /// `Context::window_origin` — the window's top-left in pass-0 PIXEL space, measured RELATIVE TO
    /// THE HOME SURFACE (apps compensate content by origin deltas in pixels, so on macOS the point
    /// origin is scaled up by `window_scale` under the standard rounding convention).
    ///
    /// Surface-relative, NOT global desktop space: `FEvent::CursorMoved` carries winit's raw
    /// surface-LOCAL position (0-based within the reporting surface), so a consumer computing
    /// `raw_position − window_origin` to get a window-relative coordinate needs the origin in that
    /// same surface-local space. On the anchor surface (origin 0,0) the two are identical; on a
    /// monitor at a non-zero origin — e.g. a 4K panel placed at desktop (−434,−2160) — using the
    /// global origin put every click off by the surface origin (the "move to the other monitor →
    /// clicks way off" field report: ~+2130px in y). Subtracting the home surface's origin lands it.
    fn ctx_window_origin(&self) -> (i32, i32) {
        let k = self.unit_to_px() as f64;
        let (sox, soy) = self.surfaces.get(self.home).map_or((0, 0), |s| s.origin);
        (
            (((self.window_rect.x - sox) as f64) * k).round() as i32,
            (((self.window_rect.y - soy) as f64) * k).round() as i32,
        )
    }

    /// Build the pass-0 viewport for a window of `w × h` desktop units: identical dims on X11/Windows, points × `window_scale` on macOS (the app lays out span-relative, so the scaled dims carry the density and `ru` stays the user's zoom multiplier untouched).
    fn pass0_viewport(&self, w: u32, h: u32, ru: Coord) -> Viewport {
        let k = self.unit_to_px() as f64;
        // WHY/PROOF: w and h are the OS window's, 0 while minimized — a 0-px viewport divides by zero in the effective span.
        let pw = (((w as f64) * k).round() as u32).max(1);
        let ph = (((h as f64) * k).round() as u32).max(1);
        Viewport::new(pw, ph).with_ru(ru)
    }

    /// Indices of surfaces whose monitor rect intersects `window_rect` — the set that composites this frame (phase B).
    fn involved(&self) -> Vec<usize> {
        let r = (
            self.window_rect.x,
            self.window_rect.y,
            self.window_rect.w,
            self.window_rect.h,
        );
        self.surfaces
            .iter()
            .enumerate()
            .filter(|(_, s)| intersect_rect(r, s.rect()).is_some())
            .map(|(i, _)| i)
            .collect()
    }

    /// The monitor whose rect contains `(x, y)`, else the one whose centre is nearest, else a
    /// degenerate fallback. With Linux on a single desktop-spanning surface, "which monitor is the
    /// window on?" can no longer be answered from `surfaces` — it comes from `monitors` via this.
    fn monitor_for(&self, x: i32, y: i32) -> MonitorRect {
        if let Some(m) = self.monitors.iter().find(|m| {
            x >= m.origin.0
                && x < m.origin.0 + m.size.0 as i32
                && y >= m.origin.1
                && y < m.origin.1 + m.size.1 as i32
        }) {
            return *m;
        }
        // Outside every monitor (a gap between mismatched panels): nearest centre wins.
        let mut best: Option<(i64, MonitorRect)> = None;
        for m in &self.monitors {
            let cx = m.origin.0 as i64 + (m.size.0 as i64) / 2;
            let cy = m.origin.1 as i64 + (m.size.1 as i64) / 2;
            let d = (cx - x as i64).pow(2) + (cy - y as i64).pow(2);
            if best.map_or(true, |(bd, _)| d < bd) {
                best = Some((d, *m));
            }
        }
        best.map(|(_, m)| m).unwrap_or(MonitorRect {
            origin: (0, 0),
            size: (1, 1),
            work_area: (0, 0, 1, 1),
        })
    }

    /// The monitor a newly opened window belongs on: the one under the pointer, where the operator is looking, else the primary (first in `monitors`).
    /// Never the desktop-spanning Linux surface: centred on that, a window opens on whichever screen sits in the middle of the union, which on a three-monitor desk is often one nobody is looking at (Nick 2026-10-28: apps that "never appeared" had opened there).
    fn launch_monitor(&self) -> Option<MonitorRect> {
        #[cfg(target_os = "linux")]
        if let Some((px, py)) = x11_atomic::global_pointer() {
            if let Some(m) = self.monitors.iter().find(|m| {
                px >= m.origin.0 && px < m.origin.0 + m.size.0 as i32 && py >= m.origin.1 && py < m.origin.1 + m.size.1 as i32
            }) {
                return Some(*m);
            }
        }
        self.monitors.first().copied()
    }

    /// The monitor the visible window currently sits on, by its centre point.
    fn window_monitor(&self) -> MonitorRect {
        let cx = self.window_rect.x + (self.window_rect.w as i32) / 2;
        let cy = self.window_rect.y + (self.window_rect.h as i32) / 2;
        self.monitor_for(cx, cy)
    }

    /// Re-elect the home surface = argmax window-overlap area, ties keep the current home. Called after EVERY `window_rect` mutation (drag tick, resize tick, maximize, surface-resize clamp). A home change invalidates the composited chrome state (shadow band, AA edges were built against the old home), so it promotes to a full repaint. `window_scale` is NOT touched here — the DPI rebase waits for a settle point ([`Self::settle_rebase`]).
    fn update_home(&mut self) {
        let r = (
            self.window_rect.x,
            self.window_rect.y,
            self.window_rect.w,
            self.window_rect.h,
        );
        let mut best = self.home;
        let mut best_area: u64 = 0;
        if let Some(s) = self.surfaces.get(self.home) {
            if let Some((_, _, w, h)) = intersect_rect(r, s.rect()) {
                best_area = (w as u64) * (h as u64);
            }
        }
        for (i, s) in self.surfaces.iter().enumerate() {
            if i == self.home {
                continue;
            }
            if let Some((_, _, w, h)) = intersect_rect(r, s.rect()) {
                let a = (w as u64) * (h as u64);
                if a > best_area {
                    best = i;
                    best_area = a;
                }
            }
        }
        if best != self.home {
            log::info!("FLUOR-MON: home {} → {} (window=({},{}) {}x{})", self.home, best, r.0, r.1, r.2, r.3);
            self.home = best;
            self.pending_full_repaint = true;
        }
    }

    /// Flip surfaces between active and dormant as the window enters/leaves them (phase B). Entering: wake, arm `needs_full_blit` so the first composite refills the buffer, push the real input region. Leaving: zero the buffer, present the zeros once (the vacated monitor goes visually empty immediately), go dormant, push the now-empty input region (fully click-thru). The home surface is by definition involved; the extra guard keeps it live even in the degenerate zero-overlap case mid-drag.
    fn refresh_involvement(&mut self) {
        let r = (
            self.window_rect.x,
            self.window_rect.y,
            self.window_rect.w,
            self.window_rect.h,
        );
        for si in 0..self.surfaces.len() {
            let inv = intersect_rect(r, self.surfaces[si].rect()).is_some();
            if inv && self.surfaces[si].dormant {
                log::info!("FLUOR-MON: surface {} WAKES (window=({},{}) {}x{} ∩ surface={:?})", si, r.0, r.1, r.2, r.3, self.surfaces[si].rect());
                self.surfaces[si].dormant = false;
                self.surfaces[si].needs_full_blit = true;
                // Pump several presents so the reconfigured Metal layer actually displays even on a
                // static screen (see `wake_pump`). ~8 frames ≈ a few vsyncs of headroom.
                self.wake_pump = self.wake_pump.max(8);
                self.push_input_region(si);
            } else if !inv && !self.surfaces[si].dormant && si != self.home {
                log::info!("FLUOR-MON: surface {} EVACUATES (window left it)", si);
                self.surfaces[si].persistent_screen.fill(0);
                self.present_surface_raw(si);
                self.surfaces[si].dormant = true;
                self.push_input_region(si);
            }
        }
    }

    /// Present surface `si` thru its GPU presenter: the app's layer under the chrome where the window is on this surface. `all` marks the whole buffer changed; `clip` uploads the window's clip mask (its shape was cut again: a full repaint).
    #[cfg(fluor_gpu)]
    fn gpu_present(&mut self, si: usize, all: bool, clip: bool) {
        let layer = self.under.clone();
        let (vw, vh) = (self.viewport.width_px, self.viewport.height_px);
        let Some(gpu) = self.gpu.as_ref() else {
            return;
        };
        let s = &mut self.surfaces[si];
        let pr = s.pixel_ratio;
        // The window on this surface in backing pixels, under the one unit→backing rounding convention (multiply, then `.round()`).
        let rect = (
            (((self.window_rect.x - s.origin.0) as f64) * pr).round() as i32,
            (((self.window_rect.y - s.origin.1) as f64) * pr).round() as i32,
            ((self.window_rect.w as f64) * pr).round() as i32,
            ((self.window_rect.h as f64) * pr).round() as i32,
        );
        let dormant = s.dormant;
        let Some(p) = s.presenter.as_mut() else {
            return;
        };
        if all {
            p.mark_all();
        }
        if layer.is_some() && (clip || !p.has_clip(vw, vh)) {
            p.set_clip(gpu, &self.clip_mask, vw, vh);
        }
        p.present(gpu, &s.persistent_screen, if dormant { None } else { layer.as_ref() }, rect);
    }

    /// Push surface `si`'s persistent buffer to the OS as-is — no finalize, no overlay, no outline. Serves non-home `RedrawRequested` (OS expose), the dormant first present (all-zero buffer = fully transparent, so a fresh window never flashes back-buffer garbage), and the evacuation present that clears a just-vacated monitor.
    fn present_surface_raw(&mut self, si: usize) {
        let Some(s) = self.surfaces.get_mut(si) else {
            return;
        };
        let (scr_w, scr_h) = s.backing();
        let scr_px = scr_w * scr_h;
        if s.persistent_screen.len() != scr_px {
            s.persistent_screen.resize(scr_px, 0);
        }
        #[cfg(fluor_gpu)]
        if s.presenter.is_some() {
            self.gpu_present(si, true, false);
            return;
        }
        #[cfg(target_os = "windows")]
        {
            super::windows_layered::present(&s.window, &s.persistent_screen, scr_w as u32, scr_h as u32);
        }
        #[cfg(all(not(target_os = "macos"), not(target_os = "windows")))]
        {
            let Some(surface) = s.surface.as_mut() else {
                return;
            };
            // The present buffer follows the surface (see the home present): a stale size never strands a raw present either.
            if let (Some(w), Some(h)) = (std::num::NonZeroU32::new(scr_w as u32), std::num::NonZeroU32::new(scr_h as u32)) {
                surface.resize(w, h).expect("softbuffer Surface::resize");
            }
            let mut buffer = surface.buffer_mut().expect("softbuffer buffer_mut");
            if buffer.len() != s.persistent_screen.len() {
                return;
            }
            buffer.copy_from_slice(&s.persistent_screen);
            buffer.present().expect("softbuffer buffer.present");
        }
    }

    /// The surface that FULLY contains `r`, if any. The drag-move wrap-shift fast path is only legal when the whole window lived on ONE surface at the last paint AND still lives on that same surface now — the shift slides pixels within a single buffer and can't cross a seam.
    fn surface_fully_containing(&self, r: WindowRect) -> Option<usize> {
        self.surfaces.iter().position(|s| {
            r.x >= s.origin.0
                && r.y >= s.origin.1
                && r.x + r.w as i32 <= s.origin.0 + s.size.0 as i32
                && r.y + r.h as i32 <= s.origin.1 + s.size.1 as i32
        })
    }

    /// Clamp a restore-from-maximize rect into the union of surface rects: if it still intersects any surface it stands as saved; otherwise (its monitor shrank or vanished) it snaps into the NEAREST surface's work area — size clamped to fit, position clamped inside.
    fn clamp_rect_to_surfaces(&self, r: WindowRect) -> WindowRect {
        let rr = (r.x, r.y, r.w, r.h);
        if self
            .surfaces
            .iter()
            .any(|s| intersect_rect(rr, s.rect()).is_some())
        {
            return r;
        }
        let cx = r.x as i64 + (r.w as i64) / 2;
        let cy = r.y as i64 + (r.h as i64) / 2;
        let mut best = 0usize;
        let mut best_d = i64::MAX;
        for (i, s) in self.surfaces.iter().enumerate() {
            let sx = s.origin.0 as i64 + (s.size.0 as i64) / 2;
            let sy = s.origin.1 as i64 + (s.size.1 as i64) / 2;
            let d = (sx - cx) * (sx - cx) + (sy - cy) * (sy - cy);
            if d < best_d {
                best_d = d;
                best = i;
            }
        }
        let Some(s) = self.surfaces.get(best) else {
            return r;
        };
        let (wx, wy, ww, wh) = s.work_area;
        // WHY/PROOF: not a guard but this function's job — snap the user's or a restored rect into an OS work area, which reads 0 on a monitor mid-unplug.
        let w = r.w.min(ww.max(1));
        let h = r.h.min(wh.max(1));
        let x = r.x.max(wx).min(wx + ww as i32 - w as i32);
        let y = r.y.max(wy).min(wy + wh as i32 - h as i32);
        WindowRect { x, y, w, h }
    }

    /// Pull `r` fully inside a real monitor's work area: kept where it is when it already sits on
    /// one, otherwise snapped into the nearest. Size is clamped to fit first, then position. This is
    /// the safety net for geometry changes that invalidate the old rect — the screen shrinking under
    /// the window (the fgtw host resolution following a remote viewer) or a monitor unplugged.
    fn clamp_rect_to_monitors(&self, r: WindowRect) -> WindowRect {
        if self.monitors.is_empty() {
            return r;
        }
        let m = self.monitor_for(r.x + (r.w as i32) / 2, r.y + (r.h as i32) / 2);
        let (wx, wy, ww, wh) = if m.work_area.2 > 1 && m.work_area.3 > 1 {
            m.work_area
        } else {
            (m.origin.0, m.origin.1, m.size.0, m.size.1)
        };
        // WHY/PROOF: not a guard but this function's job — snap the user's or a restored rect into an OS work area, which reads 0 on a monitor mid-unplug.
        let w = r.w.min(ww.max(1));
        let h = r.h.min(wh.max(1));
        let x = r.x.max(wx).min(wx + ww as i32 - w as i32);
        let y = r.y.max(wy).min(wy + wh as i32 - h as i32);
        WindowRect { x, y, w, h }
    }

    /// The window manager rewrote `_NET_WORKAREA` (its panels moved, or settled after a screen change): every monitor's and surface's work area is read again, and a maximized window refills its monitor's new one. A window that is not maximized keeps its rect.
    #[cfg(target_os = "linux")]
    fn refit_work_areas(&mut self) {
        for m in self.monitors.iter_mut() {
            m.work_area = monitor_work_area(m.origin, m.size);
        }
        for s in self.surfaces.iter_mut() {
            s.work_area = monitor_work_area(s.origin, s.size);
        }
        log::info!("FLUOR-MON: work area changed → {:?}", self.window_monitor().work_area);
        if self.saved_rect_for_maximize.is_some() {
            self.pending_full_repaint = true;
            self.apply_window_rect(self.maximized_rect());
        }
    }

    /// Re-derive the desktop-spanning surface after a RandR layout change (monitor hotplug, or the
    /// fgtw host resizing its framebuffer to follow a remote viewer). Re-enumerates the monitors,
    /// recomputes the union, resizes + repositions the single OS window to match, and pulls the
    /// visible window back onto a real monitor — its old rect can be entirely outside the new
    /// desktop when the screen shrank. No-op when nothing actually moved.
    #[cfg(target_os = "linux")]
    fn rebuild_span(&mut self, event_loop: &ActiveEventLoop) {
        // THE LAYOUT FROM THE SERVER, NOT A CACHE (Nick 2026-10-22: after a monitor plug, an unplug or a resolution change, Photon painted the whole screen black or would not appear until relaunched).
        // winit's list could still be the old one here (see x11_atomic::monitor_layout), the rebuild then saw "nothing moved", and the change was never looked at again.
        let new_mons: Vec<MonitorRect> = match x11_atomic::monitor_layout() {
            Some(layout) => layout
                .into_iter()
                .map(|(x, y, w, h)| MonitorRect { origin: (x, y), size: (w, h), work_area: monitor_work_area((x, y), (w, h)) })
                .collect(),
            None => {
                // PRIMARY FIRST, same ordering rule as `resumed`.
                let mut mons: Vec<winit::monitor::MonitorHandle> = Vec::new();
                if let Some(p) = event_loop.primary_monitor() {
                    mons.push(p);
                }
                for m in event_loop.available_monitors() {
                    if !mons.iter().any(|q| *q == m) {
                        mons.push(m);
                    }
                }
                mons.iter().map(monitor_rect_of).collect()
            }
        };
        if new_mons.is_empty() {
            return;
        }
        let (mut x0, mut y0, mut x1, mut y1) = (i32::MAX, i32::MAX, i32::MIN, i32::MIN);
        for m in &new_mons {
            x0 = x0.min(m.origin.0);
            y0 = y0.min(m.origin.1);
            x1 = x1.max(m.origin.0 + m.size.0 as i32);
            y1 = y1.max(m.origin.1 + m.size.1 as i32);
        }
        let origin = (x0, y0);
        // Same one-row undersize `create_monitor_surface` applies, for the same anti-fullscreen reason.
        let size = (
            // WHY/PROOF: the union is of OS-reported monitors, degenerate when winit reports 0×0 ones — width at least 1, height one row shy but never below 1.
            (x1 - x0).max(1) as u32,
            ((y1 - y0).max(2) - 1) as u32,
        );

        let same_monitors = self.monitors.len() == new_mons.len()
            && self
                .monitors
                .iter()
                .zip(&new_mons)
                .all(|(a, b)| a.origin == b.origin && a.size == b.size);
        let same_span = self
            .surfaces
            .first()
            .is_some_and(|s| s.origin == origin && s.size == size);
        if same_monitors && same_span {
            return;
        }
        log::info!(
            "FLUOR-MON: layout changed → {} monitor(s), span origin={:?} size={:?}",
            new_mons.len(),
            origin,
            size
        );
        self.monitors = new_mons;
        self.span_pushed_back = None;
        self.span_moved_back = None;
        if let Some(s) = self.surfaces.first_mut() {
            s.origin = origin;
            s.size = size;
            s.work_area = monitor_work_area(origin, size);
            let w = s.window.clone();
            w.set_outer_position(winit::dpi::PhysicalPosition::new(origin.0, origin.1));
            let _ = w.request_inner_size(winit::dpi::PhysicalSize::new(size.0, size.1));
        }
        // The region is clipped against the surface we just moved/resized — re-assert it now rather
        // than waiting for a Resized that may not come (origin-only changes produce none).
        self.push_input_region(0);
        let want = if self.desired_size.0 > 0 && self.desired_size.1 > 0 {
            WindowRect {
                x: self.window_rect.x,
                y: self.window_rect.y,
                w: self.desired_size.0,
                h: self.desired_size.1,
            }
        } else {
            self.window_rect
        };
        // A MAXIMIZED window stays maximized across a layout change (Nick 2026-11-07: a resolution change on a maximized window left it at the old screen's size, now a third of the new one): it refills its monitor's new work area, and the rect saved for restore is kept.
        // Any other window keeps its own size, clamped onto the monitors that remain.
        let rect = if self.saved_rect_for_maximize.is_some() {
            self.maximized_rect()
        } else {
            self.clamp_rect_to_monitors(want)
        };
        self.pending_full_repaint = true;
        self.apply_window_rect(rect);
    }

    /// The displays were reconfigured (macOS: `NSApplicationDidChangeScreenParametersNotification`): a display plugged in or out, a resolution or arrangement change, another display made main.
    /// Everything fluor knew about the screens came from launch, and the global point space is anchored to the MAIN display, so all of it can be stale at once.
    /// Stale surface origins put the cursor in the wrong place, so the shell judged it outside a window it was over and went click-thru: the click fell to the app behind, which came forward and took it (Nick 2026-12-24, after monitor changes).
    /// Re-read every display, pin each surface back onto its own, close the surfaces whose display is gone, spawn dormant ones for new displays, carry the window with its display and clamp it onto what remains, then re-assert the click-thru state from scratch.
    #[cfg(target_os = "macos")]
    fn rebuild_macos_surfaces(&mut self, event_loop: &ActiveEventLoop) {
        // PRIMARY FIRST, same ordering rule as `resumed`: monitors[0] is the main display, the origin of the global point space.
        let mut mons: Vec<winit::monitor::MonitorHandle> = Vec::new();
        if let Some(p) = event_loop.primary_monitor() {
            mons.push(p);
        }
        for m in event_loop.available_monitors() {
            if !mons.iter().any(|q| *q == m) {
                mons.push(m);
            }
        }
        if mons.is_empty() || self.surfaces.is_empty() {
            return;
        }
        self.monitors = mons.iter().map(monitor_rect_of).collect();
        log::info!("FLUOR-MON: displays changed → {} monitor(s): {:?}", self.monitors.len(), self.monitors);

        // The home's origin before and after: a display keeps the windows on it when the arrangement moves, so the window moves with its display.
        let old_home_origin = self.surfaces.get(self.home).map(|s| s.origin);
        let old_home = self.home;
        let mut new_home = None;
        let mut kept: Vec<MonitorSurface> = Vec::with_capacity(self.surfaces.len());
        for (i, s) in std::mem::take(&mut self.surfaces).into_iter().enumerate() {
            if mons.iter().any(|m| *m == s.monitor) {
                if i == old_home {
                    new_home = Some(kept.len());
                }
                kept.push(s);
            } else {
                log::info!("FLUOR-MON: surface {i} closes (its display is gone)");
            }
        }
        self.surfaces = kept;
        // Each kept surface follows its display: origin and scale now, size thru the Resized the request below brings (`handle_surface_resized` reallocates the buffers there).
        for s in self.surfaces.iter_mut() {
            let m = monitor_rect_of(&s.monitor);
            s.origin = m.origin;
            s.scale = s.monitor.scale_factor();
            s.pixel_ratio = s.scale;
            s.work_area = m.work_area;
            s.needs_full_blit = true;
            s.window.set_outer_position(winit::dpi::LogicalPosition::new(m.origin.0 as f64, m.origin.1 as f64));
            let _ = s.window.request_inner_size(winit::dpi::LogicalSize::new(m.size.0 as f64, m.size.1 as f64));
        }
        // A display with no surface yet gets one, dormant like every non-anchor surface at launch.
        for m in mons.iter() {
            if self.surfaces.iter().any(|s| s.monitor == *m) {
                continue;
            }
            let mut s = self.create_monitor_surface(event_loop, m.clone(), false, None);
            s.dormant = true;
            s.surface_ready = true;
            log::info!("FLUOR-MON: surface {} opens for a new display at {:?}", self.surfaces.len(), s.origin);
            self.surfaces.push(s);
        }
        if self.anchor >= self.surfaces.len() {
            self.anchor = 0;
        }

        // Carry the window with its display; if that display is gone, it lands on the main one and the clamp below pulls it on.
        let mut want = self.window_rect;
        match (new_home, old_home_origin) {
            (Some(h), Some(o)) => {
                self.home = h;
                want.x += self.surfaces[h].origin.0 - o.0;
                want.y += self.surfaces[h].origin.1 - o.1;
            }
            _ => {
                self.home = 0;
                want.x = self.surfaces[0].origin.0;
                want.y = self.surfaces[0].origin.1;
            }
        }
        // A maximized window refills its display's work area, as after a Linux layout change; any other keeps its size, clamped onto the displays that remain.
        let rect = if self.saved_rect_for_maximize.is_some() {
            let carried = self.window_rect;
            self.window_rect = want;
            let r = self.maximized_rect();
            self.window_rect = carried;
            r
        } else {
            self.clamp_rect_to_monitors(want)
        };
        self.pending_full_repaint = true;
        if rect == self.window_rect {
            // Nothing moved, so `apply_window_rect` would return early; do its re-election and click-thru reset here.
            self.update_home();
            self.refresh_involvement();
            if let Some(m) = self.hittest_monitor.as_ref() {
                let (hx, hy, hw, hh) = self.hittable_rect();
                m.update_rect(hx, hy, hw, hh);
            }
            self.hittest_off = false;
        } else {
            self.apply_window_rect(rect);
        }
        if let Some(m) = self.hittest_monitor.as_ref() {
            m.set_screen_h(self.monitors[0].size.1);
        }
        // Every surface's region is pushed again: the dedupe compares against regions taken in the old geometry.
        for si in 0..self.surfaces.len() {
            self.surfaces[si].last_input_region = (0, 0, 0, 0);
            self.push_input_region(si);
        }
        self.apply_macos_hittest();
        self.settle_rebase();
        if let Some(w) = self.home_window() {
            w.request_redraw();
        }
    }

    /// DPI settle rebase (phase C): once the window SETTLES on a home surface whose scale differs from `window_scale` — drag release, resize release, restore-from-maximize, a home `ScaleFactorChanged` — re-anchor the geometry to the new scale so apparent size stays constant and the straddle passes collapse back to one.
    /// macOS: `window_rect` is in POINTS, so w/h don't change — apparent size is constant by construction and the rebase is just `window_scale` adoption + a pass-0 rebuild at the new density. X11/Windows: desktop units are physical px, so w/h scale by `home.scale ÷ window_scale` about the center, then the position clamps into the home work area. User zoom (`viewport.ru`) is untouched — it stays a separate multiplier by design.
    fn settle_rebase(&mut self) {
        let Some(hs) = self.surfaces.get(self.home).map(|s| s.scale) else {
            return;
        };
        if (hs - self.window_scale).abs() < 1e-6 {
            return;
        }
        #[cfg(not(target_os = "macos"))]
        {
            let r = hs / self.window_scale;
            // WHY/PROOF: r is the ratio of two OS scale factors, and the rescaled side (and below, the position clamp into the OS work area) must stay on a real monitor and at least 1 px.
            let new_w = (((self.window_rect.w as f64) * r).round() as u32).max(1);
            let new_h = (((self.window_rect.h as f64) * r).round() as u32).max(1);
            self.window_rect.x += (self.window_rect.w as i32 - new_w as i32) / 2;
            self.window_rect.y += (self.window_rect.h as i32 - new_h as i32) / 2;
            self.window_rect.w = new_w;
            self.window_rect.h = new_h;
            // Position-only clamp into the WINDOW'S MONITOR work area — the size was just chosen to preserve apparent size, so only the placement gets corrected.
            let (wx, wy, ww, wh) = self.window_monitor().work_area;
            if ww > 1 && wh > 1 {
                self.window_rect.x = self
                    .window_rect
                    .x
                    .min(wx + ww as i32 - self.window_rect.w as i32)
                    .max(wx);
                self.window_rect.y = self
                    .window_rect
                    .y
                    .min(wy + wh as i32 - self.window_rect.h as i32)
                    .max(wy);
            }
        }
        self.window_scale = hs;
        self.rebuild_pass0_geometry();
        if let Some(window) = self.home_window() {
            window.request_redraw();
        }
    }

    /// Rebuild pass 0 (viewport + scratch + clip_mask) for the current `window_rect` under the current `window_scale`, notify the app via `on_resize`, mark the full repaint, and re-push the home input region. Shared tail of [`Self::settle_rebase`] and `toggle_maximized`'s scale sync; user zoom rides thru unchanged.
    fn rebuild_pass0_geometry(&mut self) {
        self.viewport = self.pass0_viewport(self.window_rect.w, self.window_rect.h, self.viewport.ru);
        let win_px = (self.viewport.width_px as usize) * (self.viewport.height_px as usize);
        self.scratch = vec![P::EMPTY; win_px];
        self.clip_mask = vec![255u8; win_px];
        self.pending_full_repaint = true;
        let (vw, vh) = (self.viewport.width_px, self.viewport.height_px);
        let (ccx, ccy) = self.win_cursor_px();
        let wo = self.ctx_window_origin();
        if let (Some(window), Some(text)) = (self.home_window(), self.text.as_mut()) {
            let mut ctx = Context {
                pressed_hit: self.pointer.held_id(),
                layers: None,
                damage_rects: crate::canvas::DamageRects::EMPTY,
                scroll: None,
                viewport: self.viewport,
                text,
                clip_mask: &mut self.clip_mask,
                damage: &mut self.pending_damage,
                window: &*window,
                modifiers: winit_compat::from_winit_mods(self.modifiers),
                cursor_x: ccx,
                cursor_y: ccy,
                is_maximized: self.saved_rect_for_maximize.is_some(),
                window_origin: wo,
                damage_clip: crate::canvas::PixelRect::new(0, 0, vw as usize, vh as usize),
            };
            self.app.on_resize(vw, vh, &mut ctx);
        }
        self.push_input_region(self.home);
    }

    /// The extra raster pass matching surface `si`'s scale, or `None` for pass 0 — the matching-scale case, the [`STRADDLE_DUAL_RASTER`]-off escape hatch, and the not-yet-built fallback all composite from pass 0.
    fn pass_for_surface(&self, si: usize) -> Option<usize> {
        if !STRADDLE_DUAL_RASTER {
            return None;
        }
        let sc = self.surfaces[si].scale;
        if (sc - self.window_scale).abs() < 1e-6 {
            return None;
        }
        self.extra_passes
            .iter()
            .position(|p| (p.scale - sc).abs() < 1e-6)
    }

    /// Render one FULL pass per distinct involved-surface scale that differs from `window_scale` (mixed-DPI straddle only; a no-op the rest of the time). Mirrors `apply_zoom_change`'s sequence per pass: `on_resize` the app into the pass viewport, render the whole frame into the pass scratch, and after all passes `on_resize` back to pass 0 so the app ends the frame at pass-0 geometry. Known cost: app-side cache thrash from the viewport swaps — that's what [`STRADDLE_DUAL_RASTER`] gates.
    fn render_extra_passes(&mut self) {
        if !STRADDLE_DUAL_RASTER {
            self.extra_passes.clear();
            return;
        }
        // Distinct non-pass-0 scales among the involved surfaces.
        let mut scales: Vec<f64> = Vec::new();
        for si in self.involved() {
            let sc = self.surfaces[si].scale;
            if (sc - self.window_scale).abs() > 1e-6 && !scales.iter().any(|s| (s - sc).abs() < 1e-6) {
                scales.push(sc);
            }
        }
        // Drop passes whose straddle ended.
        self.extra_passes
            .retain(|p| scales.iter().any(|s| (s - p.scale).abs() < 1e-6));
        if scales.is_empty() {
            return;
        }
        let user_ru = self.viewport.ru;
        let Some(window) = self.home_window() else {
            return;
        };
        for sc in scales {
            // Pass geometry — see [`RasterPass`]: same dims + ru multiplier on X11/Windows, points × scale dims + bare user ru on macOS.
            #[cfg(target_os = "macos")]
            let (pw, ph, pru) = (
                // WHY/PROOF: sc is an OS scale factor and the rect the OS window's — a 0-px pass viewport divides by zero in the effective span.
                (((self.window_rect.w as f64) * sc).round() as u32).max(1),
                (((self.window_rect.h as f64) * sc).round() as u32).max(1),
                user_ru,
            );
            #[cfg(not(target_os = "macos"))]
            let (pw, ph, pru) = (
                self.window_rect.w,
                self.window_rect.h,
                user_ru * (sc / self.window_scale) as Coord,
            );
            let vp = Viewport::new(pw, ph).with_ru(pru);
            let px = (pw as usize) * (ph as usize);
            let pi = match self.extra_passes.iter().position(|p| (p.scale - sc).abs() < 1e-6) {
                Some(pi) => pi,
                None => {
                    self.extra_passes.push(RasterPass {
                        scale: sc,
                        viewport: vp,
                        scratch: Vec::new(),
                        clip_mask: Vec::new(),
                    });
                    self.extra_passes.len() - 1
                }
            };
            self.extra_passes[pi].viewport = vp;
            if self.extra_passes[pi].scratch.len() != px {
                self.extra_passes[pi].scratch = vec![P::EMPTY; px];
            } else {
                self.extra_passes[pi].scratch.fill(P::EMPTY);
            }
            // Reset to fully-visible before the swap-in `on_resize` — the app re-carves its window shape (corner cutouts) in its resize path.
            self.extra_passes[pi].clip_mask.clear();
            self.extra_passes[pi].clip_mask.resize(px, 255);
            // Cursor + origin in THIS pass's pixel density.
            #[cfg(target_os = "macos")]
            let pk = sc as Coord;
            #[cfg(not(target_os = "macos"))]
            let pk: Coord = 1.0;
            let ccx = (self.cursor_x - self.window_rect.x as Coord) * pk;
            let ccy = (self.cursor_y - self.window_rect.y as Coord) * pk;
            let wo = (
                ((self.window_rect.x as f64) * pk as f64).round() as i32,
                ((self.window_rect.y as f64) * pk as f64).round() as i32,
            );
            let full = crate::canvas::PixelRect::new(0, 0, pw as usize, ph as usize);
            let Some(text) = self.text.as_mut() else {
                return;
            };
            let RasterPass {
                scratch, clip_mask, ..
            } = &mut self.extra_passes[pi];
            // Swap-in: the app reflows to the pass viewport exactly like a zoom change (the apply_zoom_change precedent), then paints the whole frame at the pass density.
            {
                let mut ctx = Context {
                    pressed_hit: self.pointer.held_id(),
                    layers: None,
                    damage_rects: crate::canvas::DamageRects::EMPTY,
                    scroll: None,
                    viewport: vp,
                    text: &mut *text,
                    clip_mask: clip_mask.as_mut_slice(),
                    damage: &mut self.pending_damage,
                    window: &*window,
                    modifiers: winit_compat::from_winit_mods(self.modifiers),
                    cursor_x: ccx,
                    cursor_y: ccy,
                    is_maximized: self.saved_rect_for_maximize.is_some(),
                    window_origin: wo,
                    damage_clip: full,
                };
                self.app.on_resize(pw, ph, &mut ctx);
            }
            {
                let mut ctx = Context {
                    pressed_hit: self.pointer.held_id(),
                    layers: None,
                    damage_rects: crate::canvas::DamageRects::EMPTY,
                    scroll: None,
                    viewport: vp,
                    text: &mut *text,
                    clip_mask: clip_mask.as_mut_slice(),
                    damage: &mut self.pending_damage,
                    window: &*window,
                    modifiers: winit_compat::from_winit_mods(self.modifiers),
                    cursor_x: ccx,
                    cursor_y: ccy,
                    is_maximized: self.saved_rect_for_maximize.is_some(),
                    window_origin: wo,
                    damage_clip: full,
                };
                self.app.render(scratch.as_mut_slice(), &mut ctx);
            }
        }
        // Swap back: the composite reads pass 0 for matching-scale surfaces and the app must end the frame laid out at pass-0 geometry (its widget metadata feeds the pass-0 overlay + hit map).
        let (vw, vh) = (self.viewport.width_px, self.viewport.height_px);
        let (ccx, ccy) = self.win_cursor_px();
        let wo = self.ctx_window_origin();
        if let Some(text) = self.text.as_mut() {
            let mut ctx = Context {
                pressed_hit: self.pointer.held_id(),
                layers: None,
                damage_rects: crate::canvas::DamageRects::EMPTY,
                scroll: None,
                viewport: self.viewport,
                text,
                clip_mask: &mut self.clip_mask,
                damage: &mut self.pending_damage,
                window: &*window,
                modifiers: winit_compat::from_winit_mods(self.modifiers),
                cursor_x: ccx,
                cursor_y: ccy,
                is_maximized: self.saved_rect_for_maximize.is_some(),
                window_origin: wo,
                damage_clip: crate::canvas::PixelRect::new(0, 0, vw as usize, vh as usize),
            };
            self.app.on_resize(vw, vh, &mut ctx);
        }
    }

    /// THE hittable rect: `window_rect` inflated on every side by the resize band (`strip_height/4`, the classifier's band), in global desktop units. This is the one definition of "the cursor counts as on the window" — the input region, the macOS click-thru decision and the global re-entry monitor all derive from it, so the invisible grab band past the hairline is real on every platform. Before 2026-09-18 the region was inflated but the macOS decision and monitor tested the BARE rect, so on macOS the outer band flipped the surface click-thru the pixel the cursor crossed the hairline: no arrows, no grab, and "intermittent" depending on which side of the line the hand stopped.
    fn hittable_rect(&self) -> (i32, i32, u32, u32) {
        let band = (super::chrome::strip_height(self.viewport) / 4.0).ceil() as i32;
        let r = &self.window_rect;
        (r.x - band, r.y - band, r.w + 2 * band as u32, r.h + 2 * band as u32)
    }

    /// Re-assert per-surface `ignoresMouseEvents` from current shell state: a surface accepts events only when the shell isn't in cursor-outside click-thru AND its last-pushed window∩surface input region is non-empty (dormant surfaces are always click-thru; the creation sentinel counts as empty).
    #[cfg(target_os = "macos")]
    fn apply_macos_hittest(&mut self) {
        let off = self.hittest_off;
        for s in self.surfaces.iter() {
            let empty = s.last_input_region.2 == 0 || s.last_input_region.3 == 0;
            let _ = s.window.set_cursor_hittest(!(off || empty));
        }
    }

    /// Push the click-thru input region for surface `si`: the window ∩ surface intersection in surface-local desktop units, `(0, 0, 0, 0)` (fully click-thru) when they don't overlap. Deduped against `last_input_region` so repeated pushes with unchanged geometry cost nothing. Replaces every direct `x11_atomic::set_input_region` call site. On macOS the equivalent is per-window `ignoresMouseEvents` (there's no sub-window shape): an empty region turns the surface fully click-thru, a non-empty one accepts events unless the shell's cursor-outside state (`hittest_off`) is engaged. No-op on Windows (the layered window's α channel routes clicks already).
    fn push_input_region(&mut self, si: usize) {
        #[cfg(target_os = "macos")]
        let hittest_off = self.hittest_off;
        let hit = self.hittable_rect();
        let Some(s) = self.surfaces.get_mut(si) else {
            return;
        };
        // Inflate the hittable region by the resize band so the border extends INVISIBLY past the window edge — the CSD convention. With the region exactly the window rect, a cursor approaching an edge from OUTSIDE parked on pixels that received no events at all (they pass thru to the window below), so resize could only ever be grabbed from inside ("moving mouse in from outside never lets you resize"). get_resize_edge already classifies just-outside (negative window-relative) coords as the matching edge, and hit_at bounds-checks, so the only missing piece was the region. Same band as the classifier: strip_height/4.
        let (hx, hy, hw, hh) = hit;
        let ix0 = hx.max(s.origin.0);
        let iy0 = hy.max(s.origin.1);
        let ix1 = (hx + hw as i32).min(s.origin.0 + s.size.0 as i32);
        let iy1 = (hy + hh as i32).min(s.origin.1 + s.size.1 as i32);
        let region = if ix0 < ix1 && iy0 < iy1 {
            (
                ix0 - s.origin.0,
                iy0 - s.origin.1,
                (ix1 - ix0) as u32,
                (iy1 - iy0) as u32,
            )
        } else {
            (0, 0, 0, 0)
        };
        if region == s.last_input_region {
            return;
        }
        // An EMPTY region makes the whole surface click-thru — correct for a dormant/evacuated
        // surface, but on the live home surface it means every press falls to the window
        // underneath. It should be unreachable there; shout if it happens so an intermittent
        // "click passed through" stops being guesswork.
        if region == (0, 0, 0, 0) && si == self.home && !s.dormant {
            log::warn!(
                "FLUOR-MON: EMPTY input region on live home surface {si} — window={:?} surface origin={:?} size={:?}; clicks will pass thru",
                self.window_rect, s.origin, s.size
            );
        }
        s.last_input_region = region;
        #[cfg(target_os = "linux")]
        x11_atomic::set_input_region(&s.window, region.0, region.1, region.2, region.3);
        // The window left this surface: nothing of it is painted here, so the surface's shape empties. Where the window overlaps, composite_and_present sets the exact silhouette from the carved clip mask after each frame.
        #[cfg(target_os = "linux")]
        if region.2 == 0 || region.3 == 0 {
            x11_atomic::set_bounding_region(&s.window, &[]);
            s.last_bounding = Some(Vec::new());
        }
        #[cfg(target_os = "macos")]
        {
            let empty = region.2 == 0 || region.3 == 0;
            let _ = s.window.set_cursor_hittest(!(hittest_off || empty));
        }
        #[cfg(not(any(target_os = "linux", target_os = "macos")))]
        let _ = region;
    }

    /// Create one fullscreen transparent OS surface pinned to `monitor` — window attributes as the old single-window `resumed` PLUS the monitor-origin position, softbuffer/wgpu at monitor size, work area from the (origin, size) signature. We deliberately avoid `with_fullscreen` — it triggers the WM's animated transition (default-window-size → grow → fullscreen) which makes the chrome appear to scale up from the top-left. Instead, ask for a plain borderless transparent window covering the monitor: the WM creates it at the requested geometry directly, no animation.
    /// The GPU present on `window`: fluor's device made with the first surface (asking the app what it needs), then a presenter per surface. `None` when there is no device (Linux, the app not asking) or it can't present here.
    #[cfg(fluor_gpu)]
    fn make_presenter(&mut self, window: &Arc<Window>, w: u32, h: u32) -> Option<super::gpu::Presenter> {
        let instance = match &self.gpu {
            Some(g) => g.instance.clone(),
            None if self.gpu_tried => return None,
            None => super::gpu::Gpu::instance(),
        };
        let surface = instance
            .create_surface(window.clone())
            .map_err(|e| log::warn!("fluor gpu: no surface on the window: {e}"))
            .ok()?;
        if self.gpu.is_none() {
            self.gpu_tried = true;
            let app = &self.app;
            self.gpu = Some(super::gpu::Gpu::new(instance, &surface, |adapter| app.gpu_request(adapter))?);
        }
        super::gpu::Presenter::new(self.gpu.as_ref()?, window.clone(), surface, w, h)
    }

    fn create_monitor_surface(
        &mut self,
        event_loop: &ActiveEventLoop,
        monitor: winit::monitor::MonitorHandle,
        is_anchor: bool,
        span: Option<((i32, i32), (u32, u32))>,
    ) -> MonitorSurface {
        let _ = &span;
        let scale = monitor.scale_factor();
        // Desktop units: winit reports monitor position/size in PHYSICAL px on every platform. On macOS the native space is POINTS and winit derives the physical values FROM the point layout by multiplying by scale, so dividing back is an exact recovery of the point rect. Everywhere else desktop units ARE physical px.
        #[cfg(target_os = "macos")]
        let (origin, size) = (
            (
                ((monitor.position().x as f64) / scale).round() as i32,
                ((monitor.position().y as f64) / scale).round() as i32,
            ),
            (
                // WHY/PROOF: winit reports 0×0 for a monitor mid-unplug, and a fractional scale can round a 1-px side to 0 — a zero-sized surface panics the buffer setup.
                ((monitor.size().width as f64) / scale).round().max(1.0) as u32,
                ((monitor.size().height as f64) / scale).round().max(1.0) as u32,
            ),
        );
        // `span` overrides the monitor rect when one surface must cover MORE than its monitor —
        // the Linux desktop-spanning surface (see `resumed`). None = pin to this monitor exactly.
        #[cfg(not(target_os = "macos"))]
        let (origin, size) = match span {
            Some((o, sz)) => (o, sz),
            None => (
                // WHY/PROOF: winit reports 0×0 for a monitor mid-unplug — a zero-sized surface panics the buffer setup.
                (monitor.position().x, monitor.position().y),
                (monitor.size().width.max(1), monitor.size().height.max(1)),
            ),
        };
        // Linux/X11: undersize the surface by ONE pixel row. An undecorated window EXACTLY monitor-sized gets auto-promoted to legacy FULLSCREEN by Mutter-family WMs (Muffin 6.4 verified live 2026-07-25: _NET_WM_STATE grew FULLSCREEN unrequested) — fullscreen-layer stacking sits ABOVE the panel, burying the taskbar (the "black taskbar" lockup; _NET_WM_BYPASS_COMPOSITOR=2 and the unredirect gsetting were both red herrings). h−1 defeats the exact-size match; the missing row is imperceptible — maximize targets the work area, and the bottom row usually sits over the panel anyway.
        // WHY/PROOF: the size is the OS monitor's; one row shy, never below 1.
        #[cfg(target_os = "linux")]
        let size = (size.0, size.1.max(2) - 1);
        #[cfg(target_os = "macos")]
        let pixel_ratio = scale;
        #[cfg(not(target_os = "macos"))]
        let pixel_ratio = 1.0f64;

        // Title (and later the icon) only on the anchor surface — the taskbar/alt-tab/cmd-tab shows ONE entry for the app, not one per monitor.
        let title = if is_anchor {
            self.app.title().to_string()
        } else {
            String::new()
        };
        let attrs = WindowAttributes::default()
            .with_title(title)
            .with_decorations(false)
            .with_transparent(true)
            .with_visible(!self.app.start_hidden())
            .with_resizable(false);
        // Geometry in the platform's request currency: macOS takes LOGICAL (point) values so the window lands exactly on its NSScreen regardless of per-monitor scale; X11/Windows take physical px.
        #[cfg(target_os = "macos")]
        let attrs = attrs
            .with_inner_size(winit::dpi::LogicalSize::new(size.0 as f64, size.1 as f64))
            .with_position(winit::dpi::LogicalPosition::new(
                origin.0 as f64,
                origin.1 as f64,
            ));
        #[cfg(not(target_os = "macos"))]
        let attrs = attrs
            .with_inner_size(winit::dpi::PhysicalSize::new(size.0, size.1))
            .with_position(winit::dpi::PhysicalPosition::new(origin.0, origin.1));
        let window = Arc::new(event_loop.create_window(attrs).expect("create_window"));
        // Pin the surface to its monitor's origin post-create — some WMs apply their own placement to the pre-map with_position request, and the compositor model requires the surface to sit exactly on its monitor.
        #[cfg(target_os = "macos")]
        window.set_outer_position(winit::dpi::LogicalPosition::new(
            origin.0 as f64,
            origin.1 as f64,
        ));
        #[cfg(not(target_os = "macos"))]
        window.set_outer_position(winit::dpi::PhysicalPosition::new(origin.0, origin.1));

        // A monitor-sized window is exactly what compositors unredirect for performance — and unredirected means no alpha, so our transparent pixels (including the strip over the taskbar) render opaque black. Opt out permanently.
        #[cfg(target_os = "linux")]
        x11_atomic::set_never_bypass_compositor(&window);

        #[cfg(target_os = "macos")]
        {
            use winit::platform::macos::WindowExtMacOS;
            window.set_has_shadow(false);
        }

        // Windows: make the OS window LAYERED so UpdateLayeredWindow can present per-pixel alpha (and route clicks thru the α=0 region). winit's `with_transparent(true)` alone gives an opaque softbuffer surface on Windows — the layered style is what the fullscreen compositor needs.
        #[cfg(target_os = "windows")]
        super::windows_layered::make_layered(&window);

        // Per-monitor work area (monitor minus panels/taskbars/menu-bar+Dock), in GLOBAL desktop units, so the visible window — and especially its bottom chrome status band — doesn't end up under a taskbar.
        let work_area = monitor_work_area(origin, size);

        // The GPU present, sized to BACKING pixels (points × scale = the raw physical size winit reported). macOS always has it; on Linux it exists only when the app asked for fluor's device and the device presents to this window.
        #[cfg(fluor_gpu)]
        let presenter = self.make_presenter(
            &window,
            // WHY/PROOF: the size is winit's, 0 on a minimized window — wgpu panics configuring a zero-sized surface.
            ((size.0 as f64) * pixel_ratio).round().max(1.0) as u32,
            ((size.1 as f64) * pixel_ratio).round().max(1.0) as u32,
        );
        #[cfg(target_os = "macos")]
        assert!(presenter.is_some(), "fluor: no Metal device presents to the window");
        // Windows presents via UpdateLayeredWindow from `persistent_screen` directly (softbuffer's BitBlt present is opaque), so it needs no softbuffer surface. Every other non-macOS target (Linux/X11, Redox/Orbital) uses softbuffer, unless the GPU presents.
        #[cfg(all(not(target_os = "macos"), not(target_os = "windows"), fluor_gpu))]
        let gpu_presents = presenter.is_some();
        #[cfg(all(not(target_os = "macos"), not(target_os = "windows"), not(fluor_gpu)))]
        let gpu_presents = false;
        #[cfg(all(not(target_os = "macos"), not(target_os = "windows")))]
        let surface = if gpu_presents { None } else {
            use std::num::NonZeroU32;
            let context =
                softbuffer::Context::new(window.clone()).expect("softbuffer Context::new");
            let mut surface = softbuffer::Surface::new(&context, window.clone())
                .expect("softbuffer Surface::new");
            surface
                .resize(
                    NonZeroU32::new(size.0).expect("nonzero screen width"),
                    NonZeroU32::new(size.1).expect("nonzero screen height"),
                )
                .expect("softbuffer Surface::resize");
            Some(surface)
        };
        #[cfg(target_os = "windows")]
        let surface = None;

        // Persistent buffer at backing pixels (== desktop units on X11/Windows, points × scale on macOS).
        // WHY/PROOF: the size is the OS monitor's, 0 mid-unplug — the persistent buffer and its row math need at least one pixel.
        let bw = ((size.0 as f64) * pixel_ratio).round().max(1.0) as usize;
        let bh = ((size.1 as f64) * pixel_ratio).round().max(1.0) as usize;
        // Multi-monitor diagnostic (rides the consumer's log bridge into the pullable app log): the raw winit monitor geometry AND the derived desktop-unit rect. The macOS cross-monitor vanish investigation hinges on whether these origins land in ONE coherent point space when the two monitors carry different scales — a wrong origin makes involved() miss the second surface forever.
        log::info!(
            "FLUOR-MON: surface for {:?} anchor={} raw_pos=({},{}) raw_size={}x{} scale={} → origin=({},{}) size={}x{} ratio={} work_area={:?}",
            monitor.name(), is_anchor, monitor.position().x, monitor.position().y,
            monitor.size().width, monitor.size().height, scale,
            origin.0, origin.1, size.0, size.1, pixel_ratio, work_area
        );
        MonitorSurface {
            window,
            monitor,
            origin,
            size,
            scale,
            pixel_ratio,
            work_area,
            #[cfg(fluor_gpu)]
            presenter,
            #[cfg(not(target_os = "macos"))]
            surface,
            persistent_screen: vec![0u32; bw * bh],
            surface_ready: false,
            dormant: false,
            focused: false,
            needs_full_blit: false,
            // Sentinel that can never equal a computed region (x is never negative there), so the first push always reaches the OS.
            last_input_region: (i32::MIN, i32::MIN, 0, 0),
            #[cfg(target_os = "linux")]
            last_bounding: None,
        }
    }

    /// Surface `si`'s OS window moved. Linux's one spanning surface is placed by fluor alone at the desktop's origin — every blit is `window_rect − surface.origin` — so any other position is the window manager's doing, and the app would draw displaced by the difference. Move it back every time; a WM that imposes the same position again within a second has its position adopted as the surface's origin, so the blit at least follows where the surface really is.
    /// A move is also how the WM carries out the user's own "move to monitor" — its window menu, the taskbar's, the Super+Shift+Arrow shortcut — on what it takes for an ordinary window, so it is read as that request too: the visible window goes to the monitor the WM sent the surface to (the monitor whose origin is nearest the new position). The WM only knows the surface, which sits on the monitor at the desktop's origin; when the visible window is already where the WM sent it, the user is asking for the WM's starting monitor, so with two monitors a request always toggles. Not a request: a move in the host's first two seconds (the WM placing a new window) or within half a second of fluor's own move-to-monitor (the WM acting on the same shortcut fluor already answered from its raw keys).
    #[cfg(target_os = "linux")]
    fn handle_surface_moved(&mut self, si: usize, pos: (i32, i32)) {
        if si != 0 || pos == self.surfaces[0].origin {
            return;
        }
        let insists = self.span_moved_back.is_some_and(|(p, t)| p == pos && t.elapsed() < std::time::Duration::from_secs(1));
        if insists {
            log::info!("FLUOR-MON: the window manager insists on {pos:?} for the spanning surface — adopting it");
            self.surfaces[0].origin = pos;
            self.push_input_region(0);
            self.pending_full_repaint = true;
            self.surfaces[0].window.request_redraw();
            return;
        }
        let origin = self.surfaces[0].origin;
        log::info!("FLUOR-MON: the window manager moved the spanning surface to {pos:?} (ours is at {origin:?}) — putting it back");
        self.span_moved_back = Some((pos, std::time::Instant::now()));
        self.surfaces[0].window.set_outer_position(winit::dpi::PhysicalPosition::new(origin.0, origin.1));
        let placing = self.started.elapsed() < std::time::Duration::from_secs(2);
        let answered = self.last_monitor_move.is_some_and(|t| t.elapsed() < std::time::Duration::from_millis(500));
        if placing || answered || self.monitors.len() < 2 {
            return;
        }
        let nearest = |p: (i32, i32)| {
            self.monitors.iter().copied().min_by_key(|m| {
                let (dx, dy) = ((m.origin.0 - p.0) as i64, (m.origin.1 - p.1) as i64);
                dx * dx + dy * dy
            })
        };
        let here = self.window_monitor();
        let (Some(sent), Some(from)) = (nearest(pos), nearest(origin)) else {
            return;
        };
        let there = if sent.origin != here.origin { sent } else { from };
        if there.origin != here.origin {
            log::info!("FLUOR-MON: window-manager move-to-monitor {:?} → {:?}", here.origin, there.origin);
            self.move_window_to(here, there);
        }
    }

    /// Surface `si`'s OS window resized. In the fullscreen-compositor architecture the OS surface is the whole monitor — `size` is that surface's size, not the consumer-visible viewport. WMs commonly fire Resized multiple times during fullscreen activation (default-window-size → animating → final fullscreen); each tick we resize the surface buffers to match, re-centre the visible window inside the new bounds (when it lives on this surface), and re-issue the input region. Suppresses the "chrome appears in the top-left of a growing window" artefact during WM fullscreen animations.
    fn handle_surface_resized(&mut self, si: usize, size: winit::dpi::PhysicalSize<u32>) {
        if size.width == 0 || size.height == 0 {
            return;
        }
        // Windows reports minimize as a Resized with the caption-stub geometry (~160×24), NOT 0×0 — adopting it clamps window_rect down to the stub, and the restore's Resized then "preserves the user's current size" at that clamped stub: the restore-from-minimize super-tiny-window bug. A minimized window has no visible surface to size against; ignore the event wholesale (is_minimized is None where the platform can't say, which safely falls thru).
        if self.surfaces[si].window.is_minimized() == Some(true) {
            log::info!("FLUOR: Resized {}x{} while minimized — ignored", size.width, size.height);
            return;
        }
        if size.width == self.surfaces[si].size.0
            && size.height == self.surfaces[si].size.1
            && self.surfaces[si].surface_ready
        {
            return;
        }
        // Linux's one spanning surface is sized by fluor alone (the app's window is drawn inside it), so any other size is the window manager's doing: a screen that shrank makes it constrain the now-oversized surface to the monitor.
        // Exactly monitor-sized and undecorated, Muffin promotes it to legacy FULLSCREEN, which unredirects it past the compositor and turns every transparent pixel black — the whole-screen black Nick saw after a monitor or resolution change (2026-10-22; the same promotion the one-row undersize exists for).
        // Put our size back once; the same imposed size a second time is adopted below, so an insistent WM cannot start a loop.
        #[cfg(target_os = "linux")]
        if si == 0 && self.surfaces[0].surface_ready && self.span_pushed_back != Some((size.width, size.height)) {
            let want = self.surfaces[0].size;
            let origin = self.surfaces[0].origin;
            log::info!(
                "FLUOR-MON: the window manager resized the spanning surface to {}x{} (ours is {}x{} at {:?}) — putting it back",
                size.width,
                size.height,
                want.0,
                want.1,
                origin
            );
            self.span_pushed_back = Some((size.width, size.height));
            let w = self.surfaces[0].window.clone();
            w.set_outer_position(winit::dpi::PhysicalPosition::new(origin.0, origin.1));
            let _ = w.request_inner_size(winit::dpi::PhysicalSize::new(want.0, want.1));
            return;
        }
        // Convert the OS physical size to desktop units — points on macOS (physical ÷ scale is exact: winit derives physical FROM the point layout, so the division inverts it), physical px everywhere else.
        #[cfg(target_os = "macos")]
        let unit_size = {
            // WHY/PROOF: pixel_ratio is the OS backing scale, which can read 0 before the first scale event — the division below would make an infinite size.
            let pr = self.surfaces[si].pixel_ratio.max(0.5);
            (
                ((size.width as f64) / pr).round().max(1.0) as u32,
                ((size.height as f64) / pr).round().max(1.0) as u32,
            )
        };
        #[cfg(not(target_os = "macos"))]
        let unit_size = (size.width, size.height);
        // On macOS a scale change can keep the POINT size identical while the backing size doubles/halves — the unit-size equality alone must not skip the renderer resize below.
        #[cfg(target_os = "macos")]
        let backing_matches = {
            let (bw, bh) = self.surfaces[si].backing();
            bw == size.width as usize && bh == size.height as usize
        };
        #[cfg(not(target_os = "macos"))]
        let backing_matches = true;
        if unit_size == self.surfaces[si].size && backing_matches && self.surfaces[si].surface_ready
        {
            return;
        }
        // Sample readiness BEFORE mutating — the pre-ready branch below re-derives the initial size against the first real geometry.
        let was_ready = self.surfaces[si].surface_ready;

        self.surfaces[si].size = unit_size;

        // Platform present buffers stay at BACKING pixels — the raw physical size the OS just reported.
        #[cfg(fluor_gpu)]
        if let (Some(p), Some(gpu)) = (self.surfaces[si].presenter.as_mut(), self.gpu.as_ref()) {
            p.resize(gpu, size.width, size.height);
        }
        #[cfg(not(target_os = "macos"))]
        if let Some(surface) = self.surfaces[si].surface.as_mut() {
            use std::num::NonZeroU32;
            if let (Some(w), Some(h)) =
                (NonZeroU32::new(size.width), NonZeroU32::new(size.height))
            {
                surface.resize(w, h).expect("softbuffer Surface::resize");
            }
        }
        // The backing changed, so every pixel kept in the persistent buffer sits at the wrong place for the new width (a rotation even keeps the length): the buffer is wiped and the next frame repaints it whole, never a damage-only composite over stale rows (Windows field 2026-11-30: a garbled background that stayed until something repainted every pixel).
        let (bw, bh) = self.surfaces[si].backing();
        let scr_px = bw * bh;
        self.surfaces[si].persistent_screen.clear();
        self.surfaces[si].persistent_screen.resize(scr_px, 0);
        self.pending_full_repaint = true;
        // Re-query the work area against the refreshed monitor rect — panels/struts may have moved with the mode change.
        self.surfaces[si].work_area =
            monitor_work_area(self.surfaces[si].origin, self.surfaces[si].size);

        // Dormant surface (phase B): confirm geometry, present one all-zero frame so the fresh transparent window never shows back-buffer garbage, and stop — no window re-clamp, no render tick.
        if self.surfaces[si].dormant {
            self.surfaces[si].surface_ready = true;
            self.surfaces[si].persistent_screen.fill(0);
            self.present_surface_raw(si);
            return;
        }

        // Re-centre + clamp window_rect within this surface's GLOBAL rect on every surface-size change (initial fullscreen, monitor switch, etc.) — but only when the window actually lives on this surface (phase A: it always does, there's one surface). Skip during an active drag — the user is steering the rect themselves.
        //
        // SIZE comes from the app: on the FIRST real surface (before surface_ready) we (re)apply `FluorApp::initial_size` now that the true screen size is known — `resumed` set it against the monitor we *expected*, and Windows in particular reports a different size here (DPI virtualization), so deriving it again keeps the app's aspect (e.g. Photon's tall portrait window) instead of the old hardcoded screen/2 that made the window "supa fat". On LATER resizes we PRESERVE the current window size (the user may have resized it) and only re-centre + clamp.
        let origin = self.surfaces[si].origin;
        let (uw, uh) = unit_size;
        let intersects = {
            let r = &self.window_rect;
            r.x < origin.0 + uw as i32
                && r.x + r.w as i32 > origin.0
                && r.y < origin.1 + uh as i32
                && r.y + r.h as i32 > origin.1
        };
        // Re-clamp only when the HOME surface changed under the window — a mode change on a non-home surface must not yank a straddling window off its home (phase-D rotation handles cross-surface geometry refresh properly). A never-ready home hasn't confirmed geometry yet, so the intersect test against the stale rect doesn't gate the initial placement.
        if !self.is_dragging_resize
            && !self.is_dragging_move
            && si == self.home
            && (intersects || !was_ready)
        {
            // Size and centre against a MONITOR, never the surface: on Linux one surface spans the
            // whole desktop, so centring on it would park the window across the seam between two
            // screens. Before the first placement that's the primary monitor; after it, whichever
            // monitor the window currently sits on.
            let mon = if !was_ready {
                self.launch_monitor().unwrap_or(MonitorRect {
                    origin,
                    size: (uw, uh),
                    work_area: (origin.0, origin.1, uw, uh),
                })
            } else {
                self.window_monitor()
            };
            let (mw, mh) = mon.size;
            // Re-expand toward the size that was CHOSEN, not whatever a previous shrink left
            // behind (see `desired_size`) — then clamp to what the monitor can actually hold.
            let (want_w, want_h) = if !was_ready {
                self.app.initial_size((mw, mh))
            } else if self.desired_size.0 > 0 && self.desired_size.1 > 0 {
                self.desired_size
            } else {
                (self.window_rect.w, self.window_rect.h)
            };
            // WHY/PROOF: the wanted size is the app's or the user's last resize, and it must fit the OS monitor and keep at least 1 px.
            let (new_w, new_h) = (want_w.max(1).min(mw), want_h.max(1).min(mh));
            // FIRST placement centres on the monitor. LATER ones keep the user's placement and only
            // pull it back in bounds — re-centring on every surface resize would make the window
            // hop around all session long, since the fgtw host's resolution follows the remote
            // viewer's window and so the screen geometry changes constantly.
            let placed = if !was_ready {
                WindowRect {
                    x: mon.origin.0 + ((mw as i32) - (new_w as i32)) / 2,
                    y: mon.origin.1 + ((mh as i32) - (new_h as i32)) / 2,
                    w: new_w,
                    h: new_h,
                }
            } else {
                // FULL clamp — size shrinks to the work area FIRST, then the position is corrected
                // using that size, so a window bigger than the new canvas lands wholly on-screen
                // instead of being positioned as if it still fit.
                self.clamp_rect_to_monitors(WindowRect {
                    x: self.window_rect.x,
                    y: self.window_rect.y,
                    w: new_w,
                    h: new_h,
                })
            };
            let (new_x, new_y, new_w, new_h) = (placed.x, placed.y, placed.w, placed.h);
            // The app's own first choice is the size to come back to later.
            if !was_ready {
                self.desired_size = (new_w, new_h);
            }
            let rect_changed = new_w != self.window_rect.w
                || new_h != self.window_rect.h
                || new_x != self.window_rect.x
                || new_y != self.window_rect.y;
            self.window_rect = WindowRect {
                x: new_x,
                y: new_y,
                w: new_w,
                h: new_h,
            };
            if rect_changed {
                self.update_home();
                self.viewport = self.pass0_viewport(new_w, new_h, self.viewport.ru);
                let win_px = (self.viewport.width_px as usize) * (self.viewport.height_px as usize);
                self.scratch = vec![P::EMPTY; win_px];
                self.clip_mask = vec![255u8; win_px];
                // Surface-driven resize → window geometry changed → full repaint required.
                self.pending_full_repaint = true;
                let (vw, vh) = (self.viewport.width_px, self.viewport.height_px);
                let (ccx, ccy) = self.win_cursor_px();
                let wo = self.ctx_window_origin();
                if let (Some(window), Some(text)) = (self.home_window(), self.text.as_mut()) {
                    let mut ctx = Context {
                        pressed_hit: self.pointer.held_id(),
                        layers: None,
                        damage_rects: crate::canvas::DamageRects::EMPTY,
                        scroll: None,
                        viewport: self.viewport,
                        text,
                        clip_mask: &mut self.clip_mask,
                        damage: &mut self.pending_damage,
                        window: &*window,
                        modifiers: winit_compat::from_winit_mods(self.modifiers),
                        cursor_x: ccx,
                        cursor_y: ccy,
                        damage_clip: crate::canvas::PixelRect::new(0, 0, vw as usize, vh as usize),
                        is_maximized: self.saved_rect_for_maximize.is_some(),
                        window_origin: wo,
                    };
                    self.app.on_resize(vw, vh, &mut ctx);
                }
                self.push_input_region(si);
            }
        }

        // First Resized confirms the OS surface is actually allocated — safe to start painting.
        self.surfaces[si].surface_ready = true;
        // Re-assert the click-thru region on EVERY surface geometry change, not just when the
        // window rect moved: `push_input_region` clips the region against the surface rect, so a
        // surface that resized under a stationary window silently invalidates it — and a region
        // that clips to empty is (0,0,0,0), i.e. the whole window becomes click-thru and presses
        // fall to whatever is underneath (intermittent "click passed to the window below"). The
        // push dedups against `last_input_region`, so re-asserting costs nothing when it matches.
        self.push_input_region(si);
        self.render_frame();
    }

    /// macOS click-thru: only disable hittest when the cursor is outside the window rect.
    /// Inside the window rect we always accept events — checking alpha per-pixel there is too fragile (transparent UI elements, frame transitions, etc. cause false negatives that drop clicks to the app behind us).
    /// Hide or show the OS pointer process-wide (macOS: `NSCursor.hide`/`unhide`, a counted pair kept balanced by `os_cursor_hidden`). No-op elsewhere — winit's `set_cursor_visible` is honoured there.
    fn hide_os_cursor(&mut self, hide: bool) {
        #[cfg(target_os = "macos")]
        {
            // CoreGraphics, display-level: CGDisplayHideCursor does not care which window is key or whether the surface is click-thru — NSCursor.hide turned out to be as conditional as winit's cursor rect on this compositor (field 2026-09-20, the arrow stayed). Counted like NSCursor's, so the flag keeps it balanced.
            if hide != self.os_cursor_hidden {
                if hide {
                    objc2_core_graphics::CGDisplayHideCursor(0);
                } else {
                    objc2_core_graphics::CGDisplayShowCursor(0);
                }
                self.os_cursor_hidden = hide;
            }
        }
        #[cfg(not(target_os = "macos"))]
        {
            let _ = hide;
        }
    }

    #[cfg(target_os = "macos")]
    fn update_macos_hittest(&mut self) {
        let cx = self.cursor_x as i32;
        let cy = self.cursor_y as i32;
        // The HITTABLE rect, band included — the same rect the input region and the re-entry monitor use, so the outer resize band never flips the surface click-thru.
        let (hx, hy, hw, hh) = self.hittable_rect();
        let inside = cx >= hx && cx < hx + hw as i32 && cy >= hy && cy < hy + hh as i32;
        // NEVER re-engage click-thru mid-drag. A resize-grow (or a move) pushes the cursor to or past the CURRENT rect edge before `apply_resize_drag` catches the rect up; if we flipped hittest off there, macOS would stop delivering the drag and the window could shrink but never grow. Hold hittest ON for the whole drag; the next cursor-move after release recomputes normally.
        let should_ignore = !inside && !self.is_dragging_resize && !self.is_dragging_move;
        if should_ignore != self.hittest_off {
            if should_ignore {
                // Going click-thru is leaving: the OS pointer must be visible for whatever is behind us.
                self.hide_os_cursor(false);
                if let Some(window) = self.home_window() {
                    window.set_cursor(winit::window::CursorIcon::Default);
                    // Going click-thru: from here macOS delivers us no cursor moves, so arm the global monitor to wake this window once on the entry edge (and clear any stale flag from the last stay inside).
                    if let Some(m) = self.hittest_monitor.as_ref() {
                        m.arm(window);
                    }
                }
            }
            self.hittest_off = should_ignore;
            // Fan the flip out to every surface — each combines the shell-level cursor-outside state with its own region emptiness.
            self.apply_macos_hittest();
        }
    }

    fn render_frame(&mut self) {
        if !self.surfaces.get(self.home).is_some_and(|s| s.surface_ready) {
            return;
        }
        let Some(window) = self.home_window() else {
            return;
        };
        // Phase B: settle surface involvement BEFORE painting — wake newly-entered surfaces (their needs_full_blit forces a fresh composite) and evacuate just-left ones (zeroed, presented once, click-thru).
        self.refresh_involvement();
        let win_w = self.viewport.width_px as usize;
        let win_h = self.viewport.height_px as usize;
        let win_px = win_w * win_h;
        // Keep scratch + clip_mask in sync with the consumer-visible viewport (= window_rect dims). Resize-drag (later step) changes these; we re-allocate when the size shifts.
        if self.scratch.len() != win_px {
            self.scratch = vec![P::EMPTY; win_px];
        }
        if self.clip_mask.len() != win_px {
            self.clip_mask = vec![255u8; win_px];
        }

        // Reset the frame's damage accumulator before the consumer paints. Every Canvas the consumer constructs against `ctx.damage` will union into this; after `app.render` returns we have the bounding rect of everything touched this frame.
        self.pending_damage.clear();

        // Two render modes, chosen by an explicit host flag (NOT by comparing damage_clip's geometry to viewport_rect). `pending_full_repaint` is set by events that destroy the chrome perimeter + shadow band in persistent_screen — drag release, resize, zoom, focus change. Debug-toggle transitions (hitmask / alpha mode / FPS strip) also promote to a full repaint here because those flags change either finalize's branch or what's overlaid post-finalize, and need a clean window to flow thru. On those frames we wipe persistent_screen, reset overlay state, set damage_clip = viewport, and finalize copies every pixel (including AA edges); paint_shadow then casts ONCE into the freshly-zero band (and only when hitmask is off). On every other frame, damage_clip is whatever app.damage_rect returns (typically a small interior region or empty); finalize is narrowed AND skips non-opaque source pixels so the AA hairline pixels at the window perimeter stay untouched, and paint_shadow is NOT called so it never compounds.
        let hitmask_now =
            crate::paint::DEBUG_SHOW_HITMASK.load(std::sync::atomic::Ordering::Relaxed);
        let alpha_mode_now =
            crate::paint::DEBUG_SHOW_ALPHA.load(std::sync::atomic::Ordering::Relaxed);
        let opaque_scan_now =
            crate::paint::DEBUG_SHOW_OPAQUE_SCAN.load(std::sync::atomic::Ordering::Relaxed);
        #[cfg(feature = "text")]
        let strip_active = crate::paint::DEBUG_SHOW_FPS.load(std::sync::atomic::Ordering::Relaxed);
        #[cfg(not(feature = "text"))]
        let strip_active = false;
        if hitmask_now != self.last_hitmask
            || alpha_mode_now != self.last_alpha_mode
            || strip_active != self.last_strip_active
            || opaque_scan_now != self.last_opaque_scan
        {
            self.pending_full_repaint = true;
            self.last_hitmask = hitmask_now;
            self.last_alpha_mode = alpha_mode_now;
            self.last_strip_active = strip_active;
            self.last_opaque_scan = opaque_scan_now;
        }
        let viewport_rect = crate::canvas::PixelRect::new(0, 0, win_w, win_h);
        let full_repaint = self.pending_full_repaint;
        if full_repaint {
            self.pending_full_repaint = false;
            // The per-surface buffer wipe happens in `composite_and_present` (each surface owns its persistent_screen now); the overlay bookkeeping is shell-level and resets here.
            for a in self.last_overlay_active.iter_mut() {
                *a = false;
            }
        }
        let damage_clip = if full_repaint {
            viewport_rect
        } else {
            // The app's rects as their bounding box, cleared, drawn and finalized whole: this host keeps one damage rect (the render's context names that box as its one rect, so an app that named several draws all of it).
            app_damage(&mut self.app, self.viewport).map_or(crate::canvas::PixelRect::empty(), |d| d.bbox())
        };
        // The strip goes in front of the frame's pixels as they are converted, after finalize + overlay: it does NOT contribute to damage_clip and does NOT bump damage_pct.

        // Damage outline overlay (`[]w`).
        // Sampled once here so the post-finalize pass uses a stable value for this frame.
        // The outline goes DIRECTLY into the platform back buffer first and the persistent_screen copy fills the rest before `present()`, so it never enters persistent_screen, never flows thru finalize, and never carries state between frames.
        let outline_active =
            crate::paint::DEBUG_SHOW_DAMAGE.load(std::sync::atomic::Ordering::Relaxed);

        // Scroll-copy hint for this frame: the app declares a rigidly-translated region so `composite_and_present` can memmove persistent_screen instead of forcing a full repaint. Only meaningful on an INCREMENTAL frame — a full repaint wipes and redraws everything, so there's nothing to copy forward. Queried here (before the text borrow) so the per-surface composite loop below can apply it.
        let scroll_hint = if full_repaint {
            None
        } else {
            self.app.scroll_hint(self.viewport)
        };
        // The SCRATCH shifts too, BEFORE the damage clear below: scratch persists across frames and later incremental finalizes read any part of it, so it must stay current everywhere — and the memmove's source rows include the band the clear is about to zero (photon 2026-10-06, scroll as a memmove).
        if let Some((rect, dy)) = scroll_hint {
            crate::paint::scroll_copy_rect(&mut self.scratch, win_w, win_h, rect.x0, rect.y0, rect.x1, rect.y1, dy);
        }

        clear_scratch_rect(&mut self.scratch, win_w, damage_clip);
        // The hit map's frame boundary is the scratch's: moved with the same scroll, then cleared over the same damage, so `render` starts with an empty map there and only claims, front to back.
        if let Some((map, hw, hh)) = self.app.hit_test_map() {
            if let Some((rect, dy)) = scroll_hint {
                crate::paint::scroll_hits(map, hw, hh, rect, dy);
            }
            crate::paint::clear_hits(map, hw, hh, damage_clip);
        }

        let (ccx, ccy) = self.win_cursor_px();
        let wo = self.ctx_window_origin();
        let Some(text) = self.text.as_mut() else {
            return;
        };

        let mut ctx = Context {
            pressed_hit: self.pointer.held_id(),
            layers: None,
            damage_rects: crate::canvas::DamageRects::EMPTY,
            scroll: scroll_hint,
            viewport: self.viewport,
            text,
            clip_mask: &mut self.clip_mask,
            damage: &mut self.pending_damage,
            window: &*window,
            modifiers: winit_compat::from_winit_mods(self.modifiers),
            cursor_x: ccx,
            cursor_y: ccy,
            is_maximized: self.saved_rect_for_maximize.is_some(),
            window_origin: wo,
            damage_clip,
        };

        // Per-stage stopwatches. Each Instant brackets one pipeline stage; the strip displays each as FPS so toggling SIMD/Rayon shows which stage actually moves. `buffer.present()` is excluded everywhere because it blocks for vsync, which would pin every reading to the display refresh rate. The composite stages time themselves inside `composite_and_present` and return their readings.
        let app_start = Instant::now();
        self.app.render(&mut self.scratch, &mut ctx);
        drop(ctx);
        let app_dt = app_start.elapsed().as_secs_f32();
        // The layer of this pass-0 render, held for every present until the next (an extra pass below renders the app again at another size).
        #[cfg(fluor_gpu)]
        {
            self.under = self.app.under_layer();
        }

        // Phase C: mixed-DPI straddle — one extra full pass per involved scale that differs from window_scale, app swapped back to pass-0 geometry afterwards.
        self.render_extra_passes();

        // Composite + present EVERY involved surface (phase B); each picks the raster pass matching its scale (phase C). Stage timings sum across surfaces for the debug strip.
        let mut fill_dt = 0.0f32;
        let mut finalize_dt = 0.0f32;
        let mut shadow_dt = 0.0f32;
        for si in self.involved() {
            let (f1, f2, f3) =
                self.composite_and_present(si, damage_clip, full_repaint, outline_active, scroll_hint);
            fill_dt += f1;
            finalize_dt += f2;
            shadow_dt += f3;
        }

        // Record what we just painted so the next drag-tick can compute its delta.
        self.last_painted_rect = self.window_rect;

        // Differential stats: F (frame) bumps every present; R (rasterize) only when a primitive actually did geometric paint work this frame (via the RASTERIZE_OPS atomic). On hover-only updates the atomic stays at 0 and R sticks. `damage_pct` reflects how much of the viewport this frame actually touched — drops to a small fraction on bbox-only updates.
        let ras_ops = crate::paint::RASTERIZE_OPS.swap(0, std::sync::atomic::Ordering::Relaxed);
        let viewport_area = (win_w * win_h) as f32;
        let damage_area = (damage_clip.width() * damage_clip.height()) as f32;
        let damage_pct = if viewport_area > 0.0 {
            damage_area / viewport_area
        } else {
            0.0
        };
        if ras_ops > 0 {
            self.debug_stats
                .record_rasterize(app_dt, fill_dt, finalize_dt, shadow_dt, damage_pct);
        }
        self.debug_stats.record_present(damage_pct);
    }

    /// Composite the finished window scratch onto surface `si` and present it: finalize into the surface's persistent buffer at the per-surface blit origin (`window_rect.xy − origin`), cast the drop shadow, run the overlay + FPS-strip passes with the same translated coords, then push the buffer thru the platform present path. Returns the (fill, finalize, shadow) stage timings for the debug stats. Phase A calls this once with the home surface; phase B calls it per involved surface.
    fn composite_and_present(
        &mut self,
        si: usize,
        damage_clip: crate::canvas::PixelRect,
        full_repaint: bool,
        outline_active: bool,
        scroll_hint: Option<(crate::canvas::PixelRect, i32)>,
    ) -> (f32, f32, f32) {
        // Pass selection (phase C): composite from the raster pass matching this surface's scale; pass 0 (the shell's viewport/scratch/clip_mask trio) when the scale matches `window_scale`, when dual-raster is off, or when the pass isn't built — the documented fallback.
        let pass = self.pass_for_surface(si);
        let src_vp = match pass {
            Some(pi) => self.extra_passes[pi].viewport,
            None => self.viewport,
        };
        let win_w = src_vp.width_px as usize;
        let win_h = src_vp.height_px as usize;
        // Overlay + FPS-strip run only when this surface composites at true pass-0 density — the hit map and strip staging live at pass-0 dims, so a mismatched-scale surface (extra pass, or the escape-hatch fallback) skips them.
        let pass_primary =
            pass.is_none() && (self.surfaces[si].scale - self.window_scale).abs() < 1e-6;
        // Extra passes are full re-renders with no incremental damage bookkeeping: composite them full-blit over their whole pass rect.
        let (damage_clip, full_repaint) = if pass.is_some() {
            (crate::canvas::PixelRect::new(0, 0, win_w, win_h), true)
        } else {
            (damage_clip, full_repaint)
        };
        let hitmask_now =
            crate::paint::DEBUG_SHOW_HITMASK.load(std::sync::atomic::Ordering::Relaxed);
        #[cfg(feature = "text")]
        let strip_active = crate::paint::DEBUG_SHOW_FPS.load(std::sync::atomic::Ordering::Relaxed);
        // Per-surface full repaint: the frame-level flag OR this surface's one-shot needs_full_blit (set when the window enters a surface in phase B); the one-shot is consumed here.
        let first_after_wake = self.surfaces[si].needs_full_blit;
        let full_repaint = full_repaint || first_after_wake;
        self.surfaces[si].needs_full_blit = false;

        let (scr_w, scr_h) = self.surfaces[si].backing();
        let pr = self.surfaces[si].pixel_ratio;
        // The wake composite is the make-or-break moment of a cross-monitor drag — log its geometry once so a remote repro (macbook) shows whether the blit landed on-buffer.
        if first_after_wake {
            log::info!("FLUOR-MON: surface {} first composite after wake: blit_origin=({},{}) win_px={}x{} backing={}x{} ratio={}", si, ((self.window_rect.x - self.surfaces[si].origin.0) as f64 * pr).round() as i32, ((self.window_rect.y - self.surfaces[si].origin.1) as f64 * pr).round() as i32, ((self.window_rect.w as f64) * pr).round() as i32, ((self.window_rect.h as f64) * pr).round() as i32, scr_w, scr_h, pr);
        }
        // Per-surface blit origin in surface BACKING pixels: the window's GLOBAL desktop-unit rect translated into this surface's local space, then × pixel_ratio under the ONE unit→backing rounding convention (multiply, then `.round()`, ties away from zero) — every conversion in this function uses it.
        let rect_x = (((self.window_rect.x - self.surfaces[si].origin.0) as f64) * pr).round() as i32;
        let rect_y = (((self.window_rect.y - self.surfaces[si].origin.1) as f64) * pr).round() as i32;
        // The window's backing-pixel footprint on this surface (shadow geometry).
        let px_w = ((self.window_rect.w as f64) * pr).round() as i32;
        let px_h = ((self.window_rect.h as f64) * pr).round() as i32;
        // Source pass buffers — plain field-path borrows so the `&mut self.surfaces[..]` borrows below stay disjoint.
        let (src_scratch, src_clip): (&[P], &[u8]) = match pass {
            Some(pi) => (
                &self.extra_passes[pi].scratch,
                &self.extra_passes[pi].clip_mask,
            ),
            None => (&self.scratch, &self.clip_mask),
        };

        // The window's silhouette as this surface's X bounding shape (Josh 2026-10-28, a desktop without a compositor: every transparent pixel drew black; Nick: rounded corners as black wedges "We can't have that"). Read off the mask this frame carved, sent only when it changed; with a compositor the shape stays removed.
        #[cfg(target_os = "linux")]
        {
            let rects = x11_atomic::silhouette_rects(src_clip, win_w, win_h, rect_x, rect_y);
            if self.surfaces[si].last_bounding.as_ref() != Some(&rects) {
                x11_atomic::set_bounding_region(&self.surfaces[si].window, &rects);
                self.surfaces[si].last_bounding = Some(rects);
            }
        }

        // Persistent screen lives across frames so the post-finalize overlay (blinkey) can mutate just a few pixels each frame without re-running finalize. Resize on surface-size change; new pixels start at 0 which is fine — finalize on the next render will populate them.
        let scr_px = scr_w * scr_h;
        let t = Instant::now();
        if self.surfaces[si].persistent_screen.len() != scr_px {
            self.surfaces[si].persistent_screen.resize(scr_px, 0);
        }
        // A full repaint wipes this surface's buffer so finalize copies every pixel and paint_shadow casts into a known-zero band (the wipe lived at the top of render_frame when the buffer was shell-owned).
        if full_repaint {
            self.surfaces[si].persistent_screen.fill(0);
        }
        let fill_dt = t.elapsed().as_secs_f32();

        // Scroll-copy: before finalize, memmove the rigidly-translated region of persistent_screen so only the exposed band (in `damage_clip`) needs finalizing. Gated on `!full_repaint` — a full repaint (frame-level, first_after_wake, or an extra pass) wipes and redraws the surface, so there's nothing to carry forward. The hint is in viewport pixels; translate the rect corners and the delta into this surface's BACKING pixels with the same `(rect_x, rect_y)` blit origin + `pr` scale finalize uses, so the copy lands exactly where the finalized pixels will.
        if !full_repaint {
            if let Some((rect, dy)) = scroll_hint {
                // WHY/PROOF: rect_x and rect_y are the OS window's place on the surface, negative while the window hangs off its left or top edge — the casts would wrap.
                let bx0 = (rect_x + (rect.x0 as f64 * pr).round() as i32).max(0) as usize;
                let by0 = (rect_y + (rect.y0 as f64 * pr).round() as i32).max(0) as usize;
                let bx1 = (rect_x + (rect.x1 as f64 * pr).round() as i32).max(0) as usize;
                let by1 = (rect_y + (rect.y1 as f64 * pr).round() as i32).max(0) as usize;
                let dy_backing = (dy as f64 * pr).round() as i32;
                crate::paint::scroll_copy_rect(
                    &mut self.surfaces[si].persistent_screen,
                    scr_w,
                    scr_h,
                    bx0,
                    by0,
                    bx1,
                    by1,
                    dy_backing,
                );
                self.surfaces[si].mark(bx0 as i32, by0 as i32, bx1 as i32, by1 as i32);
            }
        }

        // Debug fade: saturating-subtract `FADE_STEP` from every persistent_screen RGB byte. Runs BEFORE finalize so pixels that finalize / overlay / strip overwrite this frame land at full brightness while pixels that nobody touches visibly decay toward black — diagnoses whether the incremental opaque-scan finalize is actually copying the regions it should. Skipped on full_repaint since persistent_screen is being wiped anyway.
        let fade_active = crate::paint::DEBUG_SHOW_FADE.load(std::sync::atomic::Ordering::Relaxed);
        if fade_active && !full_repaint {
            const FADE_STEP: u8 = 4;
            for px in self.surfaces[si].persistent_screen.iter_mut() {
                let a = *px & 0xFF00_0000;
                // WHY/PROOF: not a guard — the debug fade's saturation is what parks untouched pixels at black; wrapping would flash them back to white.
                let r = (((*px >> 16) & 0xFF) as u8).saturating_sub(FADE_STEP) as u32;
                let g = (((*px >> 8) & 0xFF) as u8).saturating_sub(FADE_STEP) as u32;
                let b = ((*px & 0xFF) as u8).saturating_sub(FADE_STEP) as u32;
                *px = a | (r << 16) | (g << 8) | b;
            }
            self.surfaces[si].mark(0, 0, scr_w as i32, scr_h as i32);
        }

        // Finalize: on a full repaint we copy every pixel from scratch (AA + opaque alike). On an incremental frame we narrow to damage_clip AND skip non-opaque source pixels — the chrome perimeter AA pixels in persistent_screen already carry their finalized RGB and the shadow boost from the last full repaint, and overwriting them would (a) drop the shadow integration and (b) require re-running paint_shadow. The opaque-only path uses left/right scans per row to find the bounded copy range, then does a contiguous finalize on that range (no per-pixel if-gating).
        // The app's picture goes under the chrome on the GPU: the chrome's anti-aliased edges are finalized for it (see `finalize_into_screen`'s `over`).
        #[cfg(fluor_gpu)]
        let over = self.under.is_some() && self.surfaces[si].presenter.is_some();
        #[cfg(not(fluor_gpu))]
        let over = false;
        let t = Instant::now();
        if !damage_clip.is_empty() {
            crate::paint::finalize_into_screen(
                src_scratch,
                src_clip,
                win_w,
                win_h,
                &mut self.surfaces[si].persistent_screen,
                scr_w,
                rect_x,
                rect_y,
                damage_clip,
                full_repaint,
                over,
            );
            self.surfaces[si].mark(rect_x + damage_clip.x0 as i32, rect_y + damage_clip.y0 as i32, rect_x + damage_clip.x1 as i32, rect_y + damage_clip.y1 as i32);
        }
        if full_repaint {
            self.surfaces[si].mark(0, 0, scr_w as i32, scr_h as i32);
        }
        let finalize_dt = t.elapsed().as_secs_f32();

        // Drop shadow runs ONCE per full repaint, into a known-cleared band (persistent_screen.fill(0) above). Never runs on incremental frames — the perimeter AA pixels with their shadow contribution were preserved by the opaque-only finalize, and the shadow band cells outside the window were not touched either, so the shadow visible from the last full repaint is still correct. Skipped when hitmask debug is on so the band doesn't disturb the raw hit-id view at the chrome edge, and skipped when maximized because there's nothing outside the window to cast onto — the OS surface already covers the screen.
        let t = Instant::now();
        if full_repaint && !hitmask_now && self.saved_rect_for_maximize.is_none() {
            // Span of the pass this surface composites from, so the shadow radius matches the density it casts over.
            let span = src_vp.effective_span();
            let target_radius = span / 16.0;
            let drop = (1240.0 / target_radius) as u32;
            let factor_256 = (256.0 - drop as f32) as u8 as u32;
            let shadow_seed: u32 = if self.is_focused { 0x80 } else { 0x40 };
            // Shadow casts in surface-local BACKING pixels — the same translated blit origin finalize used, with the window footprint scaled by pixel_ratio.
            let rect_for_shadow = (rect_x, rect_y, px_w, px_h);
            crate::paint::paint_shadow(
                &mut self.surfaces[si].persistent_screen,
                scr_w,
                factor_256,
                shadow_seed,
                rect_for_shadow,
            );
        }
        let shadow_dt = t.elapsed().as_secs_f32();

        // Post-finalize, post-shadow overlay pass. For each pixel whose hit id is currently tinted OR was tinted last frame, copy the scratch pixel → XOR to visible → optionally wrap-sub the per-id delta → write to persistent_screen. Restores the scratch baseline on unhover and applies the tint on hover — no diff math, no accumulation, just "copy and conditionally adjust." Runs every frame regardless of damage_clip so hover tints follow the cursor even when nothing else dirtied scratch.
        //
        // Order matters: [`FluorApp::overlay_deltas`] takes `&mut self` (so the app can walk its widget tree), so we build the table first and release the borrow before grabbing the shared `hit_test_map` borrow used by `apply_overlay`.
        // The whole overlay walk is pass-0-only (`pass_primary`) — the hit map is stamped at pass-0 dims, so running it against an extra pass would misindex. Mid-straddle the far-density half simply skips hover tints for those frames (it's re-rendered fully each frame anyway).
        if pass_primary {
            let current = self.app.overlay_deltas();
            // Parallel bbox table so the overlay scan is bounded to each hovered widget's rect, not the whole window.
            // Built before the hit_test_map borrow (both take &mut / &self respectively).
            let bboxes = self.app.overlay_bboxes(win_w, win_h);
            if let Some((map, hw, hh)) = self.app.hit_test_map() {
                // Match last_overlay_active length to deltas length. Grow with `false` if the app registered new IDs since last frame; shrink if it (rare) collapsed. apply_overlay debug-asserts equal lengths.
                if self.last_overlay_active.len() != current.len() {
                    self.last_overlay_active.resize(current.len(), false);
                }
                let touched = crate::paint::apply_overlay(
                    src_scratch,
                    &mut self.surfaces[si].persistent_screen,
                    scr_w,
                    rect_x,
                    rect_y,
                    map,
                    hw,
                    hh,
                    &current,
                    &bboxes,
                    &mut self.last_overlay_active,
                );
                if let Some(r) = touched {
                    self.surfaces[si].mark(rect_x + r.x0 as i32, rect_y + r.y0 as i32, rect_x + r.x1 as i32, rect_y + r.y1 as i32);
                }
            }
        }

        // FPS strip: the frontmost layer of the frame, so it goes in first: rasterized at the frame's depth into a DEDICATED staging buffer (`self.strip_buf`, never the app's scratch or clip_mask), then each strip pixel takes the frame's own pixel under it (`strip.under_premult(scratch)`) and that composite is converted at its screen place, as finalize converts any pixel, into persistent_screen.
        // The whole pass is bracketed by a snapshot+restore of `RASTERIZE_OPS` so the strip's text/rect rasterizers don't bump the R counter or pollute `damage_pct`.
        // Does NOT contribute to `damage_clip`, does NOT trigger paint_shadow.
        // Toggle on/off promotes to full repaint via the transition detector above so the strip-rect underlying pixels get correctly restored when it disappears.
        // Until 2026-11-17 the strip was converted alone and clobbered over the finished screen, drawn last: its bar is translucent (α E0), and what was under it never showed thru.
        #[cfg(feature = "text")]
        if strip_active && pass_primary {
            let strip_h = crate::paint::DEBUG_STRIP_H;
            // Centre the strip in the bottom 1/12th of the window (mirrors the old computation; flush-bottom would collide with the squircle corner cutouts).
            let band_top = (win_h * 11) / 12;
            // WHY/PROOF: win_h is the OS window's, and a window shorter than 12 strip heights leaves the band thinner than the strip — the subtraction would underflow usize.
            let strip_y_in_window = band_top + ((win_h - band_top).saturating_sub(strip_h)) / 2;
            // WHY/PROOF: in that same short window the strip hangs past the window's bottom (strip_y_in_window is band_top, at most win_h), and the rows past it have no frame pixel to go under them: the scratch read would index past it.
            let strip_rows = strip_h.min(win_h - strip_y_in_window);

            let strip_px = win_w * strip_h;
            if self.strip_buf.len() != strip_px {
                self.strip_buf = vec![P::EMPTY; strip_px];
            } else {
                self.strip_buf.fill(P::EMPTY);
            }
            let saved_ops = crate::paint::RASTERIZE_OPS.load(std::sync::atomic::Ordering::Relaxed);
            if let Some(text) = self.text.as_mut() {
                let mut strip_damage = crate::canvas::Damage::new();
                let mut canvas = crate::canvas::Canvas::new(
                    &mut self.strip_buf,
                    win_w,
                    strip_h,
                    &mut strip_damage,
                );
                crate::paint::draw_debug_strip(&mut canvas, text, &self.debug_stats, 0);
            }
            crate::paint::RASTERIZE_OPS.store(saved_ops, std::sync::atomic::Ordering::Relaxed);

            // Each strip pixel in front of the frame's pixel at its place, converted into this surface's persistent_screen at the surface-local `(rect_x, rect_y + strip_y_in_window)`, α forced to 0xFF.
            // WHY/PROOF that order cannot matter: the value written is a function of the strip and this frame's scratch alone, not of what persistent_screen held, so it replaces finalize's conversion of the same scratch pixel with the conversion of the strip in front of it; nothing composed there is lost.
            let rect_y_top = rect_y + strip_y_in_window as i32;
            let ps = &mut self.surfaces[si].persistent_screen;
            // WHY/PROOF: rect_x and rect_y are the OS window's place on the surface, off its edges while the window hangs past them — the row and column tests keep the strip inside persistent_screen.
            for y in 0..strip_rows {
                let scr_y = rect_y_top + y as i32;
                if scr_y < 0 || (scr_y as usize) >= scr_h {
                    continue;
                }
                let scr_y = scr_y as usize;
                let sb_row = y * win_w;
                let frame_row = (strip_y_in_window + y) * win_w;
                let ps_row = scr_y * scr_w;
                for x in 0..win_w {
                    let scr_x = rect_x + x as i32;
                    if scr_x < 0 || (scr_x as usize) >= scr_w {
                        continue;
                    }
                    let scr_x = scr_x as usize;
                    let composite = self.strip_buf[sb_row + x].under_premult(src_scratch[frame_row + x], crate::pixel::BlendMode::Normal);
                    let v = composite.to_sdr_visible_at(scr_x, scr_y);
                    ps[ps_row + scr_x] = 0xFF00_0000 | (v & 0x00FF_FFFF);
                }
            }
            self.surfaces[si].mark(rect_x, rect_y_top, rect_x + win_w as i32, rect_y_top + strip_rows as i32);
        }

        // Copy persistent_screen → platform back buffer (whichever softbuffer/wgpu hands us this frame; it may be stale or rotated, but we always overwrite the whole thing from our owned persistent_screen).
        // The damage outline overlay goes into the back buffer first and persistent_screen fills the rest ([`crate::paint::compose_damage_outline`]), so it lives for exactly one frame and never touches persistent_screen.
        // The GPU present (macOS always; Linux when the app draws on fluor's device): the changed part of persistent_screen uploaded, the app's layer laid under it on the GPU. The damage outline (a dev overlay) goes into a copy first, the screen filling the rest, presented whole, and the next present uploads the clean buffer whole again.
        #[cfg(fluor_gpu)]
        if self.surfaces[si].presenter.is_some() {
            // First composite after a wake (cross-monitor move / window entering a dormant surface): the surface was configured back at creation, while this window was dormant/off-screen, so its CAMetalLayer drawable is stale — `get_current_texture` hands back a black drawable and every later present inherits it (root cause of the "move to the other monitor → solid black, stays black" field report). Configure it again at its current backing so the layer re-establishes a live drawable bound to the monitor it's actually showing on. One-shot: `first_after_wake` was consumed above.
            if first_after_wake {
                if let (Some(p), Some(gpu)) = (self.surfaces[si].presenter.as_mut(), self.gpu.as_ref()) {
                    p.resize(gpu, scr_w as u32, scr_h as u32);
                }
            }
            if outline_active && !damage_clip.is_empty() {
                let mut stamped = vec![0u32; self.surfaces[si].persistent_screen.len()];
                crate::paint::compose_damage_outline(&mut stamped, &self.surfaces[si].persistent_screen, scr_w, scr_h, damage_clip, rect_x, rect_y);
                let clean = std::mem::replace(&mut self.surfaces[si].persistent_screen, stamped);
                self.gpu_present(si, true, full_repaint);
                self.surfaces[si].persistent_screen = clean;
                self.surfaces[si].mark(0, 0, scr_w as i32, scr_h as i32);
            } else {
                self.gpu_present(si, false, full_repaint);
            }
            // Update the global mouse monitor's window rect for re-entry detection — GLOBAL desktop points now (the monitor flips NSEvent's bottom-left mouseLocation against the primary screen height, landing in the same global top-left point space window_rect lives in).
            #[cfg(target_os = "macos")]
            if let Some(ref monitor) = self.hittest_monitor {
                let (hx, hy, hw, hh) = self.hittable_rect();
                monitor.update_rect(hx, hy, hw, hh);
            }
            return (fill_dt, finalize_dt, shadow_dt);
        }
        // Windows: present the owned screen buffer thru the layered window (per-pixel alpha + click-thru on α=0).
        // The damage outline (a dev overlay) goes into a scratch copy first, the screen filling the rest, so it lives one frame and never touches persistent_screen, matching the softbuffer path.
        #[cfg(target_os = "windows")]
        {
            let s = &self.surfaces[si];
            let (sw, sh) = (scr_w as u32, scr_h as u32);
            if outline_active && !damage_clip.is_empty() {
                let mut scratch_screen = vec![0u32; s.persistent_screen.len()];
                crate::paint::compose_damage_outline(
                    &mut scratch_screen,
                    &s.persistent_screen,
                    scr_w,
                    scr_h,
                    damage_clip,
                    rect_x,
                    rect_y,
                );
                super::windows_layered::present(&s.window, &scratch_screen, sw, sh);
            } else {
                super::windows_layered::present(&s.window, &s.persistent_screen, sw, sh);
            }
        }
        #[cfg(all(not(target_os = "macos"), not(target_os = "windows")))]
        {
            let s = &mut self.surfaces[si];
            let Some(surface) = s.surface.as_mut() else {
                return (fill_dt, finalize_dt, shadow_dt);
            };
            // THE PRESENT BUFFER FOLLOWS THE SURFACE (Nick 2026-10-27, a black screen over both monitors after every resolution change): a layout change records the new span size before the OS resizes the window, so the Resized that follows matched it and returned before resizing softbuffer — and every present after skipped on the length mismatch below, forever, leaving the grown window unpainted.
            // Sizing the present buffer to the surface's backing here (softbuffer's resize is a no-op at an unchanged size) means no path can strand it.
            if let (Some(w), Some(h)) = (std::num::NonZeroU32::new(scr_w as u32), std::num::NonZeroU32::new(scr_h as u32)) {
                surface.resize(w, h).expect("softbuffer Surface::resize");
            }
            let mut buffer = surface.buffer_mut().expect("softbuffer buffer_mut");
            // A monitor layout change can resize the surface between the paint and this present (field 2026-09-10, Nick's desktop: span 2560×1569 arrived mid-frame, 4016640 vs 8290560 bytes) — the same guard the macOS branch already had. Skip this present; the resize repaints at the new size.
            if buffer.len() != s.persistent_screen.len() {
                return (fill_dt, finalize_dt, shadow_dt);
            }
            // The damage outline (a dev overlay) goes in first and the screen fills the rest; without it the screen is the whole buffer.
            if outline_active && !damage_clip.is_empty() {
                crate::paint::compose_damage_outline(
                    &mut buffer,
                    &s.persistent_screen,
                    scr_w,
                    scr_h,
                    damage_clip,
                    rect_x,
                    rect_y,
                );
            } else {
                buffer.copy_from_slice(&s.persistent_screen);
            }
            buffer.present().expect("softbuffer buffer.present");
        }

        (fill_dt, finalize_dt, shadow_dt)
    }

    /// Drag-tick fast path: shift the screen buffer in place by the delta since the last paint, push the input region update, and present. Skips consumer render, scratch fill, finalize, and shadow rasterization entirely — the existing chrome pixels just slide thru the screen buffer, with anything that falls off any edge wrapping to the opposite side. On drag release, a normal `render_frame` overwrites the wrap artefacts in one clean frame.
    fn apply_move_drag_shift(&mut self) {
        let dx = self.window_rect.x - self.last_painted_rect.x;
        let dy = self.window_rect.y - self.last_painted_rect.y;
        if dx == 0 && dy == 0 {
            return;
        }
        let si = self.home;
        let Some(s) = self.surfaces.get_mut(si) else {
            return;
        };
        let (scr_w, scr_h) = s.backing();
        // Unit delta → backing-pixel delta under the standard rounding convention; on X11/Windows pixel_ratio is 1 so this is the old integer delta.
        let dxp = ((dx as f64) * s.pixel_ratio).round() as i32;
        let dyp = ((dy as f64) * s.pixel_ratio).round() as i32;
        // The GPU present: shift our copy and upload it whole; the app's layer is laid under at the window's new place, so it moves with the window without a render.
        #[cfg(fluor_gpu)]
        if s.presenter.is_some() {
            if s.persistent_screen.len() != scr_w * scr_h {
                return;
            }
            crate::paint::shift_screen_wrap(&mut s.persistent_screen, scr_w, scr_h, dxp, dyp);
            self.gpu_present(si, true, false);
            self.push_input_region(si);
            self.last_painted_rect = self.window_rect;
            return;
        }
        // Windows: no softbuffer surface — shift the surface's owned persistent_screen and re-present it thru the layered window. (The layered window already moves with window_rect via the α channel, so there's no OS input-region call to push like X11 does below.)
        #[cfg(target_os = "windows")]
        {
            crate::paint::shift_screen_wrap(&mut s.persistent_screen, scr_w, scr_h, dxp, dyp);
            super::windows_layered::present(
                &s.window,
                &s.persistent_screen,
                scr_w as u32,
                scr_h as u32,
            );
        }
        #[cfg(all(not(target_os = "macos"), not(target_os = "windows")))]
        {
            let Some(surface) = s.surface.as_mut() else {
                return;
            };
            // Shift OUR copy, then hand the platform the whole of it: the buffer softbuffer returns is only the last frame when its age is 1 (X11). On Wayland it rotates two or more buffers, and shifting a two-frames-old buffer by one frame's delta put the window at alternating positions every other frame (Emma's Arch laptop, 2026-10-25: "jitters while you drag, stops when you stop").
            crate::paint::shift_screen_wrap(&mut s.persistent_screen, scr_w, scr_h, dxp, dyp);
            // The present buffer follows the surface (see the home present): a stale size never strands the drag shift either.
            if let (Some(w), Some(h)) = (std::num::NonZeroU32::new(scr_w as u32), std::num::NonZeroU32::new(scr_h as u32)) {
                surface.resize(w, h).expect("softbuffer Surface::resize");
            }
            let mut buffer = surface.buffer_mut().expect("softbuffer buffer_mut");
            if buffer.len() != s.persistent_screen.len() {
                return;
            }
            buffer.copy_from_slice(&s.persistent_screen);
            buffer.present().expect("softbuffer buffer.present");
        }
        self.push_input_region(si);
        self.last_painted_rect = self.window_rect;
    }

    /// Apply an [`EventResponse`] returned from `app.on_event`. Returns `true` if the response was `Close` (caller should terminate).
    fn apply_response(&mut self, response: EventResponse) -> bool {
        let Some(window) = self.home_window() else {
            return false;
        };
        match response {
            EventResponse::Handled | EventResponse::Pass => false,
            EventResponse::StartWindowDrag => {
                // Fullscreen-compositor model: OS window.drag_window() would do nothing (OS window is fullscreen). Drag is internal — capture the anchor here and move window_rect on CursorMoved. We ARM the drag without committing; the first CursorMoved commits it (no dead zone). Click-without-motion never commits, so no wrap-shift fast path runs, no persistent_screen wrap artefacts, and the textbox's small `glow_bbox` damage_rect drives the only repaint.
                //
                // Maximized state suppresses drag entirely. Most WMs handle this with "drag a maximized window → unmaximize and resume drag at cursor"; that's the right ergonomic but more involved (need to compute the unmaximized origin relative to cursor, then begin the drag). For v0 the simpler rule is "ignore the drag request" — title-bar clicks while maximized do nothing instead of producing nonsense (the drag would translate the fullscreen-sized rect into negative offsets and clip_through the input region). Revisit when we add the unmaximize-then-drag flow.
                if self.saved_rect_for_maximize.is_none() {
                    // Same capture rule as start_resize: the move gesture must see its own release wherever it lands.
                    #[cfg(target_os = "windows")]
                    if let Some(w) = self.home_window() {
                        super::windows_layered::capture_mouse(&w);
                    }
                    self.move_drag_armed = true;
                    self.drag_move_anchor_screen = (self.cursor_x as i32, self.cursor_y as i32);
                    self.drag_move_rect_start = (self.window_rect.x, self.window_rect.y);
                }
                false
            }
            EventResponse::StartResize(edge) => {
                self.start_resize(edge);
                false
            }
            EventResponse::StartFileDrag => {
                // The press that crossed the threshold becomes the OS's drag: no click fires on its release (the platform drag eats it) and no window move arms.
                self.pointer.on_cancel();
                self.move_drag_armed = false;
                if let Some(file) = super::file_drag::take() {
                    let name = file.name.clone();
                    if !super::file_drag::start(&window, file) {
                        log::info!("FLUOR: file drag of {} unavailable on this platform or session", name);
                    }
                }
                false
            }
            EventResponse::Close => {
                // Same policy gate as the OS CloseRequested path: a resident app hides instead of dying.
                if self.app.on_close_requested() {
                    window.set_visible(false);
                    false
                } else {
                    std::process::exit(0);
                }
            }
            EventResponse::ShowWindow => {
                // Surface a hidden resident window: un-hide EVERY monitor surface (hide-on-close hid them all), focus the home one, and repaint everything — the surface content is stale (or never-painted, on a start_hidden boot). Dormant surfaces stay all-zero, so showing them is invisible.
                log::info!("FLUOR: ShowWindow — surfacing (home ready={})", self.surfaces.get(self.home).is_some_and(|s| s.surface_ready));
                for s in self.surfaces.iter() {
                    // Windows: a layered window whose style bit got dropped presents into the void. The calls below strip it again (winit rewrites the extended style on every state change), so the real guard is the per-frame check in windows_layered::present; this one only covers a present racing the show.
                    #[cfg(target_os = "windows")]
                    super::windows_layered::make_layered(&s.window);
                    s.window.set_visible(true);
                    // Un-minimize too. A minimized window is VISIBLE-but-minimized, so set_visible(true)
                    // and focus_window() are both no-ops against it and it stays parked in the Dock/taskbar.
                    // This is why "Show" from the tray menu did nothing after a minimize.
                    s.window.set_minimized(false);
                }
                self.app.on_window_shown();
                // Muffin (and X11 WMs generally) DENY focus_window from a background app as focus stealing, so the un-hidden window surfaced BEHIND the stack ("shows very briefly, goes behind" — field, 2026-08-16). A window-LEVEL pulse raises unconditionally — restack requests are not focus requests — then drops back to normal; focus_window afterwards has a fighting chance, and the worst case is raised-but-unfocused instead of buried.
                window.set_window_level(winit::window::WindowLevel::AlwaysOnTop);
                window.set_window_level(winit::window::WindowLevel::Normal);
                window.focus_window();
                // SURFACE WHERE THE OPERATOR IS (2026-09-10): a show that lands on a monitor the operator is not looking at is a show that did not happen (Nick's remote session sat on a virtual display beyond every xrandr output while the window surfaced at the physical monitor's origin). If the pointer is outside the window, move the window to the pointer: onto that monitor's work area when a known monitor holds the pointer, else a 1920×1080 window centred on the pointer.
                #[cfg(all(feature = "host-winit", target_os = "linux"))]
                if let Some((px, py)) = x11_atomic::global_pointer() {
                    let r = self.window_rect;
                    let inside = px >= r.x && px < r.x + r.w as i32 && py >= r.y && py < r.y + r.h as i32;
                    if !inside {
                        // MOVE the window to the operator — never RESIZE it. The first cut set the
                        // rect to the pointer's whole monitor work area, which is "maximize on every
                        // reopen": locally the pointer is always on the one real monitor, so every
                        // close→reopen blew the window up to fill the screen, and every drag/resize
                        // back down then ran on a screen-sized rect (leviathan 2026-09-12, caught by
                        // reading the surface: drawn=(0,0,1920,1078) right after a show). Keep the
                        // window's own size, centre it on the pointer, and clamp it onto the pointer's
                        // monitor when one is known. When none is (a virtual head that appeared after
                        // startup and no RandR notice yet), leave it centred on the pointer unclamped
                        // so it still lands on the display the operator is actually looking at.
                        let known = self.monitors.iter().any(|m| px >= m.origin.0 && px < m.origin.0 + m.size.0 as i32 && py >= m.origin.1 && py < m.origin.1 + m.size.1 as i32);
                        let centred = WindowRect {
                            x: px - (r.w as i32) / 2,
                            y: py - (r.h as i32) / 2,
                            w: r.w,
                            h: r.h,
                        };
                        let rect = if known { self.clamp_rect_to_monitors(centred) } else { centred };
                        log::info!("FLUOR: ShowWindow — pointer at ({px}, {py}) is outside the window, moving {}x{} to {rect:?}", r.w, r.h);
                        self.saved_rect_for_maximize = None;
                        self.apply_window_rect(rect);
                    }
                }
                self.pending_full_repaint = true;
                window.request_redraw();
                false
            }
            EventResponse::Raise => {
                // Front + focus only; the rect is the operator's and stays put. Same restack pulse as ShowWindow (focus_window alone is denied as focus stealing on X11 WMs).
                for s in self.surfaces.iter() {
                    s.window.set_visible(true);
                    s.window.set_minimized(false);
                }
                self.app.on_window_shown();
                window.set_window_level(winit::window::WindowLevel::AlwaysOnTop);
                window.set_window_level(winit::window::WindowLevel::Normal);
                window.focus_window();
                window.request_redraw();
                false
            }
            EventResponse::ToggleMaximized => {
                self.toggle_maximized();
                false
            }
            EventResponse::Minimize => {
                log::info!("FLUOR: minimize requested");
                window.set_minimized(true);
                false
            }
            EventResponse::MoveToMonitor(delta) => {
                self.move_to_monitor(delta);
                false
            }
        }
    }

    /// Move the visible window to another connected monitor, cycling `home` by `delta` (wrapping)
    /// and filling that surface's work area through the full `apply_window_rect` machinery. No-op
    /// with a single surface. Clears any saved-for-maximize rect so a later maximize toggle
    /// re-captures against the new monitor.
    fn move_to_monitor(&mut self, delta: i32) {
        let n = self.monitors.len() as i32;
        if n <= 1 {
            return;
        }
        // Cycle over MONITORS, not surfaces — Linux has a single surface spanning them all, and the
        // visible window is placed by its global rect either way.
        let here = self.window_monitor();
        let cur = self
            .monitors
            .iter()
            .position(|m| m.origin == here.origin)
            .unwrap_or(0) as i32;
        let target = (cur + delta).rem_euclid(n) as usize;
        let m = self.monitors[target];
        let (wx, wy, ww, wh) = m.work_area;
        let rect = if ww > 1 && wh > 1 {
            WindowRect { x: wx, y: wy, w: ww, h: wh }
        } else {
            let o = m.origin;
            WindowRect { x: o.0, y: o.1, w: m.size.0, h: m.size.1 }
        };
        log::info!("FLUOR-MON: move window to monitor {target}/{n} rect={rect:?}");
        self.saved_rect_for_maximize = None;
        self.apply_window_rect(rect);
    }

    /// One raw key (X keycode, pressed?) from fluor's own X Input 2.2 subscription: tracks Super and Shift, and on Super+Shift+Arrow — the desktop's move-to-monitor chord on Muffin and Mutter — moves the window that way, when this app is the window manager's active window (which is when the WM would have moved it).
    /// Keycodes are the X server's evdev ones (evdev code + 8), which every current Linux X server uses: Super 133/134, Shift 50/62, arrows Up 111, Left 113, Right 114, Down 116.
    #[cfg(target_os = "linux")]
    fn raw_key(&mut self, code: u32, down: bool) {
        let bit = match code {
            133 => 1,
            134 => 1 << 1,
            50 => 1 << 2,
            62 => 1 << 3,
            _ => 0,
        };
        if bit != 0 {
            self.raw_mods = if down { self.raw_mods | bit } else { self.raw_mods & !bit };
            return;
        }
        let chord = self.raw_mods & 0b0011 != 0 && self.raw_mods & 0b1100 != 0;
        if !down || !chord || self.is_dragging_move || self.is_dragging_resize {
            return;
        }
        // Ours to move only when the window manager's active window is this app: winit's focus reads false here, because the WM's grab on Super already sent the window a focus-out (measured 2026-10-28), while the WM's own record of the active window stays put through the grab.
        if !self.surfaces.iter().any(|s| x11_atomic::is_active(&s.window)) {
            return;
        }
        let (dx, dy) = match code {
            113 => (-1, 0),
            114 => (1, 0),
            111 => (0, -1),
            116 => (0, 1),
            _ => return,
        };
        // The WM's own move of the surface for this same chord can land first; it was answered there (handle_surface_moved), so this one would be a second step.
        if self.last_monitor_move.is_some_and(|t| t.elapsed() < std::time::Duration::from_millis(500)) {
            return;
        }
        self.move_to_monitor_dir(dx, dy);
    }

    /// Move the visible window to the monitor next to its own in direction `(dx, dy)` (each −1, 0 or +1), the way the desktop's move-to-monitor shortcut moves an ordinary window: the nearest monitor whose centre lies that way, with the window keeping its size and its place relative to the monitor's work area, clamped onto the new one.
    /// A maximized window stays maximized, filling the new monitor's work area, and its restore rect travels with it. No monitor that way: nothing happens (no wrap, as Muffin does).
    #[cfg_attr(not(target_os = "linux"), allow(dead_code))]
    fn move_to_monitor_dir(&mut self, dx: i32, dy: i32) {
        let here = self.window_monitor();
        let centre = |m: &MonitorRect| (m.origin.0 as i64 + m.size.0 as i64 / 2, m.origin.1 as i64 + m.size.1 as i64 / 2);
        let (hx, hy) = centre(&here);
        let mut best: Option<(i64, MonitorRect)> = None;
        for m in &self.monitors {
            let (mx, my) = centre(m);
            let (ox, oy) = (mx - hx, my - hy);
            // That way: the step along the asked axis has the asked sign and outweighs the step across it.
            let along = ox * dx as i64 + oy * dy as i64;
            let across = (ox * dy as i64 - oy * dx as i64).abs();
            if along > 0 && along >= across {
                let d = ox * ox + oy * oy;
                if best.map_or(true, |(bd, _)| d < bd) {
                    best = Some((d, *m));
                }
            }
        }
        let Some((_, there)) = best else {
            return;
        };
        log::info!("FLUOR-MON: move-to-monitor ({dx}, {dy}) {:?} → {:?}", here.origin, there.origin);
        self.move_window_to(here, there);
    }

    /// Carry the visible window from monitor `here` to monitor `there`: its size and its place relative to the work area kept, clamped onto the new one; a maximized window stays maximized there, its restore rect travelling with it.
    #[cfg_attr(not(target_os = "linux"), allow(dead_code))]
    fn move_window_to(&mut self, here: MonitorRect, there: MonitorRect) {
        self.last_monitor_move = Some(std::time::Instant::now());
        let area = |m: &MonitorRect| if m.work_area.2 > 1 && m.work_area.3 > 1 { m.work_area } else { (m.origin.0, m.origin.1, m.size.0, m.size.1) };
        let (fx, fy, _, _) = area(&here);
        let (tx, ty, tw, th) = area(&there);
        let carry = |r: WindowRect| WindowRect { x: r.x - fx + tx, y: r.y - fy + ty, w: r.w, h: r.h };
        let rect = match self.saved_rect_for_maximize {
            Some(prev) => {
                self.saved_rect_for_maximize = Some(self.clamp_rect_to_monitors(carry(prev)));
                WindowRect { x: tx, y: ty, w: tw, h: th }
            }
            None => self.clamp_rect_to_monitors(carry(self.window_rect)),
        };
        self.apply_window_rect(rect);
        if let Some(w) = self.home_window() {
            w.request_redraw();
        }
    }

    /// Flip `window_rect` between the user-sized rect (saved in `saved_rect_for_maximize`) and the home surface's work area. Mirrors the geometry-change tail of `resize_drag_update`: resize scratch + clip_mask, reflow viewport, notify the consumer via `on_resize`, mark full-repaint, and update the X11 input region. No-op if the home surface's size is still a placeholder — first `Resized` event hasn't landed yet, no real geometry to swap to.
    fn toggle_maximized(&mut self) {
        if self.home_window().is_none() {
            return;
        }
        let mon = self.window_monitor();
        let (scr_w, scr_h) = mon.size;
        if scr_w <= 1 || scr_h <= 1 {
            return;
        }
        let new_rect = match self.saved_rect_for_maximize.take() {
            // Restore clamps into the union of surface rects — if the saved rect's monitor shrank or vanished, it snaps into the nearest surviving surface's work area.
            Some(prev) => self.clamp_rect_to_surfaces(prev),
            None => {
                self.saved_rect_for_maximize = Some(self.window_rect);
                // Maximize to the WINDOW'S MONITOR work area (monitor minus panels), not the raw screen, and emphatically not the surface, which on Linux spans every monitor.
                self.maximized_rect()
            }
        };

        self.apply_window_rect(new_rect);
    }

    /// The rect a maximized window fills, as `toggle_maximized` computes it: its monitor's work area, the full monitor when the OS reports none.
    fn maximized_rect(&self) -> WindowRect {
        let mon = self.window_monitor();
        let (wx, wy, ww, wh) = mon.work_area;
        if ww > 1 && wh > 1 {
            WindowRect { x: wx, y: wy, w: ww, h: wh }
        } else {
            WindowRect { x: mon.origin.0, y: mon.origin.1, w: mon.size.0, h: mon.size.1 }
        }
    }

    /// Adopt an explicit desktop-unit `window_rect` thru the FULL machinery — home re-election, scale settle, viewport/scratch/clip rebuild, consumer `on_resize`, input region, repaint. The one path every programmatic placement shares (maximize/restore, the geometry-restore setting); raw OS-window calls are meaningless here (the OS window is the fullscreen surface — moving IT was the 2026-08-16 vanish + dead-click field failure).
    fn apply_window_rect(&mut self, new_rect: WindowRect) {
        let Some(window) = self.home_window() else {
            return;
        };
        if new_rect.w == self.window_rect.w
            && new_rect.h == self.window_rect.h
            && new_rect.x == self.window_rect.x
            && new_rect.y == self.window_rect.y
        {
            return;
        }

        let size_changed = new_rect.w != self.window_rect.w || new_rect.h != self.window_rect.h;
        self.window_rect = new_rect;
        // Maximize targets the (pre-toggle) home; restore may land the rect on a different surface — re-elect before the scale sync below.
        self.update_home();
        // Waking the target surface is NOT optional when the rect crosses monitors: a bare home
        // re-election leaves the destination surface dormant, so it keeps presenting its all-zero
        // (black) frame. This is the fix for "Move to Next Monitor briefly shows content, then goes
        // black" — relocating home must also wake its surface (and evacuate the one we left).
        self.refresh_involvement();
        // macOS click-thru: a programmatic move (esp. from the menu bar) happens with the cursor
        // OUTSIDE the window, so `hittest_off` is stale-true and the just-woken destination surface
        // would keep ignoring clicks — worst on a secondary monitor, where cursor re-entry may not
        // re-toggle it. Point the global hittest monitor at the new rect and re-enable mouse
        // acceptance on the new home now; the normal cursor-outside logic re-engages on next move.
        #[cfg(target_os = "macos")]
        {
            if let Some(m) = self.hittest_monitor.as_ref() {
                let (hx, hy, hw, hh) = self.hittable_rect();
                m.update_rect(hx, hy, hw, hh);
            }
            self.hittest_off = false;
            self.apply_macos_hittest();
        }
        // Maximize/restore hands us an explicit desktop-unit rect, so no geometric w/h rebase applies — just adopt the (possibly new) home scale before the pass-0 rebuild so the viewport lands at the right density (phase C settle semantics).
        let scale_changed = self
            .surfaces
            .get(self.home)
            .is_some_and(|s| (s.scale - self.window_scale).abs() > 1e-6);
        if scale_changed {
            self.window_scale = self.surfaces[self.home].scale;
        }

        if size_changed || scale_changed {
            self.viewport = self.pass0_viewport(new_rect.w, new_rect.h, self.viewport.ru);
            let win_px = (self.viewport.width_px as usize) * (self.viewport.height_px as usize);
            self.scratch = vec![P::EMPTY; win_px];
            self.clip_mask = vec![255u8; win_px];
            self.pending_full_repaint = true;

            let (vw, vh) = (self.viewport.width_px, self.viewport.height_px);
            let (ccx, ccy) = self.win_cursor_px();
            let wo = self.ctx_window_origin();
            if let Some(text) = self.text.as_mut() {
                let mut ctx = Context {
                    pressed_hit: self.pointer.held_id(),
                    layers: None,
                    damage_rects: crate::canvas::DamageRects::EMPTY,
                    scroll: None,
                    viewport: self.viewport,
                    text,
                    clip_mask: &mut self.clip_mask,
                    damage: &mut self.pending_damage,
                    window: &*window,
                    modifiers: winit_compat::from_winit_mods(self.modifiers),
                    cursor_x: ccx,
                    cursor_y: ccy,
                    is_maximized: self.saved_rect_for_maximize.is_some(),
                    window_origin: wo,
                    damage_clip: crate::canvas::PixelRect::new(0, 0, vw as usize, vh as usize),
                };
                self.app.on_resize(vw, vh, &mut ctx);
            }
        } else {
            // Position-only change still needs a full repaint — the old window_rect's pixels in persistent_screen are stale.
            self.pending_full_repaint = true;
        }

        self.push_input_region(self.home);

        // Redraw the NEW home window, not the stale `window` captured before `update_home` may have
        // moved us to another surface — otherwise the destination monitor never repaints (black).
        if let Some(w) = self.home_window() {
            w.request_redraw();
        }
    }

    /// Begin a self-driven resize drag. In the fullscreen-compositor model we resize `window_rect` inside our own screen buffer instead of asking the OS to resize the OS window (which is fullscreen). Captures the start geometry (window_rect size + position) and the desktop-unit cursor anchor; subsequent cursor moves compute the new (w, h, x, y) by delta from these starting values.
    fn start_resize(&mut self, edge: ResizeEdge) {
        // Windows: own the mouse for the gesture — a release over an α=0 click-thru pixel otherwise goes to the window underneath and the drag never ends (see windows_layered::capture_mouse).
        #[cfg(target_os = "windows")]
        if let Some(w) = self.home_window() {
            super::windows_layered::capture_mouse(&w);
        }
        self.is_dragging_resize = true;
        self.resize_edge = edge;
        self.drag_start_size = (self.window_rect.w, self.window_rect.h);
        self.drag_start_window_pos = (self.window_rect.x, self.window_rect.y);
        // cursor_x/y are global desktop units (surface-local + surface origin) so no translation needed for the anchor.
        self.drag_start_cursor_screen_pos = (self.cursor_x as i32, self.cursor_y as i32);
    }

    /// Apply one tick of the self-driven resize drag — in-buffer. Called from `RedrawRequested` when `is_dragging_resize` (throttled to vsync). Updates `window_rect` directly (no OS round-trip — the OS window is fullscreen and request_inner_size / set_outer_position are no-ops). When the size changed, resizes `scratch` + `clip_mask` to the new dimensions and calls the consumer's `on_resize` so they can reflow. Always pushes a new XShape input region so click-thru follows the visible window. The subsequent `render_frame` paints at the new geometry into the screen buffer.
    fn apply_resize_drag(&mut self) {
        let Some(window) = self.home_window() else {
            return;
        };

        // Screen-relative cursor delta from the drag-start anchor. cursor_x/y is already screen-space (raw winit / OS = screen in fullscreen) so no per-frame translation needed.
        let dx = (self.cursor_x as i32 - self.drag_start_cursor_screen_pos.0) as Coord;
        let dy = (self.cursor_y as i32 - self.drag_start_cursor_screen_pos.1) as Coord;

        // WHY/PROOF: dx and dy are the user's drag, which can pull an edge past the opposite one — the min size keeps the window real and the squircle math from degenerating.
        // Min size keeps the squircle math from degenerating. 128 px matches the pre-pivot limit.
        let min_size: Coord = 128.0;

        let (new_w, new_h, new_x, new_y) = match self.resize_edge {
            ResizeEdge::Right => {
                let w = (self.drag_start_size.0 as Coord + dx).max(min_size) as u32;
                (
                    w,
                    self.drag_start_size.1,
                    self.drag_start_window_pos.0,
                    self.drag_start_window_pos.1,
                )
            }
            ResizeEdge::Left => {
                let w = (self.drag_start_size.0 as Coord - dx).max(min_size) as u32;
                let dw = self.drag_start_size.0 as i32 - w as i32;
                (
                    w,
                    self.drag_start_size.1,
                    self.drag_start_window_pos.0 + dw,
                    self.drag_start_window_pos.1,
                )
            }
            ResizeEdge::Bottom => {
                let h = (self.drag_start_size.1 as Coord + dy).max(min_size) as u32;
                (
                    self.drag_start_size.0,
                    h,
                    self.drag_start_window_pos.0,
                    self.drag_start_window_pos.1,
                )
            }
            ResizeEdge::Top => {
                let h = (self.drag_start_size.1 as Coord - dy).max(min_size) as u32;
                let dh = self.drag_start_size.1 as i32 - h as i32;
                (
                    self.drag_start_size.0,
                    h,
                    self.drag_start_window_pos.0,
                    self.drag_start_window_pos.1 + dh,
                )
            }
            ResizeEdge::TopRight => {
                let w = (self.drag_start_size.0 as Coord + dx).max(min_size) as u32;
                let h = (self.drag_start_size.1 as Coord - dy).max(min_size) as u32;
                let dh = self.drag_start_size.1 as i32 - h as i32;
                (
                    w,
                    h,
                    self.drag_start_window_pos.0,
                    self.drag_start_window_pos.1 + dh,
                )
            }
            ResizeEdge::TopLeft => {
                let w = (self.drag_start_size.0 as Coord - dx).max(min_size) as u32;
                let h = (self.drag_start_size.1 as Coord - dy).max(min_size) as u32;
                let dw = self.drag_start_size.0 as i32 - w as i32;
                let dh = self.drag_start_size.1 as i32 - h as i32;
                (
                    w,
                    h,
                    self.drag_start_window_pos.0 + dw,
                    self.drag_start_window_pos.1 + dh,
                )
            }
            ResizeEdge::BottomRight => {
                let w = (self.drag_start_size.0 as Coord + dx).max(min_size) as u32;
                let h = (self.drag_start_size.1 as Coord + dy).max(min_size) as u32;
                (
                    w,
                    h,
                    self.drag_start_window_pos.0,
                    self.drag_start_window_pos.1,
                )
            }
            ResizeEdge::BottomLeft => {
                let w = (self.drag_start_size.0 as Coord - dx).max(min_size) as u32;
                let h = (self.drag_start_size.1 as Coord + dy).max(min_size) as u32;
                let dw = self.drag_start_size.0 as i32 - w as i32;
                (
                    w,
                    h,
                    self.drag_start_window_pos.0 + dw,
                    self.drag_start_window_pos.1,
                )
            }
            ResizeEdge::None => return,
        };

        let size_changed = new_w != self.window_rect.w || new_h != self.window_rect.h;
        let pos_changed = new_x != self.window_rect.x || new_y != self.window_rect.y;
        if !size_changed && !pos_changed {
            return;
        }

        // Manual resize invalidates any saved-for-maximize rect: the user has picked a new "natural" size and that's what the next un-maximize should restore to. Clearing here means the next ToggleMaximized will save the post-resize rect, not the pre-toggle one.
        if size_changed {
            self.saved_rect_for_maximize = None;
        }

        self.window_rect = WindowRect {
            x: new_x,
            y: new_y,
            w: new_w,
            h: new_h,
        };
        // Resize-drag is a window_rect mutation like any other — an edge dragged deep into a neighbour can shift the overlap majority (resize tick, per the update_home contract).
        self.update_home();

        if size_changed {
            // Carry the user's zoom (ru) across the resize so Ctrl+/Ctrl-/Ctrl+scroll state survives.
            self.viewport = self.pass0_viewport(new_w, new_h, self.viewport.ru);
            let win_px = (self.viewport.width_px as usize) * (self.viewport.height_px as usize);
            self.scratch = vec![P::EMPTY; win_px];
            self.clip_mask = vec![255u8; win_px];
            // Window dims changed → perimeter, AA edges, shadow rays all need a fresh single-pass repaint.
            self.pending_full_repaint = true;

            // Let the consumer reflow — they may relayout panes, recompute glyph metrics, etc.
            let (vw, vh) = (self.viewport.width_px, self.viewport.height_px);
            let (ccx, ccy) = self.win_cursor_px();
            let wo = self.ctx_window_origin();
            if let Some(text) = self.text.as_mut() {
                let mut ctx = Context {
                    pressed_hit: self.pointer.held_id(),
                    layers: None,
                    damage_rects: crate::canvas::DamageRects::EMPTY,
                    scroll: None,
                    viewport: self.viewport,
                    text,
                    clip_mask: &mut self.clip_mask,
                    damage: &mut self.pending_damage,
                    window: &*window,
                    modifiers: winit_compat::from_winit_mods(self.modifiers),
                    cursor_x: ccx,
                    cursor_y: ccy,
                    is_maximized: self.saved_rect_for_maximize.is_some(),
                    window_origin: wo,
                    damage_clip: crate::canvas::PixelRect::new(0, 0, vw as usize, vh as usize),
                };
                self.app.on_resize(vw, vh, &mut ctx);
            }
        }

        // Update click-thru region so the OS routes clicks based on the new rect.
        self.push_input_region(self.home);
    }
}

#[cfg(feature = "host-winit")]
impl<A: FluorApp<P> + 'static, P: Finalize> ApplicationHandler<A::UserEvent> for DesktopShell<A, P> {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        // Watch app activation so a Dock click can reach the window layer at all — see macos_reopen.
        #[cfg(target_os = "macos")]
        super::macos_reopen::install();
        // Screen sleep / session switch → the app's focus (see macos_screen).
        #[cfg(target_os = "macos")]
        super::macos_screen::install();
        // Teach the same delegate to answer applicationDockMenu:. Wired before the menu spec is read
        // (below) — it simply answers null until `install_dock_menu` publishes one.
        #[cfg(target_os = "macos")]
        super::macos_dock_menu::install();
        // Claim the menu bar BEFORE anything reads a monitor's work area. Process-global, so it
        // belongs here and not in per-surface creation — and the ordering is load-bearing, not
        // tidiness: the monitor list is enumerated a few lines down, and if it measures
        // `visibleFrame` while the bar is still reserved it bakes a 30pt-short work area into every
        // later "move/maximize to this monitor". See `macos_presentation`.
        #[cfg(target_os = "macos")]
        if self.app.covers_menu_bar() {
            super::macos_presentation::set_menu_bar_hidden(true);
        }

        if !self.surfaces.is_empty() {
            return;
        }

        // Probe the monitors BEFORE creating windows so we can request OS surfaces of exactly the right size + position — see `create_monitor_surface` for the no-`with_fullscreen` rationale. Phase B eager-spawns one surface per output, PRIMARY FIRST: index 0 is both `anchor` (title + icon + taskbar identity) and the initial `home`; the fallback when the platform reports no primary is whatever monitor enumerates first.
        let mut monitors: Vec<winit::monitor::MonitorHandle> = Vec::new();
        if let Some(p) = event_loop.primary_monitor() {
            monitors.push(p);
        }
        for m in event_loop.available_monitors() {
            if !monitors.iter().any(|q| *q == m) {
                monitors.push(m);
            }
        }
        if monitors.is_empty() {
            // No monitor to pin a surface to (headless X server mid-teardown); nothing to create.
            return;
        }
        // Monitor geometry is recorded independently of the surfaces — on Linux one surface spans
        // them all, so this is the only remaining source of per-monitor rects (maximize,
        // move-to-monitor, initial centring).
        self.monitors = monitors.iter().map(monitor_rect_of).collect();
        // Layout changes invalidate the spanning surface below — subscribe before it can happen.
        #[cfg(target_os = "linux")]
        x11_atomic::watch_screen_changes();
        #[cfg(target_os = "linux")]
        x11_atomic::watch_raw_keys();
        log::info!("FLUOR-MON: {} monitor(s): {:?}", self.monitors.len(), self.monitors);

        // LINUX: ONE surface spanning every monitor. Mutter-family WMs run their own placement
        // policy on per-monitor windows and strand them off their monitors — ignoring PPosition,
        // USPosition and explicit moves alike — so the app ends up rendering into an off-screen
        // window. A single desktop-spanning window is the same shape as the single-monitor case
        // that has always worked: the WM places it, and it keeps its taskbar entry, normal stacking
        // and normal focus while fluor composites the per-monitor regions inside it. Sound here
        // because the Linux path is ONE uniform pixel space (`pixel_ratio` is 1.0 for every
        // surface); macOS genuinely needs a surface per display since each NSScreen carries its own
        // backing scale, so it keeps the per-monitor split below.
        #[cfg(target_os = "linux")]
        {
            let (mut x0, mut y0, mut x1, mut y1) = (i32::MAX, i32::MAX, i32::MIN, i32::MIN);
            for m in &self.monitors {
                x0 = x0.min(m.origin.0);
                y0 = y0.min(m.origin.1);
                x1 = x1.max(m.origin.0 + m.size.0 as i32);
                y1 = y1.max(m.origin.1 + m.size.1 as i32);
            }
            // WHY/PROOF: the union is of OS-reported monitors, degenerate when winit reports none or 0×0 ones — a zero-sized spanning surface panics the buffer setup.
            let span = ((x0, y0), ((x1 - x0).max(1) as u32, (y1 - y0).max(1) as u32));
            log::info!("FLUOR-MON: single spanning surface {span:?}");
            let primary = monitors.into_iter().next().expect("monitors is non-empty");
            let surface = self.create_monitor_surface(event_loop, primary, true, Some(span));
            self.surfaces.push(surface);
        }
        #[cfg(not(target_os = "linux"))]
        for (i, monitor) in monitors.into_iter().enumerate() {
            let mut surface = self.create_monitor_surface(event_loop, monitor, i == 0, None);
            if i != 0 {
                // Non-anchor surfaces start DORMANT: no input region, no taskbar/pager entry, and their first Resized presents one all-zero (fully transparent) frame instead of ticking the render loop.
                surface.dormant = true;
                // macOS needs no skip-taskbar equivalent — auxiliary NSWindows don't get their own Dock/cmd-tab entries.
            }
            self.surfaces.push(surface);
        }
        let window = self.surfaces[0].window.clone();
        self.home = 0;
        self.anchor = 0;
        self.window_scale = self.surfaces[0].scale;

        // Explicitly activate the home surface on first launch. A borderless, monitor-sized, transparent surface is exactly what Linux WMs (with focus-stealing prevention) decline to auto-raise/focus on map — so the app opened un-topmost, sometimes below the previously-active window. winit's focus_window() issues _NET_ACTIVE_WINDOW (X11) / the platform activate, matching the proven
        // ShowWindow + macOS-reopen paths. Skipped when starting hidden: a resident boot must NOT grab focus.
        if !self.app.start_hidden() {
            window.focus_window();
        }

        // Match the OS window icon (taskbar / alt-tab / title bar) to the app's orb. winit honours this on Windows + X11; it's a no-op on Wayland (icon from .desktop app_id)
        // and macOS (icon from the .app bundle), which source the icon at packaging time.
        if let Some(icon) = self.app.window_icon() {
            if let Some(winit_icon) = icon.to_winit_icon() {
                window.set_window_icon(Some(winit_icon));
            }
        }

        #[cfg(target_os = "macos")]
        {
            // Install with the PRIMARY screen's height in POINTS (surfaces[0].size is points now) — that's the flip reference NSEvent's bottom-left-origin global mouseLocation needs to land in the same top-left global point space as window_rect.
            self.hittest_monitor =
                super::macos_hittest::HittestMonitor::install(self.surfaces[0].size.1);
        }

        // Build the app's native menu bar once (macOS NSMenu; no-op on other platforms). Clicks
        // come back via the queue drained in `about_to_wait` and dispatched as Event::MenuItem.
        super::macos_menu::install(&self.app.menu());
        // And its Dock-icon menu, which is where those controls are actually reachable for an app
        // that covers the menu bar. Same spec, same click queue.
        super::macos_menu::install_dock_menu(&self.app.dock_menu());

        // Initial visible-window size: app-supplied (defaults to half the screen in each axis), clamped to the LAUNCH MONITOR's work area and centred within it (see `launch_monitor`: the pointer's monitor, else the primary). Work areas are in GLOBAL desktop units, so the centering places the window correctly even when that monitor isn't at (0, 0). The surface's own work area is only the fallback when no monitor is known — on Linux it spans every monitor. Apps with aspect-ratio opinions override [`FluorApp::initial_size`].
        let (wa_x, wa_y, wa_w, wa_h) = match self.launch_monitor() {
            Some(m) if m.work_area.2 > 1 && m.work_area.3 > 1 => m.work_area,
            Some(m) => (m.origin.0, m.origin.1, m.size.0, m.size.1),
            None => self.surfaces[0].work_area,
        };
        let (req_w, req_h) = self.app.initial_size((wa_w, wa_h));
        // WHY/PROOF: the requested size is the app's, and it must fit the OS work area and keep at least 1 px.
        let initial_w = req_w.max(1).min(wa_w);
        let initial_h = req_h.max(1).min(wa_h);
        let win_x = wa_x + ((wa_w as i32) - (initial_w as i32)) / 2;
        let win_y = wa_y + ((wa_h as i32) - (initial_h as i32)) / 2;
        self.window_rect = WindowRect {
            x: win_x,
            y: win_y,
            w: initial_w,
            h: initial_h,
        };
        // Pass-0 viewport at the home density (identical dims on X11/Windows; points × scale on macOS).
        self.viewport = self.pass0_viewport(initial_w, initial_h, 1.0);

        if self.text.is_none() {
            self.text = Some(TextRenderer::new());
        }

        // Scratch + clip_mask are sized to the pass-0 viewport, NOT the screen. The host blits scratch into each involved surface's buffer at the window_rect offset; pixels outside the window stay at the screen buffer's α=0 init.
        let win_px = (self.viewport.width_px as usize) * (self.viewport.height_px as usize);
        self.scratch = vec![P::EMPTY; win_px];
        self.clip_mask = vec![255u8; win_px];

        // fluor's device (made with the first surface) to the app before its init, so it draws on it from the first frame.
        #[cfg(fluor_gpu)]
        if let Some(gpu) = self.gpu.clone() {
            self.app.gpu_ready(&gpu);
        }

        // Hand control to the consumer's init.
        {
            let (ccx, ccy) = self.win_cursor_px();
            let wo = self.ctx_window_origin();
            let text = self.text.as_mut().expect("text renderer initialized");
            let mut ctx = Context {
                pressed_hit: self.pointer.held_id(),
                layers: None,
                damage_rects: crate::canvas::DamageRects::EMPTY,
                scroll: None,
                viewport: self.viewport,
                text,
                clip_mask: &mut self.clip_mask,
                damage: &mut self.pending_damage,
                window: &*window,
                modifiers: winit_compat::from_winit_mods(self.modifiers),
                cursor_x: ccx,
                cursor_y: ccy,
                is_maximized: self.saved_rect_for_maximize.is_some(),
                window_origin: wo,
                damage_clip: crate::canvas::PixelRect::new(
                    0,
                    0,
                    self.viewport.width_px as usize,
                    self.viewport.height_px as usize,
                ),
            };
            self.app.init(&mut ctx);
        }

        // Surfaces are created at their requested monitor sizes — we can paint immediately. The Resized handler still re-derives if a different first size arrives (X11 always sends the initial ConfigureNotify; Windows resizes during creation under DPI virtualization). Marking ready applies to EVERY surface, not just the anchor: macOS never delivers an initial Resized for a window created at its final size, so a non-anchor surface waiting on one stayed !surface_ready forever — and the moment a cross-monitor drag flipped `home` onto it, render_frame's ready-gate bailed while dormancy had already evacuated the old surface: the window VANISHED (macbook repro 2026-07-25, "Safari moves fine, photon disappears").
        for s in self.surfaces.iter_mut() {
            s.surface_ready = true;
        }

        // Click-thru: tell the OS each surface's hittable area is just its window_rect intersection — the anchor gets the real region, every dormant surface gets the empty (fully click-thru) one. Drag-to-move + resize-drag re-push these on every rect change.
        for si in 0..self.surfaces.len() {
            self.push_input_region(si);
        }

        window.request_redraw();
    }

    fn about_to_wait(&mut self, event_loop: &ActiveEventLoop) {
        // RandR layout change (hotplug, or the fgtw host's framebuffer following a remote viewer)?
        // Draining the queue is free when nothing happened — see `x11_atomic::screen_changed`.
        #[cfg(target_os = "linux")]
        {
            let drained = x11_atomic::drain();
            if drained.screen_changed {
                self.rebuild_span(event_loop);
            }
            if drained.work_area_changed {
                self.refit_work_areas();
            }
            for (code, down) in drained.keys {
                self.raw_key(code, down);
            }
        }
        // The displays were reconfigured (macos_screen): re-read them all before anything below judges the cursor or the window against the old geometry.
        #[cfg(target_os = "macos")]
        if super::macos_screen::take_layout_change() {
            self.rebuild_macos_surfaces(event_loop);
        }
        // The display went dark or came back (macos_screen): fold it into the app's focus and deliver the edge exactly as a window's focus change is delivered — the raw Focused event, then on_focus_changed.
        #[cfg(target_os = "macos")]
        if let Some(asleep) = super::macos_screen::take_change() {
            self.display_asleep = asleep;
            let was = self.is_focused;
            self.is_focused = self.surfaces.iter().any(|s| s.focused) && !asleep;
            log::info!("FLUOR-FOCUS: display {} — app focus {}", if asleep { "asleep" } else { "awake" }, self.is_focused);
            if self.is_focused != was {
                self.dispatch_event(WindowEvent::Focused(self.is_focused));
                self.app.on_focus_changed(self.is_focused);
                self.pending_full_repaint = true;
            }
        }
        // Dock icon clicked. macOS asks the APPLICATION delegate, never the window, which is why this cannot be handled in `window_event` and why it was silently dropped before (see macos_reopen).
        #[cfg(target_os = "macos")]
        if super::macos_reopen::take_reopen() {
            log::info!("FLUOR-REOPEN: Dock reopen (#{})", super::macos_reopen::reopen_count());
            for s in self.surfaces.iter() {
                s.window.set_minimized(false);
                s.window.set_visible(true);
            }
            // Tell the app before the focus edge lands, so a resident app's hidden flag is already cleared when it judges whether anyone is looking.
            self.app.on_window_shown();
            if let Some(window) = self.home_window() {
                window.focus_window();
                window.request_redraw();
            }
            self.pending_full_repaint = true;
        }

        self.consume_app_placement_requests();

        // Native menu clicks queued (on the main thread) since the last loop: dispatch each as
        // Event::MenuItem, apply any window-level response (e.g. a menu Fullscreen → ToggleMaximized),
        // then repaint. Empty (and free) on platforms without a menu bar.
        let menu_ids = super::macos_menu::drain();
        if !menu_ids.is_empty() {
            let (mcx, mcy) = self.win_cursor_px();
            let mwo = self.ctx_window_origin();
            let mut responses: Vec<EventResponse> = Vec::new();
            if let (Some(window), Some(text)) = (self.home_window(), self.text.as_mut()) {
                let mut ctx = Context {
                    pressed_hit: self.pointer.held_id(),
                    layers: None,
                    damage_rects: crate::canvas::DamageRects::EMPTY,
                    scroll: None,
                    viewport: self.viewport,
                    text,
                    clip_mask: &mut self.clip_mask,
                    damage: &mut self.pending_damage,
                    window: &*window,
                    modifiers: winit_compat::from_winit_mods(self.modifiers),
                    cursor_x: mcx,
                    cursor_y: mcy,
                    is_maximized: self.saved_rect_for_maximize.is_some(),
                    window_origin: mwo,
                    damage_clip: crate::canvas::PixelRect::new(
                        0,
                        0,
                        self.viewport.width_px as usize,
                        self.viewport.height_px as usize,
                    ),
                };
                for id in menu_ids {
                    responses.push(self.app.on_event(&FEvent::MenuItem(id), &mut ctx));
                }
            }
            for r in responses {
                self.apply_response(r);
            }
            if let Some(window) = self.home_window() {
                window.request_redraw();
            }
        }

        let (ccx, ccy) = self.win_cursor_px();
        let wo = self.ctx_window_origin();
        let needs_redraw = if let (Some(window), Some(text)) =
            (self.home_window(), self.text.as_mut())
        {
            let mut ctx = Context {
                pressed_hit: self.pointer.held_id(),
                layers: None,
                damage_rects: crate::canvas::DamageRects::EMPTY,
                scroll: None,
                viewport: self.viewport,
                text,
                clip_mask: &mut self.clip_mask,
                damage: &mut self.pending_damage,
                window: &*window,
                modifiers: winit_compat::from_winit_mods(self.modifiers),
                cursor_x: ccx,
                cursor_y: ccy,
                is_maximized: self.saved_rect_for_maximize.is_some(),
                window_origin: wo,
                damage_clip: crate::canvas::PixelRect::new(
                    0,
                    0,
                    self.viewport.width_px as usize,
                    self.viewport.height_px as usize,
                ),
            };
            self.app.tick(&mut ctx)
        } else {
            false
        };
        if needs_redraw {
            if let Some(window) = self.home_window() {
                window.request_redraw();
            }
        }

        if let Some(when) = self.app.wake_at() {
            // FLOOR a deadline that is already due. `WaitUntil(past)` wakes instantly, so the loop
            // re-enters, re-renders and re-sets the same past instant — an unbounded busy-loop that
            // pins a core with nothing in the log to show for it. Apps ask for this legitimately
            // (returning `Instant::now()` means "wake me every frame" to drive an animation), but an
            // animation flag that never clears then spins as fast as the CPU allows (field: photon
            // 2026-09, ~100% on the main thread for minutes). One frame of floor keeps a real
            // animator at ~vsync — which is all it wanted — and turns a stuck flag into bounded
            // 60 Hz instead of a hard spin. Deadlines genuinely in the future are left alone, so
            // short timers (a 5 ms cursor blink) keep their exact schedule.
            const MIN_WAKE: std::time::Duration = std::time::Duration::from_millis(16);
            let now = Instant::now();
            let when = if when <= now { now + MIN_WAKE } else { when };
            event_loop.set_control_flow(winit::event_loop::ControlFlow::WaitUntil(when));
        } else {
            // Nothing scheduled: sleep until an event.
            // winit's control flow is STICKY — without this the last WaitUntil stays armed, and once its instant passes every loop wakes at once and re-arms the same past instant (macOS: the waker's 0.1 µs repeating timer fires back to back), a hard spin the floor above never sees.
            event_loop.set_control_flow(winit::event_loop::ControlFlow::Wait);
        }
    }

    fn window_event(&mut self, _event_loop: &ActiveEventLoop, id: WindowId, event: WindowEvent) {
        // Route by WindowId first — every event names the surface it arrived on; events for windows we don't own (or surfaces already dropped) are ignored wholesale.
        let Some(si) = self.surface_for_window(id) else {
            return;
        };
        match &event {
            WindowEvent::CloseRequested => {
                // Resident apps hide on close and keep running (see FluorApp::on_close_requested); everyone else exits, as ever. Hiding hides every surface — the app is one entity across monitors.
                if self.app.on_close_requested() {
                    for s in self.surfaces.iter() {
                        s.window.set_visible(false);
                    }
                } else {
                    std::process::exit(0);
                }
            }
            WindowEvent::Resized(size) => {
                self.handle_surface_resized(si, *size);
            }
            #[cfg(target_os = "linux")]
            WindowEvent::Moved(pos) => {
                self.handle_surface_moved(si, (pos.x, pos.y));
            }
            WindowEvent::CursorMoved { position, .. } => {
                // Promote surface-local cursor coords to GLOBAL desktop units by the reporting surface's origin — everything downstream (window-relative subtraction, drag anchors) already speaks the global space. winit delivers the local position in surface BACKING pixels; ÷ pixel_ratio recovers desktop units (points on macOS — exact, winit derives physical FROM the point layout; a no-op ÷1 on X11/Windows). Cross-monitor drags ride X11's implicit press-grab: the pressed surface keeps reporting out-of-bounds locals and this same math lands them on the neighbour — no special case.
                let pr = self.surfaces[si].pixel_ratio as Coord;
                self.cursor_x = position.x as Coord / pr + self.surfaces[si].origin.0 as Coord;
                self.cursor_y = position.y as Coord / pr + self.surfaces[si].origin.1 as Coord;

                #[cfg(target_os = "macos")]
                {
                    self.update_macos_hittest();
                    if self.hittest_off {
                        return;
                    }
                }

                // During a self-driven resize drag, CursorMoved fires at hundreds of Hz (raw input rate) AND we synthesize more via set_outer_position (window-relative cursor pos changes when the window moves). Doing a full resize+paint+OS-update per event floods X11 (`XIO: fatal IO error 11`) and creates a multi-second backlog of stale requests that play back after release. Coalesce: just stash the new cursor pos and request a redraw — winit caps RedrawRequested to vsync (~60-144 Hz), and the actual drag tick runs there. Skips consumer event dispatch too (consumer doesn't need to see resize-drag cursor moves).
                if self.is_dragging_resize {
                    if let Some(window) = self.home_window() {
                        window.request_redraw();
                    }
                    return;
                }

                // In-buffer drag-to-move: update window_rect.x/y by the cursor delta from the drag anchor. The actual screen-buffer shift + input-region update + present happens at vsync in `apply_move_drag_shift` (called from RedrawRequested), naturally coalescing the 200+ Hz raw input rate down to the display refresh rate. Skip consumer dispatch — they don't need cursor moves during the drag. The drag commits once the pointer passes the OS drag threshold (os_input::drag_threshold_px — 0 where the OS publishes none), then tracks 1:1 from the press point, so the window never lags the cursor by the threshold.
                if self.move_drag_armed {
                    let dx = (self.cursor_x as i32) - self.drag_move_anchor_screen.0;
                    let dy = (self.cursor_y as i32) - self.drag_move_anchor_screen.1;
                    // The press becomes a drag only past the user's OS drag threshold (0 where the OS publishes none — then the first pixel commits). Until then it is still a click on whatever it pressed, so the arbiter keeps tracking it below.
                    let t = crate::host::os_input::drag_threshold_px();
                    if !self.is_dragging_move && dx.unsigned_abs() <= t && dy.unsigned_abs() <= t {
                        let hit = self.hit_under_cursor();
                        if self.pointer.on_move(hit) {
                            if let Some(window) = self.home_window() {
                                window.request_redraw();
                            }
                        }
                        return;
                    }
                    if !self.is_dragging_move {
                        self.is_dragging_move = true;
                        // A committed move is not a click: whatever the press armed (a button, a row) fires nothing on the release.
                        self.pointer.on_cancel();
                        if let Some(window) = self.home_window() {
                            window.set_cursor(winit::window::CursorIcon::Grabbing);
                        }
                    }
                    self.window_rect.x = self.drag_move_rect_start.0 + dx;
                    self.window_rect.y = self.drag_move_rect_start.1 + dy;
                    // Drag tick = window_rect mutation → re-elect home so ticks/renders follow the overlap majority mid-drag (the DPI rebase itself waits for release).
                    self.update_home();
                    if let Some(window) = self.home_window() {
                        window.request_redraw();
                    }
                    return;
                }

                // Press-hold-release: while a press is in flight, track whether the pointer is still over the armed target. A drag off (or back on) toggles the held colour — request a redraw so it appears/clears. Runs before the app dispatch so ctx.pressed_hit below reflects this move.
                let hit = self.hit_under_cursor();
                if self.pointer.on_move(hit) {
                    if let Some(window) = self.home_window() {
                        window.request_redraw();
                    }
                }

                let (ccx, ccy) = self.win_cursor_px();
                let wo = self.ctx_window_origin();
                    // The pointer leaving us, or focus leaving us, must show the OS cursor again no matter what the app last asked for — a click-thru surface gets no cursor move after the edge, so the per-move icon path never runs (field 2026-09-20: no cursor outside the window until a click).
                    if matches!(event, WindowEvent::CursorLeft { .. } | WindowEvent::Focused(false)) {
                        self.hide_os_cursor(false);
                    }
                if let (Some(window), Some(text)) =
                    (self.home_window(), self.text.as_mut())
                {
                    let mut ctx = Context {
                        pressed_hit: self.pointer.held_id(),
                        layers: None,
                        damage_rects: crate::canvas::DamageRects::EMPTY,
                        scroll: None,
                        viewport: self.viewport,
                        text,
                        clip_mask: &mut self.clip_mask,
                        damage: &mut self.pending_damage,
                        window: &*window,
                        modifiers: winit_compat::from_winit_mods(self.modifiers),
                        cursor_x: ccx,
                        cursor_y: ccy,
                        is_maximized: self.saved_rect_for_maximize.is_some(),
                        window_origin: wo,
                        damage_clip: crate::canvas::PixelRect::new(
                            0,
                            0,
                            self.viewport.width_px as usize,
                            self.viewport.height_px as usize,
                        ),
                    };
                    // Translate winit → fluor at the boundary. Events that don't map (decorator/raw-input/etc.) skip app.on_event entirely; the host continues handling them internally below as needed.
                    let response = match winit_compat::from_winit_event(&event) {
                        Some(fevent) => self.app.on_event(&fevent, &mut ctx),
                        None => EventResponse::Pass,
                    };
                    // Cursor coords must be window-relative — same translation as Context's cursor_x/y — so the consumer's hit_at sees the chrome at origin (0,0). Raw screen-space coords would miss every button when the window_rect isn't at (0,0).
                    let icon = self.app.cursor_for(ctx.cursor_x, ctx.cursor_y, &ctx);
                    drop(ctx);
                    // `Hidden` is a visibility, not a shape: hide the OS pointer over the window
                    // (a viewer that paints the host's cursor shape needs the native arrow gone).
                    // Every other icon re-shows it — winit never un-hides on its own.
                    if icon == FCursorIcon::Hidden {
                        window.set_cursor_visible(false);
                        self.hide_os_cursor(true);
                    } else {
                        window.set_cursor_visible(true);
                        window.set_cursor(winit_compat::to_winit_cursor(icon));
                        self.hide_os_cursor(false);
                        #[cfg(target_os = "macos")]
                        if !window.has_focus() {
                            set_unfocused_cursor(icon);
                        }
                    }
                    self.apply_response(response);
                }
            }
            WindowEvent::ModifiersChanged(mods) => {
                self.modifiers = mods.state();
                self.dispatch_event(event);
            }
            WindowEvent::KeyboardInput {
                event: key_event, ..
            } if (self.modifiers.control_key() || self.modifiers.super_key())
                && key_event.state == ElementState::Pressed =>
            {
                // Ctrl/Cmd + =/+/-/0 → zoom. Match `logical_key.to_text()` (the produced character) rather than `physical_key` so non-US layouts (Colemak/Dvorak/etc.) work — the user pressing the key labelled `=` should zoom in regardless of which physical-position that key occupies. `+` covers Shift+= and the numpad `+`; `=` covers the plain key on US. `-` covers minus and the numpad `-`. `0` covers digit and numpad 0.
                if let Some(text) = key_event.logical_key.to_text().filter(|_| self.app.builtin_zoom_chords()) {
                    match text {
                        "=" | "+" => {
                            self.apply_zoom_change(Some(1.0));
                            return;
                        }
                        "-" => {
                            self.apply_zoom_change(Some(-1.0));
                            return;
                        }
                        "0" => {
                            self.apply_zoom_change(None);
                            return;
                        }
                        _ => {}
                    }
                }
                self.dispatch_event(event);
            }
            WindowEvent::MouseWheel { delta, .. }
                if (self.modifiers.control_key() || self.modifiers.super_key())
                    && self.app.builtin_zoom_chords() =>
            {
                // Ctrl/Cmd + scroll → zoom. 1 step per scroll notch (LineDelta). Trackpad PixelDelta accumulates many small events; a step's worth of travel is span/(1<<6) — ≈21 px on a 1920×1080 window (the legacy photon "20 px" notch feel), derived from the display instead of hardcoded (no fixed pixels). Bare span, not effective_span: feed sensitivity must not compound with the ru being adjusted. Direction-independent — the dense-reachability design lives in `zoom_step_factor`'s in/out ratios, not the feed (the old 31/32-px split was fixed pixels AND redundant asymmetry).
                let steps: f32 = match delta {
                    MouseScrollDelta::LineDelta(_, y) => *y,
                    MouseScrollDelta::PixelDelta(p) => p.y as f32 / (self.viewport.span / (1 << 6) as f32),
                };
                if steps != 0.0 {
                    self.apply_zoom_change(Some(steps));
                    return;
                }
                self.dispatch_event(event);
            }
            // Plain (non-zoom) wheel — the consumer scrolls its content. Scrolling MOVES content under a stationary cursor, so it's a content-moving event exactly like resize / zoom / drag-release: the incremental opaque-only finalize would leave stale AA pixels (avatar rims, glyph edges, dividers) at the pre-scroll positions, and the post-finalize hover overlay would then tint the current hit-map over that stale content (the "hover fill in the wrong spot" on scroll). Promote to a full repaint so the whole window re-finalizes at the new positions, AA pixels included, and the overlay reads coherent content. Dispatch to the consumer first so it updates its scroll offset, then repaint.
            WindowEvent::MouseWheel { .. } => {
                self.dispatch_event(event);
                self.pending_full_repaint = true;
                if let Some(window) = self.home_window() {
                    window.request_redraw();
                }
            }
            WindowEvent::Focused(focused) => {
                let focused = *focused;
                // Per-surface focus, folded into the shell-level flag — the app is focused when ANY of its surfaces is.
                self.surfaces[si].focused = focused;
                let was_focused = self.is_focused;
                self.is_focused = self.surfaces.iter().any(|s| s.focused) && !self.display_asleep;
                // The app hears the FOLDED edge only — per-surface flicker while focus hops between spans is not a focus change.
                if self.is_focused != was_focused {
                    self.app.on_focus_changed(self.is_focused);
                }
                // Cancel any in-progress resize drag if we lose focus mid-drag (the user alt-tabbed or the WM stole focus). Keeps state consistent.
                if !focused && self.is_dragging_resize {
                    self.is_dragging_resize = false;
                    self.resize_edge = ResizeEdge::None;
                }
                // STALE MODIFIERS on the focus edge: Windows in particular releases keys while another window holds focus and never tells us — a Shift held at alt-tab stayed latched forever, and the next plain click on the close button read as the Shift+close deliberate-quit chord (Emma's Windows log 2026-09-01: 'deliberate quit' on an ordinary red-X press, app fully exited instead of hiding to tray). Clear on BOTH edges: keys released while we were away are unknowable, and winit re-sends ModifiersChanged after focus for keys still genuinely down.
                self.modifiers = ModifiersState::empty();
                // Shadow seed depends on focus (full strength vs quarter strength) → re-cast shadow over a fresh band, which only happens on the full-repaint path.
                self.pending_full_repaint = true;
                self.dispatch_event(event);
                // Repaint so the drop shadow dims/brightens immediately.
                if let Some(window) = self.home_window() {
                    window.request_redraw();
                }
            }
            WindowEvent::MouseInput {
                state: ElementState::Pressed,
                button: MouseButton::Left,
                ..
            } => {
                // Press-hold-release: arm the element under the pointer. The action does NOT fire here — it waits for a release over the same element (drag-off cancels). The raw press is still forwarded so the app can do its press-time work (focus, textbox cursor, drag-select arm, window-drag / resize). Redraw so the "held" colour appears.
                let hit = self.hit_under_cursor();
                self.pointer.on_down(hit);
                // Raise-on-click: a press that reached our surface means the pointer is over the visible app, so bring it to the front if it isn't already. Without this, clicking the app on a fullscreen-surface model didn't raise the OS window — it could stay behind another window the WM had stacked above.
                // Gated on `!is_focused` so an already-front window never re-requests activation (no WM flicker/fight).
                if !self.is_focused {
                    if let Some(window) = self.home_window() {
                        window.focus_window();
                    }
                }
                self.dispatch_event(event);
                if let Some(window) = self.home_window() {
                    window.request_redraw();
                }
            }
            WindowEvent::MouseInput {
                state: ElementState::Released,
                button: MouseButton::Left,
                ..
            } => {
                // Press-hold-release: a release over the SAME element the press armed is a validated activation; a release after a drag-off fires nothing. Emit the activation BEFORE forwarding the raw release so the app's release-time bookkeeping sees a consistent world.
                let hit = self.hit_under_cursor();
                let activate = self.pointer.on_up(hit);
                // Captured BEFORE the end-blocks clear the flags: a committed move or an active resize ending on THIS release is the geometry-persistence edge.
                let gesture_ended = self.is_dragging_resize || self.is_dragging_move;
                // Windows: hand the mouse back the moment any gesture's press ends (no-op when nothing was captured).
                #[cfg(target_os = "windows")]
                if self.is_dragging_resize || self.move_drag_armed {
                    super::windows_layered::release_mouse();
                }
                // End of resize drag — release ownership of the loop. The buffer is already in the final state from the last drag tick; no extra repaint needed.
                if self.is_dragging_resize {
                    self.is_dragging_resize = false;
                    self.resize_edge = ResizeEdge::None;
                    // A resize can carry the window's bulk onto another monitor too — same settle semantics as a move release (no-op when scales match).
                    self.update_home();
                    self.settle_rebase();
                }
                // End of in-buffer drag-to-move. Two release paths: (a) armed but never committed (zero cursor motion during the press) — no shifts happened, persistent_screen is intact, consumer's damage_rect drives the next paint. (b) Committed (`is_dragging_move = true`) — the wrap-shift fast path moved persistent_screen contents, leaving wrap artefacts at whichever edges the window slid across, so a full repaint is required to clean them up. Always request_redraw on either path so consumer-side invalidations queued during the press window (e.g. textbox defocus → glow_bbox damage) get a fresh render_frame to flush.
                if self.move_drag_armed {
                    self.move_drag_armed = false;
                    if self.is_dragging_move {
                        self.is_dragging_move = false;
                        self.pending_full_repaint = true;
                        // Settle point: the drag ended — if it landed on a different-scale home, re-anchor now (phase-C rebase; no-op on matching scales).
                        self.update_home();
                        self.settle_rebase();
                    }
                    if let Some(window) = self.home_window() {
                        window.set_cursor(winit::window::CursorIcon::Default);
                        window.request_redraw();
                    }
                }
                // Geometry-persistence edge: the rect the user just settled on, once per gesture. Maximized is a mode, not a placement — its rect never persists.
                if gesture_ended && self.saved_rect_for_maximize.is_none() {
                    let r = self.window_rect;
                    // A settled drag/resize IS the user's intent — the size to restore toward after
                    // any later clamp (see `desired_size`).
                    self.desired_size = (r.w, r.h);
                    self.app.on_window_rect_changed(r.x, r.y, r.w, r.h);
                }
                if let Some(id) = activate {
                    self.dispatch_activate(id);
                }
                self.dispatch_event(event);
                // Clear the "held" colour now that the press ended (whether it fired or cancelled).
                if let Some(window) = self.home_window() {
                    window.request_redraw();
                }
            }
            WindowEvent::RedrawRequested => {
                // Non-home surfaces never tick or drag — an OS expose just re-presents whatever the surface holds (zeros while dormant: the transparent first present that keeps a fresh window from flashing back-buffer garbage; the last composite otherwise).
                if si != self.home {
                    self.present_surface_raw(si);
                    return;
                }
                // macOS click-thru: the global monitor woke us with one request_redraw on the cursor's entry edge (macos_hittest.rs) — consume the flag and flip hittest back on, fanning the state out to every surface. An edge, not a poll: nothing here re-requests a redraw.
                #[cfg(target_os = "macos")]
                if self.hittest_off {
                    if let Some(ref monitor) = self.hittest_monitor {
                        if monitor.check_reenter() {
                            self.hittest_off = false;
                            self.apply_macos_hittest();
                        }
                    }
                }
                // Drag-to-move fast path: shift the existing screen pixels by the per-tick delta instead of re-rendering anything. Skips consumer.render(), scratch fill, finalize, and shadow rasterization. ONLY legal when the window was fully inside one surface at the last paint AND is fully inside that SAME surface now — the shift slides pixels within a single buffer and can't cross a seam. Straddle ticks fall thru to the normal render path (finalize's clipping does the partial blits), which must be a full repaint because the window moved and the composited pixels sit at stale offsets.
                if self.is_dragging_move {
                    let prev = self.surface_fully_containing(self.last_painted_rect);
                    let now = self.surface_fully_containing(self.window_rect);
                    if prev.is_some() && prev == now {
                        self.apply_move_drag_shift();
                        return;
                    }
                    self.pending_full_repaint = true;
                }
                // Resize drag: apply the new geometry in-buffer, then paint at the new size.
                if self.is_dragging_resize {
                    self.apply_resize_drag();
                }
                // Adopt any restored zoom/geometry BEFORE pixels are presented — the about_to_wait consume runs AFTER the event batch, so frame one would paint at the default placement and flash (field report, 2026-08-16). Ordering: read state, place window, THEN render.
                self.consume_app_placement_requests();
                self.render_frame();
                // Post-wake present pump: keep re-presenting the (already-correct) buffer for a few
                // frames so a freshly-reconfigured Metal layer on a just-shown window actually
                // displays, even with no video/input to drive further redraws. See `wake_pump`.
                if self.wake_pump > 0 {
                    self.wake_pump -= 1;
                    if let Some(window) = self.home_window() {
                        window.request_redraw();
                    }
                }
            }
            WindowEvent::ScaleFactorChanged { scale_factor, .. } => {
                // A monitor's scale changed under a surface (display-settings change, or the OS reporting the true per-monitor scale post-create). Adopt it on the surface; if it's the home surface the window re-anchors immediately — there's no drag mid-flight when the OS emits this, so it's a settle point. The matching Resized (new backing size) follows separately and flows thru handle_surface_resized.
                let sc = *scale_factor;
                self.surfaces[si].scale = sc;
                #[cfg(target_os = "macos")]
                {
                    self.surfaces[si].pixel_ratio = sc;
                }
                if si == self.home {
                    self.settle_rebase();
                }
            }
            _ => {
                self.dispatch_event(event);
            }
        }
    }

    /// Cross-thread user-event payload from [`EventLoopProxy::send_event`]. Builds a [`Context`] over the host's shared resources and hands the typed event to [`FluorApp::on_user_event`]. The consumer typically reads/mutates app state and calls `ctx.window.request_redraw()` if the state change should repaint; if it doesn't request_redraw the next tick still runs normally.
    fn user_event(&mut self, _event_loop: &ActiveEventLoop, event: A::UserEvent) {
        let Some(window) = self.home_window() else {
            return;
        };
        let (ccx, ccy) = self.win_cursor_px();
        let wo = self.ctx_window_origin();
        let Some(text) = self.text.as_mut() else {
            return;
        };
        let mut ctx = Context {
            pressed_hit: self.pointer.held_id(),
            layers: None,
            damage_rects: crate::canvas::DamageRects::EMPTY,
            scroll: None,
            viewport: self.viewport,
            text,
            clip_mask: &mut self.clip_mask,
            damage: &mut self.pending_damage,
            window: &*window,
            modifiers: winit_compat::from_winit_mods(self.modifiers),
            cursor_x: ccx,
            cursor_y: ccy,
            is_maximized: self.saved_rect_for_maximize.is_some(),
            window_origin: wo,
            damage_clip: crate::canvas::PixelRect::new(
                0,
                0,
                self.viewport.width_px as usize,
                self.viewport.height_px as usize,
            ),
        };
        let response = self.app.on_user_event(event, &mut ctx);
        self.apply_response(response);
    }
}

#[cfg(feature = "host-winit")]
impl<A: FluorApp<P> + 'static, P: Finalize> DesktopShell<A, P> {
    /// Apply a zoom change to `self.viewport.ru` and propagate to the consumer. `steps = Some(s)` adjusts by `s` photon-asymmetric log steps (positive in, negative out); `steps = None` resets to 1.0 (Ctrl+0 binding). Calls `app.on_resize` with unchanged pixel dimensions so the consumer's existing resize path picks up the new `ctx.viewport.ru`, marks chrome / widget layers dirty (via their internal Group resize), and re-rasterizes at the new effective span. No separate `on_zoom` callback needed — the consumer's on_resize is the single "viewport changed" entry point.
    /// Drain the app's one-shot placement requests — restored zoom, then restored window geometry. Called from TWO sites: the top of the home surface's `RedrawRequested` (so frame one adopts the restored placement BEFORE any pixels are presented — the launch-flash fix) and `about_to_wait` (requests armed outside a redraw, e.g. a later settings load). Geometry is taken only once the home surface has real dimensions, so an early pass can't burn the one-shot against placeholders.
    fn consume_app_placement_requests(&mut self) {
        // Restored zoom: set the ru, then run the standard zoom propagation with a zero-step change (factor 1.0 — the set already happened) so chrome/widgets re-rasterize exactly like a user zoom.
        if let Some(ru) = self.app.take_zoom_request() {
            self.viewport.set_zoom(ru);
            self.apply_zoom_change(Some(0.0));
        }
        // Restored window geometry: a window_rect in GLOBAL desktop units, applied thru the same machinery maximize uses — clamped into the surviving surfaces so an unplugged monitor's rect snaps on-screen.
        if self
            .surfaces
            .get(self.home)
            .is_some_and(|s| s.size.0 > 1 && s.size.1 > 1)
        {
            if let Some((x, y, w, h)) = self.app.take_window_geometry_request() {
                if w > 0 && h > 0 {
                    let target = self.clamp_rect_to_surfaces(WindowRect { x, y, w, h });
                    self.apply_window_rect(target);
                }
            }
        }
    }

    fn apply_zoom_change(&mut self, steps: Option<f32>) {
        // The app may own the gesture (a fullscreen viewer zooming its picture): deliver the step factor raw and leave `ru` alone — otherwise Ctrl+wheel zoomed the whole UI underneath the image at the same time. A reset (steps = None, Ctrl+0) stays global: it is a viewport command, not a content gesture.
        if steps.is_some() && self.app.owns_zoom_gesture() {
            let factor = crate::geom::zoom_step_factor(steps.unwrap_or(0.0));
            let (ccx, ccy) = self.win_cursor_px();
            let (vw, vh) = (self.viewport.width_px as Coord, self.viewport.height_px as Coord);
            let (ax, ay) = if ccx >= 0.0 && ccx < vw && ccy >= 0.0 && ccy < vh { (ccx, ccy) } else { (vw / 2.0, vh / 2.0) };
            let wo = self.ctx_window_origin();
            if let (Some(window), Some(text)) = (self.home_window(), self.text.as_mut()) {
                let mut ctx = Context {
                    pressed_hit: self.pointer.held_id(),
                    layers: None,
                    damage_rects: crate::canvas::DamageRects::EMPTY,
                    scroll: None,
                    viewport: self.viewport,
                    text,
                    clip_mask: &mut self.clip_mask,
                    damage: &mut self.pending_damage,
                    window: &*window,
                    modifiers: winit_compat::from_winit_mods(self.modifiers),
                    cursor_x: ax,
                    cursor_y: ay,
                    is_maximized: self.saved_rect_for_maximize.is_some(),
                    window_origin: wo,
                    damage_clip: crate::canvas::PixelRect::new(0, 0, self.viewport.width_px as usize, self.viewport.height_px as usize),
                };
                if factor != 1.0 {
                    self.app.on_zoom(factor, ax, ay, &mut ctx);
                }
                drop(ctx);
                window.request_redraw();
            }
            return;
        }
        let ru_before = self.viewport.ru;
        match steps {
            Some(s) => self.viewport.adjust_zoom(s),
            None => self.viewport.reset_zoom(),
        }
        // The consumer's anchor: the ratio the zoom actually applied (post-clamp — a pinned ru moves nothing) and the pixel to hold still. The cursor when it's inside the window; the window centre otherwise (a Ctrl+/− chord with the pointer parked on another screen, or no pointer known yet).
        let factor = self.viewport.ru / ru_before;
        let (ccx, ccy) = self.win_cursor_px();
        let (vw, vh) = (self.viewport.width_px as Coord, self.viewport.height_px as Coord);
        let (ax, ay) = if ccx >= 0.0 && ccx < vw && ccy >= 0.0 && ccy < vh {
            (ccx, ccy)
        } else {
            (vw / 2.0, vh / 2.0)
        };
        // Zoom changes effective_span → chrome perimeter, AA edges, glyphs, shadow ray length all scale. Full repaint required.
        self.pending_full_repaint = true;
        let wo = self.ctx_window_origin();
        if let (Some(window), Some(text)) = (self.home_window(), self.text.as_mut()) {
            let mut ctx = Context {
                pressed_hit: self.pointer.held_id(),
                layers: None,
                damage_rects: crate::canvas::DamageRects::EMPTY,
                scroll: None,
                viewport: self.viewport,
                text,
                clip_mask: &mut self.clip_mask,
                damage: &mut self.pending_damage,
                window: &*window,
                modifiers: winit_compat::from_winit_mods(self.modifiers),
                cursor_x: ccx,
                cursor_y: ccy,
                is_maximized: self.saved_rect_for_maximize.is_some(),
                window_origin: wo,
                damage_clip: crate::canvas::PixelRect::new(
                    0,
                    0,
                    self.viewport.width_px as usize,
                    self.viewport.height_px as usize,
                ),
            };
            if factor != 1.0 {
                self.app.on_zoom(factor, ax, ay, &mut ctx);
            }
            self.app
                .on_resize(self.viewport.width_px, self.viewport.height_px, &mut ctx);
            drop(ctx);
            window.request_redraw();
        }
    }

    /// Helper: dispatch a generic event to `app.on_event`, applying any returned [`EventResponse`].
    /// Hit id under the cursor right now, read from the app's [`FluorApp::hit_test_map`] at the window-local cursor position — the same map + indexing the overlay pass uses. `HIT_NONE` when the app exposes no map, or the cursor is out of bounds. Feeds the [`crate::host::pointer::PointerArbiter`] on every down / move / up.
    fn hit_under_cursor(&mut self) -> crate::paint::HitId {
        // Window-relative pass-0 PIXELS (the hit map's space) — on macOS that's points × window_scale, elsewhere the plain subtraction.
        let (cx, cy) = self.win_cursor_px();
        let x = cx as i32;
        let y = cy as i32;
        if x < 0 || y < 0 {
            return crate::paint::HIT_NONE;
        }
        match self.app.hit_test_map() {
            Some((map, w, h)) if (x as usize) < w && (y as usize) < h => {
                map[(y as usize) * w + (x as usize)]
            }
            _ => crate::paint::HIT_NONE,
        }
    }

    /// Deliver a validated activation ([`FluorApp::on_activate`]) — pointer up over the same element it went down on, no drag-off. Mirrors [`Self::dispatch_event`]'s Context build; called from the mouse-release arm before the raw Released is forwarded.
    fn dispatch_activate(&mut self, hit_id: crate::paint::HitId) {
        let (px, py) = self.win_cursor_px();
        let wo = self.ctx_window_origin();
        if let (Some(window), Some(text)) = (self.home_window(), self.text.as_mut()) {
            let x = px;
            let y = py;
            let mods = winit_compat::from_winit_mods(self.modifiers);
            let mut ctx = Context {
                pressed_hit: crate::paint::HIT_NONE,
                layers: None,
                damage_rects: crate::canvas::DamageRects::EMPTY,
                scroll: None,
                viewport: self.viewport,
                text,
                clip_mask: &mut self.clip_mask,
                damage: &mut self.pending_damage,
                window: &*window,
                modifiers: mods,
                cursor_x: x,
                cursor_y: y,
                is_maximized: self.saved_rect_for_maximize.is_some(),
                window_origin: wo,
                damage_clip: crate::canvas::PixelRect::new(
                    0,
                    0,
                    self.viewport.width_px as usize,
                    self.viewport.height_px as usize,
                ),
            };
            let response = self.app.on_activate(hit_id, x, y, mods, &mut ctx);
            drop(ctx);
            self.apply_response(response);
        }
    }

    fn dispatch_event(&mut self, event: WindowEvent) {
        let (ccx, ccy) = self.win_cursor_px();
        let wo = self.ctx_window_origin();
        if let (Some(window), Some(text)) = (self.home_window(), self.text.as_mut()) {
            let mut ctx = Context {
                pressed_hit: self.pointer.held_id(),
                layers: None,
                damage_rects: crate::canvas::DamageRects::EMPTY,
                scroll: None,
                viewport: self.viewport,
                text,
                clip_mask: &mut self.clip_mask,
                damage: &mut self.pending_damage,
                window: &*window,
                modifiers: winit_compat::from_winit_mods(self.modifiers),
                cursor_x: ccx,
                cursor_y: ccy,
                is_maximized: self.saved_rect_for_maximize.is_some(),
                window_origin: wo,
                damage_clip: crate::canvas::PixelRect::new(
                    0,
                    0,
                    self.viewport.width_px as usize,
                    self.viewport.height_px as usize,
                ),
            };
            let response = match winit_compat::from_winit_event(&event) {
                Some(fevent) => self.app.on_event(&fevent, &mut ctx),
                None => EventResponse::Pass,
            };
            drop(ctx);
            self.apply_response(response);
        }
    }
}

/// macOS: the pointer's shape while our window is NOT key (Nick 2026-10-15: "none of the cursor changes happen if it's not raised except for the resize edges").
/// winit sets the cursor thru a cursor rect, and AppKit consults cursor rects only on the key window — so over a background window the hand and the I-beam never showed, while the resize arrows (drawn by the window server) did.
/// Setting the NSCursor directly on each move works whichever app is active; the next move over another app's window is that app's to set.
/// The diagonal resize shapes have no public NSCursor, and the edge bands get the window server's arrows anyway, so those stay with winit.
#[cfg(target_os = "macos")]
fn set_unfocused_cursor(icon: FCursorIcon) {
    use objc2_app_kit::NSCursor;
    #[allow(deprecated)]
    let cursor = match icon {
        FCursorIcon::Pointer => NSCursor::pointingHandCursor(),
        FCursorIcon::Text => NSCursor::IBeamCursor(),
        FCursorIcon::NsResize => NSCursor::resizeUpDownCursor(),
        FCursorIcon::EwResize => NSCursor::resizeLeftRightCursor(),
        FCursorIcon::Default => NSCursor::arrowCursor(),
        FCursorIcon::NwseResize | FCursorIcon::NeswResize | FCursorIcon::Hidden => return,
    };
    cursor.set();
}

#[cfg(all(test, target_os = "linux"))]
mod silhouette_tests {
    use super::x11_atomic::silhouette_rects;

    /// A 6×4 window whose top-left corner pixel is cut and whose next pixel is only a third covered: the top row starts two in, the rest is one rectangle, and the whole thing is offset by the blit origin.
    #[test]
    fn corner_rows_become_strips_and_the_middle_one_rectangle() {
        let (w, h) = (6usize, 4usize);
        let mut clip = vec![255u8; w * h];
        clip[0] = 0;
        clip[1] = 85;
        let rects = silhouette_rects(&clip, w, h, 10, 20);
        assert_eq!(rects, vec![(12, 20, 4, 1), (10, 21, 6, 3)]);
    }

    /// A half-covered pixel is in, and a fully cut row draws nothing.
    #[test]
    fn half_covered_is_in_and_an_empty_row_is_skipped() {
        let (w, h) = (4usize, 3usize);
        let mut clip = vec![255u8; w * h];
        clip[..w].fill(0);
        clip[w] = 128;
        let rects = silhouette_rects(&clip, w, h, 0, 0);
        assert_eq!(rects, vec![(0, 1, 4, 2)]);
    }
}

#[cfg(test)]
mod safe_area_tests {
    use super::SafeArea;

    /// The 8a's circle (ferros_sys `active_circle` on a 1080 × 2400 panel, the cutout's bottom at row 101.83): every corner is the system's with the controls up, the top two the app's in full screen, the bottom two never.
    #[test]
    fn corners_follow_the_halves() {
        let r = (2400. - 101.83) * 0.5;
        let up = SafeArea { cx: 540., cy: 101.83 + r, r, top: true, bottom: true };
        let full = SafeArea { top: false, ..up };
        let corners = [(4., 4.), (1076., 4.), (4., 2396.), (1076., 2396.)];
        assert_eq!(corners.map(|(x, y)| up.contains(x, y)), [false; 4]);
        assert_eq!(corners.map(|(x, y)| full.contains(x, y)), [true, true, false, false]);
        // The middle of the frame and the circle's own bottom are the app's either way.
        assert!(up.contains(540., 1200.) && up.contains(540., 2398.));
        // Above the cutout's bottom, on the middle column: outside the circle, the console's while it shows.
        assert!(!up.contains(540., 50.) && full.contains(540., 50.));
    }
}

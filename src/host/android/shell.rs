//! [`AndroidShell`] — the Android-side equivalent of host-winit's `DesktopShell`.
//!
//! Owns a [`FluorApp`] instance + the rendering pipeline + the Android surface. Photon's `jni_android.rs` constructs one of these in `nativeInit` and ferries the pointer back to Kotlin as a `jlong`. Each subsequent JNI entry point downcasts the pointer back to `&mut AndroidShell<A>` and invokes the matching method.
//!
//! Pipeline mirrors `DesktopShell::render_frame` but stripped to the bare essentials Android needs:
//! - No drop shadow (the surface IS the full screen, no band to cast onto).
//! - No persistent_screen distinction (window_rect = full surface = same buffer).
//! - No clip_mask carving (no rounded window corners on Android).
//! - Choreographer-driven scheduling, not winit's event loop.
//! - Skip render entirely when the AndroidWindow dirty flag is false (saves the ANativeWindow lock/copy cycle on idle frames, tho Choreographer still advances).

use alloc::string::String;
use alloc::vec::Vec;
use std::time::Instant;

use ndk::native_window::NativeWindow;

use super::events;
use super::surface::Surface;
use super::window::AndroidWindow;
use crate::canvas::{Damage, PixelRect};
use crate::coord::Coord;
use crate::event::{Event as FEvent, ModifiersState as FModifiersState};
use crate::geom::Viewport;
use crate::host::app::{Context, FluorApp};
use crate::host::wake::NoopWakeSender;
use crate::host::EventResponse;
use crate::paint::{HitId, HIT_NONE};
use crate::text::TextRenderer;
use crate::paint::Finalize;
use crate::pixel::{Argb8, Pixel};
use alloc::sync::Arc;

/// The Android equivalent of `DesktopShell`. Wraps a [`FluorApp`] with the surface + pipeline + input translation needed to drive it from Android's Choreographer + JNI.
/// `P` is the app's pixel depth (8-bit unless the app implements `FluorApp<G2t16>`): the scratch is held at it and the present finalizes from it, dithered to the 8-bit window or straight into the 10-bit HDR surface ([`crate::paint::Finalize`]).
pub struct AndroidShell<A: FluorApp<P>, P: Finalize = Argb8> {
    app: A,
    surface: Surface,
    text: Option<TextRenderer>,
    window: AndroidWindow,
    viewport: Viewport,
    cursor_x: Coord,
    cursor_y: Coord,
    modifiers: FModifiersState,
    /// Scratch buffer in α + darkness format that the app paints into via `app.render`.
    scratch: Vec<P>,
    /// Window-shape clip mask. Android has no rounded corners so this stays all-255 (fully visible). Resized to match scratch.
    clip_mask: Vec<u8>,
    /// Damage accumulator for the current frame.
    pending_damage: Damage,
    /// Press-hold-release + drag-off-cancel arbiter (shared with the desktop host). Fed the hit id under the finger at each touch DOWN / MOVE / UP; gates action dispatch to a validated release and surfaces the held id for the "held" colour. See [`crate::host::pointer`].
    pointer: crate::host::pointer::PointerArbiter,
    /// A finger is currently down (between ACTION_DOWN and ACTION_UP/CANCEL). Gates touch-drag → scroll: a MOVE while down emits a synthetic `MouseWheel` so the app's existing wheel handling scrolls (contacts, conversation, settings) — desktop has a wheel, touch didn't.
    touch_down: bool,
    /// The app's folded focus as the Activity reports it ([`on_focus`](Self::on_focus)); starts true (the shell is built for a resumed, visible Activity).
    focused: bool,
    touch_last_x: Coord,
    /// The finger's y at the last touch event, for the per-move scroll delta.
    touch_last_y: Coord,
    /// Distance the finger has travelled since DOWN. Past `TOUCH_SLOP` the gesture is a SCROLL and the tap arbiter is disarmed (Nick 2026-09-16: "disable selecting anything once scroll or zoom is entered until full release") — the arbiter alone only checks that the release lands on the same element, and a list row moves WITH the finger, so a scroll used to select whatever it ended on.
    touch_travel: Coord,
    /// What the finger went down on, kept until the press ends: a press on an element that ends with no activation is said in the log with why (`touch_dropped`), since a tap that does nothing leaves no other trace.
    touch_pressed: HitId,
    /// Last-known good last_tick used by `tick`-style apps.
    #[allow(dead_code)]
    last_tick: Option<Instant>,
    /// FRAME REPORT (2026-09-10, a phone at 100% CPU on an idle screen): frames, dirty frames and the summed tick / render / present time since the last report; logged once per five seconds only when dirty frames exceed thirty a second.
    frame_stat: (Option<Instant>, u32, u32, f32, f32, f32),
}

impl<A: FluorApp<P>, P: Finalize> AndroidShell<A, P> {
    /// Construct the shell. Caller provides the surface dimensions Android opened the SurfaceView at (typically full-screen). The app's `set_event_proxy` is invoked with a [`NoopWakeSender`] (Android background tasks talk to the UI thread thru JNI callbacks, not the proxy) and then `init` runs once the shell has its viewport + text renderer ready — same host contract as `DesktopShell`.
    pub fn new(mut app: A, width: u32, height: u32) -> Self {
        // Android writes finalize output directly into an ANativeWindow_lock'd buffer that the SurfaceFlinger compositor consumes after unlockAndPost. Worker-thread writes to that buffer need to be visible to the compositor by the time unlockAndPost runs; rayon's join is a CPU memory barrier but not a guaranteed device-coherent flush across all worker cores. Forcing par_rows / par_chunks sequential keeps writes on the calling thread so unlockAndPost's cache flush covers everything in one shot — eliminates the "horizontal white band at a random row" tear we hit with parallel finalize.
        crate::par::FORCE_SEQUENTIAL.store(true, core::sync::atomic::Ordering::Relaxed);
        // The surface NEVER resizes for the IME (the Activity runs adjustNothing and does no layoutParams surgery — the keyboard composites over it and the app lifts its bottom strips via the reported inset), so the live harmonic mean IS the stable full-screen scale: no pinned basis needed. Rotation swaps w/h, and 2wh/(w+h) is symmetric, so even that preserves the scale exactly.
        let viewport = Viewport::new(width, height);
        // Host contract: set_event_proxy fires BEFORE init. On desktop run_app wraps winit's EventLoopProxy; here we hand the app a no-op sender. Apps that override `on_user_event` to react to background-task pings won't see any (background tasks should use JNI callbacks to wake the Activity on Android instead).
        let wake: Arc<dyn crate::host::wake::WakeSender<A::UserEvent>> = Arc::new(NoopWakeSender);
        app.set_event_proxy(wake);
        let mut shell = Self {
            app,
            surface: Surface::new(width, height),
            text: Some(TextRenderer::new()),
            window: AndroidWindow::new(),
            viewport,
            cursor_x: 0.0,
            cursor_y: 0.0,
            modifiers: FModifiersState::empty(),
            scratch: alloc::vec![P::EMPTY; (width as usize) * (height as usize)],
            clip_mask: alloc::vec![255u8; (width as usize) * (height as usize)],
            pending_damage: Damage::new(),
            pointer: crate::host::pointer::PointerArbiter::new(),
            touch_down: false,
            focused: true,
            touch_last_x: 0.0,
            touch_last_y: 0.0,
            touch_travel: 0.0,
            touch_pressed: HIT_NONE,
            last_tick: None,
            frame_stat: (None, 0, 0, 0.0, 0.0, 0.0),
        };
        shell.with_context(|app, ctx| app.init(ctx));
        shell
    }

    /// Resize the surface + viewport + scratch + clip_mask. Called from `nativeResize` on surfaceChanged — which now fires ONLY on creation, rotation, and real window resizes (split-screen): the IME never resizes the surface (adjustNothing + inset reporting). So the plain live harmonic mean is always the correct scale; rotation preserves it exactly (span is symmetric in w/h).
    pub fn resize(&mut self, width: u32, height: u32) {
        if width == 0 || height == 0 {
            return;
        }
        self.surface.resize(width, height);
        self.viewport = Viewport::new(width, height).with_ru(self.viewport.ru);
        let px = (width as usize) * (height as usize);
        self.scratch.resize(px, P::EMPTY);
        self.clip_mask.resize(px, 255);
        self.window.mark_dirty();
        self.with_context(|app, ctx| app.on_resize(width, height, ctx));
    }

    /// Render one frame. Returns `true` if pixels were actually written to the ANativeWindow surface (the magic-pixel cache can short-circuit on cached buffers).
    pub fn draw(&mut self, window: &NativeWindow) -> bool {
        let now = Instant::now();
        self.last_tick = Some(now);
        // The app's one-shot zoom restore lands before the tick, so the frame that follows a settings load is already at the device's zoom (the winit host drains the same request at the top of its redraw).
        if let Some(ru) = self.app.take_zoom_request() {
            if ru.is_finite() && ru > 0.0 {
                self.set_zoom_and_relayout(ru);
            }
        }
        let tick_dirty = self.with_context(|app, ctx| app.tick(ctx));
        let t_tick = now.elapsed().as_secs_f32() * 1000.0;
        if tick_dirty {
            self.window.mark_dirty();
        }

        let win_w = self.viewport.width_px as usize;
        let win_h = self.viewport.height_px as usize;
        let viewport_rect = PixelRect::new(0, 0, win_w, win_h);
        let was_dirty = self.window.take_dirty();
        let t0 = Instant::now();

        if was_dirty {
            // The app's damage, as the rects it named (each cleared and handed to the render; the present below finalizes the whole frame from the scratch, so what lies between them stays as it was); None from the app is the whole frame, as before.
            let rects = crate::host::app::app_damage(&mut self.app, self.viewport).map_or(crate::canvas::DamageRects::one(viewport_rect), |d| d.cut(win_w, win_h));
            let damage_clip = rects.bbox();
            if !damage_clip.is_empty() {
                // SCROLL AS A MEMMOVE (photon 2026-10-06): the app's rigid-shift hint moves the scratch rows BEFORE the damage clear (the clear would otherwise zero the memmove's source band) — the same step the desktop host takes in `render_frame`; Android has no persistent screen, so scratch is the only buffer to shift and the present finalizes it whole or by damage as it always did.
                // Taken unless the frame is drawn whole as one rect: a hint's frame may name rects whose box is the whole frame (a pane with fixed bands above and below it drawn again), and the pane between them is still only moved.
                let scroll = if rects.as_slice() == [viewport_rect] { None } else { self.app.scroll_hint(self.viewport) };
                if let Some((rect, dy)) = scroll {
                    crate::paint::scroll_copy_rect(&mut self.scratch, win_w, win_h, rect.x0, rect.y0, rect.x1, rect.y1, dy);
                }
                for &r in rects.as_slice() {
                    clear_scratch_rect(&mut self.scratch, win_w, r);
                }
                // The hit map's frame boundary is the scratch's: moved with the same scroll, then cleared over the same rects, so `render` starts with an empty map there and only claims, front to back.
                if let Some((map, hw, hh)) = self.app.hit_test_map() {
                    if let Some((rect, dy)) = scroll {
                        crate::paint::scroll_hits(map, hw, hh, rect, dy);
                    }
                    for &r in rects.as_slice() {
                        crate::paint::clear_hits(map, hw, hh, r);
                    }
                }
                self.pending_damage.clear();
                self.with_context_render(rects, scroll, |app, scratch, ctx| {
                    app.render(scratch, ctx);
                });
            }
        }

        // Single-pass present: finalize scratch (α + darkness) directly into the locked ANativeWindow bits at the buffer's stride, skipping the intermediate Vec<u32>. The full viewport is passed as the finalize clip — on Android we treat every paint as a full repaint, so on cache-miss frames the locked buffer gets refreshed from scratch's current state regardless of which damage rect drove this frame.
        let t_render = t0.elapsed().as_secs_f32() * 1000.0;
        let t1 = Instant::now();
        let out = self.surface.present(
            window,
            &self.scratch,
            &self.clip_mask,
            win_w,
            win_h,
            viewport_rect,
            was_dirty,
        );
        let t_present = t1.elapsed().as_secs_f32() * 1000.0;
        // FRAME REPORT: dirty frames a second, and where the frame time goes, once per five seconds and only under a storm — an idle screen redrawing every vsync is the whole-CPU bug this names.
        {
            let st = &mut self.frame_stat;
            let since = *st.0.get_or_insert(now);
            st.1 += 1;
            if was_dirty {
                st.2 += 1;
            }
            st.3 += t_tick;
            st.4 += t_render;
            st.5 += t_present;
            let secs = now.duration_since(since).as_secs_f32();
            // Every 30 s unconditionally (one line — the per-frame cost of an idle screen is exactly what a hot phone needs on record), every 5 s under a dirty storm.
            let storm = st.2 as f32 / secs > 30.0;
            if (secs >= 5.0 && storm) || secs >= 30.0 {
                {
                    let n = st.1 as f32;
                    log::info!(
                        "FLUOR: frames — {:.0} frames/s, {:.0} dirty/s; per frame tick {:.1} ms, render {:.1} ms, present {:.1} ms",
                        st.1 as f32 / secs,
                        st.2 as f32 / secs,
                        st.3 / n,
                        st.4 / n,
                        st.5 / n
                    );
                }
                *st = (Some(now), 0, 0, 0.0, 0.0, 0.0);
            }
        }
        out
    }

    /// Touch dispatch from `nativeOnTouch`. Translates Android action codes into one or two fluor events, dispatches each thru `app.on_event`. Tracks cursor position on CursorMoved so Context.cursor_x/y stays accurate.
    ///
    /// Return value is the Android `nativeOnTouch` ABI: `1` = host should show the soft keyboard (focus moved into a text input), `-1` = hide, `0` = no change. Wraps `FluorApp::wants_keyboard`; the JNI shim passes it straight back to Java.
    pub fn on_touch(&mut self, action: i32, x: f32, y: f32) -> i32 {
        use crate::event::{ElementState, MouseButton};
        let (count, evs) = events::translate_touch(action, x as Coord, y as Coord);
        for ev in &evs[..count] {
            if let FEvent::CursorMoved { x: cx, y: cy } = ev {
                self.cursor_x = *cx;
                self.cursor_y = *cy;
            }
            // Feed the press-hold-release arbiter (identical semantics to the desktop host). Down arms the element under the finger; a drag off toggles the held colour; a release over the same element is the validated activation (`on_activate`); ACTION_CANCEL (→ CursorLeft) disarms. Arbiter runs BEFORE `dispatch(ev)` so a release's activation is delivered ahead of the raw Released, matching desktop ordering.
            match ev {
                FEvent::MouseInput { state: ElementState::Pressed, button: MouseButton::Left, .. } => {
                    let hit = self.hit_under_cursor();
                    self.pointer.on_down(hit);
                    // Arm touch-drag scroll from the press position (the DOWN's CursorMoved already updated cursor_y just above).
                    self.touch_down = true;
                    self.touch_last_x = self.cursor_x;
                    self.touch_last_y = self.cursor_y;
                    self.touch_travel = 0.0;
                    self.touch_pressed = hit;
                }
                FEvent::MouseInput { state: ElementState::Released, button: MouseButton::Left, .. } => {
                    let hit = self.hit_under_cursor();
                    if let Some(id) = self.pointer.on_up(hit) {
                        self.dispatch_activate(id);
                    } else if self.touch_pressed != HIT_NONE {
                        log::info!("TOUCH: the press on element {} activated nothing: lifted over element {} at ({:.0}, {:.0}) after {:.0} px of travel", self.touch_pressed, hit, self.cursor_x, self.cursor_y, self.touch_travel);
                    }
                    self.touch_pressed = HIT_NONE;
                    self.touch_down = false;
                }
                FEvent::CursorMoved { .. } => {
                    let hit = self.hit_under_cursor();
                    if self.pointer.on_move(hit) {
                        self.touch_dropped("the finger moved onto another element", hit);
                        self.window.mark_dirty();
                    }
                }
                FEvent::CursorLeft => {
                    if self.pointer.held_id() != HIT_NONE {
                        self.touch_dropped("the system cancelled the gesture", HIT_NONE);
                    }
                    self.pointer.on_cancel();
                    self.touch_down = false;
                }
                _ => {}
            }
            let _ = self.dispatch(ev);
            // Touch-drag → scroll: a MOVE while the finger is down emits a synthetic MouseWheel so the app's wheel handling scrolls (contacts / conversation / settings). Same sign convention as a trackpad flick — drag up (y decreases) yields a negative pixel delta, which the app's wheel arm turns into "reveal lower". Dispatched AFTER the CursorMoved so the arbiter's drag-off (tap cancel) is already processed. The DOWN's own CursorMoved arrives before `touch_down` is armed, so it never scrolls.
            if let FEvent::CursorMoved { x: cx, y: cy } = ev {
                if self.touch_down {
                    // Natural touch: dragging the finger UP reveals what's below. The finger delta feeds the app's wheel handling; this sign matches the desktop wheel convention so ONE scroll path serves both. (Corrected here after the first real on-Android test showed touch scrolling inverted vs the mouse wheel — the prior sign was never device-verified.)
                    // Both axes ride the synthetic wheel: vertical drives the lists as ever, and the horizontal delta is there for the consumers that pan (the fullscreen image viewer) — everyone else ignores x.
                    let dx = *cx - self.touch_last_x;
                    let dy = *cy - self.touch_last_y;
                    self.touch_last_x = *cx;
                    self.touch_last_y = *cy;
                    // A drag past the slop is a scroll: the press is no longer a tap, whatever the release lands on.
                    self.touch_travel += dx.abs() + dy.abs();
                    if self.touch_travel > self.touch_slop() && self.pointer.held_id() != HIT_NONE {
                        self.touch_dropped("the finger travelled past the tap slop", HIT_NONE);
                        self.pointer.on_cancel();
                        self.window.mark_dirty();
                    }
                    if dx != 0.0 || dy != 0.0 {
                        let _ = self.dispatch(&FEvent::MouseWheel {
                            delta: crate::event::MouseScrollDelta::Pixels(dx, dy),
                        });
                    }
                }
            }
        }
        self.window.mark_dirty();
        self.poll_keyboard()
    }

    /// A press that will activate nothing, said once with its cause: the element pressed, what is under the finger now, how far it travelled and the slop it is held to.
    fn touch_dropped(&mut self, why: &str, now: HitId) {
        if self.touch_pressed == HIT_NONE {
            return;
        }
        log::info!("TOUCH: the press on element {} is dropped: {} (now over element {} at ({:.0}, {:.0}), {:.0} px of travel, slop {:.0} px)", self.touch_pressed, why, now, self.cursor_x, self.cursor_y, self.touch_travel, self.touch_slop());
        self.touch_pressed = HIT_NONE;
    }

    /// The scroll-vs-tap slop in pixels: a sixty-fourth of the effective span (≈ the width of a finger's wobble at any zoom — the same notch the zoom feed uses). It was a QUARTER of the span (photon field report 2026-10-01, "after a scroll on the contact screen it triggers a select"): on a phone that is a few hundred pixels, so every scroll shorter than a third of the screen released as a tap on whatever row the finger stopped over.
    fn touch_slop(&self) -> Coord {
        self.viewport.effective_span() / 64.0
    }

    /// Hit id under the finger right now, from the app's [`FluorApp::hit_test_map`] at the surface-local cursor (Android's surface IS the window, so cursor coords need no origin offset). `HIT_NONE` when there is no map or the point is out of bounds. Feeds the [`crate::host::pointer::PointerArbiter`].
    fn hit_under_cursor(&mut self) -> HitId {
        let x = self.cursor_x as i32;
        let y = self.cursor_y as i32;
        if x < 0 || y < 0 {
            return HIT_NONE;
        }
        match self.app.hit_test_map() {
            Some((map, w, h)) if (x as usize) < w && (y as usize) < h => {
                map[(y as usize) * w + (x as usize)]
            }
            _ => HIT_NONE,
        }
    }

    /// Deliver a validated activation ([`FluorApp::on_activate`]) — finger up over the same element it went down on. Android mirror of the desktop `dispatch_activate`.
    fn dispatch_activate(&mut self, hit_id: HitId) {
        let (x, y, mods) = (self.cursor_x, self.cursor_y, self.modifiers);
        self.with_context(|app, ctx| {
            let _ = app.on_activate(hit_id, x, y, mods, ctx);
        });
    }

    /// Poll `FluorApp::wants_keyboard` and map its one-shot Option to the Android IME-action ABI (`1` = show, `-1` = hide, `0` = no change). Called from both `on_touch` (focus changes driven by user taps) and the JNI shim's per-frame `nativePollKeyboard` hook so app-driven focus changes (e.g. `change_focus(None)` from `submit_handle` while the user is just watching the "Attesting…" spinner) propagate to the Activity without waiting for the next touch.
    pub fn poll_keyboard(&mut self) -> i32 {
        match self.app.wants_keyboard() {
            Some(true) => 1,
            Some(false) => -1,
            None => 0,
        }
    }

    /// Poll `FluorApp::wants_input_reset` → `1` (the Activity should `InputMethodManager.restartInput` to clear a stale IME composing buffer after a programmatic text clear) or `0`. One-shot, drained here.
    /// Text an app put on the clipboard since last taken, once, for the activity's clipboard manager (the JNI shim polls this each frame beside the keyboard).
    pub fn take_clipboard(&self) -> Option<String> {
        self.window.take_clipboard()
    }

    pub fn poll_input_reset(&mut self) -> i32 {
        self.app.wants_input_reset() as i32
    }

    /// Honest-IME read: the focused textbox's (text, cursor-in-chars), or ("", 0) when nothing editable has focus.
    pub fn ime_editor_state(&mut self) -> (alloc::string::String, usize) {
        self.app.ime_editor_state().unwrap_or_default()
    }

    /// Honest-IME write: range-replace on the focused textbox (chars). No-op without an editable focus.
    pub fn ime_replace_chars(&mut self, start: usize, end: usize, s: &str) {
        if let Some(text) = self.text.as_mut() {
            self.app.ime_replace_chars(start, end, s, text);
        }
        self.window.mark_dirty();
    }

    /// Key event from `nativeOnKeyEvent`. Returns true if the host handled it (app's response was `Handled`). Untranslated keys (Key::Unidentified) return false so Android's default behavior runs.
    pub fn on_key_event(&mut self, key_code: i32) -> bool {
        let Some(ev) = events::key_press_from_keycode(key_code) else {
            return false;
        };
        let handled = matches!(self.dispatch(&ev), EventResponse::Handled);
        self.window.mark_dirty();
        handled
    }

    /// APP FOCUS from the Activity (Nick 2026-10-15: "should be the same on all platforms. screen off should be treated as defocus"): Kotlin folds resumed ∧ window-focused ∧ display-on and reports the result on every change. Delivered exactly as the desktop host delivers a window's focus — the `Focused` event thru `on_event`, then `on_focus_changed` — so an app's focus edges (saving work, sleeping the caret, telling its other devices) run on Android the same as everywhere. Repeats are dropped: only an edge reaches the app.
    pub fn on_focus(&mut self, focused: bool) {
        if self.focused == focused {
            return;
        }
        self.focused = focused;
        let _ = self.dispatch(&FEvent::Focused(focused));
        self.app.on_focus_changed(focused);
        self.window.mark_dirty();
    }

    /// Text input from `nativeOnTextInput` (Java `String` committed by the soft IME). Builds an `Event::Ime(Commit(text))` and dispatches.
    pub fn on_text_input(&mut self, text: String) {
        let ev = events::ime_commit(text);
        let _ = self.dispatch(&ev);
        self.window.mark_dirty();
    }

    /// Android back button. Today we route it as `Escape` (cancels focus / closes overlays). Apps that want explicit back-handling can intercept `Event::KeyboardInput` with `NamedKey::Escape` and respond accordingly.
    pub fn on_back_pressed(&mut self) -> bool {
        let Some(ev) = events::key_press_from_keycode(111 /* KEYCODE_ESCAPE */) else {
            return false;
        };
        let handled = matches!(self.dispatch(&ev), EventResponse::Handled);
        self.window.mark_dirty();
        handled
    }

    /// Pinch-to-zoom. Multiplies the viewport's `ru` by the scale factor and triggers `on_resize` so layout code re-runs against the new effective span. Matches the desktop Ctrl++/Ctrl-+ semantic.
    pub fn on_scale(&mut self, scale_factor: f32) {
        if scale_factor <= 0.0 || !scale_factor.is_finite() {
            return;
        }
        // The app may own the gesture (a fullscreen viewer zooming its picture): deliver the raw factor and leave the viewport's `ru` alone — otherwise a pinch zoomed the whole UI underneath the image at the same time.
        if self.app.owns_zoom_gesture() {
            self.window.mark_dirty();
            let (cx, cy) = (self.cursor_x, self.cursor_y);
            let (vw, vh) = (self.viewport.width_px as Coord, self.viewport.height_px as Coord);
            let (ax, ay) = if cx >= 0.0 && cx < vw && cy >= 0.0 && cy < vh { (cx, cy) } else { (vw / 2.0, vh / 2.0) };
            self.with_context(|app, ctx| app.on_zoom(scale_factor, ax, ay, ctx));
            return;
        }
        self.set_zoom_and_relayout(self.viewport.ru * scale_factor);
    }

    /// The pinch ended (the platform's scale-end, Kotlin's `onScaleEnd`): the app told once (`FluorApp::on_zoom_end`), the edge to keep the zoom on, as the ferros host tells it when a pinch's fingers lift.
    pub fn on_scale_end(&mut self) {
        self.with_context(|app, ctx| app.on_zoom_end(ctx));
    }

    /// Set the viewport's `ru` to an absolute value and re-run layout — the pinch's tail, and the one-shot restore of the persisted per-device zoom (`FluorApp::take_zoom_request`, drained at the top of `draw`). Until 2026-09-13 only the winit host drained that request: Android logged "restoring device zoom" and never applied it (Brittany's Samsung, "the scale didn't remember").
    fn set_zoom_and_relayout(&mut self, new_ru: f32) {
        let ru_before = self.viewport.ru;
        // Thru set_zoom, NOT with_ru: pinch was the one zoom writer skipping the production clamp (12.5%–300%), which is how a phone could pinch `ru` into oblivion while desktop Ctrl+zoom stayed bounded.
        self.viewport.set_zoom(new_ru);
        self.window.mark_dirty();
        let (w, h) = (self.viewport.width_px, self.viewport.height_px);
        // The applied ratio (post-clamp) and the anchor for `on_zoom`: the last touch point when it's on the surface — the nearest thing to the pinch focus the shell holds — else the surface centre.
        let factor = self.viewport.ru / ru_before;
        let (cx, cy) = (self.cursor_x, self.cursor_y);
        let (vw, vh) = (w as Coord, h as Coord);
        let (ax, ay) = if cx >= 0.0 && cx < vw && cy >= 0.0 && cy < vh {
            (cx, cy)
        } else {
            (vw / 2.0, vh / 2.0)
        };
        self.with_context(|app, ctx| {
            if factor != 1.0 {
                app.on_zoom(factor, ax, ay, ctx);
            }
            app.on_resize(w, h, ctx)
        });
    }

    /// Borrow the underlying app. Lets photon's JNI shim wire app-specific functionality that doesn't fit fluor's compositor surface (avatar picker, FCM peer updates).
    pub fn app(&mut self) -> &mut A {
        &mut self.app
    }

    // ------------------------------------------------------------------------

    // Internal Context builders
    fn with_context<R>(&mut self, f: impl FnOnce(&mut A, &mut Context) -> R) -> R {
        let text = self
            .text
            .as_mut()
            .expect("TextRenderer must be initialized in AndroidShell::new");
        let mut ctx = Context {
            pressed_hit: self.pointer.held_id(),
            layers: None,
            damage_rects: crate::canvas::DamageRects::EMPTY,
            scroll: None,
            viewport: self.viewport,
            text,
            clip_mask: &mut self.clip_mask,
            damage: &mut self.pending_damage,
            window: &self.window,
            modifiers: self.modifiers,
            cursor_x: self.cursor_x,
            cursor_y: self.cursor_y,
            is_maximized: false,
            window_origin: (0, 0),
            damage_clip: PixelRect::new(
                0,
                0,
                self.viewport.width_px as usize,
                self.viewport.height_px as usize,
            ),
        };
        f(&mut self.app, &mut ctx)
    }

    fn with_context_render(
        &mut self,
        damage_rects: crate::canvas::DamageRects,
        scroll: Option<(PixelRect, i32)>,
        f: impl FnOnce(&mut A, &mut [P], &mut Context),
    ) {
        let text = self
            .text
            .as_mut()
            .expect("TextRenderer must be initialized in AndroidShell::new");
        let mut ctx = Context {
            pressed_hit: self.pointer.held_id(),
            layers: None,
            damage_rects,
            scroll,
            viewport: self.viewport,
            text,
            clip_mask: &mut self.clip_mask,
            damage: &mut self.pending_damage,
            window: &self.window,
            modifiers: self.modifiers,
            cursor_x: self.cursor_x,
            cursor_y: self.cursor_y,
            is_maximized: false,
            window_origin: (0, 0),
            damage_clip: damage_rects.bbox(),
        };
        f(&mut self.app, &mut self.scratch, &mut ctx);
    }

    fn dispatch(&mut self, ev: &FEvent) -> EventResponse {
        self.with_context(|app, ctx| app.on_event(ev, ctx))
    }
}

/// Clear `scratch[y0..y1][x0..x1]` to α=0 + zero-darkness. Same shape as `DesktopShell::clear_scratch_rect`.
fn clear_scratch_rect<P: Pixel>(scratch: &mut [P], width: usize, rect: PixelRect) {
    if rect.is_empty() || width == 0 {
        return;
    }
    let x0 = rect.x0;
    // WHY/PROOF: rect is the app's damage rect, which can overhang the surface (a widget past a just-rotated edge) — the clear would index past the row.
    let x1 = rect.x1.min(width);
    if x0 >= x1 {
        return;
    }
    let row_len = x1 - x0;
    for y in rect.y0..rect.y1 {
        let base = y * width + x0;
        if base + row_len > scratch.len() {
            break;
        }
        for cell in &mut scratch[base..base + row_len] {
            *cell = P::EMPTY;
        }
    }
}

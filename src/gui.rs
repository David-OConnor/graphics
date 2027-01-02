//! GUI code for EGUI, to run on the WGPU painter.
//! See [this unofficial example](https://github.com/kaphula/winit-egui-wgpu-template/tree/master/src)
//! https://github.com/rust-windowing/winit/issues/3626

use std::sync::Arc;

use egui::{ClippedPrimitive, Context, FullOutput, Ui};
use egui_wgpu::{Renderer, RendererOptions, ScreenDescriptor};
use wgpu::{self, CommandEncoder, Device, Queue, TextureFormat};
use winit::window::Window;

use crate::{
    graphics::{EntityUpdate, GraphicsState},
    text_overlay::{draw_framerate, draw_text_overlay},
    types::{EngineUpdates, Scene, UiSettings},
    vector_overlay::draw_vector_overlays,
};

// A discarded egui pass still mutates the scene. Keep its upload requests until the frame draws.
fn merge_gui_updates(frame: &mut EngineUpdates, pass: EngineUpdates) {
    frame.meshes |= pass.meshes;
    frame.camera |= pass.camera;
    frame.lighting |= pass.lighting;
    frame.request_redraw |= pass.request_redraw;

    // Only the last layout determines the viewport.
    frame.ui_reserved_px = pass.ui_reserved_px;
    if pass.graphics_settings.is_some() {
        frame.graphics_settings = pass.graphics_settings;
    }

    frame.entities = match (std::mem::take(&mut frame.entities), pass.entities) {
        (EntityUpdate::None, update) | (update, EntityUpdate::None) => update,
        // Partial updates from different passes may refer to different instance layouts.
        _ => EntityUpdate::All,
    };
}

/// State related to the GUI.
pub(crate) struct GuiState {
    pub egui_state: egui_winit::State,
    pub egui_renderer: Renderer,
    /// Used to disable inputs while the mouse is in the GUI section.
    pub mouse_in_gui: bool,
    /// The size the GUI reserves, in EGUI points, as the application reports it. We store this,
    /// so we know if we need to perform a resize if it changes.
    /// (X, Y)
    pub size: (f32, f32),
    /// `size`, in physical pixels. Matches the surface size, the render viewport, and cursor
    /// positions from winit.
    pub size_px: (f32, f32),
}

impl GuiState {
    pub fn new(
        window: Arc<Window>,
        device: &Device,
        texture_format: TextureFormat,
        _msaa_samples: u32,
    ) -> Self {
        let egui_context = Context::default();
        let egui_state = egui_winit::State::new(
            egui_context,
            egui::viewport::ViewportId::ROOT,
            &window,
            Some(window.scale_factor() as f32),
            None,
            None,
        );

        // The egui pass always runs at 1× MSAA in its own dedicated render
        // pass after the 3D overlays, so it never needs to be recreated when
        // the 3D MSAA level changes.
        let egui_renderer = Renderer::new(
            device,
            texture_format,
            RendererOptions {
                msaa_samples: 1,
                depth_stencil_format: None,
                dithering: false,
                predictable_texture_filtering: false,
            },
        );

        Self {
            egui_state,
            egui_renderer,
            mouse_in_gui: false,
            size: (0., 0.),
            size_px: (0., 0.),
        }
    }

    /// True while EGUI owns the pointer: it's hovering one of its areas (panel, window, popup)
    /// with no button held, or a click or drag that started on one of its widgets is still in
    /// progress.
    ///
    /// The drag half is the important one: it stays true for the whole of e.g. a slider drag,
    /// including after the pointer wanders off the widget, or out of the panel entirely. That's
    /// what lets us keep the same drag from also driving the camera. It's the complement of
    /// `mouse_in_gui`, which only knows about the rectangle the UI reserves, and so misses
    /// floating windows over the 3D view.
    pub(crate) fn owns_pointer(&self) -> bool {
        self.egui_state.egui_ctx().egui_wants_pointer_input()
    }

    /// This function contains code specific to rendering the GUI prior to the render pass.
    pub(crate) fn render_gui_pre_rpass<T>(
        &mut self,
        graphics: &mut GraphicsState,
        user_state: &mut T,
        device: &Device,
        // mut gui_handler: impl FnMut(&mut T, &Context, &mut Scene) -> EngineUpdates,
        mut gui_handler: impl FnMut(&mut T, &mut Ui, &mut Scene) -> EngineUpdates,
        encoder: &mut CommandEncoder,
        queue: &Queue,
        ui_settings: &UiSettings,
        width: u32,
        height: u32,
        updates_gui: &mut EngineUpdates,
    ) -> (FullOutput, Vec<ClippedPrimitive>, ScreenDescriptor, bool) {
        let screen_descriptor = ScreenDescriptor {
            size_in_pixels: [width, height],
            pixels_per_point: graphics.window.scale_factor() as f32,
        };

        self.egui_state
            .egui_ctx()
            .set_pixels_per_point(screen_descriptor.pixels_per_point);

        let mut resize_required = false;

        let raw_input = self.egui_state.take_egui_input(&graphics.window);

        // Clone the cheap context handle so the closure can also update the other GuiState fields.
        let ctx = self.egui_state.egui_ctx().clone();
        let mut full_output = ctx.run_ui(raw_input, |ui| {
            let pass = gui_handler(user_state, ui, &mut graphics.scene);
            merge_gui_updates(updates_gui, pass);

            // The application reports this in EGUI points, e.g. from a panel's `response.rect`.
            // The 3D viewport is in physical pixels; these differ when the display is scaled,
            // e.g. 125% on Windows. Treating points as pixels makes the viewport extend under the
            // UI, so the center of the 3D view sits above the center of its visible area.
            let new_size = updates_gui.ui_reserved_px;
            let ppp = screen_descriptor.pixels_per_point;
            let new_size_px = (new_size.0 * ppp, new_size.1 * ppp);

            // Also check the pixel size, as the scale factor may change, e.g. when moving the
            // window to a different monitor.
            if self.size != new_size || self.size_px != new_size_px {
                resize_required = true;
                self.size = new_size;
                self.size_px = new_size_px;

                // Allows us to access the GUI size in places where the Scene is available, e.g.
                // the application. In physical pixels, like `scene.window_size`.
                graphics.scene.gui_size = self.size_px;
            }

            // Submit overlays before egui ends and tessellates this pass. Submitting them afterward
            // leaves them queued for a later frame, which is visible when an overlay follows a
            // moving camera.
            draw_text_overlay(graphics, &ctx, self.size, ui_settings, width, height);
            draw_vector_overlays(graphics, &ctx, ui_settings, self.size, width, height);
            draw_framerate(graphics, &ctx, self.size, ui_settings, width, height);
        });

        // Take these fields rather than cloning them; the caller only needs
        // `textures_delta` from the returned FullOutput.
        self.egui_state.handle_platform_output(
            &graphics.window,
            std::mem::take(&mut full_output.platform_output),
        );

        let tris = self.egui_state.egui_ctx().tessellate(
            std::mem::take(&mut full_output.shapes),
            self.egui_state.egui_ctx().pixels_per_point(),
        );

        // Drain rather than iterate by reference: egui panics on `Drop` if a
        // `TexturesDelta` still holds unapplied deltas.
        for (id, image_deltas) in full_output.textures_delta.set.drain() {
            for image_delta in &image_deltas {
                self.egui_renderer
                    .update_texture(device, queue, id, image_delta);
            }
        }

        self.egui_renderer
            .update_buffers(device, queue, encoder, &tris, &screen_descriptor);

        (full_output, tris, screen_descriptor, resize_required)
    }
}

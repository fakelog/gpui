//! An embedded, interactive GPUI view consumed by a separate host GPU pass.
//! The test platform drives real layout, hit testing, text and frame callbacks;
//! it never creates a native window.

use super::{BgraPixels, OffscreenRenderTarget, WgpuOffscreenRenderer};
use crate::{CosmicTextSystem, WgpuContext};
use anyhow::{Context as _, Result};
use gpui::{
    AppContext as _, BgraImage, Context, DevicePixels, InteractiveElement as _, IntoElement,
    Modifiers, ParentElement as _, PlatformAtlas, PlatformHeadlessRenderer, Render, Scene, Size,
    StatefulInteractiveElement as _, Styled as _, TestAppContext, VisualTestContext, Window,
    WindowBackgroundAppearance, div, point, px, rgb, size, white,
};
use std::{
    borrow::Cow,
    cell::{Cell, RefCell},
    rc::Rc,
    sync::Arc,
};

const WIDTH: u32 = 480;
const HEIGHT: u32 = 240;
const IBM_PLEX: &[u8] =
    include_bytes!("../../../../assets/fonts/ibm-plex-sans/IBMPlexSans-Regular.ttf");

struct TogglePanel {
    active: bool,
}

impl Render for TogglePanel {
    fn render(&mut self, _: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        div().size_full().relative().child(
            div()
                .absolute()
                .left(px(12.))
                .top(px(12.))
                .w(px(210.))
                .h(px(96.))
                .bg(gpui::rgba(0xff000080))
                .flex()
                .items_center()
                .justify_center()
                .child(
                    div()
                        .id("toggle")
                        .w(px(128.))
                        .h(px(48.))
                        .flex()
                        .items_center()
                        .justify_center()
                        .bg(if self.active {
                            rgb(0xffa000)
                        } else {
                            rgb(0x008000)
                        })
                        .font_family("IBM Plex Sans")
                        .text_size(px(22.))
                        .text_color(white())
                        .on_click(cx.listener(|this, _, _, cx| {
                            this.active = !this.active;
                            cx.notify();
                        }))
                        .child(if self.active { "ON" } else { "OFF" }),
                ),
        )
    }
}

// The consumer deliberately owns its textures and its render pipeline. The
// offscreen renderer only sees the scene and the texture into which it draws.
struct Host {
    context: WgpuContext,
    ui: OffscreenRenderTarget,
    output: OffscreenRenderTarget,
    pipeline: wgpu::RenderPipeline,
    bind_group: wgpu::BindGroup,
    frames: Cell<usize>,
}

impl Host {
    fn new(context: WgpuContext, format: wgpu::TextureFormat) -> Self {
        let device = &context.device;
        let allocate = |label, format, usage| {
            let texture = device.create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size: wgpu::Extent3d {
                    width: WIDTH,
                    height: HEIGHT,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage,
                view_formats: &[],
                texture_binding_view_dimension: None,
            });
            let view = texture.create_view(&Default::default());
            OffscreenRenderTarget { texture, view }
        };
        let ui = allocate(
            "UI texture owned by host",
            format,
            wgpu::TextureUsages::RENDER_ATTACHMENT
                | wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::COPY_SRC,
        );
        let output = allocate(
            "host output",
            wgpu::TextureFormat::Rgba8Unorm,
            wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        );
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("host compositing shader"),
            source: wgpu::ShaderSource::Wgsl(
                r#"
                @group(0) @binding(0) var ui: texture_2d<f32>;

                @vertex
                fn vs(@builtin(vertex_index) index: u32) -> @builtin(position) vec4f {
                    let positions = array(vec2f(-1., -1.), vec2f(3., -1.), vec2f(-1., 3.));
                    return vec4f(positions[index], 0., 1.);
                }

                @fragment
                fn fs(@builtin(position) position: vec4f) -> @location(0) vec4f {
                    return textureLoad(ui, vec2i(position.xy), 0);
                }
                "#
                .into(),
            ),
        });
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("host compositing pipeline"),
            layout: None,
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs"),
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: wgpu::TextureFormat::Rgba8Unorm,
                    blend: Some(wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: Default::default(),
            depth_stencil: None,
            multisample: Default::default(),
            multiview_mask: None,
            cache: None,
        });
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("host's UI input"),
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(&ui.view),
            }],
        });

        Self {
            context,
            ui,
            output,
            pipeline,
            bind_group,
            frames: Cell::new(0),
        }
    }

    fn composite(&self) -> Result<()> {
        // No CPU readback or wait between GPUI's submission and this pass:
        // both use the host's GPU queue.
        let mut encoder = self
            .context
            .device
            .create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("host pass after GPUI"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &self.output.view,
                    resolve_target: None,
                    depth_slice: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color {
                            r: 0.,
                            g: 0.,
                            b: 1.,
                            a: 1.,
                        }),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                ..Default::default()
            });
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &self.bind_group, &[]);
            pass.draw(0..3, 0..1);
        }
        self.context
            .queue
            .submit([encoder.finish()])
            .context("host composition submission failed")?;
        Ok(())
    }
}

struct EmbeddedRenderer {
    renderer: Rc<RefCell<WgpuOffscreenRenderer>>,
    host: Rc<Host>,
}

impl EmbeddedRenderer {
    fn draw(&mut self, scene: &Scene, size: Size<DevicePixels>) -> Result<()> {
        anyhow::ensure!(
            size == self.host.ui.size(),
            "unexpected embedded window dimensions: {size:?}"
        );
        self.renderer
            .borrow_mut()
            .render_to_texture(scene, &self.host.ui.texture)?;
        self.host.composite()?;
        Ok(())
    }
}

impl PlatformHeadlessRenderer for EmbeddedRenderer {
    fn render_scene(&mut self, scene: &Scene, size: Size<DevicePixels>) -> Result<()> {
        self.draw(scene, size)?;
        self.host.frames.set(self.host.frames.get() + 1);
        Ok(())
    }

    fn render_scene_to_image(
        &mut self,
        scene: &Scene,
        size: Size<DevicePixels>,
    ) -> Result<BgraImage> {
        self.draw(scene, size)?;

        // Only the assertion/capture path reads pixels back. The normal frame
        // path above ends with GPU submission to the independent consumer.
        let mut renderer = self.renderer.borrow_mut();
        let output = renderer.core.read_render_target(&self.host.output)?;
        renderer.check_gpu_errors()?;
        BgraImage::from_bgra(output.width, output.height, output.bytes)
    }

    fn sprite_atlas(&self) -> Rc<dyn PlatformAtlas> {
        self.renderer.borrow().sprite_atlas().clone()
    }
}

fn pixel(bytes: &[u8], x: usize, y: usize) -> [u8; 4] {
    // Scale factor is fixed to the test platform's 2x device pixels.
    let offset = (y * 2 * WIDTH as usize + x * 2) * 4;
    bytes[offset..offset + 4].try_into().unwrap()
}

#[track_caller]
fn assert_pixel(actual: [u8; 4], expected: [u8; 4]) {
    assert!(
        actual.iter().zip(expected).all(|(a, e)| a.abs_diff(e) <= 2),
        "pixel {actual:?}, expected {expected:?}"
    );
}

fn white_text_pixels(bytes: &[u8]) -> usize {
    // Count opaque white glyph interiors inside the button, not its edges.
    (42 * 2..78 * 2)
        .flat_map(|y| {
            (70 * 2..166 * 2).map(move |x| {
                let start = (y * WIDTH as usize + x) * 4;
                &bytes[start..start + 4]
            })
        })
        .filter(|p| p.iter().all(|channel| *channel >= 240))
        .count()
}

#[test]
fn offscreen_widget_scene_composites_and_responds_to_click() -> Result<()> {
    let renderer = Rc::new(RefCell::new(WgpuOffscreenRenderer::new()?));
    let host = Rc::new({
        let renderer = renderer.borrow();
        Host::new(renderer.context().clone(), renderer.target_format())
    });
    let mut cx = TestAppContext::builder()
        .with_text_system(Arc::new(CosmicTextSystem::new_without_system_fonts(
            "IBM Plex Sans",
        )))
        .with_renderer_factory({
            let host = host.clone();
            let renderer = renderer.clone();
            let created = Cell::new(false);
            move || {
                anyhow::ensure!(!created.replace(true), "only one host window expected");
                Ok(Some(Box::new(EmbeddedRenderer {
                    renderer: renderer.clone(),
                    host: host.clone(),
                })))
            }
        })
        .build();
    cx.text_system().add_fonts(vec![Cow::Borrowed(IBM_PLEX)])?;

    let window = cx.open_window(size(px(240.), px(120.)), |window, _| {
        window.set_background_appearance(WindowBackgroundAppearance::Transparent);
        TogglePanel { active: false }
    });
    let view = window.entity(&cx)?;
    let mut input = VisualTestContext::from_window(window.into(), &cx);

    cx.run_until_parked();
    input.platform_window().force_frame();
    let frames_before_click = host.frames.get();
    assert!(
        frames_before_click > 0,
        "GPUI did not submit its initial frame"
    );

    // Inspect the already-submitted host textures without requesting a
    // screenshot render of the GPUI scene. Only these assertions read back.
    let capture = || -> Result<(BgraPixels, BgraPixels)> {
        let mut renderer = renderer.borrow_mut();
        let raw = renderer.core.read_render_target(&host.ui)?;
        let composited = renderer.core.read_render_target(&host.output)?;
        renderer.check_gpu_errors()?;
        Ok((raw, composited))
    };
    let (raw, before) = capture()?;
    assert_eq!((before.width, before.height), (WIDTH, HEIGHT));
    assert_pixel(pixel(&raw.bytes, 2, 2), [0, 0, 0, 0]);
    assert_pixel(pixel(&raw.bytes, 20, 20), [0, 0, 128, 128]);
    // Blue host background remains visible through the transparent UI texture.
    assert_pixel(pixel(&before.bytes, 2, 2), [255, 0, 0, 255]);
    assert_pixel(pixel(&before.bytes, 20, 20), [127, 0, 128, 255]);
    assert_pixel(pixel(&before.bytes, 58, 42), [0, 128, 0, 255]);
    assert!(
        white_text_pixels(&before.bytes) > 30,
        "OFF glyphs were not drawn"
    );

    input.simulate_click(point(px(117.), px(60.)), Modifiers::default());
    cx.run_until_parked();
    assert!(cx.read_entity(&view, |panel, _| panel.active));
    input.platform_window().simulate_scheduled_frame();
    assert!(
        host.frames.get() > frames_before_click,
        "click did not submit an updated frame"
    );
    let (_, after) = capture()?;
    assert_pixel(pixel(&after.bytes, 2, 2), [255, 0, 0, 255]);
    assert_pixel(pixel(&after.bytes, 20, 20), [127, 0, 128, 255]);
    assert_pixel(pixel(&after.bytes, 58, 42), [0, 160, 255, 255]);
    assert!(
        white_text_pixels(&after.bytes) > 30,
        "ON glyphs were not drawn"
    );
    assert_ne!(
        white_text_pixels(&before.bytes),
        white_text_pixels(&after.bytes),
        "changing the label did not update glyph pixels"
    );

    cx.update_window(window.into(), |_, window, _| window.remove_window())?;
    cx.quit();
    cx.run_until_parked();
    Ok(())
}

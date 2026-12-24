//! Linux EGL interop proof: a WGPU GL texture exported as an EGLImage and
//! consumed in a separate native GLES context on the same EGL display.
//! This is not a Vulkan DMA-BUF export and uses no CPU pixel staging.

use super::WgpuOffscreenRenderer;
use crate::WgpuContext;
use anyhow::{Context as _, Result};
use glow::HasContext as _;
use gpui::{BorderStyle, Bounds, ContentMask, Corners, Edges, Hsla, Quad, Scene};
use khronos_egl as egl;
use std::ffi::c_void;
use wgpu::hal::{api::Gles, gles::TextureInner};

const WIDTH: u32 = 32;
const HEIGHT: u32 = 16;

type Egl = egl::DynamicInstance<egl::EGL1_5>;

/// Holds only the host's EGL objects. WGPU owns and initializes the shared
/// display, and its renderer outlives this host.
struct HostContext<'a> {
    egl: &'a Egl,
    display: egl::Display,
    context: egl::Context,
    surface: egl::Surface,
    producer_api: egl::Enum,
}

impl HostContext<'_> {
    fn make_current(&self) -> Result<()> {
        self.egl.bind_api(egl::OPENGL_ES_API)?;
        self.egl.make_current(
            self.display,
            Some(self.surface),
            Some(self.surface),
            Some(self.context),
        )?;
        Ok(())
    }

    fn unbind(&self, producer_api: egl::Enum) -> Result<()> {
        self.egl.make_current(self.display, None, None, None)?;
        self.egl.bind_api(producer_api)?;
        Ok(())
    }
}

impl Drop for HostContext<'_> {
    fn drop(&mut self) {
        // EGL objects belong to this host and are destroyed before WGPU's
        // context/display. Unbind only the context that we created.
        if self.egl.get_current_context() == Some(self.context) {
            let _ = self.egl.make_current(self.display, None, None, None);
        }
        let _ = self.egl.destroy_surface(self.display, self.surface);
        let _ = self.egl.destroy_context(self.display, self.context);
        let _ = self.egl.bind_api(self.producer_api);
    }
}

/// EGLImage lifetime is independent of either sibling texture's lifetime.
/// This guard is declared before the consumer context, so the consumer
/// is torn down before its image if an assertion fails.
struct SharedImage<'a> {
    egl: &'a Egl,
    display: egl::Display,
    image: egl::Image,
}

impl Drop for SharedImage<'_> {
    fn drop(&mut self) {
        let _ = self.egl.destroy_image(self.display, self.image);
    }
}

fn make_host(egl: &Egl, display: egl::Display, producer_api: egl::Enum) -> Result<HostContext<'_>> {
    let config = egl
        .choose_first_config(
            display,
            &[
                egl::SURFACE_TYPE,
                egl::PBUFFER_BIT,
                egl::RENDERABLE_TYPE,
                egl::OPENGL_ES3_BIT,
                egl::RED_SIZE,
                8,
                egl::GREEN_SIZE,
                8,
                egl::BLUE_SIZE,
                8,
                egl::ALPHA_SIZE,
                8,
                egl::NONE,
            ],
        )?
        .context("no EGL GLES3 pbuffer config")?;
    egl.bind_api(egl::OPENGL_ES_API)?;
    let context = egl.create_context(
        display,
        config,
        None, // Independent GLES context, not a shared GL object namespace.
        &[egl::CONTEXT_CLIENT_VERSION, 3, egl::NONE],
    )?;
    let surface = match egl.create_pbuffer_surface(
        display,
        config,
        &[
            egl::WIDTH,
            WIDTH as i32,
            egl::HEIGHT,
            HEIGHT as i32,
            egl::NONE,
        ],
    ) {
        Ok(surface) => surface,
        Err(error) => {
            egl.destroy_context(display, context)?;
            return Err(error.into());
        }
    };
    Ok(HostContext {
        egl,
        display,
        context,
        surface,
        producer_api,
    })
}

fn quad(x: f32, width: f32, color: Hsla) -> Quad {
    let bounds = Bounds {
        origin: gpui::Point {
            x: x.into(),
            y: 0.0.into(),
        },
        size: gpui::Size {
            width: width.into(),
            height: (HEIGHT as f32).into(),
        },
    };
    Quad {
        order: 0,
        border_style: BorderStyle::Solid,
        bounds,
        content_mask: ContentMask { bounds },
        background: color.into(),
        border_color: color,
        corner_radii: Corners::default(),
        border_widths: Edges::default(),
    }
}

fn scene(color: Hsla) -> Scene {
    let mut scene = Scene::default();
    scene.insert_primitive(quad(0., 8., color));
    scene.insert_primitive(quad(8., 8., gpui::green().opacity(0.5)));
    scene.finish();
    scene
}

/// Create a display-local EGL fence in WGPU's currently locked GL context.
/// No WGPU methods may be called while its HAL context lock is held.
fn producer_fence(context: &WgpuContext, egl: &Egl, display: egl::Display) -> Result<egl::Sync> {
    // SAFETY: we only borrow the correct Gles device and maintain the
    // adapter context lock for native GL operations. WGPU owns the device.
    let hal = unsafe { context.device.as_hal::<Gles>() }.context("not a GL device")?;
    let gl = hal.context().lock();
    // SAFETY: this display belongs to the currently locked context, and
    // the fence has no external attributes. Flush submits the fence.
    let sync = unsafe { egl.create_sync(display, egl::SYNC_FENCE as _, &[egl::ATTRIB_NONE])? };
    unsafe { gl.flush() };
    Ok(sync)
}

fn wait_back_on_producer(
    context: &WgpuContext,
    egl: &Egl,
    display: egl::Display,
    sync: egl::Sync,
) -> Result<()> {
    // SAFETY: same live device as producer_fence. The lock makes its EGL
    // context current; no WGPU calls while the lock is held.
    let hal = unsafe { context.device.as_hal::<Gles>() }.context("not a GL device")?;
    let _gl = hal.context().lock();
    egl.wait_sync(display, sync, 0)?;
    // SAFETY: sync belongs to the same EGL display and the server wait
    // retains it until completion.
    unsafe { egl.destroy_sync(display, sync)? };
    Ok(())
}

fn compile_program(gl: &glow::Context) -> Result<glow::Program> {
    // SAFETY: the caller holds the current GLES host context; objects are
    // allocated, compiled and destroyed in that context.
    unsafe {
        let program = gl.create_program().map_err(anyhow::Error::msg)?;
        let sources = [
            (
                glow::VERTEX_SHADER,
                r#"#version 300 es
            void main() {
                vec2 p[3] = vec2[3](vec2(-1., -1.), vec2(3., -1.), vec2(-1., 3.));
                gl_Position = vec4(p[gl_VertexID], 0., 1.);
            }"#,
            ),
            (
                glow::FRAGMENT_SHADER,
                r#"#version 300 es
            precision highp float;
            uniform sampler2D ui;
            out vec4 color;
            void main() {
                color = texelFetch(ui, ivec2(gl_FragCoord.xy), 0);
            }"#,
            ),
        ];
        for (kind, source) in sources {
            let shader = gl.create_shader(kind).map_err(anyhow::Error::msg)?;
            gl.shader_source(shader, source);
            gl.compile_shader(shader);
            anyhow::ensure!(
                gl.get_shader_compile_status(shader),
                "{}",
                gl.get_shader_info_log(shader)
            );
            gl.attach_shader(program, shader);
            gl.delete_shader(shader);
        }
        gl.link_program(program);
        anyhow::ensure!(
            gl.get_program_link_status(program),
            "{}",
            gl.get_program_info_log(program)
        );
        Ok(program)
    }
}

fn new_output(gl: &glow::Context) -> Result<(glow::Texture, glow::Framebuffer)> {
    // SAFETY: current GLES host context, and texture storage is sized to
    // the render target. The caller retains both GL names.
    unsafe {
        let texture = gl.create_texture().map_err(anyhow::Error::msg)?;
        gl.bind_texture(glow::TEXTURE_2D, Some(texture));
        gl.tex_storage_2d(
            glow::TEXTURE_2D,
            1,
            glow::RGBA8,
            WIDTH as i32,
            HEIGHT as i32,
        );
        let fbo = gl.create_framebuffer().map_err(anyhow::Error::msg)?;
        gl.bind_framebuffer(glow::FRAMEBUFFER, Some(fbo));
        gl.framebuffer_texture_2d(
            glow::FRAMEBUFFER,
            glow::COLOR_ATTACHMENT0,
            glow::TEXTURE_2D,
            Some(texture),
            0,
        );
        anyhow::ensure!(
            gl.check_framebuffer_status(glow::FRAMEBUFFER) == glow::FRAMEBUFFER_COMPLETE,
            "host FBO incomplete"
        );
        Ok((texture, fbo))
    }
}

fn composite(
    gl: &glow::Context,
    host: &HostContext,
    producer: egl::Sync,
    texture: glow::Texture,
    program: glow::Program,
    vao: glow::VertexArray,
    output: glow::Framebuffer,
) -> Result<egl::Sync> {
    host.egl.wait_sync(host.display, producer, 0)?;
    // SAFETY: all handles belong to the current host context, and the
    // producer fence belongs to the same display. No pixel readback here.
    unsafe {
        host.egl.destroy_sync(host.display, producer)?;
        gl.bind_framebuffer(glow::FRAMEBUFFER, Some(output));
        gl.viewport(0, 0, WIDTH as i32, HEIGHT as i32);
        gl.clear_color(0., 0., 1., 1.);
        gl.clear(glow::COLOR_BUFFER_BIT);
        gl.enable(glow::BLEND);
        gl.blend_func(glow::ONE, glow::ONE_MINUS_SRC_ALPHA);
        gl.use_program(Some(program));
        gl.active_texture(glow::TEXTURE0);
        gl.bind_texture(glow::TEXTURE_2D, Some(texture));
        let location = gl
            .get_uniform_location(program, "ui")
            .context("host sampler missing")?;
        gl.uniform_1_i32(Some(&location), 0);
        gl.bind_vertex_array(Some(vao));
        gl.draw_arrays(glow::TRIANGLES, 0, 3);
        anyhow::ensure!(gl.get_error() == glow::NO_ERROR, "host draw failed");
        let sync = host
            .egl
            .create_sync(host.display, egl::SYNC_FENCE as _, &[egl::ATTRIB_NONE])?;
        gl.flush();
        Ok(sync)
    }
}

fn read_pixel(gl: &glow::Context, fbo: glow::Framebuffer, x: i32) -> [u8; 4] {
    let mut result = [0; 4];
    // SAFETY: the GLES context is current, FBO is a valid RGBA8 target and
    // we provide four bytes for one RGBA/UNSIGNED_BYTE pixel.
    unsafe {
        gl.bind_framebuffer(glow::FRAMEBUFFER, Some(fbo));
        gl.read_pixels(
            x,
            8,
            1,
            1,
            glow::RGBA,
            glow::UNSIGNED_BYTE,
            glow::PixelPackData::Slice(Some(&mut result)),
        );
    }
    result
}

#[track_caller]
fn assert_pixel(actual: [u8; 4], expected: [u8; 4]) {
    assert!(
        actual.iter().zip(expected).all(|(a, e)| a.abs_diff(e) <= 2),
        "pixel {actual:?}, expected {expected:?}"
    );
}

#[test]
#[ignore = "requires EGL 1.5 and GL texture/EGLImage support; run explicitly on Linux"]
fn offscreen_gl_texture_is_consumed_by_native_gles_via_egl_image() -> Result<()> {
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
        backends: wgpu::Backends::GL,
        flags: Default::default(),
        backend_options: Default::default(),
        memory_budget_thresholds: Default::default(),
        display: None,
    });
    let (context, _) = WgpuContext::create_headless_with_instance(instance)?;
    let mut renderer =
        WgpuOffscreenRenderer::with_context(&context, wgpu::TextureFormat::Rgba8Unorm)?;
    let texture = context.device.create_texture(&wgpu::TextureDescriptor {
        label: Some("offscreen GL texture"),
        size: wgpu::Extent3d {
            width: WIDTH,
            height: HEIGHT,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: renderer.target_format(),
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
        texture_binding_view_dimension: None,
    });
    renderer.render_to_texture(&scene(gpui::red()), &texture)?;

    // SAFETY: load the native EGL 1.5 dispatch library. The context and
    // display obtained below stay alive in the WGPU context, which owns them.
    let egl = unsafe { Egl::load_required() }.context("EGL 1.5 is required")?;
    let (display, producer_api, image) = {
        // SAFETY: both HAL borrows are from this WGPU device. The texture is
        // a 2D texture created on that device and remains alive throughout.
        let hal = unsafe { context.device.as_hal::<Gles>() }.context("expected GL backend")?;
        let texture_hal = unsafe { texture.as_hal::<Gles>() }.context("expected GL texture")?;
        let TextureInner::Texture { raw, .. } = texture_hal.inner else {
            anyhow::bail!("offscreen target is not a GL texture");
        };
        let display = *hal
            .context()
            .raw_display()
            .context("WGPU has no EGL display")?;
        let gl = hal.context().lock();
        let producer_api = egl.query_api();
        let producer = egl
            .get_current_context()
            .context("WGPU EGL context is not current")?;
        // SAFETY: EGL_GL_TEXTURE_2D accepts a GL object name encoded as a
        // client buffer. This name belongs to the currently locked context.
        let buffer = unsafe { egl::ClientBuffer::from_ptr(raw.0.get() as usize as *mut c_void) };
        let image = egl.create_image(
            display,
            producer,
            egl::GL_TEXTURE_2D as _,
            buffer,
            &[egl::IMAGE_PRESERVED as _, egl::TRUE as _, egl::ATTRIB_NONE],
        )?;
        // The EGLImage and the original texture share storage. No copies.
        unsafe { gl.flush() };
        (display, producer_api, image)
    };
    let image = SharedImage {
        egl: &egl,
        display,
        image,
    };
    let first_fence = producer_fence(&context, &egl, display)?;
    let host = make_host(&egl, display, producer_api)?;
    host.make_current()?;
    // SAFETY: the current context is the host's GLES context, EGL proc
    // addresses are loaded from this display's implementation.
    let gl = unsafe {
        glow::Context::from_loader_function(|name| {
            egl.get_proc_address(name)
                .map_or(std::ptr::null(), |p| p as *const c_void)
        })
    };
    anyhow::ensure!(
        gl.supported_extensions().contains("GL_OES_EGL_image"),
        "GL_OES_EGL_image missing"
    );
    let import = egl
        .get_proc_address("glEGLImageTargetTexture2DOES")
        .context("missing EGLImage target entry point")?;
    type ImportImage = unsafe extern "system" fn(u32, *const c_void);
    // SAFETY: extension is advertised and the specified EGL proc name has
    // precisely the GL_OES_EGL_image signature above.
    let import: ImportImage = unsafe { std::mem::transmute(import) };
    // SAFETY: the GLES host context is current; the EGLImage is live on
    // this same display, and the extension binds it as a sibling texture.
    let (imported, vao) = unsafe {
        let imported = gl.create_texture().map_err(anyhow::Error::msg)?;
        gl.bind_texture(glow::TEXTURE_2D, Some(imported));
        import(glow::TEXTURE_2D, image.image.as_ptr());
        gl.tex_parameter_i32(
            glow::TEXTURE_2D,
            glow::TEXTURE_MIN_FILTER,
            glow::NEAREST as _,
        );
        gl.tex_parameter_i32(
            glow::TEXTURE_2D,
            glow::TEXTURE_MAG_FILTER,
            glow::NEAREST as _,
        );
        anyhow::ensure!(
            gl.get_error() == glow::NO_ERROR,
            "EGLImage texture import failed"
        );
        let vao = gl.create_vertex_array().map_err(anyhow::Error::msg)?;
        (imported, vao)
    };
    let program = compile_program(&gl)?;
    let first = new_output(&gl)?;
    let second = new_output(&gl)?;
    let release = composite(&gl, &host, first_fence, imported, program, vao, first.1)?;
    host.unbind(producer_api)?;

    // Acquire again on the producer before repainting the same texture.
    wait_back_on_producer(&context, &egl, display, release)?;
    renderer.render_to_texture(&scene(gpui::rgb(0xffa000).into()), &texture)?;
    let second_fence = producer_fence(&context, &egl, display)?;
    host.make_current()?;
    let release = composite(&gl, &host, second_fence, imported, program, vao, second.1)?;
    // Both frames were composited on GLES before any CPU readback.
    // Collect observations, then release the GL/EGL resources before
    // asserting, so an intentionally broken test can exit cleanly.
    let first_pixels = [
        read_pixel(&gl, first.1, 4),
        read_pixel(&gl, first.1, 12),
        read_pixel(&gl, first.1, 24),
    ];
    let second_pixels = [
        read_pixel(&gl, second.1, 4),
        read_pixel(&gl, second.1, 12),
        read_pixel(&gl, second.1, 24),
    ];

    // SAFETY: cleanup only the host's GL resources in its current context.
    // The EGLImage sibling does not own the WGPU texture name.
    unsafe {
        gl.delete_vertex_array(vao);
        gl.delete_program(program);
        gl.delete_texture(imported);
        for (texture, fbo) in [first, second] {
            gl.delete_framebuffer(fbo);
            gl.delete_texture(texture);
        }
    }
    host.unbind(producer_api)?;
    wait_back_on_producer(&context, &egl, display, release)?;
    drop(host);
    drop(image);
    renderer.check_gpu_errors()?;
    assert_pixel(first_pixels[0], [255, 0, 0, 255]);
    assert_pixel(first_pixels[1], [0, 64, 127, 255]);
    assert_pixel(first_pixels[2], [0, 0, 255, 255]);
    assert_pixel(second_pixels[0], [255, 160, 0, 255]);
    assert_pixel(second_pixels[1], [0, 64, 127, 255]);
    assert_pixel(second_pixels[2], [0, 0, 255, 255]);
    Ok(())
}

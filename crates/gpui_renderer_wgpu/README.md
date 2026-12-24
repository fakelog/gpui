# gpui_renderer_wgpu

This renderer draws [GPUI](https://gpui.rs) scenes with [wgpu](https://wgpu.rs/).
The Linux and browser backends use it to render windows and canvases.
The `headless-renderer` feature also supports drawing to an offscreen texture
on native targets.

Applications normally use [gpui_platform](https://crates.io/crates/gpui_platform)
to select a backend rather than constructing the renderer directly.

[API reference](https://docs.rs/gpui_renderer_wgpu)

## Embedding on native targets

`WgpuOffscreenRenderer` draws into a texture allocated by the host. It does
not create a window, present a surface, or read pixels back to the CPU.

```rust
use gpui_renderer_wgpu::{WgpuOffscreenRenderer, wgpu};

fn main() -> anyhow::Result<()> {
    let mut renderer = WgpuOffscreenRenderer::new()?;
    let context = renderer.context().clone();
    let texture = context.device.create_texture(&wgpu::TextureDescriptor {
        label: Some("embedded GPUI"),
        size: wgpu::Extent3d {
            width: 640,
            height: 480,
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
    // For a real window, generate the scene with renderer.sprite_atlas().
    let scene = gpui::Scene::default();
    let submission = renderer.render_to_texture(&scene, &texture)?;
    // A host can submit further GPU rendering on context.queue without
    // waiting here. This example waits for the frame before exiting.
    context.device.poll(wgpu::PollType::Wait {
        submission_index: Some(submission),
        timeout: Some(std::time::Duration::from_secs(30)),
    })?;
    Ok(())
}
```

The target is cleared on each draw and contains sRGB-encoded color values in a
non-sRGB RGBA/BGRA format, with premultiplied alpha. The host can reuse the
texture or supply a different size next frame; the renderer owns its atlas and
intermediate resources, not the target. Use `with_context` to share an existing
GPUI WGPU context between renderers. Importing/exporting native GPU handles,
external synchronization, damage tracking and implementing an embedded
`PlatformWindow` are outside this API.

On Linux, the offscreen widget regression test exercises a real GPUI view
with text and a click handler on the test platform. A separate host GPU pass
samples and composites its texture; pixel reads are restricted to test
assertions. It does not require a native window or display server.

```sh
cargo test --locked -p gpui_renderer_wgpu --lib offscreen_widget_scene
```

An opt-in Linux EGL interop test illustrates a native consumer instead of
another WGPU render pass: with the WGPU GL backend, it creates an EGLImage
from the target texture, imports that image as a texture in an independent
GLES context on the same EGL display, and synchronizes both directions
with EGL fences. Two frames reuse the same image; the consumer frames are
read back only for final pixel assertions.

```sh
EGL_PLATFORM=surfaceless cargo test --locked -p gpui_renderer_wgpu --lib \
    offscreen_gl_texture_is_consumed -- --ignored --test-threads=1
```

This test needs EGL 1.5, GL texture image support and `GL_OES_EGL_image`.
It is deliberately opt-in, since not all drivers provide these features.
The host and producer remain on one EGL display; it does not prove Vulkan
DMA-BUF import/export or cross-device synchronization. Those require a
compatible DRM render device, modifiers and native fence support.

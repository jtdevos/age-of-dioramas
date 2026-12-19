"""GPU-lit 3D tabletop diorama renderer (``--style diorama3d``).

Renders the same heightfield scene the glTF/USDZ exporter builds
(:func:`aoe2previewz.export3d.build_diorama_scene`) offscreen with ModernGL:

1. **Shadow map**: depth from an orthographic sun camera, sampled with
   12-tap Poisson PCF for soft directional shadows.
2. **G-buffer**: view-space position and normal of the opaque geometry.
3. **SSAO**: 16-sample hemisphere ambient occlusion plus a depth-aware blur.
4. **Lit pass** (4x MSAA): sun and hemispheric sky light, shadows, AO,
   Blinn-Phong specular (glossy gold), and translucent water with ripple
   normals, Fresnel sky reflection, and sun glints.
5. **Tilt-shift** (NumPy/Pillow): depth-driven depth-of-field blur, so the
   near and far edges of the board go soft like a miniature photo.

The result is composited onto the same studio backdrop, drop shadow, player
badges, and title plaque as the 2.5D ``diorama`` style.

If no OpenGL 3.3 context can be created (no GPU, headless Linux without EGL,
``moderngl`` missing, or ``AOE2PREVIEWZ_NO_GPU=1``), this raises
:class:`Diorama3DUnavailable`. :func:`aoe2previewz.render.render_map` catches
that and falls back to the 2.5D diorama with a warning.
"""

from __future__ import annotations

import math
import os
import sys
from typing import TYPE_CHECKING, Any

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from aoe2previewz.models import MapGrid, RenderConfig, TerrainKind
from aoe2previewz.render.diorama import _draw_title_and_legend, _make_studio_backdrop
from aoe2previewz.render.palettes import load_font, player_color

if TYPE_CHECKING:  # export3d.mesh imports render.palettes, so import it lazily at runtime
    from aoe2previewz.export3d.mesh import DioramaScene, MeshPart

NO_GPU_ENV = "AOE2PREVIEWZ_NO_GPU"

# Scene constants mirrored from export3d.mesh.build_diorama_scene (span 10, elev scale 0.14).
_SPAN = 10.0
_ELEV_SCALE = 0.14
_SHADOW_SIZE = 4096
_FOV_Y = 22.0
_CAM_DIST = 30.0
_SUN_ELEVATION = 48.0

_WATER_IDS = {
    int(TerrainKind.WATER),
    int(TerrainKind.MED_WATER),
    int(TerrainKind.DEEP_WATER),
    int(TerrainKind.SHALLOW),
    int(TerrainKind.MANGROVE_SHALLOW),
}


class Diorama3DUnavailable(RuntimeError):
    """Raised when no usable OpenGL context is available for the 3D renderer."""


_CTX: Any = None


def _get_context() -> Any:
    """Create (once) and return a headless OpenGL 3.3+ ModernGL context."""
    global _CTX
    if os.environ.get(NO_GPU_ENV, "").strip() not in ("", "0"):
        raise Diorama3DUnavailable(f"disabled by {NO_GPU_ENV}")
    if _CTX is not None:
        return _CTX
    try:
        import moderngl
    except ImportError as exc:  # pragma: no cover - moderngl is a declared dependency
        raise Diorama3DUnavailable("moderngl is not installed") from exc

    attempts: list[dict[str, str]] = [{}]
    if sys.platform.startswith("linux"):
        attempts.append({"backend": "egl"})
    errors: list[str] = []
    for kwargs in attempts:
        try:
            _CTX = moderngl.create_standalone_context(require=330, **kwargs)
            return _CTX
        except Exception as exc:  # noqa: BLE001 - any backend failure means "no GPU"
            errors.append(f"{kwargs.get('backend', 'default')}: {exc}")
    raise Diorama3DUnavailable("no OpenGL 3.3 context (" + "; ".join(errors) + ")")


def gpu_available() -> bool:
    """True if the 3D renderer can create an OpenGL context on this machine."""
    try:
        _get_context()
    except Diorama3DUnavailable:
        return False
    return True


# --------------------------------------------------------------------------- math


def _normalize(v: np.ndarray) -> np.ndarray:
    return v / max(1e-9, float(np.linalg.norm(v)))


def _perspective(fovy_deg: float, aspect: float, near: float, far: float) -> np.ndarray:
    f = 1.0 / math.tan(math.radians(fovy_deg) / 2.0)
    m = np.zeros((4, 4), dtype=np.float64)
    m[0, 0] = f / aspect
    m[1, 1] = f
    m[2, 2] = (far + near) / (near - far)
    m[2, 3] = 2.0 * far * near / (near - far)
    m[3, 2] = -1.0
    return m


def _ortho(half: float, near: float, far: float) -> np.ndarray:
    m = np.eye(4, dtype=np.float64)
    m[0, 0] = 1.0 / half
    m[1, 1] = 1.0 / half
    m[2, 2] = -2.0 / (far - near)
    m[2, 3] = -(far + near) / (far - near)
    return m


def _look_at(eye: np.ndarray, target: np.ndarray, up: np.ndarray) -> np.ndarray:
    f = _normalize(target - eye)
    s = _normalize(np.cross(f, up))
    u = np.cross(s, f)
    m = np.eye(4, dtype=np.float64)
    m[0, :3], m[1, :3], m[2, :3] = s, u, -f
    m[0, 3] = -float(np.dot(s, eye))
    m[1, 3] = -float(np.dot(u, eye))
    m[2, 3] = float(np.dot(f, eye))
    return m


def _dir_from_angles(azimuth_deg: float, elevation_deg: float) -> np.ndarray:
    az, el = math.radians(azimuth_deg), math.radians(elevation_deg)
    return np.array([math.sin(az) * math.cos(el), math.sin(el), math.cos(az) * math.cos(el)])


def _gl(m: np.ndarray) -> bytes:
    """Row-major NumPy matrix -> column-major float32 bytes for GLSL."""
    return np.ascontiguousarray(m.T, dtype=np.float32).tobytes()


def _fit_projection(proj_view: np.ndarray, corners: np.ndarray, width: int, height: int) -> np.ndarray:
    """Scale/translate in NDC so the scene's bounding box fills the frame like the 2.5D diorama."""
    hom = np.c_[corners, np.ones(len(corners))] @ proj_view.T
    ndc = hom[:, :2] / hom[:, 3:4]
    (xmin, ymin), (xmax, ymax) = ndc.min(axis=0), ndc.max(axis=0)
    s = min(2.0 * 0.88 / max(1e-6, xmax - xmin), 2.0 * 0.80 / max(1e-6, ymax - ymin))
    tx = -s * (xmin + xmax) / 2.0
    ty = -s * (ymin + ymax) / 2.0 + 0.07  # nudge up to leave room for the title plaque
    fit = np.eye(4, dtype=np.float64)
    fit[0, 0] = fit[1, 1] = s
    fit[0, 3], fit[1, 3] = tx, ty
    return fit


# ------------------------------------------------------------------------ shaders

_FULLSCREEN_VS = """
#version 330
in vec2 in_vert;
out vec2 v_uv;
void main() { v_uv = in_vert * 0.5 + 0.5; gl_Position = vec4(in_vert, 0.0, 1.0); }
"""

_SHADOW_VS = """
#version 330
uniform mat4 u_light_vp;
in vec3 in_pos;
void main() { gl_Position = u_light_vp * vec4(in_pos, 1.0); }
"""

_SHADOW_FS = """
#version 330
void main() {}
"""

_GBUF_VS = """
#version 330
uniform mat4 u_view;
uniform mat4 u_proj;
in vec3 in_pos;
in vec3 in_norm;
out vec3 v_vpos;
out vec3 v_vnorm;
void main() {
    vec4 vp = u_view * vec4(in_pos, 1.0);
    v_vpos = vp.xyz;
    v_vnorm = mat3(u_view) * in_norm;
    gl_Position = u_proj * vp;
}
"""

_GBUF_FS = """
#version 330
in vec3 v_vpos;
in vec3 v_vnorm;
layout(location = 0) out vec4 o_pos;
layout(location = 1) out vec4 o_norm;
void main() {
    vec3 n = normalize(v_vnorm);
    if (dot(n, -v_vpos) < 0.0) n = -n;
    o_pos = vec4(v_vpos, 1.0);
    o_norm = vec4(n, 1.0);
}
"""

_SSAO_FS = """
#version 330
uniform sampler2D g_pos;
uniform sampler2D g_norm;
uniform mat4 u_proj;
uniform vec3 u_kernel[16];
uniform float u_radius;
in vec2 v_uv;
out float o_ao;
float hash(vec2 p) { return fract(sin(dot(p, vec2(12.9898, 78.233))) * 43758.5453); }
void main() {
    vec4 P4 = texture(g_pos, v_uv);
    if (P4.w < 0.5) { o_ao = 1.0; return; }
    vec3 P = P4.xyz;
    vec3 N = normalize(texture(g_norm, v_uv).xyz);
    float a = hash(gl_FragCoord.xy) * 6.2831853;
    vec3 rv = vec3(cos(a), sin(a), 0.0);
    vec3 T = normalize(rv - N * dot(rv, N));
    mat3 TBN = mat3(T, cross(N, T), N);
    float occ = 0.0;
    for (int i = 0; i < 16; ++i) {
        vec3 S = P + TBN * u_kernel[i] * u_radius;
        vec4 off = u_proj * vec4(S, 1.0);
        vec2 suv = off.xy / off.w * 0.5 + 0.5;
        if (suv.x < 0.0 || suv.x > 1.0 || suv.y < 0.0 || suv.y > 1.0) continue;
        vec4 sp = texture(g_pos, suv);
        if (sp.w < 0.5) continue;
        float range = smoothstep(0.0, 1.0, u_radius / max(1e-4, abs(P.z - sp.z)));
        occ += (sp.z >= S.z + 0.015 ? 1.0 : 0.0) * range;
    }
    o_ao = 1.0 - occ / 16.0;
}
"""

_AO_BLUR_FS = """
#version 330
uniform sampler2D u_ao;
uniform sampler2D g_pos;
in vec2 v_uv;
out float o_ao;
void main() {
    vec2 texel = 1.0 / vec2(textureSize(u_ao, 0));
    float zc = texture(g_pos, v_uv).z;
    float sum = 0.0, wsum = 0.0;
    for (int x = -2; x <= 2; ++x) {
        for (int y = -2; y <= 2; ++y) {
            vec2 uv = v_uv + vec2(x, y) * texel;
            float w = 1.0 / (1.0 + 40.0 * abs(texture(g_pos, uv).z - zc));
            sum += texture(u_ao, uv).r * w;
            wsum += w;
        }
    }
    o_ao = sum / max(wsum, 1e-4);
}
"""

_MAIN_VS = """
#version 330
uniform mat4 u_vp;
uniform mat4 u_light_vp;
in vec3 in_pos;
in vec3 in_norm;
in vec3 in_col;
out vec3 v_wpos;
out vec3 v_norm;
out vec3 v_col;
out vec4 v_lpos;
void main() {
    v_wpos = in_pos;
    v_norm = in_norm;
    v_col = in_col;
    v_lpos = u_light_vp * vec4(in_pos, 1.0);
    gl_Position = u_vp * vec4(in_pos, 1.0);
}
"""

_MAIN_FS = """
#version 330
uniform sampler2DShadow u_shadow;
uniform sampler2D u_ao;
uniform vec3 u_light_dir;
uniform vec3 u_eye;
uniform float u_rough;
uniform float u_metal;
uniform float u_opacity;
uniform int u_water;
uniform float u_shadow_texel;
in vec3 v_wpos;
in vec3 v_norm;
in vec3 v_col;
in vec4 v_lpos;
out vec4 o_col;

const vec2 POISSON[12] = vec2[](
    vec2(-0.326, -0.406), vec2(-0.840, -0.074), vec2(-0.696, 0.457), vec2(-0.203, 0.621),
    vec2(0.962, -0.195), vec2(0.473, -0.480), vec2(0.519, 0.767), vec2(0.185, -0.893),
    vec2(0.507, 0.064), vec2(0.896, 0.412), vec2(-0.322, -0.933), vec2(-0.792, -0.598)
);

float shadow_at(float ndl) {
    vec3 p = v_lpos.xyz / v_lpos.w * 0.5 + 0.5;
    if (p.z > 1.0 || p.x < 0.0 || p.x > 1.0 || p.y < 0.0 || p.y > 1.0) return 1.0;
    float bias = mix(0.0022, 0.0005, ndl);
    float s = 0.0;
    for (int i = 0; i < 12; ++i) {
        s += texture(u_shadow, vec3(p.xy + POISSON[i] * u_shadow_texel * 2.4, p.z - bias));
    }
    return s / 12.0;
}

vec3 aces(vec3 x) { return clamp((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14), 0.0, 1.0); }

void main() {
    vec3 N = normalize(v_norm);
    vec3 V = normalize(u_eye - v_wpos);
    if (dot(N, V) < 0.0) N = -N;
    if (u_water == 1) {
        float w1 = v_wpos.x * 7.0 + v_wpos.z * 4.3;
        float w2 = v_wpos.x * -3.1 + v_wpos.z * 8.7;
        N = normalize(N + vec3(0.06 * sin(w1) + 0.04 * sin(w2 * 1.3), 0.0, 0.05 * cos(w2) + 0.03 * cos(w1 * 1.7)));
    }
    vec3 albedo = pow(v_col, vec3(2.2));
    vec3 L = normalize(u_light_dir);
    float ndl = max(dot(N, L), 0.0);
    float sh = shadow_at(ndl);
    float ao = (u_water == 1) ? 1.0 : texelFetch(u_ao, ivec2(gl_FragCoord.xy), 0).r;

    vec3 sun = vec3(1.0, 0.94, 0.84) * 2.0;
    vec3 sky = vec3(0.50, 0.60, 0.78);
    vec3 ground = vec3(0.36, 0.31, 0.26);
    vec3 ambient = mix(ground, sky, N.y * 0.5 + 0.5) * 0.55;

    vec3 col = albedo * (sun * ndl * sh + ambient * ao) * (1.0 - u_metal * 0.55);

    vec3 H = normalize(L + V);
    float shininess = mix(8.0, 900.0, pow(1.0 - u_rough, 2.0));
    float spec = pow(max(dot(N, H), 0.0), shininess) * (shininess + 8.0) / 25.13;
    float fres = pow(1.0 - max(dot(N, V), 0.0), 5.0);
    vec3 F0 = mix(vec3(0.04), albedo, u_metal);
    col += sun * spec * (F0 + (1.0 - F0) * fres) * ndl * sh;

    float alpha = 1.0;
    if (u_water == 1) {
        vec3 R = reflect(-V, N);
        vec3 refl = mix(vec3(0.24, 0.38, 0.52), vec3(0.62, 0.74, 0.86), clamp(R.y, 0.0, 1.0));
        float fr = 0.04 + 0.96 * fres;
        col = mix(col, refl, fr * 0.7);
        alpha = mix(u_opacity, 1.0, fr);
    }
    col = pow(aces(col * 0.82), vec3(1.0 / 2.2));
    col = clamp(mix(vec3(dot(col, vec3(0.2126, 0.7152, 0.0722))), col, 1.18), 0.0, 1.0);  // ACES desaturates; restore pop
    o_col = vec4(col * alpha, alpha);  // premultiplied alpha
}
"""


def _ssao_kernel() -> np.ndarray:
    rng = np.random.default_rng(7)
    out = []
    for i in range(16):
        v = rng.uniform(-1.0, 1.0, 3)
        v[2] = abs(v[2])
        v = _normalize(v) * rng.uniform(0.0, 1.0)
        scale = 0.1 + 0.9 * (i / 16.0) ** 2
        out.append(v * scale)
    return np.asarray(out, dtype=np.float32)


# ---------------------------------------------------------------------- rendering


def _interleave(part: MeshPart) -> bytes:
    data = np.hstack([part.positions, part.normals, part.colors]).astype(np.float32)
    return np.ascontiguousarray(data).tobytes()


def _render_layers(
    scene: DioramaScene,
    width: int,
    height: int,
    yaw: float,
    pitch: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """GPU passes. Returns (premultiplied RGBA float [0,1], view depth (0 where empty), view-proj)."""
    import moderngl

    ctx = _get_context()
    owned: list[Any] = []

    def keep(obj: Any) -> Any:
        owned.append(obj)
        return obj

    try:
        bmin = np.asarray(scene.bounds_min, dtype=np.float64)
        bmax = np.asarray(scene.bounds_max, dtype=np.float64)
        center = (bmin + bmax) / 2.0
        corners = np.array([[x, y, z] for x in (bmin[0], bmax[0]) for y in (bmin[1], bmax[1]) for z in (bmin[2], bmax[2])])

        up = np.array([0.0, 1.0, 0.0])
        eye = center + _dir_from_angles(yaw, pitch) * _CAM_DIST
        view = _look_at(eye, center, up)
        proj = _perspective(_FOV_Y, width / height, _CAM_DIST - 16.0, _CAM_DIST + 16.0)
        proj = _fit_projection(proj @ view, corners, width, height) @ proj
        view_proj = proj @ view

        # Sun from the camera's upper-left, like the 2.5D diorama's NW light.
        light_dir = _dir_from_angles(yaw + 225.0, _SUN_ELEVATION)
        radius = float(np.linalg.norm(bmax - bmin)) / 2.0 + 0.3
        light_view = _look_at(center + light_dir * 20.0, center, up)
        light_vp = _ortho(radius, 1.0, 40.0) @ light_view

        opaque = [p for p in scene.parts if p.name != "Water"]
        water = [p for p in scene.parts if p.name == "Water"]
        buffers = {
            id(p): (keep(ctx.buffer(_interleave(p))), keep(ctx.buffer(p.indices.astype(np.uint32).tobytes())))
            for p in scene.parts
        }

        def vao(prog: Any, part: MeshPart, fmt: str, *attrs: str) -> Any:
            vbo, ibo = buffers[id(part)]
            return keep(ctx.vertex_array(prog, [(vbo, fmt, *attrs)], index_buffer=ibo, index_element_size=4))

        quad = keep(ctx.buffer(np.array([-1, -1, 1, -1, -1, 1, 1, 1], dtype="f4").tobytes()))

        def fullscreen(prog: Any) -> Any:
            return keep(ctx.vertex_array(prog, [(quad, "2f", "in_vert")]))

        ctx.enable(moderngl.DEPTH_TEST)
        ctx.disable(moderngl.CULL_FACE)
        ctx.disable(moderngl.BLEND)

        # 1. Shadow map
        shadow_tex = keep(ctx.depth_texture((_SHADOW_SIZE, _SHADOW_SIZE)))
        shadow_tex.compare_func = "<="
        shadow_tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
        shadow_tex.repeat_x = shadow_tex.repeat_y = False
        shadow_fbo = keep(ctx.framebuffer(depth_attachment=shadow_tex))
        shadow_prog = keep(ctx.program(vertex_shader=_SHADOW_VS, fragment_shader=_SHADOW_FS))
        shadow_prog["u_light_vp"].write(_gl(light_vp))
        shadow_fbo.use()
        ctx.viewport = (0, 0, _SHADOW_SIZE, _SHADOW_SIZE)
        shadow_fbo.clear(depth=1.0)
        for part in opaque:
            vao(shadow_prog, part, "3f 24x", "in_pos").render(moderngl.TRIANGLES)

        # 2. G-buffer (view-space position + normal) for SSAO and depth of field
        size = (width, height)
        g_pos = keep(ctx.texture(size, 4, dtype="f4"))
        g_norm = keep(ctx.texture(size, 4, dtype="f2"))
        for tex in (g_pos, g_norm):
            tex.filter = (moderngl.NEAREST, moderngl.NEAREST)
            tex.repeat_x = tex.repeat_y = False
        g_fbo = keep(ctx.framebuffer(color_attachments=[g_pos, g_norm], depth_attachment=keep(ctx.depth_renderbuffer(size))))
        g_prog = keep(ctx.program(vertex_shader=_GBUF_VS, fragment_shader=_GBUF_FS))
        g_prog["u_view"].write(_gl(view))
        g_prog["u_proj"].write(_gl(proj))
        g_fbo.use()
        ctx.viewport = (0, 0, width, height)
        g_fbo.clear(0.0, 0.0, 0.0, 0.0, depth=1.0)
        for part in opaque:
            vao(g_prog, part, "3f 3f 12x", "in_pos", "in_norm").render(moderngl.TRIANGLES)

        # 3. SSAO + depth-aware blur
        ctx.disable(moderngl.DEPTH_TEST)
        ao_raw = keep(ctx.texture(size, 1, dtype="f1"))
        ao_tex = keep(ctx.texture(size, 1, dtype="f1"))
        for tex in (ao_raw, ao_tex):
            tex.repeat_x = tex.repeat_y = False
        ssao_prog = keep(ctx.program(vertex_shader=_FULLSCREEN_VS, fragment_shader=_SSAO_FS))
        g_pos.use(0)
        g_norm.use(1)
        ssao_prog["g_pos"].value = 0
        ssao_prog["g_norm"].value = 1
        ssao_prog["u_proj"].write(_gl(proj))
        ssao_prog["u_kernel"].write(_ssao_kernel().tobytes())
        ssao_prog["u_radius"].value = 0.32
        raw_fbo = keep(ctx.framebuffer(color_attachments=[ao_raw]))
        raw_fbo.use()
        ctx.viewport = (0, 0, width, height)
        fullscreen(ssao_prog).render(moderngl.TRIANGLE_STRIP)

        blur_prog = keep(ctx.program(vertex_shader=_FULLSCREEN_VS, fragment_shader=_AO_BLUR_FS))
        ao_raw.use(2)
        blur_prog["u_ao"].value = 2
        blur_prog["g_pos"].value = 0
        ao_fbo = keep(ctx.framebuffer(color_attachments=[ao_tex]))
        ao_fbo.use()
        ctx.viewport = (0, 0, width, height)
        fullscreen(blur_prog).render(moderngl.TRIANGLE_STRIP)

        # 4. Lit pass with MSAA
        samples = max(0, min(4, int(ctx.max_samples)))
        ms_color = keep(ctx.renderbuffer(size, 4, samples=samples))
        ms_depth = keep(ctx.depth_renderbuffer(size, samples=samples))
        ms_fbo = keep(ctx.framebuffer(color_attachments=[ms_color], depth_attachment=ms_depth))
        main_prog = keep(ctx.program(vertex_shader=_MAIN_VS, fragment_shader=_MAIN_FS))
        main_prog["u_vp"].write(_gl(view_proj))
        main_prog["u_light_vp"].write(_gl(light_vp))
        main_prog["u_light_dir"].value = tuple(float(v) for v in light_dir)
        main_prog["u_eye"].value = tuple(float(v) for v in eye)
        main_prog["u_shadow_texel"].value = 1.0 / _SHADOW_SIZE
        shadow_tex.use(3)
        ao_tex.use(4)
        main_prog["u_shadow"].value = 3
        main_prog["u_ao"].value = 4

        ms_fbo.use()
        ctx.viewport = (0, 0, width, height)
        ms_fbo.clear(0.0, 0.0, 0.0, 0.0, depth=1.0)
        ctx.enable(moderngl.DEPTH_TEST)

        def draw(part: MeshPart, is_water: bool) -> None:
            main_prog["u_rough"].value = float(part.roughness)
            main_prog["u_metal"].value = float(part.metallic)
            main_prog["u_opacity"].value = float(part.opacity)
            main_prog["u_water"].value = 1 if is_water else 0
            vao(main_prog, part, "3f 3f 3f", "in_pos", "in_norm", "in_col").render(moderngl.TRIANGLES)

        for part in opaque:
            draw(part, False)
        if water:
            ctx.enable(moderngl.BLEND)
            ctx.blend_func = moderngl.ONE, moderngl.ONE_MINUS_SRC_ALPHA
            ms_fbo.depth_mask = False
            for part in water:
                draw(part, True)
            ms_fbo.depth_mask = True
            ctx.disable(moderngl.BLEND)

        resolved = keep(ctx.texture(size, 4))
        resolve_fbo = keep(ctx.framebuffer(color_attachments=[resolved]))
        ctx.copy_framebuffer(resolve_fbo, ms_fbo)

        rgba = np.frombuffer(resolved.read(), dtype=np.uint8).reshape(height, width, 4)
        rgba = np.flipud(rgba).astype(np.float32) / 255.0
        pos = np.frombuffer(g_pos.read(), dtype=np.float32).reshape(height, width, 4)
        pos = np.flipud(pos)
        depth = np.where(pos[..., 3] > 0.5, -pos[..., 2], 0.0).astype(np.float32)
        return rgba, depth, view_proj
    finally:
        for obj in reversed(owned):
            try:
                obj.release()
            except Exception:  # noqa: BLE001 - best-effort GPU cleanup
                pass


def _tilt_shift(rgba: np.ndarray, depth: np.ndarray, width: int) -> np.ndarray:
    """Depth-driven depth of field: sharp mid-board band, soft near and far edges."""
    h = rgba.shape[0]
    geom = depth > 0.0
    if not geom.any():
        return rgba
    d_near, d_far = np.percentile(depth[geom], [1, 99])
    d_focus = (d_near + d_far) / 2.0
    half_range = max(1e-4, (d_far - d_near) / 2.0)
    band = 0.22
    coc_geom = np.clip((np.abs(depth - d_focus) / half_range - band) / (1.0 - band), 0.0, 1.0) ** 1.15

    # Empty pixels take a screen-row estimate so blurred silhouettes feather naturally.
    rows = np.linspace(-1.0, 1.0, h, dtype=np.float32)[:, None]
    coc_rows = np.clip((np.abs(rows - 0.06) - 0.25) / 0.55, 0.0, 1.0) * np.ones_like(depth)
    coc = np.where(geom, coc_geom, coc_rows).astype(np.float32)
    coc_img = Image.fromarray((coc * 255).astype(np.uint8), mode="L").filter(ImageFilter.GaussianBlur(radius=6))
    coc = np.asarray(coc_img, dtype=np.float32) / 255.0

    max_r = 0.0042 * width
    src = Image.fromarray((np.clip(rgba, 0.0, 1.0) * 255).astype(np.uint8), mode="RGBA")
    # Premultiplied RGBA blurs cleanly across the transparent silhouette edge.
    l1 = np.asarray(src.filter(ImageFilter.GaussianBlur(radius=max_r * 0.4)), dtype=np.float32) / 255.0
    l2 = np.asarray(src.filter(ImageFilter.GaussianBlur(radius=max_r)), dtype=np.float32) / 255.0
    t = (coc * 2.0)[..., None]
    low = rgba * (1.0 - np.clip(t, 0.0, 1.0)) + l1 * np.clip(t, 0.0, 1.0)
    high = l1 * (1.0 - np.clip(t - 1.0, 0.0, 1.0)) + l2 * np.clip(t - 1.0, 0.0, 1.0)
    return np.where(t <= 1.0, low, high)


def _project_to_screen(view_proj: np.ndarray, point: tuple[float, float, float], width: int, height: int) -> tuple[float, float]:
    clip = view_proj @ np.array([point[0], point[1], point[2], 1.0])
    ndc = clip[:3] / clip[3]
    return (ndc[0] * 0.5 + 0.5) * width, (1.0 - (ndc[1] * 0.5 + 0.5)) * height


def _draw_player_badges(
    canvas: Image.Image,
    grid: MapGrid,
    view_proj: np.ndarray,
    height_grid: np.ndarray | None = None,
) -> None:
    from aoe2previewz.export3d.mesh import sample_height_grid

    overlay = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    font = load_font(13, serif=False, bold=True)
    w, h = canvas.size
    for ps in grid.player_starts:
        ix = max(0, min(grid.size - 1, int(round(ps.x))))
        iy = max(0, min(grid.size - 1, int(round(ps.y))))
        if int(grid.terrain[iy, ix]) in _WATER_IDS:
            wy = 0.0
        elif height_grid is not None:
            wy = sample_height_grid(height_grid, ps.x, ps.y, grid.size)
        else:
            wy = float(grid.elevation[iy, ix]) * _ELEV_SCALE
        wx = (ps.x / float(grid.size) - 0.5) * _SPAN
        wz = (ps.y / float(grid.size) - 0.5) * _SPAN
        sx, sy = _project_to_screen(view_proj, (wx, wy + 0.42, wz), w, h)
        pcol = player_color(ps.player_id)
        draw.rounded_rectangle([sx - 16, sy - 10, sx + 16, sy + 10], radius=8, fill=(18, 22, 28, 225), outline=(*pcol, 255), width=2)
        draw.text((sx - 8, sy - 7), f"P{ps.player_id}", fill=(246, 246, 248, 255), font=font)
    canvas.paste(overlay, (0, 0), overlay)


def render_diorama3d(
    grid: MapGrid,
    config: RenderConfig,
    *,
    scene: DioramaScene | None = None,
) -> Image.Image:
    """Render a GPU-lit 3D diorama preview. Raises :class:`Diorama3DUnavailable` without a GPU."""
    width, height = int(config.width), int(config.height)
    _get_context()  # fail fast, before building the scene
    if scene is None:
        from aoe2previewz.export3d.mesh import build_diorama_scene

        scene = build_diorama_scene(grid, resolution=grid.size, include_resources=config.show_resources)
    pitch = float(np.clip(config.camera_pitch, 5.0, 89.0))
    rgba, depth, view_proj = _render_layers(scene, width, height, float(config.camera_yaw) % 360.0, pitch)
    rgba = _tilt_shift(rgba, depth, width)

    # Studio backdrop + soft contact shadow under the floating board, then the premultiplied render.
    canvas = _make_studio_backdrop(width, height).astype(np.float32)
    alpha = Image.fromarray((np.clip(rgba[..., 3], 0.0, 1.0) * 255).astype(np.uint8), mode="L")
    offset = Image.new("L", alpha.size, 0)
    offset.paste(alpha, (0, int(height * 0.022)))
    shadow = np.asarray(offset.filter(ImageFilter.GaussianBlur(radius=width * 0.016)), dtype=np.float32) / 255.0
    canvas *= (1.0 - 0.55 * shadow)[..., None]
    canvas = canvas * (1.0 - rgba[..., 3:4]) + rgba[..., :3] * 255.0
    image = Image.fromarray(np.clip(canvas, 0, 255).astype(np.uint8), mode="RGB")

    if config.show_player_badges:
        _draw_player_badges(image, grid, view_proj, scene.height_grid)
    _draw_title_and_legend(image, grid, config, style_label="Diorama 3D")
    return image

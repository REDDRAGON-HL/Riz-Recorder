"""Pack a resolved RGB frame into one readback for the fast 4:2:0 mode."""

from __future__ import annotations

import moderngl


_VERT = """#version 330 core
void main() {
    vec2 p = vec2(gl_VertexID == 1 ? 3.0 : -1.0, gl_VertexID == 2 ? 3.0 : -1.0);
    gl_Position = vec4(p, 0.0, 1.0);
}
"""

_FRAG = """#version 330 core
uniform sampler2D source;
uniform ivec2 size;
out uvec4 packed_color;

vec3 rgb(ivec2 p) {
    return texelFetch(source, ivec2(p.x, size.y - 1 - p.y), 0).rgb;
}

uvec4 bytes_from(vec4 value) {
    return uvec4(floor(clamp(value, 0.0, 1.0) * 255.0 + 0.5));
}

float luma(int i) {
    ivec2 p = ivec2(i % size.x, i / size.x);
    return dot(rgb(p), vec3(0.2126, 0.7152, 0.0722));
}

float chroma(int i, vec3 k) {
    int w = size.x / 2;
    ivec2 p = ivec2(i % w, i / w) * 2;
    // Center vertically, but align horizontally to the left luma sample.
    ivec2 left = ivec2(max(p.x - 1, 0), p.y);
    vec3 avg = (rgb(p) + rgb(p + ivec2(0, 1))) * 0.25
             + (rgb(left) + rgb(left + ivec2(0, 1))
              + rgb(p + ivec2(1, 0)) + rgb(p + ivec2(1, 1))) * 0.125;
    return dot(avg, k) + 128.0 / 255.0;
}

const vec3 cb = vec3(-0.114572, -0.385428, 0.5);
const vec3 cr = vec3(0.5, -0.454153, -0.045847);

float plane_byte(int i, int n, int c) {
    if (i < n + c) return chroma(i - n, cb);
    if (i < n + 2 * c) return chroma(i - n - c, cr);
    return 0.0;
}

void main() {
    ivec2 p = ivec2(gl_FragCoord.xy);
    int i = (p.x + p.y * size.x) * 4;
    int n = size.x * size.y;
    int c = n / 4;
    // Pack four consecutive planar bytes into one RGBA pixel.
    vec4 values;
    if (i < n) {
        values = vec4(luma(i), luma(i+1), luma(i+2), luma(i+3));
    } else if (i + 3 < n + c) {
        int j = i - n;
        values = vec4(chroma(j, cb), chroma(j+1, cb), chroma(j+2, cb), chroma(j+3, cb));
    } else if (i >= n + c && i + 3 < n + 2*c) {
        int j = i - n - c;
        values = vec4(chroma(j, cr), chroma(j+1, cr), chroma(j+2, cr), chroma(j+3, cr));
    } else if (i < n + 2*c) {
        values = vec4(plane_byte(i, n, c), plane_byte(i+1, n, c),
                      plane_byte(i+2, n, c), plane_byte(i+3, n, c));
    } else {
        values = vec4(0.0);
    }
    packed_color = bytes_from(values);
}
"""


class Packed420:
    """Full-range BT.709 with left-sited 4:2:0 chroma."""

    def __init__(self, ctx: moderngl.Context, width: int, height: int):
        self.ctx = ctx
        self.size = width * height * 3 // 2
        self.luma_size = width * height
        packed_height = (height * 3 + 7) // 8
        self.texture = ctx.texture((width, packed_height), 4, dtype="u1")
        self.fbo = ctx.framebuffer([self.texture])
        self.program = ctx.program(vertex_shader=_VERT, fragment_shader=_FRAG)
        self.program["source"].value = 0
        self.program["size"].value = (width, height)
        self.vao = ctx.vertex_array(self.program, [])

    def read(self, rgb, target) -> memoryview:
        self.fbo.use()
        self.ctx.disable(moderngl.BLEND)
        try:
            rgb.use(0)
            self.vao.render(vertices=3)
            data = self.fbo.read(components=4, dtype="u1")
            return memoryview(data)[:self.size]
        finally:
            target.use()
            self.ctx.enable(moderngl.BLEND)

    def black_frame(self) -> bytes:
        return bytes(self.luma_size) + b"\x80" * (self.size - self.luma_size)

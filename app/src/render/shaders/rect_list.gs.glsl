// MW12 renderer: Xenos rectangle lists. Every 3 vertices are 3 corners of a rectangle; the fourth corner
// is the sum of the two corners next to the right angle minus the right-angle corner, for the position
// and every interpolator. The translated shaders pass 22 float4 interpolators at locations 0-21
// (TEXCOORD0-15, COLOR0-5).
//
// Compile: glslangValidator -V -S geom --vn rect_list_gs -o rect_list_gs.h rect_list.gs.glsl
#version 450

layout(triangles) in;
layout(triangle_strip, max_vertices = 4) out;

layout(location = 0) in vec4 v_in[][22];
layout(location = 0) out vec4 v_out[22];

void EmitCorner(int i) {
  gl_Position = gl_in[i].gl_Position;
  for (int k = 0; k < 22; ++k) {
    v_out[k] = v_in[i][k];
  }
  EmitVertex();
}

void main() {
  vec2 p0 = gl_in[0].gl_Position.xy / gl_in[0].gl_Position.w;
  vec2 p1 = gl_in[1].gl_Position.xy / gl_in[1].gl_Position.w;
  vec2 p2 = gl_in[2].gl_Position.xy / gl_in[2].gl_Position.w;
  vec2 e01 = p1 - p0, e12 = p2 - p1, e20 = p0 - p2;
  float d01 = dot(e01, e01), d12 = dot(e12, e12), d20 = dot(e20, e20);
  // The right-angle corner is opposite the longest edge (the diagonal).
  int c = (d01 >= d12 && d01 >= d20) ? 2 : (d12 >= d20 ? 0 : 1);
  int a = (c + 1) % 3;
  int b = (c + 2) % 3;
  // Strip c, a, b, d: triangles (c, a, b) and (a, d, b) share the diagonal a-b and keep the input's
  // winding (d is opposite c).
  EmitCorner(c);
  EmitCorner(a);
  EmitCorner(b);
  gl_Position = gl_in[a].gl_Position + gl_in[b].gl_Position - gl_in[c].gl_Position;
  for (int k = 0; k < 22; ++k) {
    v_out[k] = v_in[a][k] + v_in[b][k] - v_in[c][k];
  }
  EmitVertex();
  EndPrimitive();
}

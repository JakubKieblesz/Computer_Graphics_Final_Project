#version 330 core

// Full-screen quad for the post-processing passes: the vertices are already in
// normalised device coordinates (-1..1), so no matrix is needed.

layout(location = 0) in vec2 vertexPosition;

out vec2 uv;

void main() {
    gl_Position = vec4(vertexPosition, 0.0, 1.0);
    uv = vertexPosition * 0.5 + 0.5;    // -1..1 -> 0..1 texture coordinates
}

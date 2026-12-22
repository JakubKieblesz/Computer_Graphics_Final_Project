#version 330 core

// Room shell: the same mesh is drawn for every room in the grid, moved by roomOffset.

// Input
layout(location = 0) in vec3 vertexPosition;
layout(location = 1) in vec3 vertexColor;
layout(location = 2) in vec3 vertexNormal;
layout(location = 3) in vec2 vertexUV;

// Output data, to be interpolated for each fragment
out vec3 color;
out vec3 worldPosition;
out vec3 worldNormal;
out vec3 texCoord;          // (u, v, pattern)

uniform mat4 VP;            // projection * view
uniform vec3 roomOffset;    // where this room is (a multiple of the room size)
uniform float pattern;      // layer of the pattern texture array
uniform vec3 tint;          // per-room wall colour (white for the floor, ceiling, etc.)

void main() {
    // The room is only moved (no rotation or scale), so the normal stays the same
    worldPosition = vertexPosition + roomOffset;
    worldNormal = vertexNormal;

    // Transform vertex
    gl_Position = VP * vec4(worldPosition, 1);

    // Pass vertex color to the fragment shader
    color = vertexColor * tint;

    // Texture coordinates (as in Lab 2). The room size is a whole number of texture
    // tiles, so the texture still lines up between neighbouring rooms.
    texCoord = vec3(vertexUV, pattern);
}

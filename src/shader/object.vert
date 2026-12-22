#version 330 core

// Foreground objects (blocks and spheres), drawn with instancing: one draw call
// for all the blocks in the grid, and one for all the spheres. Each instance has
// its own model matrix, colour and pattern (glVertexAttribDivisor = 1).

// Input
layout(location = 0) in vec3 vertexPosition;
layout(location = 1) in vec4 instanceColor;    // per instance: rgb = colour, a = pattern (texture array layer)
layout(location = 2) in vec3 vertexNormal;
layout(location = 3) in vec2 vertexUV;
layout(location = 4) in mat4 instanceModel;    // per instance, a mat4 uses locations 4, 5, 6 and 7

// Output data, to be interpolated for each fragment
out vec3 color;
out vec3 worldPosition;
out vec3 worldNormal;
out vec3 texCoord;              // (u, v, pattern)

uniform mat4 VP;                // projection * view
uniform float textureTileSize;  // world units covered by one copy of the pattern
uniform int scaleUV;            // 1 for blocks, 0 for spheres

void main() {
    vec4 world = instanceModel * vec4(vertexPosition, 1.0);
    gl_Position = VP * world;
    worldPosition = world.xyz;

    // The model matrix can scale differently along each axis (block sizes), so normals
    // are transformed with the inverse transpose of the model matrix (the normal matrix).
    worldNormal = normalize(mat3(transpose(inverse(instanceModel))) * vertexNormal);

    color = instanceColor.rgb;

    // The unit block is stretched to its size, but its pattern should not be: scale the
    // texture coordinates by the size of the face (the lengths of the matrix columns)
    vec2 uv = vertexUV;
    if (scaleUV == 1) {
        vec3 size = vec3(length(instanceModel[0]), length(instanceModel[1]), length(instanceModel[2]));
        uv *= (abs(vertexNormal.y) > 0.5 ? size.xz : size.xy) / textureTileSize;   // (blocks are square: size.x = size.z)
    }
    texCoord = vec3(uv, instanceColor.a);
}

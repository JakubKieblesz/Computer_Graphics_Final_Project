#version 330 core

// Foreground objects (blocks and spheres), drawn with instancing: one draw call
// for all the blocks in the grid, and one for all the spheres. Each instance has
// its own model matrix and colour (glVertexAttribDivisor = 1).

// Input
layout(location = 0) in vec3 vertexPosition;
layout(location = 1) in vec3 instanceColor;    // per instance
layout(location = 2) in vec3 vertexNormal;
layout(location = 4) in mat4 instanceModel;    // per instance, a mat4 uses locations 4, 5, 6 and 7

// Output data, to be interpolated for each fragment
out vec3 color;
out vec3 worldPosition;
out vec3 worldNormal;
out vec2 uv;

uniform mat4 VP;                // projection * view
uniform float textureTileSize;  // world units covered by one copy of the texture

void main() {
    vec4 world = instanceModel * vec4(vertexPosition, 1.0);
    gl_Position = VP * world;
    worldPosition = world.xyz;

    // The model matrix can scale differently along each axis (block sizes), so normals
    // are transformed with the inverse transpose of the model matrix (the normal matrix).
    worldNormal = normalize(mat3(transpose(inverse(instanceModel))) * vertexNormal);

    color = instanceColor;

    // Planar texture coordinates from the world position, the same rule the room uses
    vec3 n = abs(worldNormal);
    if (n.y > 0.5)      uv = world.xz;
    else if (n.x > 0.5) uv = world.zy;
    else                uv = world.xy;
    uv /= textureTileSize;
}

#version 330 core

// Skinned character: the vertex shader from Lab 4 (linear blend skinning), plus a model
// matrix that places the character in the world. The outputs are the same as room.vert,
// so the character is shaded by room.frag (room light, shadows and fog like everything else).

// Input
layout(location = 0) in vec3 vertexPosition;
layout(location = 1) in vec3 vertexNormal;
layout(location = 2) in vec2 vertexUV;
layout(location = 3) in vec4 jointIndices;
layout(location = 4) in vec4 jointWeights;

// Output data, to be interpolated for each fragment
out vec3 color;
out vec3 worldPosition;
out vec3 worldNormal;
out vec3 texCoord;                  // (u, v, pattern)

uniform mat4 VP;                    // projection * view (camera, or the light in the shadow pass)
uniform mat4 M;                     // model matrix: translate * rotateY * uniform scale
uniform mat4 jointMatrices[64];     // global joint transform * inverse bind matrix, per joint
uniform vec3 tint;                  // colour of the character

void main() {

    // Linear blend skinning: the weighted sum of the 4 joint matrices that move this vertex
    mat4 skinMatrix =
        jointWeights.x * jointMatrices[int(jointIndices.x)] +
        jointWeights.y * jointMatrices[int(jointIndices.y)] +
        jointWeights.z * jointMatrices[int(jointIndices.z)] +
        jointWeights.w * jointMatrices[int(jointIndices.w)];

    // Posed position in the model's space, then placed in the world
    vec4 world = M * skinMatrix * vec4(vertexPosition, 1.0);
    gl_Position = VP * world;
    worldPosition = world.xyz;

    // Skin the normal too (as fixed in Lab 4), so the lighting follows the pose.
    // M only has a uniform scale, so mat3(M) keeps normals perpendicular; normalize fixes the length.
    worldNormal = normalize(mat3(M) * mat3(skinMatrix) * vertexNormal);

    color = tint;
    texCoord = vec3(vertexUV, 0.0);   // layer 0: plaster
}

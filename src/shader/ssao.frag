#version 330 core

// Screen-space ambient occlusion (Tutorial 9). For every pixel, sample points in a
// hemisphere around its normal and check in the depth (view-space position) buffer
// whether something in front covers them. The fraction of covered samples is the
// occlusion: corners, creases and the ground next to objects get darker.

in vec2 uv;

out float ambientOcclusion;    // 1 = fully open, 0 = fully occluded

uniform sampler2D positionTexture;  // G-buffer: view-space position
uniform sampler2D normalTexture;    // G-buffer: view-space normal
uniform sampler2D noiseTexture;     // 4x4 random rotation vectors, tiled over the screen

uniform vec3 samples[16];      // the sample kernel: points in a unit hemisphere around +Z
uniform mat4 projection;       // camera projection, to find where a sample point is on screen
uniform vec2 noiseScale;       // screen size / 4, so the 4x4 noise texture repeats
uniform float radius;          // size of the hemisphere in world units
uniform float bias;            // small offset against self-occlusion from limited precision

void main()
{
	vec3 P = texture(positionTexture, uv).xyz;
	vec3 N = normalize(texture(normalTexture, uv).xyz);

	// Background (nothing drawn here): no occlusion
	if (P.z < -100000.0) {
		ambientOcclusion = 1.0;
		return;
	}

	// Rotate the kernel by a random angle around the normal. With 16 samples the result
	// is noisy, but the noise only repeats every 4 pixels and the blur pass removes it.
	// Gram-Schmidt: make the random vector perpendicular to N to get the tangent.
	vec3 randomVec = texture(noiseTexture, uv * noiseScale).xyz;
	vec3 T = normalize(randomVec - N * dot(randomVec, N));
	vec3 B = cross(N, T);
	mat3 TBN = mat3(T, B, N);    // tangent space (kernel around +Z) -> view space (around N)

	float occlusion = 0.0;
	for (int i = 0; i < 16; ++i) {
		// Sample point in view space
		vec3 s = P + TBN * samples[i] * radius;

		// Where is it on the screen? Project it like a vertex: clip space -> NDC -> [0, 1]
		vec4 offset = projection * vec4(s, 1.0);
		offset.xy /= offset.w;
		offset.xy = offset.xy * 0.5 + 0.5;

		// Depth of the visible surface at that screen position (view space looks down -Z,
		// so a larger z is closer to the camera)
		float sceneDepth = texture(positionTexture, offset.xy).z;

		// Range check: a surface much closer to the camera than P (e.g. an object far in front
		// of a wall) should not darken it. The weight fades out when the depth difference is
		// larger than the radius.
		float rangeCheck = smoothstep(0.0, 1.0, radius / abs(P.z - sceneDepth));

		// The sample is occluded if the visible surface there is in front of it
		occlusion += (sceneDepth >= s.z + bias ? 1.0 : 0.0) * rangeCheck;
	}

	// Fraction of open samples, squared to give the effect more contrast
	float open = 1.0 - occlusion / 16.0;
	ambientOcclusion = open * open;
}

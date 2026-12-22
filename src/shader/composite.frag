#version 330 core

// Final pass: puts the G-buffer, the SSAO, the bloom and the path traced image together into
// the image on screen.
//   colour = direct light + emission + ambient * albedo * AO
//   blended with the path traced colour (P and L keys)
//   then exposure, + bloom, Reinhard tone mapping, gamma 2.2 (as in Lab 3), and distance fog.

in vec2 uv;

out vec3 finalColor;

uniform sampler2D hdrTexture;      // rgb = direct light (with shadows) + emission, a = 0 for the character
uniform sampler2D albedoTexture;   // rgb = albedo, a = fog factor
uniform sampler2D aoTexture;       // blurred ambient occlusion
uniform sampler2D bloomTexture;    // blurred bright pixels (half resolution, already exposed)
uniform sampler2D tracedTexture;   // path traced image (low resolution, see PathTracer in main.cpp)
uniform float traceBlend;          // 0 = OpenGL only, 1 = path traced

uniform float ambient;             // strength of the ambient light (a stand-in for indirect light)
uniform float exposure;
uniform float bloomStrength;       // 0 turns bloom off
uniform int ssaoOn;                // 0 = ignore the AO
uniform int showAO;                // 1 = show the AO buffer instead of the image
uniform vec3 fogColor;

void main()
{
	float ao = texture(aoTexture, uv).r;
	if (showAO == 1) {
		finalColor = vec3(ao);   // the raw AO buffer, for the video
		return;
	}
	if (ssaoOn == 0)
		ao = 1.0;

	vec4 albedoFog = texture(albedoTexture, uv);
	vec3 albedo = albedoFog.rgb;
	float fog = albedoFog.a;   // 1 near the camera, 0 far away (and for the background)

	// Local lighting misses indirect light, so faces turned away from the light would be black.
	// The ambient term stands in for it, and SSAO darkens it where little indirect light gets in.
	vec4 hdr = texture(hdrTexture, uv);
	vec3 color = hdr.rgb + ambient * albedo * ao;

	// Path traced global illumination. On diffuse surfaces (alpha 1) the tracer stored the
	// light per unit albedo, so multiplying by the full-resolution, textured albedo brings
	// back the sharp texture detail the low-resolution trace does not have. Mirror, glass and
	// the lights (alpha 0) already hold their final colour. The character is not traced
	// (hdr.a = 0), so it keeps its OpenGL colour.
	if (traceBlend > 0.0) {
		vec4 traced = texture(tracedTexture, uv);
		vec3 tracedColor = traced.rgb * mix(vec3(1.0), albedo, traced.a);
		color = mix(color, tracedColor, traceBlend * hdr.a);
	}

	// Exposure, then the bloom glow is added on top (it was taken from exposed colours)
	color = color * exposure + bloomStrength * texture(bloomTexture, uv).rgb;

	// Reinhard tone mapping c = v / (1 + v), then gamma 2.2 for display (Lab 3)
	color = color / (1.0 + color);
	color = pow(color, vec3(1.0 / 2.2));

	// Distance fog: far rooms fade into the background colour
	finalColor = mix(fogColor, color, fog);
}

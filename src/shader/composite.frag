#version 330 core

// Final pass: puts the G-buffer, the SSAO and the bloom together into the image on screen.
//   colour = direct light + emission + ambient * albedo * AO
//   then exposure, + bloom, Reinhard tone mapping, gamma 2.2 (as in Lab 3), and distance fog.

in vec2 uv;

out vec3 finalColor;

uniform sampler2D hdrTexture;      // direct light (with shadows) + emission
uniform sampler2D albedoTexture;   // rgb = albedo, a = fog factor
uniform sampler2D aoTexture;       // blurred ambient occlusion
uniform sampler2D bloomTexture;    // blurred bright pixels (half resolution, already exposed)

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
	vec3 color = texture(hdrTexture, uv).rgb + ambient * albedo * ao;

	// Exposure, then the bloom glow is added on top (it was taken from exposed colours)
	color = color * exposure + bloomStrength * texture(bloomTexture, uv).rgb;

	// Reinhard tone mapping c = v / (1 + v), then gamma 2.2 for display (Lab 3)
	color = color / (1.0 + color);
	color = pow(color, vec3(1.0 / 2.2));

	// Distance fog: far rooms fade into the background colour
	finalColor = mix(fogColor, color, fog);
}

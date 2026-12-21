#version 330 core

// Bloom, step 1: the bright pass. Keeps only the part of each pixel's brightness that is
// above the threshold (after exposure); darker pixels become black. Subtracting the
// threshold (instead of keeping or dropping the whole pixel) makes the glow fade in
// smoothly, without a hard edge. It is drawn into a half-resolution texture, so the
// linear filtering also averages 2x2 pixels.

in vec2 uv;

out vec3 brightColor;

uniform sampler2D hdrTexture;   // G-buffer: direct light + emission (HDR, before exposure)
uniform float exposure;
uniform float threshold;        // brightness cut-off, after exposure

void main()
{
	vec3 c = texture(hdrTexture, uv).rgb * exposure;
	float luminance = dot(c, vec3(0.2126, 0.7152, 0.0722));   // perceived brightness
	// Scale the colour so its brightness becomes (luminance - threshold), keeping its hue
	brightColor = c * max(luminance - threshold, 0.0) / max(luminance, 1e-4);
}

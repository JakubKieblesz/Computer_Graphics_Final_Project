#version 330 core

// Box blur of the raw SSAO result (Tutorial 9 box blur). The 4x4 noise pattern repeats
// every 4 pixels, so averaging 4x4 pixels removes it.

in vec2 uv;

out float ambientOcclusion;

uniform sampler2D ssaoTexture;

void main()
{
	vec2 texel = 1.0 / vec2(textureSize(ssaoTexture, 0));
	float sum = 0.0;
	for (int y = -2; y < 2; ++y)
		for (int x = -2; x < 2; ++x)
			sum += texture(ssaoTexture, uv + vec2(x, y) * texel).r;
	ambientOcclusion = sum / 16.0;
}

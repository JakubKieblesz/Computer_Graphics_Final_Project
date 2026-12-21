#version 330 core

// Bloom, step 2: separable Gaussian blur. A 2D Gaussian is the product of two 1D ones,
// so instead of a 9x9 filter (81 samples) we blur horizontally, then vertically
// (9 + 9 samples). main.cpp ping-pongs between two textures, several times, to make
// the glow wider.

in vec2 uv;

out vec3 blurredColor;

uniform sampler2D image;
uniform vec2 direction;   // (1, 0) for the horizontal pass, (0, 1) for the vertical pass

// 9-tap weights from the binomial coefficients 1 8 28 56 70 56 28 8 1 (divided by 256),
// which are a close approximation of a Gaussian and add up to exactly 1
const float weights[5] = float[](70.0 / 256.0, 56.0 / 256.0, 28.0 / 256.0, 8.0 / 256.0, 1.0 / 256.0);

void main()
{
	vec2 texelStep = direction / vec2(textureSize(image, 0));
	vec3 sum = texture(image, uv).rgb * weights[0];
	for (int i = 1; i < 5; ++i) {
		sum += texture(image, uv + texelStep * float(i)).rgb * weights[i];
		sum += texture(image, uv - texelStep * float(i)).rgb * weights[i];
	}
	blurredColor = sum;
}

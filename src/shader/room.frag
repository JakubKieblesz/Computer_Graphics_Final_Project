#version 330 core

// Room shading: Lab 2 texture lookup + Lab 3 Lambertian point light, shadow mapping,
// tone mapping and gamma.

in vec3 color;
in vec3 worldPosition;
in vec3 worldNormal;
in vec2 uv;

out vec3 finalColor;

uniform vec3 lightPosition;
uniform vec3 lightIntensity;
uniform mat4 lightSpaceMatrix;   // light projection * light view (same matrix as the shadow pass)
uniform sampler2D shadowMap;     // depth rendered from the light, values in [0, 1]
uniform sampler2D textureSampler; // surface texture (floor tiles or wall plaster)

// Returns 1.0 when lit, 0.2 when in shadow (the lab's darkening factor), averaged over a
// 3x3 neighbourhood of shadow-map texels (percentage-closer filtering) to soften the edges.
float shadowFactor(vec3 N, vec3 L)
{
	// Normal-offset bias: look the shadow up from a point pushed slightly off the surface
	// (more at grazing angles). This removes self-shadowing "acne" on surfaces the light
	// hits at a shallow angle, e.g. the walls, without detaching shadows from objects.
	float cosTheta = clamp(dot(N, L), 0.0, 1.0);
	vec3 p = worldPosition + N * (1.0 + 4.0 * (1.0 - cosTheta));

	// Project into the light's clip space
	vec4 s = lightSpaceMatrix * vec4(p, 1.0);

	// Behind the light camera (e.g. the ceiling above the light): the projection is
	// meaningless there, and the light shines downwards, so treat it as lit.
	if (s.w <= 0.0)
		return 1.0;

	// NDC [-1, 1] -> texture coordinates and depth in [0, 1]
	vec3 c = (s.xyz / s.w) * 0.5 + 0.5;

	// Outside the light's frustum: not covered by the shadow map, so lit
	if (c.x < 0.0 || c.x > 1.0 || c.y < 0.0 || c.y > 1.0 || c.z > 1.0)
		return 1.0;

	vec2 texel = 1.0 / vec2(textureSize(shadowMap, 0));
	float sum = 0.0;
	for (int y = -1; y <= 1; ++y)
		for (int x = -1; x <= 1; ++x)
		{
			float existingDepth = texture(shadowMap, c.xy + vec2(x, y) * texel).r;
			sum += (c.z >= existingDepth + 1e-3) ? 0.2 : 1.0;
		}
	return sum / 9.0;
}

void main()
{
	vec3 N = normalize(worldNormal);
	vec3 L = lightPosition - worldPosition;
	float dist = length(L);
	L = L / dist;

	// Albedo = vertex colour * texture colour (Lab 2)
	vec3 albedo = color * texture(textureSampler, uv).rgb;

	// Lambertian BRDF (albedo / pi) * cos(theta) * point-light intensity with inverse-square falloff
	float cosTheta = max(dot(N, L), 0.0);
	vec3 radiance = albedo / 3.14159 * lightIntensity * cosTheta / (dist * dist);

	radiance *= shadowFactor(N, L);

	// Exposure, Reinhard tone mapping c = v / (1 + v), then gamma 2.2 for display
	radiance *= 20.0;
	radiance = radiance / (1.0 + radiance);
	finalColor = pow(radiance, vec3(1.0 / 2.2));
}

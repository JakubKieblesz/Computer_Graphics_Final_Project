#version 330 core

// Scene shading, used for the room shells (room.vert), the instanced objects (object.vert)
// and the character (bot.vert): Lab 2 texture lookup + Lab 3 Lambertian point light and
// shadow mapping.
//
// The result is not shown directly. It is written into the G-buffer (several textures of
// one FBO, "multiple render targets"), and the post-processing passes in main.cpp use it
// for SSAO and bloom. The final composite pass adds the ambient light, tone maps, applies
// gamma and fog (composite.frag).

in vec3 color;
in vec3 worldPosition;
in vec3 worldNormal;
in vec3 texCoord;                            // (u, v, layer of the pattern array)

layout(location = 0) out vec4 hdrColor;      // rgb = direct light (with shadows) + emission, linear HDR, before exposure
                                             // a = 1 where the path tracer can replace the colour, 0 for the character
layout(location = 1) out vec4 albedoFog;     // rgb = albedo (the ambient light is added later), a = fog factor
layout(location = 2) out vec3 viewNormal;    // view-space normal, for SSAO
layout(location = 3) out vec3 viewPosition;  // view-space position, for SSAO

uniform mat4 view;               // camera view matrix (world -> view space)
uniform vec3 emission;           // light given off by the surface itself (the ceiling light panels)
uniform int shadowsOn;           // 0 turns the shadows off (H key)
uniform float roomSize;          // rooms are centred on multiples of roomSize in x and z
uniform float lightHeight;       // every room has its light at this height, above its centre
uniform vec3 lightIntensity;
// Shadow maps of the (2 * shadowRadius + 1)^2 rooms around the camera, as tiles of one big
// depth texture (an atlas). Tile (x, z) holds the room at roomIndex (x - r, z - r).
uniform int shadowRadius;
uniform mat4 lightSpaceMatrices[25];  // per room: light projection * light view (size must match numShadowMaps in main.cpp)
uniform sampler2D shadowMap;     // the atlas: depth rendered from each room's light, values in [0, 1]
uniform sampler2DArray patterns; // surface patterns (chessboard, bricks, wood, ...), one per layer
uniform vec3 cameraPosition;
uniform float fogDensity;        // 0 turns the fog off
uniform vec3 fogColor;           // same as the background colour, so far rooms fade into it
uniform int rasterOnly;          // 1 for the character, which the path tracer does not trace

// Returns 1.0 when lit, 0.2 when in shadow (the lab's darkening factor), averaged over a
// 3x3 neighbourhood of shadow-map texels (percentage-closer filtering) to soften the edges.
float shadowFactor(vec3 N, vec3 L, vec2 roomIndex)
{
	// Which tile of the atlas belongs to this room? Rooms further away have no shadow map.
	int rooms = 2 * shadowRadius + 1;
	vec2 tile = roomIndex + float(shadowRadius);
	if (tile.x < 0.0 || tile.y < 0.0 || tile.x >= float(rooms) || tile.y >= float(rooms))
		return 1.0;
	mat4 lightSpaceMatrix = lightSpaceMatrices[int(tile.y) * rooms + int(tile.x)];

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

	// Squeeze [0, 1] into this room's tile of the atlas. The PCF samples below never
	// reach a neighbouring tile: the 90 degree light frustum covers +-500 units at the
	// floor, but the room only spans +-280, so the room is well inside its tile.
	c.xy = (tile + c.xy) / float(rooms);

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

	// Which room is this fragment in? Each room is lit only by its own ceiling light.
	// The point is pushed 1 unit along the normal first, because a wall lies exactly on
	// the border between two rooms: it belongs to the room it faces.
	vec3 p = worldPosition + N;
	vec2 roomIndex = floor(p.xz / roomSize + 0.5);
	vec3 lightPosition = vec3(roomIndex.x * roomSize, lightHeight, roomIndex.y * roomSize);

	vec3 L = lightPosition - worldPosition;
	float dist = length(L);
	L = L / dist;

	// Albedo = vertex colour * texture colour (Lab 2)
	vec3 albedo = color * texture(patterns, texCoord).rgb;

	// Lambertian BRDF (albedo / pi) * cos(theta) * point-light intensity with inverse-square falloff
	float cosTheta = max(dot(N, L), 0.0);
	vec3 radiance = albedo / 3.14159 * lightIntensity * cosTheta / (dist * dist);

	// Shadows from this room's own light (rooms near the camera only, see shadowFactor).
	// Thanks to the floating origin (see main.cpp) the camera is always in room (0, 0).
	if (shadowsOn == 1)
		radiance *= shadowFactor(N, L, roomIndex);

	// A light source (the ceiling panel) shows its own emission. It is not lit by the
	// point light, which sits just below it.
	if (emission != vec3(0.0))
		radiance = emission;

	// G-buffer outputs (tone mapping and gamma happen later, in composite.frag)
	hdrColor = vec4(radiance, rasterOnly == 1 ? 0.0 : 1.0);

	// Distance fog factor (exponential squared): f = exp(-(d * density)^2) is 1 near the
	// camera and goes to 0 far away, where the colour becomes the background colour. This
	// hides the edge of the grid of rooms. It is stored here and applied in composite.frag.
	float d = length(worldPosition - cameraPosition) * fogDensity;
	float f = exp(-d * d);
	albedoFog = vec4(albedo, f);

	// The view matrix only rotates and translates, so mat3(view) is fine for the normal
	viewNormal = normalize(mat3(view) * N);
	viewPosition = (view * vec4(worldPosition, 1.0)).xyz;
}

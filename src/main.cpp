#include <glad/gl.h>
#include <GLFW/glfw3.h>
#include <glm/glm.hpp>
#include <glm/gtc/matrix_transform.hpp>
#include <glm/gtc/type_ptr.hpp>
#include <glm/gtc/quaternion.hpp>

// GLTF model loader (as in Lab 4). tinygltf also brings stb_image_write, used to save the shadow map.
#define TINYGLTF_IMPLEMENTATION
#define STB_IMAGE_IMPLEMENTATION
#define STB_IMAGE_WRITE_IMPLEMENTATION
#include <tiny_gltf.h>

#include <render/shader.h>

#include <map>
#include <vector>
#include <random>
#include <algorithm>
#include <iostream>
#include <thread>
#define _USE_MATH_DEFINES
#include <math.h>

static GLFWwindow *window;
static int windowWidth = 1024;
static int windowHeight = 768;

static void key_callback(GLFWwindow *window, int key, int scancode, int action, int mode);
static void cursor_callback(GLFWwindow *window, double xpos, double ypos);

// ---------------------------------------------------------------------------
// Room dimensions. Every room is a Cornell box with a doorway in each wall,
// and the rooms sit next to each other in an endless grid.
// Units are the Cornell box units from Lab 3 (roughly cm).
// ---------------------------------------------------------------------------
const float roomSize = 560.0f;		// width and depth (x and z)
const float roomHeight = 550.0f;
const float doorWidth = 160.0f;
const float doorHeight = 280.0f;
const float wallThickness = 8.0f;		// each room's half of a wall: two rooms back to back make it 16 thick
const float textureTileSize = 140.0f;	// world units covered by one copy of a texture (roomSize / 4)
const int gridRadius = 4;				// rooms drawn around the camera's room: (2 * 4 + 1)^2 = 9 x 9 = 81

// ---------------------------------------------------------------------------
// Camera (free-fly)
// ---------------------------------------------------------------------------
// Start at eye height in a doorway of room (0, 2), looking into room (0, 1), across the
// character's path, and on through the next doorway into the home room (0, 0)
const glm::vec3 startPosition(0.0f, 160.0f, 900.0f);
const float startYaw = -90.0f;		// degrees, -90 = looking down -Z
const float startPitch = 0.0f;		// degrees, up/down

static glm::vec3 cameraPosition = startPosition;
static float cameraYaw = startYaw;
static float cameraPitch = startPitch;
static glm::vec3 up(0.0f, 1.0f, 0.0f);
static float FoV = 60.0f;
static float zNear = 1.0f;
static float zFar = 3200.0f;	// just past the point where the fog is complete

static float moveSpeed = 300.0f;		// units per second
static float turnSpeed = 90.0f;			// degrees per second (arrow keys)
static float mouseSensitivity = 0.15f;	// degrees per pixel

// Floating origin: the camera always stays inside the room at the origin. When it walks
// into the next room, the camera is moved back by one room and originRoom counts which
// room of the endless world is now at the origin. So the numbers used for rendering never
// get big (no float precision problems), however far the camera goes.
static int originRoomX = 0;
static int originRoomZ = 0;
static bool resetCamera = false;

// Direction the camera is looking in, from yaw and pitch (spherical coordinates)
static glm::vec3 getCameraFront() {
	float yaw = glm::radians(cameraYaw);
	float pitch = glm::radians(cameraPitch);
	glm::vec3 front;
	front.x = cos(pitch) * cos(yaw);
	front.y = sin(pitch);
	front.z = cos(pitch) * sin(yaw);
	return glm::normalize(front);
}

// Lighting. Every room has a white point light (Lab 3's was yellowish) at its ceiling centre.
// It sits just below the light panel (at 549), so the ceiling only gets grazing light and
// the glowing panel stands out.
static glm::vec3 lightIntensity(30000.0f, 30000.0f, 30000.0f);
static float lightHeight = 545.0f;

// The ceiling light panels glow (emission, before exposure). After the exposure of 20 they
// are ~20x brighter than white, so they stand out in the bloom bright pass.
const glm::vec3 lightPanelEmission(1.0f, 1.0f, 1.0f);
// Half the size of the light panel in x and z (the Cornell box light is 130 x 105)
const float lightHalfX = 65.0f;
const float lightHalfZ = 52.5f;

// Post-processing settings (see struct PostProcessing)
static float exposure = 20.0f;			// HDR colour multiplier before tone mapping (Lab 3's value)
static float ambient = 0.012f;			// ambient light (before exposure): stands in for indirect light, set to match the path tracer
static float bloomThreshold = 2.0f;		// only the brightness above this (after exposure) glows
static float bloomStrength = 0.5f;		// how much of the blurred glow is added back
static int bloomBlurPasses = 4;			// each pass = one horizontal + one vertical Gaussian blur
static float ssaoRadius = 40.0f;		// size of the SSAO hemisphere, world units
static float ssaoBias = 2.0f;			// depth offset against self-occlusion

// Toggles for the video (see key_callback)
static bool bloomOn = true;			// B
static bool ssaoOn = true;			// O
static bool showAO = false;			// V: show the raw ambient occlusion buffer
static bool shadowsOn = true;		// H
static bool pathTracingOn = false;	// P (1/2 resolution, sharper) or L (1/3 resolution, faster): blend in the path traced image

// Camera view matrix of the current frame (global, like the labs' camera globals, because
// room.frag needs it for the view-space G-buffer outputs)
static glm::mat4 viewMatrix(1.0f);

// Fog
const glm::vec3 backgroundColor(0.05f, 0.05f, 0.08f);
static bool fogOn = true;
static float fogDensity = 1.0f / 1300.0f;	// fog factor exp(-(d * density)^2): ~5% visible at 2240 units (the grid edge)

// Shadow mapping. Every room near the camera gets its own shadow map, rendered from its own
// light. The maps are tiles of one big depth texture (an atlas): 5 x 5 tiles for the 5 x 5
// rooms around the camera. Rooms further away are faded by the fog, so they go without.
const int shadowRadius = 2;									// rooms with shadows: -2..2 around the camera's room
const int shadowRooms = 2 * shadowRadius + 1;				// 5 tiles per side
const int numShadowMaps = shadowRooms * shadowRooms;		// 25 (room.frag has an array of this size)
const int shadowTileSize = 1024;							// resolution of one room's shadow map
const int shadowAtlasSize = shadowRooms * shadowTileSize;	// 5120 x 5120 texels in total
static glm::mat4 lightSpaceMatrices[numShadowMaps];			// light projection * light view, per room
static glm::vec3 lightUp(0, 0, 1);
static int framebufferWidth = 0;
static int framebufferHeight = 0;

// Light-space frustum for the shadow map: the light looks straight down (-Y) from its position.
// 90 degrees covers the whole floor from the ceiling. Near/far are kept tight around the scene
// (the light is 545 units above the floor) so the 24-bit depth buffer has good precision.
static float depthFoV = 90.f;
static float depthNear = 50.f;
static float depthFar = 700.f;

// Saves the shadow map atlas to a PNG image for debugging (Space key, from Lab 3)
static bool saveDepth = false;

static void saveDepthTexture(GLuint fbo, std::string filename) {
    int width = shadowAtlasSize;
    int height = shadowAtlasSize;
    int channels = 3;

    std::vector<float> depth(width * height);
    glBindFramebuffer(GL_FRAMEBUFFER, fbo);
    glReadBuffer(GL_DEPTH_COMPONENT);
    glReadPixels(0, 0, width, height, GL_DEPTH_COMPONENT, GL_FLOAT, depth.data());
    glBindFramebuffer(GL_FRAMEBUFFER, 0);

    std::vector<unsigned char> img(width * height * channels);
    for (int i = 0; i < width * height; ++i) img[3*i] = img[3*i+1] = img[3*i+2] = (unsigned char)(depth[i] * 255);

    stbi_write_png(filename.c_str(), width, height, channels, img.data(), width * channels);
}

// ---------------------------------------------------------------------------
// Procedural patterns (made in code like the road texture in Lab 2, so no image
// files are needed). They are the layers of one texture array, so every object
// can pick its own pattern without binding another texture. Most are close to
// white, because the shader multiplies them with the surface colour:
// albedo = color * pattern.
// ---------------------------------------------------------------------------
enum Pattern { PLASTER, CHESSBOARD, BRICKS, STRIPES, CHECKS, WOOD, POLISHED, numPatterns };
const int patternSize = 512;						// pixels per side of one pattern
static std::vector<uint8_t> patternPixels;			// all the patterns, RGB (the path tracer reads these too)

// Smooth random blotches in [-1, 1]: a coarse G x G grid of random values, interpolated
// (wrapping around at the edges, so the texture tiles)
static float blotches(const std::vector<float> &grid, int G, int x, int y) {
	float gx = (float)x / patternSize * G, gy = (float)y / patternSize * G;
	int x0 = (int)gx % G, y0 = (int)gy % G;
	int x1 = (x0 + 1) % G, y1 = (y0 + 1) % G;
	float fx = gx - (int)gx, fy = gy - (int)gy;
	float top = glm::mix(grid[y0 * G + x0], grid[y0 * G + x1], fx);
	float bottom = glm::mix(grid[y1 * G + x0], grid[y1 * G + x1], fx);
	return glm::mix(top, bottom, fy);
}

// Colour (0..255) of pixel (x, y) of a pattern. 'soft' is the blotch value there.
static glm::vec3 patternPixel(int pattern, int x, int y, float soft) {
	const int N = patternSize;
	bool lightSquare = (x / (N / 2) + y / (N / 2)) % 2 == 0;	// 2 x 2 squares

	if (pattern == CHESSBOARD) {	// ivory and near-black squares, with a faint marble cloudiness
		return lightSquare ? glm::vec3(240, 236, 222) + 12.0f * soft : glm::vec3(18, 17, 20) + 7.0f * soft;
	}
	if (pattern == BRICKS) {		// 4 rows of 2 bricks, every other row moved by half a brick
		int row = y / (N / 4);
		int shifted = (x + (row % 2) * (N / 4)) % N;
		int brick = row * 2 + shifted / (N / 2);
		if (y % (N / 4) < 8 || shifted % (N / 2) < 8) return glm::vec3(120.0f + 8.0f * soft);	// mortar
		return glm::vec3(205.0f + (brick * 37 % 5) * 10.0f + 14.0f * soft);						// each brick a bit different
	}
	if (pattern == STRIPES) {		// 2 light and 2 dark vertical stripes, all equally wide
		bool light = (x / (N / 4)) % 2 == 0;
		return glm::vec3((light ? 240.0f : 165.0f) + 8.0f * soft);
	}
	if (pattern == CHECKS) {		// squares in two shades, softer than the chessboard
		return glm::vec3((lightSquare ? 240.0f : 165.0f) + 8.0f * soft);
	}
	if (pattern == WOOD) {			// 4 planks with wavy grain lines
		int plank = x / (N / 4), inPlank = x % (N / 4);
		if (inPlank < 5) return glm::vec3(70, 45, 28);				// gap between two planks
		float grain = sinf(inPlank * 0.35f + 6.0f * soft + plank * 2.0f);
		return glm::vec3(205, 145, 90) * (0.88f + 0.05f * plank * (plank % 2) + 0.08f * grain);
	}
	if (pattern == POLISHED) return glm::vec3(240.0f);	// smooth, for mirror and glass
	return glm::vec3(235.0f + 14.0f * soft);	// PLASTER: near white with soft blotches
}

// Makes all the patterns and uploads them as one texture array (one layer per pattern)
static GLuint createPatternTexture() {
	const int N = patternSize;
	std::mt19937 rng(5);
	std::uniform_real_distribution<float> noise(-1.0f, 1.0f);
	patternPixels.resize(numPatterns * N * N * 3);

	for (int p = 0; p < numPatterns; p++) {
		const int G = 16;
		std::vector<float> grid(G * G);
		for (int i = 0; i < G * G; i++) grid[i] = noise(rng);
		for (int y = 0; y < N; y++) {
			for (int x = 0; x < N; x++) {
				glm::vec3 c = patternPixel(p, x, y, blotches(grid, G, x, y));
				if (p != POLISHED) c += 4.0f * noise(rng);	// fine grain
				c = glm::clamp(c, 1.0f, 255.0f);	// never 0: the path tracer divides by the colour
				for (int k = 0; k < 3; k++)
					patternPixels[((p * N + y) * N + x) * 3 + k] = (uint8_t)c[k];
			}
		}
	}

	GLuint texture;
	glGenTextures(1, &texture);
	glBindTexture(GL_TEXTURE_2D_ARRAY, texture);
	// To tile the patterns over a big surface, we set wrapping to repeat
	glTexParameteri(GL_TEXTURE_2D_ARRAY, GL_TEXTURE_WRAP_S, GL_REPEAT);
	glTexParameteri(GL_TEXTURE_2D_ARRAY, GL_TEXTURE_WRAP_T, GL_REPEAT);
	glTexParameteri(GL_TEXTURE_2D_ARRAY, GL_TEXTURE_MIN_FILTER, GL_LINEAR_MIPMAP_LINEAR);
	glTexParameteri(GL_TEXTURE_2D_ARRAY, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
	glPixelStorei(GL_UNPACK_ALIGNMENT, 1);
	glTexImage3D(GL_TEXTURE_2D_ARRAY, 0, GL_RGB, N, N, numPatterns, 0, GL_RGB, GL_UNSIGNED_BYTE, patternPixels.data());
	glGenerateMipmap(GL_TEXTURE_2D_ARRAY);
	return texture;
}

// The same texture lookup on the CPU, for the path tracer (nearest pixel, repeating)
static glm::vec3 patternColor(int pattern, glm::vec2 uv) {
	const int N = patternSize;
	int x = (int)((uv.x - floorf(uv.x)) * N) % N;
	int y = (int)((uv.y - floorf(uv.y)) * N) % N;
	const uint8_t *p = &patternPixels[((pattern * N + y) * N + x) * 3];
	return glm::vec3(p[0], p[1], p[2]) / 255.0f;
}

// Uniforms shared by every object drawn with room.frag (lighting, shadows, fog).
// vp is projection * view of whoever is rendering (the camera, or the light in the shadow pass).
static void setSceneUniforms(GLuint programID, glm::mat4 vp, GLuint shadowTexture) {
	glUniformMatrix4fv(glGetUniformLocation(programID, "VP"), 1, GL_FALSE, &vp[0][0]);
	glUniformMatrix4fv(glGetUniformLocation(programID, "view"), 1, GL_FALSE, &viewMatrix[0][0]);
	glUniform1i(glGetUniformLocation(programID, "shadowsOn"), shadowsOn ? 1 : 0);
	glUniform1f(glGetUniformLocation(programID, "roomSize"), roomSize);
	glUniform1f(glGetUniformLocation(programID, "lightHeight"), lightHeight);
	glUniform3fv(glGetUniformLocation(programID, "lightIntensity"), 1, &lightIntensity[0]);
	glUniform3fv(glGetUniformLocation(programID, "cameraPosition"), 1, &cameraPosition[0]);
	glUniform1f(glGetUniformLocation(programID, "fogDensity"), fogOn ? fogDensity : 0.0f);
	glUniform1f(glGetUniformLocation(programID, "textureTileSize"), textureTileSize);

	// Shadow map atlas and the light matrix of every tile (texture unit 0)
	glUniform1i(glGetUniformLocation(programID, "shadowRadius"), shadowRadius);
	glUniformMatrix4fv(glGetUniformLocation(programID, "lightSpaceMatrices"), numShadowMaps, GL_FALSE, &lightSpaceMatrices[0][0][0]);
	glActiveTexture(GL_TEXTURE0);
	glBindTexture(GL_TEXTURE_2D, shadowTexture);
	glUniform1i(glGetUniformLocation(programID, "shadowMap"), 0);

	// The surface patterns (a texture array) are on texture unit 1, bound once in main()
	glUniform1i(glGetUniformLocation(programID, "patterns"), 1);
}

// ---------------------------------------------------------------------------
// Per-room content, chosen from a hash of the room's grid coordinates, so a
// room always looks the same when you come back to it.
// ---------------------------------------------------------------------------

// Cornell box style colours (reflectances like the ones smallpt uses)
const glm::vec3 white(0.75f, 0.75f, 0.75f);
const glm::vec3 red(0.75f, 0.25f, 0.25f);
const glm::vec3 green(0.25f, 0.75f, 0.25f);
const glm::vec3 blue(0.25f, 0.3f, 0.75f);
const glm::vec3 yellow(0.75f, 0.7f, 0.25f);
const glm::vec3 purple(0.6f, 0.25f, 0.75f);
const glm::vec3 cyan(0.25f, 0.65f, 0.75f);
const glm::vec3 orange(0.8f, 0.45f, 0.2f);

// Left/right wall colour pairs to choose from
const int numWallPairs = 6;
const glm::vec3 wallPairs[numWallPairs][2] = {
	{ red, green }, { blue, yellow }, { purple, green },
	{ red, blue }, { orange, cyan }, { yellow, purple }
};
const int numSphereColors = 4;
const glm::vec3 sphereColors[numSphereColors] = { red, blue, yellow, cyan };
// Wall patterns to choose from, one per room (room (0, 0) keeps the plain Cornell box walls)
const int numWallPatterns = 3;
const int wallPatterns[numWallPatterns] = { BRICKS, STRIPES, CHECKS };
// Mirror and glass objects: OpenGL draws them in plain light grey / light cyan.
// The path tracer recognises these colours and renders them as a real mirror and glass.
const glm::vec3 mirrorColor(0.9f, 0.9f, 0.9f);
const glm::vec3 glassColor(0.75f, 0.9f, 0.9f);

// Integer hash of the room coordinates (the spatial hash with large primes from
// Teschner et al. 2003, then some bit mixing). Used as the seed of the random generator.
static unsigned int hashRoom(int x, int z) {
	unsigned int h = ((unsigned int)x * 73856093u) ^ ((unsigned int)z * 19349663u);
	h ^= h >> 13;
	h *= 0x5bd1e995u;
	h ^= h >> 15;
	return h;
}

static float randomRange(std::mt19937 &rng, float a, float b) {
	std::uniform_real_distribution<float> dist(a, b);
	return dist(rng);
}

// One room of the grid that is currently drawn
struct RoomInfo {
	glm::vec3 offset;		// centre of the room on the floor, relative to the origin room
	glm::vec3 leftColor;	// colour of the left (-x) wall
	glm::vec3 rightColor;	// colour of the right (+x) wall
	int wallPattern;		// pattern on all four walls
};

// Model matrix of a block standing on the floor: unit cube scaled to its size, rotated about Y
static glm::mat4 blockMatrix(glm::vec3 position, glm::vec3 size, float angleDegrees) {
	glm::mat4 model = glm::translate(glm::mat4(1.0f), position);
	model = glm::rotate(model, glm::radians(angleDegrees), glm::vec3(0.0f, 1.0f, 0.0f));
	model = glm::scale(model, size);
	return model;
}

// Texture coordinates from the position on a flat surface (planar mapping): floors, ceilings
// and tops use (x, z), walls and sides use the horizontal direction along them and the height
static glm::vec2 planarUV(glm::vec3 p, glm::vec3 normal) {
	if (fabs(normal.y) > 0.5f) return glm::vec2(p.x, p.z);
	if (fabs(normal.x) > 0.5f) return glm::vec2(p.z, p.y);
	return glm::vec2(p.x, p.y);
}

// Adds the two triangles of the quad a-b-c-d, whose vertices start at index 'start'. They must
// be counter-clockwise when seen from the side the normal points to, otherwise back-face
// culling removes them. So we check the winding against the normal and flip it if needed.
static void addQuadIndices(std::vector<GLuint> &indices, GLuint start, glm::vec3 a, glm::vec3 b, glm::vec3 c, glm::vec3 normal) {
	bool flip = glm::dot(glm::cross(b - a, c - a), normal) < 0.0f;
	indices.push_back(start); indices.push_back(start + (flip ? 2 : 1)); indices.push_back(start + (flip ? 1 : 2));
	indices.push_back(start); indices.push_back(start + (flip ? 3 : 2)); indices.push_back(start + (flip ? 2 : 3));
}

// ---------------------------------------------------------------------------
// Room shell: floor, ceiling, four walls with doorways and the light panel.
// One mesh is shared by all rooms; each room is drawn with its own offset and
// wall colours, so walking around never needs new geometry.
// ---------------------------------------------------------------------------
struct Room {

	// Geometry is built in code (instead of a hard-coded array as in Lab 3)
	// because each wall has a doorway cut into it.
	std::vector<GLfloat> vertex_buffer_data;
	std::vector<GLfloat> color_buffer_data;
	std::vector<GLfloat> normal_buffer_data;
	std::vector<GLfloat> uv_buffer_data;
	std::vector<GLuint> index_buffer_data;

	// The mesh is drawn in parts (index ranges), so each part can have its own pattern,
	// colour or emission: floor | ceiling | light panel | front/back walls | left wall | right wall
	int floorEnd, ceilingEnd, lightEnd, whiteWallsEnd, leftWallEnd;

	// OpenGL buffers
	GLuint vertexArrayID;
	GLuint vertexBufferID;
	GLuint colorBufferID;
	GLuint normalBufferID;
	GLuint uvBufferID;
	GLuint indexBufferID;

	GLuint programID;

	void addVertex(glm::vec3 p, glm::vec3 normal, glm::vec3 color) {
		vertex_buffer_data.push_back(p.x);
		vertex_buffer_data.push_back(p.y);
		vertex_buffer_data.push_back(p.z);
		normal_buffer_data.push_back(normal.x);
		normal_buffer_data.push_back(normal.y);
		normal_buffer_data.push_back(normal.z);
		color_buffer_data.push_back(color.r);
		color_buffer_data.push_back(color.g);
		color_buffer_data.push_back(color.b);

		// Dividing by the tile size makes the pattern repeat (GL_REPEAT) at the same size everywhere
		glm::vec2 uv = planarUV(p, normal) / textureTileSize;
		uv_buffer_data.push_back(uv.x);
		uv_buffer_data.push_back(uv.y);
	}

	void addQuad(glm::vec3 a, glm::vec3 b, glm::vec3 c, glm::vec3 d, glm::vec3 normal, glm::vec3 color) {
		GLuint start = (GLuint)(vertex_buffer_data.size() / 3);
		addVertex(a, normal, color);
		addVertex(b, normal, color);
		addVertex(c, normal, color);
		addVertex(d, normal, color);
		addQuadIndices(index_buffer_data, start, a, b, c, normal);
	}

	// A wall with a doorway in the middle, made of three quads, plus three more for the
	// inside of the doorway (its two sides and its top), which show the wall's thickness:
	//
	//   +-------------------------+
	//   |     |   lintel    |     |
	//   |     +-------------+     |
	//   | left|   doorway   |right|
	//   +-----+             +-----+
	//
	// 'start' is one bottom corner, 'along' the unit direction along the wall.
	void addWallWithDoor(glm::vec3 start, glm::vec3 along, glm::vec3 normal, glm::vec3 color) {
		float d0 = (roomSize - doorWidth) / 2.0f;	// where the doorway starts along the wall
		float d1 = (roomSize + doorWidth) / 2.0f;	// where it ends
		glm::vec3 h(0.0f, roomHeight, 0.0f);
		glm::vec3 dh(0.0f, doorHeight, 0.0f);

		// Left piece (full height)
		addQuad(start, start + along * d0, start + along * d0 + h, start + h, normal, color);
		// Right piece (full height)
		addQuad(start + along * d1, start + along * roomSize, start + along * roomSize + h, start + along * d1 + h, normal, color);
		// Lintel above the doorway
		addQuad(start + along * d0 + dh, start + along * d1 + dh, start + along * d1 + h, start + along * d0 + h, normal, color);

		// Inside of the doorway, from the wall back to the border with the next room
		glm::vec3 a = start + along * d0, b = start + along * d1;
		glm::vec3 back = -normal * wallThickness;
		addQuad(a, a + back, a + back + dh, a + dh, along, color);
		addQuad(b, b + back, b + back + dh, b + dh, -along, color);
		addQuad(a + dh, b + dh, b + dh + back, a + dh + back, glm::vec3(0, -1, 0), color);
	}

	void buildGeometry() {
		float s = roomSize / 2.0f;	// the room spans -s..s in x and z, 0..roomHeight in y
		float w = s - wallThickness;	// where the walls are
		float h = roomHeight;
		glm::vec3 one(1.0f);		// the left/right walls get their colour from the per-room tint

		// Floor (normals point into the room)
		addQuad(glm::vec3(-s, 0, -s), glm::vec3(s, 0, -s), glm::vec3(s, 0, s), glm::vec3(-s, 0, s), glm::vec3(0, 1, 0), white);
		floorEnd = (int)index_buffer_data.size();

		// Ceiling
		addQuad(glm::vec3(-s, h, -s), glm::vec3(s, h, -s), glm::vec3(s, h, s), glm::vec3(-s, h, s), glm::vec3(0, -1, 0), white);
		ceilingEnd = (int)index_buffer_data.size();

		// Light panel (drawn with emission, so it glows)
		float lx = lightHalfX, lz = lightHalfZ;
		addQuad(glm::vec3(-lx, h - 1, -lz), glm::vec3(lx, h - 1, -lz), glm::vec3(lx, h - 1, lz), glm::vec3(-lx, h - 1, lz), glm::vec3(0, -1, 0), one);
		lightEnd = (int)index_buffer_data.size();

		// Back and front walls (always white)
		addWallWithDoor(glm::vec3(-s, 0, -w), glm::vec3(1, 0, 0), glm::vec3(0, 0, 1), white);	// back wall (z = -w)
		addWallWithDoor(glm::vec3(s, 0, w), glm::vec3(-1, 0, 0), glm::vec3(0, 0, -1), white);	// front wall (z = +w)
		whiteWallsEnd = (int)index_buffer_data.size();

		// Left and right walls (coloured per room)
		addWallWithDoor(glm::vec3(-w, 0, s), glm::vec3(0, 0, -1), glm::vec3(1, 0, 0), one);	// left wall (x = -w)
		leftWallEnd = (int)index_buffer_data.size();
		addWallWithDoor(glm::vec3(w, 0, -s), glm::vec3(0, 0, 1), glm::vec3(-1, 0, 0), one);	// right wall (x = +w)
	}

	void initialize(GLuint program) {
		buildGeometry();
		programID = program;

		// Create a vertex array object
		glGenVertexArrays(1, &vertexArrayID);
		glBindVertexArray(vertexArrayID);

		// Create a vertex buffer object to store the vertex data
		glGenBuffers(1, &vertexBufferID);
		glBindBuffer(GL_ARRAY_BUFFER, vertexBufferID);
		glBufferData(GL_ARRAY_BUFFER, vertex_buffer_data.size() * sizeof(GLfloat), vertex_buffer_data.data(), GL_STATIC_DRAW);

		// Create a vertex buffer object to store the color data
		glGenBuffers(1, &colorBufferID);
		glBindBuffer(GL_ARRAY_BUFFER, colorBufferID);
		glBufferData(GL_ARRAY_BUFFER, color_buffer_data.size() * sizeof(GLfloat), color_buffer_data.data(), GL_STATIC_DRAW);

		// Create a vertex buffer object to store the vertex normals
		glGenBuffers(1, &normalBufferID);
		glBindBuffer(GL_ARRAY_BUFFER, normalBufferID);
		glBufferData(GL_ARRAY_BUFFER, normal_buffer_data.size() * sizeof(GLfloat), normal_buffer_data.data(), GL_STATIC_DRAW);

		// Create a vertex buffer object to store the UV data (as in Lab 2)
		glGenBuffers(1, &uvBufferID);
		glBindBuffer(GL_ARRAY_BUFFER, uvBufferID);
		glBufferData(GL_ARRAY_BUFFER, uv_buffer_data.size() * sizeof(GLfloat), uv_buffer_data.data(), GL_STATIC_DRAW);

		// Create an index buffer object to store the index data that defines triangle faces
		glGenBuffers(1, &indexBufferID);
		glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, indexBufferID);
		glBufferData(GL_ELEMENT_ARRAY_BUFFER, index_buffer_data.size() * sizeof(GLuint), index_buffer_data.data(), GL_STATIC_DRAW);
	}

	// Draws index range [first, last) of the mesh
	void drawRange(int first, int last) {
		glDrawElements(GL_TRIANGLES, last - first, GL_UNSIGNED_INT, (void*)(first * sizeof(GLuint)));	// byte offset into the index buffer
	}

	// Draws the shell once for every room in 'rooms'
	void render(glm::mat4 vp, GLuint shadowTexture, const std::vector<RoomInfo> &rooms) {
		glUseProgram(programID);
		glBindVertexArray(vertexArrayID);

		glEnableVertexAttribArray(0);
		glBindBuffer(GL_ARRAY_BUFFER, vertexBufferID);
		glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, 0, 0);

		glEnableVertexAttribArray(1);
		glBindBuffer(GL_ARRAY_BUFFER, colorBufferID);
		glVertexAttribPointer(1, 3, GL_FLOAT, GL_FALSE, 0, 0);

		glEnableVertexAttribArray(2);
		glBindBuffer(GL_ARRAY_BUFFER, normalBufferID);
		glVertexAttribPointer(2, 3, GL_FLOAT, GL_FALSE, 0, 0);

		glEnableVertexAttribArray(3);
		glBindBuffer(GL_ARRAY_BUFFER, uvBufferID);
		glVertexAttribPointer(3, 2, GL_FLOAT, GL_FALSE, 0, 0);

		glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, indexBufferID);

		setSceneUniforms(programID, vp, shadowTexture);
		GLuint roomOffsetID = glGetUniformLocation(programID, "roomOffset");
		GLuint tintID = glGetUniformLocation(programID, "tint");
		GLuint emissionID = glGetUniformLocation(programID, "emission");
		glm::vec3 one(1.0f);
		glm::vec3 zero(0.0f);

		GLuint patternID = glGetUniformLocation(programID, "pattern");

		for (size_t i = 0; i < rooms.size(); i++) {
			glUniform3fv(roomOffsetID, 1, &rooms[i].offset[0]);
			glUniform3fv(tintID, 1, &one[0]);
			glUniform3fv(emissionID, 1, &zero[0]);

			// Chessboard floor (8 x 8 squares per room, like a real board) and plaster ceiling
			glUniform1f(patternID, (float)CHESSBOARD);
			drawRange(0, floorEnd);
			glUniform1f(patternID, (float)PLASTER);
			drawRange(floorEnd, ceilingEnd);
			glUniform3fv(emissionID, 1, &lightPanelEmission[0]);	// the light panel glows
			drawRange(ceilingEnd, lightEnd);
			glUniform3fv(emissionID, 1, &zero[0]);

			// Walls with this room's pattern and colours
			glUniform1f(patternID, (float)rooms[i].wallPattern);
			drawRange(lightEnd, whiteWallsEnd);
			glUniform3fv(tintID, 1, &rooms[i].leftColor[0]);
			drawRange(whiteWallsEnd, leftWallEnd);
			glUniform3fv(tintID, 1, &rooms[i].rightColor[0]);
			drawRange(leftWallEnd, (int)index_buffer_data.size());
		}

		glDisableVertexAttribArray(0);
		glDisableVertexAttribArray(1);
		glDisableVertexAttribArray(2);
		glDisableVertexAttribArray(3);
	}

	void cleanup() {
		glDeleteBuffers(1, &vertexBufferID);
		glDeleteBuffers(1, &colorBufferID);
		glDeleteBuffers(1, &normalBufferID);
		glDeleteBuffers(1, &uvBufferID);
		glDeleteBuffers(1, &indexBufferID);
		glDeleteVertexArrays(1, &vertexArrayID);
	}
};

// ---------------------------------------------------------------------------
// Foreground objects drawn with instancing: one mesh (a block or a sphere)
// and a list of per-instance model matrices, colours and patterns. All the blocks in
// all 81 rooms are drawn with a single glDrawElementsInstanced call.
// ---------------------------------------------------------------------------
struct InstancedMesh {
	std::vector<GLfloat> vertex_buffer_data;
	std::vector<GLfloat> normal_buffer_data;
	std::vector<GLfloat> uv_buffer_data;
	std::vector<GLuint> index_buffer_data;

	// Per-instance data, refilled whenever the camera moves into another room
	std::vector<glm::mat4> instanceModels;
	std::vector<glm::vec4> instanceColors;	// rgb = colour, a = pattern (layer of the texture array)

	// OpenGL buffers
	GLuint vertexArrayID;
	GLuint vertexBufferID;
	GLuint normalBufferID;
	GLuint uvBufferID;
	GLuint indexBufferID;
	GLuint modelBufferID;
	GLuint colorBufferID;

	bool scaleUV;		// true for blocks: the pattern keeps its size on big and small blocks
	GLuint programID;

	void addVertex(glm::vec3 p, glm::vec3 normal, glm::vec2 uv) {
		vertex_buffer_data.push_back(p.x);
		vertex_buffer_data.push_back(p.y);
		vertex_buffer_data.push_back(p.z);
		normal_buffer_data.push_back(normal.x);
		normal_buffer_data.push_back(normal.y);
		normal_buffer_data.push_back(normal.z);
		uv_buffer_data.push_back(uv.x);
		uv_buffer_data.push_back(uv.y);
	}

	// Texture coordinates of a point on the unit sphere: the pattern goes 4 times around
	// it (longitude) and 2 times from top to bottom (latitude)
	static glm::vec2 sphereUV(float longitude, float latitude) {
		return glm::vec2(4.0f * longitude / (2.0f * (float)M_PI), 2.0f * latitude / (float)M_PI);
	}

	void addQuad(glm::vec3 a, glm::vec3 b, glm::vec3 c, glm::vec3 d, glm::vec3 normal) {
		GLuint start = (GLuint)(vertex_buffer_data.size() / 3);
		addVertex(a, normal, planarUV(a, normal));
		addVertex(b, normal, planarUV(b, normal));
		addVertex(c, normal, planarUV(c, normal));
		addVertex(d, normal, planarUV(d, normal));
		addQuadIndices(index_buffer_data, start, a, b, c, normal);
	}

	// Unit block standing on the floor: x and z in [-0.5, 0.5], y in [0, 1].
	// No bottom face, because it is never seen.
	void buildBlock() {
		scaleUV = true;
		glm::vec3 p[8] = {
			glm::vec3(-0.5f, 0, -0.5f), glm::vec3(0.5f, 0, -0.5f), glm::vec3(0.5f, 0, 0.5f), glm::vec3(-0.5f, 0, 0.5f),	// bottom
			glm::vec3(-0.5f, 1, -0.5f), glm::vec3(0.5f, 1, -0.5f), glm::vec3(0.5f, 1, 0.5f), glm::vec3(-0.5f, 1, 0.5f)		// top
		};
		addQuad(p[4], p[5], p[6], p[7], glm::vec3(0, 1, 0));	// top
		addQuad(p[0], p[1], p[5], p[4], glm::vec3(0, 0, -1));	// back
		addQuad(p[3], p[2], p[6], p[7], glm::vec3(0, 0, 1));	// front
		addQuad(p[0], p[3], p[7], p[4], glm::vec3(-1, 0, 0));	// left
		addQuad(p[1], p[2], p[6], p[5], glm::vec3(1, 0, 0));	// right
	}

	// Unit sphere (radius 1) made of stacks (latitude) and slices (longitude).
	// For a sphere centred on the origin the normal is just the position.
	void buildSphere(int stacks, int slices) {
		scaleUV = false;
		for (int i = 0; i <= stacks; i++) {
			float phi = (float)M_PI * i / stacks;				// 0 at the top, pi at the bottom
			for (int j = 0; j <= slices; j++) {
				float theta = 2.0f * (float)M_PI * j / slices;	// around the y axis
				glm::vec3 p(sin(phi) * cos(theta), cos(phi), sin(phi) * sin(theta));
				addVertex(p, p, sphereUV(theta, phi));
			}
		}
		for (int i = 0; i < stacks; i++) {
			for (int j = 0; j < slices; j++) {
				GLuint a = i * (slices + 1) + j;	// this ring
				GLuint b = a + slices + 1;			// the ring below
				// Two triangles per patch, counter-clockwise seen from outside
				index_buffer_data.push_back(a);     index_buffer_data.push_back(a + 1); index_buffer_data.push_back(b);
				index_buffer_data.push_back(a + 1); index_buffer_data.push_back(b + 1); index_buffer_data.push_back(b);
			}
		}
	}

	void initialize(GLuint program) {
		programID = program;

		glGenVertexArrays(1, &vertexArrayID);
		glBindVertexArray(vertexArrayID);

		glGenBuffers(1, &vertexBufferID);
		glBindBuffer(GL_ARRAY_BUFFER, vertexBufferID);
		glBufferData(GL_ARRAY_BUFFER, vertex_buffer_data.size() * sizeof(GLfloat), vertex_buffer_data.data(), GL_STATIC_DRAW);

		glGenBuffers(1, &normalBufferID);
		glBindBuffer(GL_ARRAY_BUFFER, normalBufferID);
		glBufferData(GL_ARRAY_BUFFER, normal_buffer_data.size() * sizeof(GLfloat), normal_buffer_data.data(), GL_STATIC_DRAW);

		glGenBuffers(1, &indexBufferID);
		glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, indexBufferID);
		glBufferData(GL_ELEMENT_ARRAY_BUFFER, index_buffer_data.size() * sizeof(GLuint), index_buffer_data.data(), GL_STATIC_DRAW);

		glGenBuffers(1, &uvBufferID);
		glBindBuffer(GL_ARRAY_BUFFER, uvBufferID);
		glBufferData(GL_ARRAY_BUFFER, uv_buffer_data.size() * sizeof(GLfloat), uv_buffer_data.data(), GL_STATIC_DRAW);

		// Instance buffers are filled later by updateInstances()
		glGenBuffers(1, &modelBufferID);
		glGenBuffers(1, &colorBufferID);
	}

	// Uploads the per-instance data (called when the grid of rooms changes)
	void updateInstances() {
		glBindBuffer(GL_ARRAY_BUFFER, modelBufferID);
		glBufferData(GL_ARRAY_BUFFER, instanceModels.size() * sizeof(glm::mat4), instanceModels.data(), GL_DYNAMIC_DRAW);
		glBindBuffer(GL_ARRAY_BUFFER, colorBufferID);
		glBufferData(GL_ARRAY_BUFFER, instanceColors.size() * sizeof(glm::vec4), instanceColors.data(), GL_DYNAMIC_DRAW);
	}

	void render(glm::mat4 vp, GLuint shadowTexture) {
		if (instanceModels.empty()) return;

		glUseProgram(programID);
		glBindVertexArray(vertexArrayID);

		// Per-vertex data
		glEnableVertexAttribArray(0);
		glBindBuffer(GL_ARRAY_BUFFER, vertexBufferID);
		glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, 0, 0);

		glEnableVertexAttribArray(2);
		glBindBuffer(GL_ARRAY_BUFFER, normalBufferID);
		glVertexAttribPointer(2, 3, GL_FLOAT, GL_FALSE, 0, 0);

		glEnableVertexAttribArray(3);
		glBindBuffer(GL_ARRAY_BUFFER, uvBufferID);
		glVertexAttribPointer(3, 2, GL_FLOAT, GL_FALSE, 0, 0);

		// Per-instance colour and pattern: the divisor of 1 means "advance once per instance, not per vertex"
		glEnableVertexAttribArray(1);
		glBindBuffer(GL_ARRAY_BUFFER, colorBufferID);
		glVertexAttribPointer(1, 4, GL_FLOAT, GL_FALSE, 0, 0);
		glVertexAttribDivisor(1, 1);

		// Per-instance model matrix: a mat4 attribute takes 4 locations (one vec4 column each)
		glBindBuffer(GL_ARRAY_BUFFER, modelBufferID);
		for (int c = 0; c < 4; c++) {
			glEnableVertexAttribArray(4 + c);
			glVertexAttribPointer(4 + c, 4, GL_FLOAT, GL_FALSE, sizeof(glm::mat4), (void*)(c * sizeof(glm::vec4)));
			glVertexAttribDivisor(4 + c, 1);
		}

		glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, indexBufferID);

		setSceneUniforms(programID, vp, shadowTexture);
		glUniform1i(glGetUniformLocation(programID, "scaleUV"), scaleUV ? 1 : 0);

		// One draw call for all instances
		glDrawElementsInstanced(GL_TRIANGLES, (GLsizei)index_buffer_data.size(), GL_UNSIGNED_INT, (void*)0, (GLsizei)instanceModels.size());

		glDisableVertexAttribArray(0);
		glDisableVertexAttribArray(1);
		glDisableVertexAttribArray(2);
		glDisableVertexAttribArray(3);
		for (int c = 0; c < 4; c++) glDisableVertexAttribArray(4 + c);
	}

	void cleanup() {
		glDeleteBuffers(1, &vertexBufferID);
		glDeleteBuffers(1, &normalBufferID);
		glDeleteBuffers(1, &uvBufferID);
		glDeleteBuffers(1, &indexBufferID);
		glDeleteBuffers(1, &modelBufferID);
		glDeleteBuffers(1, &colorBufferID);
		glDeleteVertexArrays(1, &vertexArrayID);
	}
};

// ---------------------------------------------------------------------------
// Skinned character: the jogging bot from Lab 4 (glTF loaded with tinygltf,
// keyframe animation, linear blend skinning). The code is Lab 4's MyBot with
// three changes: it is shaded by room.frag like the rest of the scene, it has
// a model matrix to place it in the world, and the clip is played "in place"
// (see updateAnimation) so that we can move it along our own path.
// ---------------------------------------------------------------------------
#define BUFFER_OFFSET(i) ((char *)NULL + (i))

struct MyBot {
	// Shader variable IDs
	GLuint modelMatrixID;
	GLuint jointMatricesID;
	GLuint tintID;
	GLuint programID;

	glm::mat4 modelMatrix;	// where the character is in the world (set every frame by main)
	glm::vec3 color;

	tinygltf::Model model;

	// Each VAO corresponds to each mesh primitive in the GLTF model
	struct PrimitiveObject {
		GLuint vao;
		std::map<int, GLuint> vbos;
	};
	std::vector<PrimitiveObject> primitiveObjects;

	// Skinning
	struct SkinObject {
		// Transforms the geometry into the space of the respective joint
		std::vector<glm::mat4> inverseBindMatrices;

		// Transforms the geometry following the movement of the joints
		std::vector<glm::mat4> globalJointTransforms;

		// Combined transforms
		std::vector<glm::mat4> jointMatrices;
	};
	std::vector<SkinObject> skinObjects;

	// Animation
	struct SamplerObject {
		std::vector<float> input;	// keyframe times (the values are read from the glTF buffer in updateAnimation)
	};
	struct AnimationObject {
		std::vector<SamplerObject> samplers;	// Animation data
	};
	std::vector<AnimationObject> animationObjects;

	glm::mat4 getNodeTransform(const tinygltf::Node& node) {
		glm::mat4 transform(1.0f);

		if (node.matrix.size() == 16) {
			transform = glm::make_mat4(node.matrix.data());
		} else {
			if (node.translation.size() == 3) {
				transform = glm::translate(transform, glm::vec3(node.translation[0], node.translation[1], node.translation[2]));
			}
			if (node.rotation.size() == 4) {
				glm::quat q(node.rotation[3], node.rotation[0], node.rotation[1], node.rotation[2]);
				transform *= glm::mat4_cast(q);
			}
			if (node.scale.size() == 3) {
				transform = glm::scale(transform, glm::vec3(node.scale[0], node.scale[1], node.scale[2]));
			}
		}
		return transform;
	}

	void computeLocalNodeTransform(const tinygltf::Model& model, int nodeIndex, std::vector<glm::mat4> &localTransforms) {
		if (nodeIndex < 0 || nodeIndex >= (int)localTransforms.size()) return;

		// First we compute the rest-pose local transform of this node
		const tinygltf::Node &node = model.nodes[nodeIndex];
		localTransforms[nodeIndex] = getNodeTransform(node);

		// Then recursively the local transforms of all children of this node
		for (int childIndex : node.children) {
			computeLocalNodeTransform(model, childIndex, localTransforms);
		}
	}

	void computeGlobalNodeTransform(const tinygltf::Model& model, const std::vector<glm::mat4> &localTransforms,
		int nodeIndex, const glm::mat4& parentTransform, std::vector<glm::mat4> &globalTransforms) {
		if (nodeIndex < 0 || nodeIndex >= (int)localTransforms.size()) return;

		// Global = parent's global * local
		glm::mat4 globalTransform = parentTransform * localTransforms[nodeIndex];
		globalTransforms[nodeIndex] = globalTransform;

		for (int childIndex : model.nodes[nodeIndex].children) {
			computeGlobalNodeTransform(model, localTransforms, childIndex, globalTransform, globalTransforms);
		}
	}

	std::vector<SkinObject> prepareSkinning(const tinygltf::Model &model) {
		std::vector<SkinObject> skinObjects;

		// The model's exporter limits each vertex to 4 joints, which is what the shader expects.
		for (size_t i = 0; i < model.skins.size(); i++) {
			SkinObject skinObject;

			const tinygltf::Skin &skin = model.skins[i];

			// Read inverseBindMatrices
			const tinygltf::Accessor &accessor = model.accessors[skin.inverseBindMatrices];
			assert(accessor.type == TINYGLTF_TYPE_MAT4);
			const tinygltf::BufferView &bufferView = model.bufferViews[accessor.bufferView];
			const tinygltf::Buffer &buffer = model.buffers[bufferView.buffer];
			const float *ptr = reinterpret_cast<const float *>(buffer.data.data() + accessor.byteOffset + bufferView.byteOffset);

			skinObject.inverseBindMatrices.resize(accessor.count);
			for (size_t j = 0; j < accessor.count; j++) {
				float m[16];
				memcpy(m, ptr + j * 16, 16 * sizeof(float));
				skinObject.inverseBindMatrices[j] = glm::make_mat4(m);
			}

			assert(skin.joints.size() == accessor.count);

			skinObject.globalJointTransforms.resize(skin.joints.size());
			skinObject.jointMatrices.resize(skin.joints.size());

			// Global transforms of all joints in the rest pose
			int rootNodeIndex = skin.joints[0];
			std::vector<glm::mat4> localNodeTransforms(model.nodes.size(), glm::mat4(1.0f));
			std::vector<glm::mat4> globalNodeTransforms(model.nodes.size(), glm::mat4(1.0f));
			computeLocalNodeTransform(model, rootNodeIndex, localNodeTransforms);
			computeGlobalNodeTransform(model, localNodeTransforms, rootNodeIndex, glm::mat4(1.0f), globalNodeTransforms);

			// Joint matrix = global joint transform * inverse bind matrix
			for (size_t j = 0; j < skin.joints.size(); ++j) {
				skinObject.globalJointTransforms[j] = globalNodeTransforms[skin.joints[j]];
				skinObject.jointMatrices[j] = skinObject.globalJointTransforms[j] * skinObject.inverseBindMatrices[j];
			}

			skinObjects.push_back(skinObject);
		}
		return skinObjects;
	}

	int findKeyframeIndex(const std::vector<float>& times, float animationTime) {
		int left = 0;
		int right = (int)times.size() - 1;

		while (left <= right) {
			int mid = (left + right) / 2;

			if (mid + 1 < (int)times.size() && times[mid] <= animationTime && animationTime < times[mid + 1]) {
				return mid;
			}
			else if (times[mid] > animationTime) {
				right = mid - 1;
			}
			else { // animationTime >= times[mid + 1]
				left = mid + 1;
			}
		}

		// Target not found
		return (int)times.size() - 2;
	}

	std::vector<AnimationObject> prepareAnimation(const tinygltf::Model &model) {
		std::vector<AnimationObject> animationObjects;
		for (const auto &anim : model.animations) {
			AnimationObject animationObject;

			for (const auto &sampler : anim.samplers) {
				SamplerObject samplerObject;

				const tinygltf::Accessor &inputAccessor = model.accessors[sampler.input];
				const tinygltf::BufferView &inputBufferView = model.bufferViews[inputAccessor.bufferView];
				const tinygltf::Buffer &inputBuffer = model.buffers[inputBufferView.buffer];

				assert(inputAccessor.componentType == TINYGLTF_COMPONENT_TYPE_FLOAT);
				assert(inputAccessor.type == TINYGLTF_TYPE_SCALAR);

				// Input (time) values
				samplerObject.input.resize(inputAccessor.count);
				const unsigned char *inputPtr = &inputBuffer.data[inputBufferView.byteOffset + inputAccessor.byteOffset];
				int stride = inputAccessor.ByteStride(inputBufferView);
				for (size_t i = 0; i < inputAccessor.count; ++i) {
					samplerObject.input[i] = *reinterpret_cast<const float*>(inputPtr + i * stride);
				}

				animationObject.samplers.push_back(samplerObject);
			}

			animationObjects.push_back(animationObject);
		}
		return animationObjects;
	}

	void updateAnimation(const tinygltf::Model &model, const tinygltf::Animation &anim, const AnimationObject &animationObject,
		float time, std::vector<glm::mat4> &nodeTransforms) {

		// The root joint (the hips). The jogging clip moves and turns the hips around the
		// recording studio ("root motion"). We take that out below, so the character jogs
		// on the spot, facing +Z, and main() moves and turns it along its own path.
		int rootJoint = model.skins[0].joints[0];

		// There are many channels so we have to accumulate the transforms
		for (const auto &channel : anim.channels) {

			int targetNodeIndex = channel.target_node;
			const auto &sampler = anim.samplers[channel.sampler];

			// Access output (value) data for the channel
			const tinygltf::Accessor &outputAccessor = model.accessors[sampler.output];
			const tinygltf::BufferView &outputBufferView = model.bufferViews[outputAccessor.bufferView];
			const tinygltf::Buffer &outputBuffer = model.buffers[outputBufferView.buffer];

			// Calculate current animation time (wrap if necessary)
			const std::vector<float> &times = animationObject.samplers[channel.sampler].input;
			float animationTime = fmod(time, times.back());

			// Find the keyframe for the current animation time
			int keyframeIndex = 0;
			if (times.size() >= 2 && animationTime >= times[0]) {
				keyframeIndex = findKeyframeIndex(times, animationTime);
			}
			int nextKeyframeIndex = (keyframeIndex + 1 < (int)times.size()) ? keyframeIndex + 1 : keyframeIndex;

			const unsigned char *outputPtr = &outputBuffer.data[outputBufferView.byteOffset + outputAccessor.byteOffset];

			// Interpolation factor t between the two keyframes
			float t = 0.0f;
			float dt = times[nextKeyframeIndex] - times[keyframeIndex];
			if (dt > 0.0f) {
				t = glm::clamp((animationTime - times[keyframeIndex]) / dt, 0.0f, 1.0f);
			}

			if (channel.target_path == "translation") {
				glm::vec3 translation0, translation1;
				memcpy(&translation0, outputPtr + keyframeIndex * 3 * sizeof(float), 3 * sizeof(float));
				memcpy(&translation1, outputPtr + nextKeyframeIndex * 3 * sizeof(float), 3 * sizeof(float));
				glm::vec3 translation = glm::mix(translation0, translation1, t);

				// In place: keep only the up/down bounce of the hips
				if (targetNodeIndex == rootJoint) {
					translation.x = 0.0f;
					translation.z = 0.0f;
				}
				nodeTransforms[targetNodeIndex] = glm::translate(nodeTransforms[targetNodeIndex], translation);
			} else if (channel.target_path == "rotation") {
				glm::quat rotation0, rotation1;
				memcpy(&rotation0, outputPtr + keyframeIndex * 4 * sizeof(float), 4 * sizeof(float));
				memcpy(&rotation1, outputPtr + nextKeyframeIndex * 4 * sizeof(float), 4 * sizeof(float));
				glm::quat rotation = glm::normalize(glm::slerp(rotation0, rotation1, t));

				// In place: remove the heading (the turn about the vertical axis) of the hips.
				// The hips' forward axis (local +Z) is turned by the rotation; its angle in the
				// ground plane is the heading, so turning back by that angle makes it face +Z.
				if (targetNodeIndex == rootJoint) {
					glm::vec3 forward = glm::mat3_cast(rotation) * glm::vec3(0.0f, 0.0f, 1.0f);
					float heading = atan2(forward.x, forward.z);
					rotation = glm::angleAxis(-heading, glm::vec3(0.0f, 1.0f, 0.0f)) * rotation;
				}
				nodeTransforms[targetNodeIndex] *= glm::mat4_cast(rotation);
			} else if (channel.target_path == "scale") {
				glm::vec3 scale0, scale1;
				memcpy(&scale0, outputPtr + keyframeIndex * 3 * sizeof(float), 3 * sizeof(float));
				memcpy(&scale1, outputPtr + nextKeyframeIndex * 3 * sizeof(float), 3 * sizeof(float));
				glm::vec3 scale = glm::mix(scale0, scale1, t);
				nodeTransforms[targetNodeIndex] = glm::scale(nodeTransforms[targetNodeIndex], scale);
			}
		}
	}

	void updateSkinning(const std::vector<glm::mat4> &nodeTransforms) {
		// For each skin, update the joint matrices based on the current node transforms
		for (size_t i = 0; i < skinObjects.size(); ++i) {
			const tinygltf::Skin &skin = model.skins[i];
			for (size_t j = 0; j < skin.joints.size(); ++j) {
				skinObjects[i].globalJointTransforms[j] = nodeTransforms[skin.joints[j]];
				skinObjects[i].jointMatrices[j] = skinObjects[i].globalJointTransforms[j] * skinObjects[i].inverseBindMatrices[j];
			}
		}
	}

	void update(float time) {
		if (model.animations.size() > 0 && model.skins.size() > 0) {
			// The first animation is the jogging clip
			const tinygltf::Animation &animation = model.animations[0];
			const AnimationObject &animationObject = animationObjects[0];
			const tinygltf::Skin &skin = model.skins[0];

			// Local transforms of all nodes at this time
			std::vector<glm::mat4> nodeTransforms(model.nodes.size(), glm::mat4(1.0f));
			updateAnimation(model, animation, animationObject, time, nodeTransforms);

			// Global transforms of all nodes, starting from the root joint
			int rootNodeIndex = skin.joints[0];
			std::vector<glm::mat4> globalNodeTransforms(model.nodes.size(), glm::mat4(1.0f));
			computeGlobalNodeTransform(model, nodeTransforms, rootNodeIndex, glm::mat4(1.0f), globalNodeTransforms);

			// Joint matrices for skinning
			updateSkinning(globalNodeTransforms);
		}
	}

	bool loadModel(tinygltf::Model &model, const char *filename) {
		tinygltf::TinyGLTF loader;
		std::string err;
		std::string warn;

		bool res = loader.LoadASCIIFromFile(&model, &err, &warn, filename);
		if (!warn.empty()) {
			std::cout << "WARN: " << warn << std::endl;
		}

		if (!err.empty()) {
			std::cout << "ERR: " << err << std::endl;
		}

		if (!res)
			std::cout << "Failed to load glTF: " << filename << std::endl;
		else
			std::cout << "Loaded glTF: " << filename << std::endl;

		return res;
	}

	void initialize(GLuint program, glm::vec3 botColor) {
		programID = program;
		color = botColor;
		modelMatrix = glm::mat4(1.0f);

		if (!loadModel(model, "../src/model/bot/bot.gltf")) {
			return;
		}

		// Prepare buffers for rendering
		primitiveObjects = bindModel(model);

		// Prepare joint matrices
		skinObjects = prepareSkinning(model);

		// Prepare animation data
		animationObjects = prepareAnimation(model);

		// Get a handle for GLSL variables
		modelMatrixID = glGetUniformLocation(programID, "M");
		jointMatricesID = glGetUniformLocation(programID, "jointMatrices");
		tintID = glGetUniformLocation(programID, "tint");
	}

	void bindMesh(std::vector<PrimitiveObject> &primitiveObjects, tinygltf::Model &model, tinygltf::Mesh &mesh) {

		std::map<int, GLuint> vbos;
		for (size_t i = 0; i < model.bufferViews.size(); ++i) {
			const tinygltf::BufferView &bufferView = model.bufferViews[i];

			int target = bufferView.target;

			if (bufferView.target == 0) {
				// The bufferView with target == 0 holds the inverse bind matrices,
				// which are read on the CPU (prepareSkinning), not drawn
				continue;
			}

			const tinygltf::Buffer &buffer = model.buffers[bufferView.buffer];
			GLuint vbo;
			glGenBuffers(1, &vbo);
			glBindBuffer(target, vbo);
			glBufferData(target, bufferView.byteLength, &buffer.data.at(0) + bufferView.byteOffset, GL_STATIC_DRAW);

			vbos[(int)i] = vbo;
		}

		// Each mesh can contain several primitives (or parts), each we need to
		// bind to an OpenGL vertex array object
		for (size_t i = 0; i < mesh.primitives.size(); ++i) {

			tinygltf::Primitive primitive = mesh.primitives[i];

			GLuint vao;
			glGenVertexArrays(1, &vao);
			glBindVertexArray(vao);

			for (auto &attrib : primitive.attributes) {
				tinygltf::Accessor accessor = model.accessors[attrib.second];
				int byteStride = accessor.ByteStride(model.bufferViews[accessor.bufferView]);
				glBindBuffer(GL_ARRAY_BUFFER, vbos[accessor.bufferView]);

				int size = 1;
				if (accessor.type != TINYGLTF_TYPE_SCALAR) {
					size = accessor.type;
				}

				int vaa = -1;
				if (attrib.first.compare("POSITION") == 0) vaa = 0;
				if (attrib.first.compare("NORMAL") == 0) vaa = 1;
				if (attrib.first.compare("TEXCOORD_0") == 0) vaa = 2;
				if (attrib.first.compare("JOINTS_0") == 0) vaa = 3;
				if (attrib.first.compare("WEIGHTS_0") == 0) vaa = 4;
				if (vaa > -1) {
					glEnableVertexAttribArray(vaa);
					glVertexAttribPointer(vaa, size, accessor.componentType,
										accessor.normalized ? GL_TRUE : GL_FALSE,
										byteStride, BUFFER_OFFSET(accessor.byteOffset));
				} else {
					std::cout << "vaa missing: " << attrib.first << std::endl;
				}
			}

			// Record VAO for later use
			PrimitiveObject primitiveObject;
			primitiveObject.vao = vao;
			primitiveObject.vbos = vbos;
			primitiveObjects.push_back(primitiveObject);

			glBindVertexArray(0);
		}
	}

	void bindModelNodes(std::vector<PrimitiveObject> &primitiveObjects, tinygltf::Model &model, tinygltf::Node &node) {
		// Bind buffers for the current mesh at the node
		if ((node.mesh >= 0) && (node.mesh < (int)model.meshes.size())) {
			bindMesh(primitiveObjects, model, model.meshes[node.mesh]);
		}

		// Recursive into children nodes
		for (size_t i = 0; i < node.children.size(); i++) {
			assert((node.children[i] >= 0) && (node.children[i] < (int)model.nodes.size()));
			bindModelNodes(primitiveObjects, model, model.nodes[node.children[i]]);
		}
	}

	std::vector<PrimitiveObject> bindModel(tinygltf::Model &model) {
		std::vector<PrimitiveObject> primitiveObjects;

		const tinygltf::Scene &scene = model.scenes[model.defaultScene];
		for (size_t i = 0; i < scene.nodes.size(); ++i) {
			assert((scene.nodes[i] >= 0) && (scene.nodes[i] < (int)model.nodes.size()));
			bindModelNodes(primitiveObjects, model, model.nodes[scene.nodes[i]]);
		}

		return primitiveObjects;
	}

	void drawMesh(const std::vector<PrimitiveObject> &primitiveObjects, tinygltf::Model &model, tinygltf::Mesh &mesh) {
		for (size_t i = 0; i < mesh.primitives.size(); ++i)
		{
			GLuint vao = primitiveObjects[i].vao;
			std::map<int, GLuint> vbos = primitiveObjects[i].vbos;

			glBindVertexArray(vao);

			tinygltf::Primitive primitive = mesh.primitives[i];
			tinygltf::Accessor indexAccessor = model.accessors[primitive.indices];

			glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, vbos.at(indexAccessor.bufferView));

			glDrawElements(primitive.mode, (GLsizei)indexAccessor.count, indexAccessor.componentType,
						BUFFER_OFFSET(indexAccessor.byteOffset));

			glBindVertexArray(0);
		}
	}

	void drawModelNodes(const std::vector<PrimitiveObject>& primitiveObjects, tinygltf::Model &model, tinygltf::Node &node) {
		// Draw the mesh at the node, and recursively do so for children nodes
		if ((node.mesh >= 0) && (node.mesh < (int)model.meshes.size())) {
			drawMesh(primitiveObjects, model, model.meshes[node.mesh]);
		}
		for (size_t i = 0; i < node.children.size(); i++) {
			drawModelNodes(primitiveObjects, model, model.nodes[node.children[i]]);
		}
	}

	void drawModel(const std::vector<PrimitiveObject>& primitiveObjects, tinygltf::Model &model) {
		// Draw all nodes
		const tinygltf::Scene &scene = model.scenes[model.defaultScene];
		for (size_t i = 0; i < scene.nodes.size(); ++i) {
			drawModelNodes(primitiveObjects, model, model.nodes[scene.nodes[i]]);
		}
	}

	void render(glm::mat4 vp, GLuint shadowTexture) {
		if (primitiveObjects.empty()) return;	// model failed to load

		glUseProgram(programID);

		// Same lighting, shadow and fog uniforms as the rooms, plus the model matrix and colour
		setSceneUniforms(programID, vp, shadowTexture);
		glUniformMatrix4fv(modelMatrixID, 1, GL_FALSE, &modelMatrix[0][0]);
		glUniform3fv(tintID, 1, &color[0]);
		// The path tracer does not trace the animated character, so mark its pixels in the
		// G-buffer: the composite then keeps the OpenGL colour there
		glUniform1i(glGetUniformLocation(programID, "rasterOnly"), 1);

		// Set joint matrices for skinning
		if (!skinObjects.empty() && !skinObjects[0].jointMatrices.empty()) {
			glUniformMatrix4fv(jointMatricesID, (GLsizei)skinObjects[0].jointMatrices.size(), GL_FALSE,
				glm::value_ptr(skinObjects[0].jointMatrices[0]));
		}

		// Draw the GLTF model
		drawModel(primitiveObjects, model);
	}

	void cleanup() {
		// The VBOs are shared by all primitives (bindMesh), so delete them once
		if (!primitiveObjects.empty()) {
			for (auto &vbo : primitiveObjects[0].vbos) glDeleteBuffers(1, &vbo.second);
		}
		for (size_t i = 0; i < primitiveObjects.size(); i++) glDeleteVertexArrays(1, &primitiveObjects[i].vao);
	}
};

// ---------------------------------------------------------------------------
// The jogger's path: laps around the home room, through the centres of the
// eight rooms around it. The centre lines between doorways are always free
// (generateRoom keeps objects in the corners), so it never runs into anything.
// Positions are in world-grid coordinates (room (0, 0) of the world at the origin).
// ---------------------------------------------------------------------------
// Size of the skinned bot in its own units (measured from the posed mesh): about 60 tall,
// with the feet at y = 34 rather than 0. So it is moved down by 34 and scaled by 3 (~180 tall,
// a person in Cornell box cm).
const float botFootHeight = 34.0f;
const float botScale = 3.0f;
const float botPlayback = 4.0f;		// animation speed (the clip's time runs slowly, so play it 4x)
// Running speed that matches the clip, so the feet do not slide: the hips of the original
// clip travel ~15.2 units per clip second, times playback speed, times our scale.
const float botSpeed = 15.2f * botPlayback * botScale;	// ~180 units per second, one lap in ~25 s
const float botStartDistance = 260.0f;	// start at the left doorway of room (0, 1), the room the camera starts in
const float botTurnSpeed = 360.0f;		// degrees per second when turning at a corner
const glm::vec3 botColor(0.8f, 0.8f, 0.85f);

// Position along the lap after 'distance' units, and the direction of travel there
static glm::vec3 jogPath(float distance, glm::vec3 &direction) {
	float s = roomSize;	// corners at the centres of rooms (-1, 1), (1, 1), (1, -1), (-1, -1)
	const glm::vec3 corners[4] = {
		glm::vec3(-s, 0.0f, s), glm::vec3(s, 0.0f, s), glm::vec3(s, 0.0f, -s), glm::vec3(-s, 0.0f, -s)
	};
	float side = 2.0f * s;
	distance = fmod(distance, 4.0f * side);		// one lap is four sides

	int k = (int)(distance / side);				// which side we are on
	float t = (distance - k * side) / side;		// how far along it, 0..1
	glm::vec3 a = corners[k];
	glm::vec3 b = corners[(k + 1) % 4];
	direction = glm::normalize(b - a);
	return glm::mix(a, b, t);
}

// The rooms currently drawn (9 x 9 around the camera's room)
static std::vector<RoomInfo> rooms;

// ---------------------------------------------------------------------------
// Shadow map tiles. The rooms and objects never move, so the 25 shadow maps
// are only all redrawn when the grid of rooms changes. Every frame, only the
// tiles of the rooms the character is in are redrawn.
// ---------------------------------------------------------------------------
static bool redrawAllShadows = true;	// set when the world is regenerated
static bool rebuildTraceScene = true;	// same, for the path tracer's copy of the scene

// Renders the depth of one room's light into its tile of the atlas (the shadow FBO must be bound)
static void renderShadowTile(int tx, int tz, Room &room, InstancedMesh &blocks, InstancedMesh &spheres, MyBot &bot) {
	// Draw into this tile only. Geometry outside the light's frustum is clipped before
	// the viewport transform, so nothing spills into the neighbouring tiles. The scissor
	// test limits the clear to this tile as well.
	glViewport(tx * shadowTileSize, tz * shadowTileSize, shadowTileSize, shadowTileSize);
	glScissor(tx * shadowTileSize, tz * shadowTileSize, shadowTileSize, shadowTileSize);
	glEnable(GL_SCISSOR_TEST);
	glClear(GL_DEPTH_BUFFER_BIT);
	glDisable(GL_SCISSOR_TEST);

	glm::mat4 lightSpaceMatrix = lightSpaceMatrices[tz * shadowRooms + tx];

	// Only this room's shell is needed: the walls of the other rooms are outside it, so
	// they cannot cast shadows inside it. The objects are cheap (one instanced draw each).
	// Texture 0: the shadow map must not be bound while it is being written.
	std::vector<RoomInfo> shadowRoom(1);
	shadowRoom[0].offset = glm::vec3((tx - shadowRadius) * roomSize, 0.0f, (tz - shadowRadius) * roomSize);
	shadowRoom[0].leftColor = shadowRoom[0].rightColor = glm::vec3(1.0f);
	shadowRoom[0].wallPattern = PLASTER;	// (only the depth matters here)
	room.render(lightSpaceMatrix, 0, shadowRoom);
	blocks.render(lightSpaceMatrix, 0);
	spheres.render(lightSpaceMatrix, 0);
	bot.render(lightSpaceMatrix, 0);
}

// Marks the tiles of the rooms that the character (a square of +-radius around its
// position) is touching. Usually one room, two while it runs through a doorway.
static void markCharacterTiles(glm::vec3 position, float radius, bool redraw[]) {
	for (int corner = 0; corner < 4; corner++) {
		float x = position.x + ((corner & 1) ? radius : -radius);
		float z = position.z + ((corner & 2) ? radius : -radius);
		int tx = (int)floor(x / roomSize + 0.5f) + shadowRadius;
		int tz = (int)floor(z / roomSize + 0.5f) + shadowRadius;
		if (tx >= 0 && tx < shadowRooms && tz >= 0 && tz < shadowRooms)
			redraw[tz * shadowRooms + tx] = true;
	}
}

// Picks the look of a block at random: mirror, glass, or one of three patterned materials.
// Returned as (rgb colour, pattern), the format of InstancedMesh::instanceColors.
static glm::vec4 randomBlockLook(std::mt19937 &rng) {
	int kind = rng() % 6;
	if (kind == 0) return glm::vec4(mirrorColor, POLISHED);
	if (kind == 1) return glm::vec4(glassColor, POLISHED);
	if (kind == 2) return glm::vec4(orange, BRICKS);
	if (kind == 3) return glm::vec4(white, CHECKS);
	return glm::vec4(white, WOOD);
}

// Fills in one room's wall colours, blocks and sphere from its world grid coordinates
// (gx, gz). 'offset' is where the room is drawn, relative to the origin room.
static void generateRoom(int gx, int gz, glm::vec3 offset, InstancedMesh &blocks, InstancedMesh &spheres) {
	RoomInfo info;
	info.offset = offset;

	// Room (0, 0) of the world is the classic Cornell box (blocks from the Lab 3 data)
	if (gx == 0 && gz == 0) {
		info.leftColor = red;
		info.rightColor = green;
		info.wallPattern = PLASTER;
		rooms.push_back(info);
		blocks.instanceModels.push_back(blockMatrix(offset + glm::vec3(92.5f, 0.0f, 111.0f), glm::vec3(166.0f, 165.0f, 166.0f), -16.7f));	// short block
		blocks.instanceColors.push_back(glm::vec4(white, WOOD));
		blocks.instanceModels.push_back(blockMatrix(offset + glm::vec3(-90.5f, 0.0f, -71.0f), glm::vec3(166.0f, 330.0f, 166.0f), 17.2f));	// tall block
		blocks.instanceColors.push_back(glm::vec4(mirrorColor, POLISHED));
		return;
	}

	// The same room coordinates always give the same seed, so the same content
	std::mt19937 rng(hashRoom(gx, gz));
	std::mt19937 lookRng(hashRoom(gx, gz) + 1);	// a second generator for the patterns and block materials

	int pair = rng() % numWallPairs;
	info.leftColor = wallPairs[pair][0];
	info.rightColor = wallPairs[pair][1];
	info.wallPattern = wallPatterns[lookRng() % numWallPatterns];
	rooms.push_back(info);

	// Objects go in the four corners (quadrants) of the room, so the cross-shaped path
	// between the doorways stays free. Shuffle the quadrants and give one to each object.
	int quadrants[4] = { 0, 1, 2, 3 };
	std::shuffle(quadrants, quadrants + 4, rng);

	int numBlocks = 1 + rng() % 3;	// 1 to 3 blocks
	for (int i = 0; i < numBlocks; i++) {
		float sx = (quadrants[i] & 1) ? 1.0f : -1.0f;
		float sz = (quadrants[i] & 2) ? 1.0f : -1.0f;
		glm::vec3 position = offset + glm::vec3(sx * randomRange(rng, 165.0f, 195.0f), 0.0f, sz * randomRange(rng, 165.0f, 195.0f));
		float width = randomRange(rng, 60.0f, 110.0f);
		float height = randomRange(rng, 80.0f, 300.0f);
		float angle = randomRange(rng, 0.0f, 90.0f);
		blocks.instanceModels.push_back(blockMatrix(position, glm::vec3(width, height, width), angle));
		blocks.instanceColors.push_back(randomBlockLook(lookRng));
	}

	// Most rooms also get a sphere in a free quadrant (numBlocks is at most 3, so one is left)
	if (randomRange(rng, 0.0f, 1.0f) < 0.75f) {
		float sx = (quadrants[numBlocks] & 1) ? 1.0f : -1.0f;
		float sz = (quadrants[numBlocks] & 2) ? 1.0f : -1.0f;
		float radius = randomRange(rng, 55.0f, 75.0f);
		glm::vec3 position = offset + glm::vec3(sx * randomRange(rng, 160.0f, 190.0f), radius, sz * randomRange(rng, 160.0f, 190.0f));
		glm::mat4 model = glm::translate(glm::mat4(1.0f), position);
		model = glm::scale(model, glm::vec3(radius));
		spheres.instanceModels.push_back(model);

		// Material: coloured (diffuse), mirror or glass (see mirrorColor / glassColor)
		int kind = rng() % 3;
		if (kind == 0) {
			glm::vec3 color = sphereColors[rng() % numSphereColors];
			spheres.instanceColors.push_back(glm::vec4(color, lookRng() % 2 ? STRIPES : CHESSBOARD));
		}
		else if (kind == 1) spheres.instanceColors.push_back(glm::vec4(mirrorColor, POLISHED));
		else                spheres.instanceColors.push_back(glm::vec4(glassColor, POLISHED));
	}
}

// Rebuilds the list of rooms around the origin room and all the instance data.
// Called at the start and whenever the camera moves into another room.
static void generateWorld(InstancedMesh &blocks, InstancedMesh &spheres) {
	rooms.clear();
	blocks.instanceModels.clear();
	blocks.instanceColors.clear();
	spheres.instanceModels.clear();
	spheres.instanceColors.clear();

	for (int i = -gridRadius; i <= gridRadius; i++) {
		for (int j = -gridRadius; j <= gridRadius; j++) {
			glm::vec3 offset(i * roomSize, 0.0f, j * roomSize);
			generateRoom(originRoomX + i, originRoomZ + j, offset, blocks, spheres);
		}
	}

	blocks.updateInstances();
	spheres.updateInstances();
	redrawAllShadows = true;	// the rooms around the camera are different now
	rebuildTraceScene = true;	// and the path tracer needs the new rooms as well
}

// ---------------------------------------------------------------------------
// Post-processing (Tutorial 9): the scene is drawn into a G-buffer FBO instead of
// the screen, then full-screen passes compute the screen-space effects:
//   G-buffer -> SSAO -> SSAO blur -> bloom bright pass -> bloom blur (ping-pong)
//            -> composite (ambient * AO, exposure, bloom, tone mapping, gamma, fog) -> screen
// ---------------------------------------------------------------------------

// A texture to render into (an FBO attachment). Clamp to edge, so blurs and SSAO samples
// near the border of the screen do not wrap around to the other side.
static GLuint createRenderTexture(int width, int height, GLint internalFormat, GLenum format, GLint filter) {
	GLuint texture;
	glGenTextures(1, &texture);
	glBindTexture(GL_TEXTURE_2D, texture);
	glTexImage2D(GL_TEXTURE_2D, 0, internalFormat, width, height, 0, format, GL_FLOAT, NULL);
	glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, filter);
	glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, filter);
	glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
	glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
	return texture;
}

// An FBO with a single colour texture (used by the SSAO and bloom passes)
static GLuint createFramebuffer(GLuint texture) {
	GLuint fbo;
	glGenFramebuffers(1, &fbo);
	glBindFramebuffer(GL_FRAMEBUFFER, fbo);
	glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, texture, 0);
	if (glCheckFramebufferStatus(GL_FRAMEBUFFER) != GL_FRAMEBUFFER_COMPLETE)
		std::cerr << "Post-processing framebuffer is incomplete." << std::endl;
	glBindFramebuffer(GL_FRAMEBUFFER, 0);
	return fbo;
}

struct PostProcessing {
	int width, height;				// full resolution (the window's framebuffer)
	int bloomWidth, bloomHeight;	// bloom runs at half resolution (cheaper, and a wider glow)

	// G-buffer: the scene pass writes 4 textures at once (multiple render targets)
	GLuint gBufferFBO;
	GLuint depthRenderbuffer;
	GLuint hdrTexture;			// 0: direct light + emission (HDR)
	GLuint albedoTexture;		// 1: albedo, fog factor in alpha
	GLuint normalTexture;		// 2: view-space normal
	GLuint positionTexture;		// 3: view-space position

	// SSAO
	GLuint ssaoFBO, ssaoTexture;			// raw (noisy) ambient occlusion
	GLuint ssaoBlurFBO, ssaoBlurTexture;	// blurred
	GLuint noiseTexture;					// 4x4 random rotations
	std::vector<glm::vec3> ssaoKernel;		// 16 sample points in a hemisphere

	// Bloom: two half-resolution textures to ping-pong the blur between
	GLuint bloomFBO[2], bloomTexture[2];

	// Full-screen quad
	GLuint quadVertexArrayID, quadVertexBufferID;

	// Shader programs
	GLuint ssaoProgramID, ssaoBlurProgramID, brightProgramID, blurProgramID, compositeProgramID;

	void initialize(int w, int h) {
		width = w;
		height = h;
		bloomWidth = w / 2;
		bloomHeight = h / 2;

		// ---- G-buffer ----
		// RGBA16F (half floats) keeps HDR values above 1. The position needs more precision
		// (32-bit floats), because SSAO compares depths that differ by only a few units.
		glGenFramebuffers(1, &gBufferFBO);
		glBindFramebuffer(GL_FRAMEBUFFER, gBufferFBO);
		hdrTexture = createRenderTexture(width, height, GL_RGBA16F, GL_RGBA, GL_LINEAR);	// linear: the bright pass downsamples it
		albedoTexture = createRenderTexture(width, height, GL_RGBA16F, GL_RGBA, GL_NEAREST);
		normalTexture = createRenderTexture(width, height, GL_RGBA16F, GL_RGBA, GL_NEAREST);
		positionTexture = createRenderTexture(width, height, GL_RGBA32F, GL_RGBA, GL_NEAREST);
		glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, hdrTexture, 0);
		glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT1, GL_TEXTURE_2D, albedoTexture, 0);
		glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT2, GL_TEXTURE_2D, normalTexture, 0);
		glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT3, GL_TEXTURE_2D, positionTexture, 0);
		// Fragment shader output location i goes to colour attachment i
		GLenum drawBuffers[4] = { GL_COLOR_ATTACHMENT0, GL_COLOR_ATTACHMENT1, GL_COLOR_ATTACHMENT2, GL_COLOR_ATTACHMENT3 };
		glDrawBuffers(4, drawBuffers);
		// Depth buffer for the depth test (never read, so a renderbuffer instead of a texture)
		glGenRenderbuffers(1, &depthRenderbuffer);
		glBindRenderbuffer(GL_RENDERBUFFER, depthRenderbuffer);
		glRenderbufferStorage(GL_RENDERBUFFER, GL_DEPTH_COMPONENT24, width, height);
		glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_RENDERBUFFER, depthRenderbuffer);
		if (glCheckFramebufferStatus(GL_FRAMEBUFFER) != GL_FRAMEBUFFER_COMPLETE)
			std::cerr << "G-buffer framebuffer is incomplete." << std::endl;
		glBindFramebuffer(GL_FRAMEBUFFER, 0);

		// ---- SSAO ----
		ssaoTexture = createRenderTexture(width, height, GL_R16F, GL_RED, GL_NEAREST);
		ssaoFBO = createFramebuffer(ssaoTexture);
		ssaoBlurTexture = createRenderTexture(width, height, GL_R16F, GL_RED, GL_LINEAR);
		ssaoBlurFBO = createFramebuffer(ssaoBlurTexture);

		// Sample kernel: random points inside a unit hemisphere around +Z (z >= 0).
		// More of them are placed close to the centre (scale grows with i^2), because
		// nearby geometry matters most for occlusion.
		std::mt19937 rng(7);
		std::uniform_real_distribution<float> random01(0.0f, 1.0f);
		for (int i = 0; i < 16; i++) {
			glm::vec3 s(random01(rng) * 2.0f - 1.0f, random01(rng) * 2.0f - 1.0f, random01(rng));
			s = glm::normalize(s) * random01(rng);
			float scale = (float)i / 16.0f;
			scale = 0.1f + 0.9f * scale * scale;	// lerp(0.1, 1.0, scale^2)
			ssaoKernel.push_back(s * scale);
		}

		// Noise: 4x4 random vectors in the XY plane, used to rotate the kernel around the
		// normal differently at neighbouring pixels (repeat wrapping tiles it over the screen)
		std::vector<glm::vec3> noise;
		for (int i = 0; i < 16; i++)
			noise.push_back(glm::vec3(random01(rng) * 2.0f - 1.0f, random01(rng) * 2.0f - 1.0f, 0.0f));
		glGenTextures(1, &noiseTexture);
		glBindTexture(GL_TEXTURE_2D, noiseTexture);
		glTexImage2D(GL_TEXTURE_2D, 0, GL_RGB32F, 4, 4, 0, GL_RGB, GL_FLOAT, noise.data());
		glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
		glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
		glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_REPEAT);
		glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_REPEAT);

		// ---- Bloom ----
		for (int i = 0; i < 2; i++) {
			bloomTexture[i] = createRenderTexture(bloomWidth, bloomHeight, GL_RGBA16F, GL_RGBA, GL_LINEAR);
			bloomFBO[i] = createFramebuffer(bloomTexture[i]);
		}

		// ---- Full-screen quad: two triangles covering NDC -1..1 ----
		static const GLfloat quad[12] = { -1, -1,  1, -1,  1, 1,   -1, -1,  1, 1,  -1, 1 };
		glGenVertexArrays(1, &quadVertexArrayID);
		glBindVertexArray(quadVertexArrayID);
		glGenBuffers(1, &quadVertexBufferID);
		glBindBuffer(GL_ARRAY_BUFFER, quadVertexBufferID);
		glBufferData(GL_ARRAY_BUFFER, sizeof(quad), quad, GL_STATIC_DRAW);
		glEnableVertexAttribArray(0);
		glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, 0, 0);
		glBindVertexArray(0);

		// ---- Shaders (all use the same full-screen vertex shader) ----
		ssaoProgramID = LoadShadersFromFile("../src/shader/screen.vert", "../src/shader/ssao.frag");
		ssaoBlurProgramID = LoadShadersFromFile("../src/shader/screen.vert", "../src/shader/ssao_blur.frag");
		brightProgramID = LoadShadersFromFile("../src/shader/screen.vert", "../src/shader/bright.frag");
		blurProgramID = LoadShadersFromFile("../src/shader/screen.vert", "../src/shader/blur.frag");
		compositeProgramID = LoadShadersFromFile("../src/shader/screen.vert", "../src/shader/composite.frag");
		if (ssaoProgramID == 0 || ssaoBlurProgramID == 0 || brightProgramID == 0 || blurProgramID == 0 || compositeProgramID == 0)
			std::cerr << "Failed to load post-processing shaders." << std::endl;
	}

	// Binds a texture to a texture unit and points a sampler uniform at it
	void bindTexture(GLuint programID, const char *name, int unit, GLuint texture) {
		glActiveTexture(GL_TEXTURE0 + unit);
		glBindTexture(GL_TEXTURE_2D, texture);
		glUniform1i(glGetUniformLocation(programID, name), unit);
	}

	void drawQuad() {
		glBindVertexArray(quadVertexArrayID);
		glDrawArrays(GL_TRIANGLES, 0, 6);
		glBindVertexArray(0);
	}

	// Call before drawing the scene: it then goes into the G-buffer instead of the screen
	void beginScene() {
		glBindFramebuffer(GL_FRAMEBUFFER, gBufferFBO);
		glViewport(0, 0, width, height);
		glClearColor(0.0f, 0.0f, 0.0f, 0.0f);	// albedo alpha (fog factor) 0 = background
		glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
		// The background's position is "infinitely far away", so it never occludes anything
		GLfloat farPosition[4] = { 0.0f, 0.0f, -1.0e6f, 1.0f };
		glClearBufferfv(GL_COLOR, 3, farPosition);
	}

	// Runs the post-processing passes and draws the final image on the screen.
	// tracedTexture / traceBlend: the path traced image and how much of it to show (0 = none).
	void render(glm::mat4 projection, GLuint tracedTexture, float traceBlend) {
		glDisable(GL_DEPTH_TEST);	// full-screen passes, no depth needed

		// ---- SSAO (only when it is used) ----
		if (ssaoOn || showAO) {
			glBindFramebuffer(GL_FRAMEBUFFER, ssaoFBO);
			glViewport(0, 0, width, height);
			glUseProgram(ssaoProgramID);
			bindTexture(ssaoProgramID, "positionTexture", 0, positionTexture);
			bindTexture(ssaoProgramID, "normalTexture", 1, normalTexture);
			bindTexture(ssaoProgramID, "noiseTexture", 2, noiseTexture);
			glUniform3fv(glGetUniformLocation(ssaoProgramID, "samples"), 16, &ssaoKernel[0][0]);
			glUniformMatrix4fv(glGetUniformLocation(ssaoProgramID, "projection"), 1, GL_FALSE, &projection[0][0]);
			glUniform2f(glGetUniformLocation(ssaoProgramID, "noiseScale"), width / 4.0f, height / 4.0f);
			glUniform1f(glGetUniformLocation(ssaoProgramID, "radius"), ssaoRadius);
			glUniform1f(glGetUniformLocation(ssaoProgramID, "bias"), ssaoBias);
			drawQuad();

			glBindFramebuffer(GL_FRAMEBUFFER, ssaoBlurFBO);
			glUseProgram(ssaoBlurProgramID);
			bindTexture(ssaoBlurProgramID, "ssaoTexture", 0, ssaoTexture);
			drawQuad();
		}

		// ---- Bloom (only when it is on) ----
		if (bloomOn) {
			// Bright pass into bloom texture 0, at half resolution
			glViewport(0, 0, bloomWidth, bloomHeight);
			glBindFramebuffer(GL_FRAMEBUFFER, bloomFBO[0]);
			glUseProgram(brightProgramID);
			bindTexture(brightProgramID, "hdrTexture", 0, hdrTexture);
			glUniform1f(glGetUniformLocation(brightProgramID, "exposure"), exposure);
			glUniform1f(glGetUniformLocation(brightProgramID, "threshold"), bloomThreshold);
			drawQuad();

			// Separable Gaussian blur, ping-ponging: 0 -> 1 horizontally, then 1 -> 0 vertically.
			// Repeating it makes the glow wider; the result ends up in bloom texture 0.
			glUseProgram(blurProgramID);
			GLuint directionID = glGetUniformLocation(blurProgramID, "direction");
			for (int i = 0; i < bloomBlurPasses; i++) {
				glBindFramebuffer(GL_FRAMEBUFFER, bloomFBO[1]);
				bindTexture(blurProgramID, "image", 0, bloomTexture[0]);
				glUniform2f(directionID, 1.0f, 0.0f);
				drawQuad();

				glBindFramebuffer(GL_FRAMEBUFFER, bloomFBO[0]);
				bindTexture(blurProgramID, "image", 0, bloomTexture[1]);
				glUniform2f(directionID, 0.0f, 1.0f);
				drawQuad();
			}
		}

		// ---- Composite onto the screen ----
		glBindFramebuffer(GL_FRAMEBUFFER, 0);
		glViewport(0, 0, width, height);
		glUseProgram(compositeProgramID);
		bindTexture(compositeProgramID, "hdrTexture", 0, hdrTexture);
		bindTexture(compositeProgramID, "albedoTexture", 1, albedoTexture);
		bindTexture(compositeProgramID, "aoTexture", 2, ssaoBlurTexture);
		bindTexture(compositeProgramID, "bloomTexture", 3, bloomTexture[0]);
		bindTexture(compositeProgramID, "tracedTexture", 4, tracedTexture);
		glUniform1f(glGetUniformLocation(compositeProgramID, "traceBlend"), traceBlend);
		glUniform1f(glGetUniformLocation(compositeProgramID, "ambient"), ambient);
		glUniform1f(glGetUniformLocation(compositeProgramID, "exposure"), exposure);
		glUniform1f(glGetUniformLocation(compositeProgramID, "bloomStrength"), bloomOn ? bloomStrength : 0.0f);
		glUniform1i(glGetUniformLocation(compositeProgramID, "ssaoOn"), ssaoOn ? 1 : 0);
		glUniform1i(glGetUniformLocation(compositeProgramID, "showAO"), showAO ? 1 : 0);
		glUniform3fv(glGetUniformLocation(compositeProgramID, "fogColor"), 1, &backgroundColor[0]);
		drawQuad();

		glActiveTexture(GL_TEXTURE0);
		glEnable(GL_DEPTH_TEST);
	}

	void cleanup() {
		glDeleteFramebuffers(1, &gBufferFBO);
		glDeleteRenderbuffers(1, &depthRenderbuffer);
		GLuint textures[6] = { hdrTexture, albedoTexture, normalTexture, positionTexture, ssaoTexture, ssaoBlurTexture };
		glDeleteTextures(6, textures);
		glDeleteTextures(1, &noiseTexture);
		glDeleteFramebuffers(1, &ssaoFBO);
		glDeleteFramebuffers(1, &ssaoBlurFBO);
		glDeleteFramebuffers(2, bloomFBO);
		glDeleteTextures(2, bloomTexture);
		glDeleteBuffers(1, &quadVertexBufferID);
		glDeleteVertexArrays(1, &quadVertexArrayID);
		glDeleteProgram(ssaoProgramID);
		glDeleteProgram(ssaoBlurProgramID);
		glDeleteProgram(brightProgramID);
		glDeleteProgram(blurProgramID);
		glDeleteProgram(compositeProgramID);
	}
};

// ---------------------------------------------------------------------------
// Path tracer (global illumination), based on smallpt by Kevin Beason (Tutorial 8).
// It runs on the CPU and traces the same rooms that OpenGL draws:
//   - diffuse surfaces: a cosine-weighted random bounce (diffuse interreflection,
//     i.e. colour bleeding) plus explicit sampling of the room's area light
//     (soft shadows)
//   - mirror spheres and blocks: perfect reflection
//   - glass spheres and blocks: refraction with Fresnel reflection (smallpt's REFR)
// Every frame each pixel gets one more sample (path), and the average of all the
// samples so far is shown (progressive accumulation). When the camera moves, the
// average starts again. The image is traced at a reduced resolution by several
// std::threads, uploaded as a texture and blended into the OpenGL image in
// composite.frag.
//
// Acceleration structure: the rooms themselves form a uniform grid. A ray only
// tests the walls and objects of the room it is in. If it hits nothing there, it
// left through a doorway, so it steps into the neighbouring room (like a 2D DDA).
// Every object lies completely inside its room, so no hit is ever missed.
// ---------------------------------------------------------------------------

static int traceDivisor = 2;			// trace at 1/2 of the window size in x and y (P key, sharper) or 1/3 (L key, about twice as fast)
const float traceEpsilon = 0.05f;		// hits closer than this are ignored (the surface the ray starts on)
const float traceClamp = 0.3f;			// most light one sample may add (removes rare "fireflies")
const float glassShadow = 0.85f;		// light that gets straight through a glass block (each face reflects at least 4%)

enum TraceMaterial { DIFFUSE, MIRROR, GLASS };	// smallpt's Refl_t { DIFF, SPEC, REFR }

struct TraceRay {
	glm::vec3 o, d;		// P(t) = o + t * d, with d normalised
};

struct TraceSphere {
	glm::vec3 center;
	float radius;
	glm::vec3 color;
	int pattern;
	TraceMaterial material;
};

// A block is InstancedMesh's unit block (x, z in [-0.5, 0.5], y in [0, 1]) moved by its model
// matrix. Instead of moving the block, the ray is moved into the block's own space.
struct TraceBlock {
	glm::mat4 inverseModel;		// world -> block space
	glm::mat3 normalMatrix;		// block-space normal -> world normal: transpose(inverse(M))
	glm::vec3 size;				// world size, to scale the pattern like object.vert does
	glm::vec3 color;
	int pattern;
	TraceMaterial material;
};

// One cell of the grid: a room's wall colours and the objects inside it
struct TraceRoom {
	glm::vec3 offset;
	glm::vec3 leftColor, rightColor;
	int wallPattern;
	std::vector<TraceBlock> blocks;
	std::vector<TraceSphere> spheres;
};

// The closest intersection along a ray
struct TraceHit {
	float t;
	glm::vec3 normal;		// outwards for objects, into the room for walls
	glm::vec3 color;
	int pattern;			// pattern on the surface and the texture coordinates there; intersect()
	glm::vec2 uv;			// multiplies the colour of a diffuse surface by it
	TraceMaterial material;
	bool light;				// hit a ceiling light panel
	bool block;				// hit a block
	float clear;			// shadow rays only: the part of the light that got through glass blocks
};

// The material of an object, recognised by its colour. Mirror and glass get smallpt's
// reflectance of 0.999 instead of the light colour that OpenGL draws them with.
static TraceMaterial traceMaterial(glm::vec3 &color) {
	TraceMaterial material = DIFFUSE;
	if (color == mirrorColor) material = MIRROR;
	if (color == glassColor) material = GLASS;
	if (material != DIFFUSE) color = glm::vec3(0.999f);
	return material;
}

// Uniform random number in [0, 1), from the top 24 bits of the generator
static float uniformRandom(std::mt19937 &rng) {
	return (rng() >> 8) * (1.0f / 16777216.0f);
}

struct PathTracer {
	int width, height;					// size of the traced image
	int gridSize;						// rooms per side (2 * gridRadius + 1)
	std::vector<TraceRoom> traceRooms;	// the rooms OpenGL draws, index = (x + R) * gridSize + (z + R)
	glm::vec3 lightRadiance;			// radiance given off by a light panel

	std::vector<glm::vec4> sum;			// per pixel: the sum of all samples so far
	std::vector<glm::vec4> image;		// per pixel: sum / samples (what is uploaded)
	int samples;						// samples per pixel so far
	glm::mat4 lastViewProjection;		// to notice when the camera moves
	int numThreads;
	GLuint textureID;

	void initialize(int w, int h) {
		width = w;
		height = h;
		gridSize = 2 * gridRadius + 1;
		sum.assign(width * height, glm::vec4(0.0f));
		image.assign(width * height, glm::vec4(0.0f));
		samples = 0;
		lastViewProjection = glm::mat4(0.0f);

		// OpenGL lights the rooms with a point light of intensity I. A small Lambertian panel
		// with radiance Le and area A has intensity Le * A straight below it, so Le = I / A
		// makes the traced rooms as bright as the OpenGL ones.
		lightRadiance = lightIntensity / (4.0f * lightHalfX * lightHalfZ);

		// One thread per hardware thread (12 on the i5-1335U)
		numThreads = (int)std::thread::hardware_concurrency();
		if (numThreads < 1) numThreads = 4;

		// Float texture: the traced values are HDR (above 1)
		textureID = createRenderTexture(width, height, GL_RGBA32F, GL_RGBA, GL_LINEAR);
	}

	// Index of the room that contains point p (-1 outside the grid)
	int roomAt(glm::vec3 p) const {
		int gx = (int)floor(p.x / roomSize + 0.5f) + gridRadius;
		int gz = (int)floor(p.z / roomSize + 0.5f) + gridRadius;
		if (gx < 0 || gz < 0 || gx >= gridSize || gz >= gridSize) return -1;
		return gx * gridSize + gz;
	}

	// Copies the rooms and objects that OpenGL draws (called whenever the world is regenerated)
	void buildScene(const std::vector<RoomInfo> &rooms, const InstancedMesh &blocks, const InstancedMesh &spheres) {
		traceRooms.clear();
		traceRooms.resize(gridSize * gridSize);
		for (size_t i = 0; i < rooms.size(); i++) {
			int index = roomAt(rooms[i].offset);
			traceRooms[index].offset = rooms[i].offset;
			traceRooms[index].leftColor = rooms[i].leftColor;
			traceRooms[index].rightColor = rooms[i].rightColor;
			traceRooms[index].wallPattern = rooms[i].wallPattern;
		}

		// Each object goes into the room its position is in
		for (size_t i = 0; i < blocks.instanceModels.size(); i++) {
			glm::mat4 model = blocks.instanceModels[i];
			TraceBlock block;
			block.inverseModel = glm::inverse(model);
			block.normalMatrix = glm::transpose(glm::mat3(block.inverseModel));
			block.size = glm::vec3(glm::length(model[0]), glm::length(model[1]), glm::length(model[2]));
			block.color = glm::vec3(blocks.instanceColors[i]);
			block.pattern = (int)blocks.instanceColors[i].a;
			block.material = traceMaterial(block.color);
			traceRooms[roomAt(glm::vec3(model[3]))].blocks.push_back(block);
		}
		for (size_t i = 0; i < spheres.instanceModels.size(); i++) {
			glm::mat4 model = spheres.instanceModels[i];	// translate(centre) * scale(radius)
			TraceSphere sphere;
			sphere.center = glm::vec3(model[3]);
			sphere.radius = glm::length(glm::vec3(model[0]));
			sphere.color = glm::vec3(spheres.instanceColors[i]);
			sphere.pattern = (int)spheres.instanceColors[i].a;
			sphere.material = traceMaterial(sphere.color);
			traceRooms[roomAt(sphere.center)].spheres.push_back(sphere);
		}
		samples = 0;	// start the average again
	}

	// Ray-sphere (smallpt): solve t^2 + 2t d.(o-c) + |o-c|^2 - R^2 = 0 (d is normalised,
	// so a = 1). Returns the nearest t in front of the ray, or 0 for a miss.
	static float intersectSphere(const TraceSphere &s, const TraceRay &r) {
		glm::vec3 op = s.center - r.o;
		float b = glm::dot(op, r.d);
		float det = b * b - glm::dot(op, op) + s.radius * s.radius;
		if (det < 0.0f) return 0.0f;
		det = sqrtf(det);
		float t;
		return (t = b - det) > traceEpsilon ? t : ((t = b + det) > traceEpsilon ? t : 0.0f);
	}

	// Ray-box "slab" test in the block's own space, where it is the axis-aligned unit block.
	// The direction is not normalised there, which keeps t the same as in world space.
	// 'uv' returns the texture coordinates of the hit point, the same ones object.vert computes.
	static bool intersectBlock(const TraceBlock &b, const TraceRay &r, float &t, glm::vec3 &normal, glm::vec2 &uv) {
		glm::vec3 o = glm::vec3(b.inverseModel * glm::vec4(r.o, 1.0f));
		glm::vec3 d = glm::mat3(b.inverseModel) * r.d;
		glm::vec3 boxMin(-0.5f, 0.0f, -0.5f), boxMax(0.5f, 1.0f, 0.5f);

		// For each axis, the ray is between the two faces for t in [t0, t1]. It is inside the
		// box where all three intervals overlap: [largest t0, smallest t1].
		float tNear = -1e30f, tFar = 1e30f;
		int axis = 0, farAxis = 0;
		for (int a = 0; a < 3; a++) {
			if (fabs(d[a]) < 1e-9f) {	// parallel to these faces: must already be between them
				if (o[a] < boxMin[a] || o[a] > boxMax[a]) return false;
				continue;
			}
			float t0 = (boxMin[a] - o[a]) / d[a];
			float t1 = (boxMax[a] - o[a]) / d[a];
			if (t0 > t1) std::swap(t0, t1);
			if (t0 > tNear) { tNear = t0; axis = a; }
			if (t1 < tFar) { tFar = t1; farAxis = a; }
		}
		if (tNear > tFar || tFar < traceEpsilon) return false;	// missed, or the box is behind the ray

		glm::vec3 n(0.0f);
		if (tNear >= traceEpsilon) {
			// The face entered is on the axis of tNear, facing against the ray
			t = tNear;
			n[axis] = d[axis] > 0.0f ? -1.0f : 1.0f;
		} else {
			// The ray starts inside the block. That only happens in glass, where it hits the face
			// it leaves through. The block stands on the floor, so there is no bottom face to
			// leave through: the ray hits the floor itself.
			if (b.material != GLASS || (farAxis == 1 && d.y < 0.0f)) return false;
			t = tFar;
			n[farAxis] = d[farAxis] > 0.0f ? 1.0f : -1.0f;
		}
		normal = glm::normalize(b.normalMatrix * n);
		uv = planarUV((o + t * d) * b.size, n) / textureTileSize;
		return true;
	}

	// Is a point on a wall (not in its doorway)? 'along' is the position along the wall,
	// measured from the wall's centre, the same way addWallWithDoor builds it.
	static bool onWall(float along, float y) {
		if (fabs(along) > roomSize / 2.0f || y < 0.0f || y > roomHeight) return false;
		return !(fabs(along) < doorWidth / 2.0f && y < doorHeight);
	}

	// Is a point between a wall's surface and the border of the room? 'across' is its x or z.
	static bool insideWall(float across) {
		return fabs(across) >= roomSize / 2.0f - wallThickness && fabs(across) <= roomSize / 2.0f;
	}

	// Stores a hit on one of the room's own (diffuse) surfaces
	static void setHit(TraceHit &hit, float t, glm::vec3 normal, glm::vec3 color, int pattern, glm::vec2 position) {
		hit.t = t;
		hit.normal = normal;
		hit.color = color;
		hit.pattern = pattern;
		hit.uv = position / textureTileSize;
		hit.material = DIFFUSE;
		hit.light = false;
		hit.block = false;
	}

	// Closest hit among the floor, ceiling, walls, light and objects of one room. Returns
	// false when the ray hits nothing in this room, which means it leaves through a doorway.
	// Shadow rays go straight through glass blocks and only lose some light (hit.clear).
	bool intersectRoom(const TraceRay &r, int roomIndex, TraceHit &hit, bool shadowRay) const {
		const TraceRoom &room = traceRooms[roomIndex];
		float s = roomSize / 2.0f;
		float w = s - wallThickness;
		glm::vec3 o = r.o - room.offset;	// ray origin relative to the room (centre of its floor)
		glm::vec3 side(r.d.x > 0.0f ? 1.0f : -1.0f, r.d.y > 0.0f ? 1.0f : -1.0f, r.d.z > 0.0f ? 1.0f : -1.0f);	// where the ray is heading
		hit.t = 1e30f;
		hit.clear = 1.0f;

		if (r.d.y != 0.0f) {
			// Floor (y = 0) when going down, ceiling (y = roomHeight) when going up
			float t = ((side.y < 0.0f ? 0.0f : roomHeight) - o.y) / r.d.y;
			glm::vec3 p = o + t * r.d;
			if (t > traceEpsilon && fabs(p.x) <= s && fabs(p.z) <= s)
				setHit(hit, t, glm::vec3(0.0f, -side.y, 0.0f), white, side.y < 0.0f ? CHESSBOARD : PLASTER, glm::vec2(p.x, p.z));
		}
		if (r.d.y > 0.0f) {
			// Light panel, 1 unit below the ceiling; it only shines downwards
			float t = (roomHeight - 1.0f - o.y) / r.d.y;
			glm::vec3 p = o + t * r.d;
			if (t > traceEpsilon && t < hit.t && fabs(p.x) <= lightHalfX && fabs(p.z) <= lightHalfZ) {
				hit.t = t;
				hit.light = true;
			}
			// Tops of the doorways
			t = (doorHeight - o.y) / r.d.y;
			p = o + t * r.d;
			bool inSideWall = insideWall(p.x) && fabs(p.z) < doorWidth / 2.0f;	// left or right wall
			bool inEndWall = insideWall(p.z) && fabs(p.x) < doorWidth / 2.0f;	// back or front wall
			if (t > traceEpsilon && t < hit.t && (inSideWall || inEndWall)) {
				glm::vec3 color = inEndWall ? white : (p.x > 0.0f ? room.rightColor : room.leftColor);
				setHit(hit, t, glm::vec3(0.0f, -1.0f, 0.0f), color, room.wallPattern, glm::vec2(p.x, p.z));
			}
		}

		// Walls. Only the two walls the ray is heading towards can be hit: the ray starts in
		// this room, or came in through a doorway in one of the walls behind it. The same goes
		// for the sides of the doorways, which are at +-doorWidth / 2.
		if (r.d.x != 0.0f) {
			float t = (side.x * w - o.x) / r.d.x;	// left (x = -w) or right (x = +w) wall, coloured per room
			glm::vec3 p = o + t * r.d;
			if (t > traceEpsilon && t < hit.t && onWall(p.z, p.y))
				setHit(hit, t, glm::vec3(-side.x, 0.0f, 0.0f), side.x > 0.0f ? room.rightColor : room.leftColor, room.wallPattern, glm::vec2(p.z, p.y));

			t = (side.x * doorWidth / 2.0f - o.x) / r.d.x;	// doorway sides in the back and front walls
			p = o + t * r.d;
			if (t > traceEpsilon && t < hit.t && insideWall(p.z) && p.y < doorHeight)
				setHit(hit, t, glm::vec3(-side.x, 0.0f, 0.0f), white, room.wallPattern, glm::vec2(p.z, p.y));
		}
		if (r.d.z != 0.0f) {
			float t = (side.z * w - o.z) / r.d.z;	// back (z = -w) or front (z = +w) wall, white
			glm::vec3 p = o + t * r.d;
			if (t > traceEpsilon && t < hit.t && onWall(p.x, p.y))
				setHit(hit, t, glm::vec3(0.0f, 0.0f, -side.z), white, room.wallPattern, glm::vec2(p.x, p.y));

			t = (side.z * doorWidth / 2.0f - o.z) / r.d.z;	// doorway sides in the left and right walls
			p = o + t * r.d;
			if (t > traceEpsilon && t < hit.t && insideWall(p.x) && p.y < doorHeight)
				setHit(hit, t, glm::vec3(0.0f, 0.0f, -side.z), p.x > 0.0f ? room.rightColor : room.leftColor, room.wallPattern, glm::vec2(p.x, p.y));
		}

		// Objects (the rays are in world space, so these use r, not o)
		for (size_t i = 0; i < room.blocks.size(); i++) {
			float t;
			glm::vec3 n;
			glm::vec2 uv;
			const TraceBlock &block = room.blocks[i];
			if (!intersectBlock(block, r, t, n, uv)) continue;
			if (shadowRay && block.material == GLASS) {
				hit.clear *= glassShadow;
				continue;
			}
			if (t < hit.t) {
				hit.t = t;
				hit.normal = n;
				hit.color = block.color;
				hit.pattern = block.pattern;
				hit.uv = uv;
				hit.material = block.material;
				hit.light = false;
				hit.block = true;
			}
		}
		for (size_t i = 0; i < room.spheres.size(); i++) {
			const TraceSphere &sphere = room.spheres[i];
			float t = intersectSphere(sphere, r);
			if (t > 0.0f && t < hit.t) {
				hit.t = t;
				hit.normal = glm::normalize(r.o + t * r.d - sphere.center);
				hit.color = sphere.color;
				hit.pattern = sphere.pattern;
				hit.uv = InstancedMesh::sphereUV(atan2(hit.normal.z, hit.normal.x), acos(glm::clamp(hit.normal.y, -1.0f, 1.0f)));
				hit.material = sphere.material;
				hit.light = false;
				hit.block = false;
			}
		}
		return hit.t < 1e30f;
	}

	// Closest hit along the ray, starting in room 'roomIndex' and walking from room to room
	// through the doorways. 'hitRoom' returns the room of the surface that was hit.
	bool intersect(const TraceRay &r, int roomIndex, TraceHit &hit, int &hitRoom) const {
		int gx = roomIndex / gridSize, gz = roomIndex % gridSize;
		float s = roomSize / 2.0f;
		for (int steps = 0; steps < 2 * gridSize; steps++) {
			int index = gx * gridSize + gz;
			if (intersectRoom(r, index, hit, false)) {
				hitRoom = index;
				if (hit.material == DIFFUSE && !hit.light)
					hit.color *= patternColor(hit.pattern, hit.uv);
				return true;
			}
			// Nothing in this room. Which side of it does the ray leave through first?
			glm::vec3 o = r.o - traceRooms[index].offset;
			float tx = r.d.x != 0.0f ? ((r.d.x > 0.0f ? s : -s) - o.x) / r.d.x : 1e30f;
			float tz = r.d.z != 0.0f ? ((r.d.z > 0.0f ? s : -s) - o.z) / r.d.z : 1e30f;
			if (tx < tz) gx += r.d.x > 0.0f ? 1 : -1;
			else         gz += r.d.z > 0.0f ? 1 : -1;
			if (gx < 0 || gz < 0 || gx >= gridSize || gz >= gridSize)
				return false;	// left the grid of rooms (hidden by the fog anyway)
		}
		return false;
	}

	// Direct light from the room's own light panel (explicit light sampling, as in smallpt,
	// but for a rectangle instead of a sphere). Pick a random point on the panel and cast a
	// shadow ray to it. Because many different points are used, shadow edges come out soft.
	//   direct = f / pi * Le * cos(theta_surface) * cos(theta_light) * area / distance^2
	glm::vec3 sampleLight(glm::vec3 x, glm::vec3 nl, glm::vec3 f, int roomIndex, std::mt19937 &rng) const {
		float u = uniformRandom(rng) * 2.0f - 1.0f;
		float v = uniformRandom(rng) * 2.0f - 1.0f;
		glm::vec3 lightPoint = traceRooms[roomIndex].offset + glm::vec3(u * lightHalfX, roomHeight - 1.0f, v * lightHalfZ);

		glm::vec3 L = lightPoint - x;
		float dist2 = glm::dot(L, L);
		L = L / sqrtf(dist2);
		float cosSurface = glm::dot(nl, L);
		float cosLight = L.y;		// the panel faces straight down: cos = dot(-L, (0, -1, 0))
		if (cosSurface <= 0.0f || cosLight <= 0.0f)
			return glm::vec3(0.0f);

		// Shadow ray. The light is in the same room as x, so only this room has to be tested.
		TraceRay shadowRay = { x, L };
		TraceHit hit;
		if (intersectRoom(shadowRay, roomIndex, hit, true) && !hit.light)
			return glm::vec3(0.0f);		// something is in the way

		float area = 4.0f * lightHalfX * lightHalfZ;
		return hit.clear * f * (float)M_1_PI * lightRadiance * cosSurface * cosLight * area / dist2;
	}

	// Radiance coming back along ray r (smallpt's radiance()). 'skipLight' is the room whose
	// light was already sampled directly at the previous (diffuse) bounce: hitting that light
	// now must add nothing, or its light would be counted twice (smallpt's E parameter).
	glm::vec3 radiance(const TraceRay &r, int roomIndex, int depth, std::mt19937 &rng, int skipLight) const {
		TraceHit hit;
		int hitRoom;
		if (!intersect(r, roomIndex, hit, hitRoom))
			return glm::vec3(0.0f);
		return shade(r, hit, hitRoom, depth, rng, skipLight);
	}

	// Radiance leaving the hit point back towards the ray's origin
	glm::vec3 shade(const TraceRay &r, const TraceHit &hit, int hitRoom, int depth, std::mt19937 &rng, int skipLight) const {
		if (hit.light)
			return hitRoom == skipLight ? glm::vec3(0.0f) : lightRadiance;

		glm::vec3 x = r.o + r.d * hit.t;						// hit point
		glm::vec3 n = hit.normal;
		glm::vec3 nl = glm::dot(n, r.d) < 0.0f ? n : -n;		// normal on the side the ray came from
		glm::vec3 f = hit.color;

		// Russian roulette (smallpt): after 5 bounces, continue with probability p = max(f) and
		// divide by p, so the average stays correct. (The hard limit only protects the stack.)
		float p = std::max(f.x, std::max(f.y, f.z));
		if (++depth > 5) {
			if (depth > 20 || uniformRandom(rng) >= p)
				return glm::vec3(0.0f);
			f = f / p;
		}

		if (hit.material == DIFFUSE) {
			// Cosine-weighted random direction in the hemisphere around nl (smallpt):
			// angle r1 around the normal, sin^2 of the angle from it = r2
			float r1 = 2.0f * (float)M_PI * uniformRandom(rng);
			float r2 = uniformRandom(rng);
			float r2s = sqrtf(r2);
			glm::vec3 w = nl;
			glm::vec3 u = glm::normalize(glm::cross(fabs(w.x) > 0.1f ? glm::vec3(0, 1, 0) : glm::vec3(1, 0, 0), w));
			glm::vec3 v = glm::cross(w, u);
			glm::vec3 d = glm::normalize(u * cosf(r1) * r2s + v * sinf(r1) * r2s + w * sqrtf(1.0f - r2));

			// Direct light (soft shadows) + indirect light from the bounce (colour bleeding)
			glm::vec3 direct = sampleLight(x, nl, f, hitRoom, rng);
			TraceRay bounce = { x, d };
			return direct + f * radiance(bounce, hitRoom, depth, rng, hitRoom);
		}

		// Mirror: R = D - 2 (N.D) N
		TraceRay reflected = { x, r.d - n * 2.0f * glm::dot(n, r.d) };
		if (hit.material == MIRROR)
			return f * radiance(reflected, hitRoom, depth, rng, -1);

		// The light behind a glass block was already sampled by a shadow ray (sampleLight), so a
		// path through the block must not count it again. Through a sphere it does count: that
		// is the caustic, the light the sphere focuses on the floor.
		int skip = hit.block ? skipLight : -1;

		// Glass (smallpt): refraction by Snell's law with indices 1 (air) and 1.5 (glass)
		bool into = glm::dot(n, nl) > 0.0f;		// is the ray entering the glass?
		float nc = 1.0f, nt = 1.5f;
		float nnt = into ? nc / nt : nt / nc;
		float ddn = glm::dot(r.d, nl);
		float cos2t = 1.0f - nnt * nnt * (1.0f - ddn * ddn);
		if (cos2t < 0.0f)		// total internal reflection
			return f * radiance(reflected, hitRoom, depth, rng, skip);
		glm::vec3 tdir = glm::normalize(r.d * nnt - n * ((into ? 1.0f : -1.0f) * (ddn * nnt + sqrtf(cos2t))));
		TraceRay refracted = { x, tdir };

		// Fresnel reflectance Re by Schlick's approximation; the rest (Tr) is transmitted
		float a = nt - nc, b = nt + nc, R0 = a * a / (b * b);
		float c = 1.0f - (into ? -ddn : glm::dot(tdir, n));
		float Re = R0 + (1.0f - R0) * c * c * c * c * c, Tr = 1.0f - Re;
		if (depth > 2) {
			// Deeper in the path: follow only one of the two rays, chosen at random with
			// probability P, and divide by that probability
			float P = 0.25f + 0.5f * Re, RP = Re / P, TP = Tr / (1.0f - P);
			if (uniformRandom(rng) < P)
				return f * radiance(reflected, hitRoom, depth, rng, skip) * RP;
			return f * radiance(refracted, hitRoom, depth, rng, skip) * TP;
		}
		return f * (radiance(reflected, hitRoom, depth, rng, skip) * Re + radiance(refracted, hitRoom, depth, rng, skip) * Tr);
	}

	// One thread's share of a frame: one new sample for each pixel in rows first, first + step, ...
	// (interleaved rows, so every thread gets a similar mix of cheap and expensive rows)
	void traceRows(int first, int step, glm::mat4 inverseViewProjection, glm::vec3 eye, int cameraRoom) {
		std::mt19937 rng(samples * 7919 + first * 104729 + 1);	// different random numbers per frame and thread

		for (int y = first; y < height; y += step) {
			for (int x = 0; x < width; x++) {
				// Random point inside the pixel (anti-aliasing, like smallpt's sub-pixel jitter),
				// in normalized device coordinates
				float ndcX = (x + uniformRandom(rng)) / width * 2.0f - 1.0f;
				float ndcY = (y + uniformRandom(rng)) / height * 2.0f - 1.0f;

				// Primary ray from the camera through that point. Un-projecting with
				// inverse(projection * view) makes it line up exactly with the OpenGL image.
				glm::vec4 farPoint = inverseViewProjection * glm::vec4(ndcX, ndcY, 1.0f, 1.0f);
				TraceRay ray = { eye, glm::normalize(glm::vec3(farPoint) / farPoint.w - eye) };

				// The traced texture is blended over the full-resolution OpenGL image. So that it
				// does not blur the textures, diffuse surfaces store the light per unit albedo
				// (alpha 1); composite.frag multiplies it by the textured albedo of the G-buffer.
				// Mirror, glass and the lights store their final colour (alpha 0).
				glm::vec4 value(0.0f);
				TraceHit hit;
				int hitRoom;
				if (intersect(ray, cameraRoom, hit, hitRoom)) {
					glm::vec3 L = shade(ray, hit, hitRoom, 0, rng, -1);
					if (hit.light)
						value = glm::vec4(L, 0.0f);
					else if (hit.material == DIFFUSE)
						value = glm::vec4(glm::min(L / hit.color, glm::vec3(traceClamp)), 1.0f);
					else
						value = glm::vec4(glm::min(L, glm::vec3(traceClamp)), 0.0f);
				}

				int i = y * width + x;
				sum[i] += value;
				image[i] = sum[i] / (float)(samples + 1);
			}
		}
	}

	// Adds one sample per pixel using all the threads, then uploads the average to the texture
	void traceFrame(glm::mat4 viewProjection, glm::vec3 eye) {
		// The camera moved: the old samples belong to a different view, so start again
		if (viewProjection != lastViewProjection) {
			samples = 0;
			lastViewProjection = viewProjection;
		}
		if (samples == 0)
			std::fill(sum.begin(), sum.end(), glm::vec4(0.0f));
		int cameraRoom = roomAt(eye);
		if (cameraRoom < 0) return;

		glm::mat4 inverseViewProjection = glm::inverse(viewProjection);
		std::vector<std::thread> threads;
		for (int t = 0; t < numThreads; t++)
			threads.push_back(std::thread(&PathTracer::traceRows, this, t, numThreads, inverseViewProjection, eye, cameraRoom));
		for (size_t t = 0; t < threads.size(); t++)
			threads[t].join();
		samples++;

		glBindTexture(GL_TEXTURE_2D, textureID);
		glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, width, height, GL_RGBA, GL_FLOAT, image.data());
	}

	void cleanup() {
		glDeleteTextures(1, &textureID);
	}
};

// Keyboard movement is read every frame (not in key_callback) so that it is
// smooth and independent of the key-repeat rate: distance = speed * deltaTime.
static void updateCamera(float deltaTime) {
	// Turn left/right and look up/down with the arrow keys
	if (glfwGetKey(window, GLFW_KEY_LEFT) == GLFW_PRESS)  cameraYaw -= turnSpeed * deltaTime;
	if (glfwGetKey(window, GLFW_KEY_RIGHT) == GLFW_PRESS) cameraYaw += turnSpeed * deltaTime;
	if (glfwGetKey(window, GLFW_KEY_UP) == GLFW_PRESS)    cameraPitch += turnSpeed * deltaTime;
	if (glfwGetKey(window, GLFW_KEY_DOWN) == GLFW_PRESS)  cameraPitch -= turnSpeed * deltaTime;
	cameraPitch = glm::clamp(cameraPitch, -89.0f, 89.0f);	// stop the view flipping over the top

	glm::vec3 front = getCameraFront();
	glm::vec3 right = glm::normalize(glm::cross(front, up));

	float speed = moveSpeed * deltaTime;
	if (glfwGetKey(window, GLFW_KEY_LEFT_SHIFT) == GLFW_PRESS) speed *= 3.0f;	// run

	// Move forward/back and strafe left/right with WASD, up/down with E/Q
	if (glfwGetKey(window, GLFW_KEY_W) == GLFW_PRESS) cameraPosition += front * speed;
	if (glfwGetKey(window, GLFW_KEY_S) == GLFW_PRESS) cameraPosition -= front * speed;
	if (glfwGetKey(window, GLFW_KEY_A) == GLFW_PRESS) cameraPosition -= right * speed;
	if (glfwGetKey(window, GLFW_KEY_D) == GLFW_PRESS) cameraPosition += right * speed;
	if (glfwGetKey(window, GLFW_KEY_E) == GLFW_PRESS) cameraPosition += up * speed;
	if (glfwGetKey(window, GLFW_KEY_Q) == GLFW_PRESS) cameraPosition -= up * speed;
}

int main(void)
{
	// Initialise GLFW
	if (!glfwInit())
	{
		std::cerr << "Failed to initialize GLFW." << std::endl;
		return -1;
	}

	glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR, 3);
	glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR, 3);
	glfwWindowHint(GLFW_OPENGL_FORWARD_COMPAT, GL_TRUE); // For MacOS
	glfwWindowHint(GLFW_OPENGL_PROFILE, GLFW_OPENGL_CORE_PROFILE);

	glfwWindowHint(GLFW_RESIZABLE, GL_FALSE);	// the G-buffer and the traced image have a fixed size

	// Open a window and create its OpenGL context
	window = glfwCreateWindow(windowWidth, windowHeight, "Tracing the Unbounded World", NULL, NULL);
	if (window == NULL)
	{
		std::cerr << "Failed to open a GLFW window." << std::endl;
		glfwTerminate();
		return -1;
	}
	glfwMakeContextCurrent(window);

	// Ensure we can capture the escape key being pressed below
	glfwSetInputMode(window, GLFW_STICKY_KEYS, GL_TRUE);
	glfwSetKeyCallback(window, key_callback);

	glfwSetCursorPosCallback(window, cursor_callback);

	// Load OpenGL functions, gladLoadGL returns the loaded version, 0 on error.
	int version = gladLoadGL(glfwGetProcAddress);
	if (version == 0)
	{
		std::cerr << "Failed to initialize OpenGL context." << std::endl;
		return -1;
	}

	// Usually the size of the window itself, but on some platforms like Mac it can be 2x that
    glfwGetFramebufferSize(window, &framebufferWidth, &framebufferHeight);

	glEnable(GL_DEPTH_TEST);
	glEnable(GL_CULL_FACE);

	// Shaders: room shells and instanced objects share the fragment shader
	GLuint roomProgramID = LoadShadersFromFile("../src/shader/room.vert", "../src/shader/room.frag");
	GLuint objectProgramID = LoadShadersFromFile("../src/shader/object.vert", "../src/shader/room.frag");
	GLuint botProgramID = LoadShadersFromFile("../src/shader/bot.vert", "../src/shader/room.frag");
	if (roomProgramID == 0 || objectProgramID == 0 || botProgramID == 0)
	{
		std::cerr << "Failed to load shaders." << std::endl;
	}

	// Procedural surface patterns. They stay bound to texture unit 1 for the whole program
	// (as a texture array, so the 2D textures of the post-processing do not replace them).
	GLuint patternTexture = createPatternTexture();
	glActiveTexture(GL_TEXTURE1);
	glBindTexture(GL_TEXTURE_2D_ARRAY, patternTexture);
	glActiveTexture(GL_TEXTURE0);

	// The room shell (one mesh for every room) and the instanced foreground objects
	Room room;
	room.initialize(roomProgramID);

	InstancedMesh blocks;
	blocks.buildBlock();
	blocks.initialize(objectProgramID);

	InstancedMesh spheres;
	spheres.buildSphere(24, 32);
	spheres.initialize(objectProgramID);

	generateWorld(blocks, spheres);

	// G-buffer and the post-processing passes (SSAO, bloom, composite)
	PostProcessing post;
	post.initialize(framebufferWidth, framebufferHeight);

	// The jogging character (Lab 4)
	MyBot bot;
	bot.initialize(botProgramID, botColor);

	// The path tracer (P / L keys), at 1/2 or 1/3 of the window resolution
	PathTracer tracer;
	tracer.initialize(framebufferWidth / traceDivisor, framebufferHeight / traceDivisor);
	float traceBlend = 0.0f;		// fades from 0 (OpenGL only) to 1 (path traced) and back
	float botYaw = 0.0f;			// the way the character faces (degrees about Y, 0 = +Z)
	bool botYawSet = false;
	glm::vec3 lastBotPosition(0.0f);
	const float botRadius = 60.0f;	// half the width of a square around the character (arms included)

	// Light-space matrix of every tile. A tile always belongs to the same room relative to
	// the camera's room, so these never change.
	glm::mat4 lightProjection = glm::perspective(glm::radians(depthFoV), 1.0f, depthNear, depthFar);	// square tiles
	for (int tz = 0; tz < shadowRooms; tz++) {
		for (int tx = 0; tx < shadowRooms; tx++) {
			// Tile (tx, tz) belongs to the room at (tx - r, tz - r) relative to the camera's room
			glm::vec3 lightPosition((tx - shadowRadius) * roomSize, lightHeight, (tz - shadowRadius) * roomSize);
			// The light looks straight down; lightUp (0,0,1) is any vector not parallel to that direction.
			glm::mat4 lightView = glm::lookAt(lightPosition, lightPosition + glm::vec3(0, -1, 0), lightUp);
			lightSpaceMatrices[tz * shadowRooms + tx] = lightProjection * lightView;
		}
	}

	// Shadow map atlas: a framebuffer object (FBO) whose only attachment is a depth texture.
	// Rendering the scene from a light into it stores, per texel, the depth of the surface
	// closest to that light. Each room near the camera renders into its own tile.
	GLuint depthFBO, depthTexture;
	glGenFramebuffers(1, &depthFBO);
	glBindFramebuffer(GL_FRAMEBUFFER, depthFBO);
	glGenTextures(1, &depthTexture);
	glBindTexture(GL_TEXTURE_2D, depthTexture);
	glTexImage2D(GL_TEXTURE_2D, 0, GL_DEPTH_COMPONENT24, shadowAtlasSize, shadowAtlasSize, 0, GL_DEPTH_COMPONENT, GL_FLOAT, NULL);
	glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
	glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
	// Outside the shadow map counts as "farthest depth" (= lit)
	glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_BORDER);
	glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_BORDER);
	float borderDepth[] = { 1.0f, 1.0f, 1.0f, 1.0f };
	glTexParameterfv(GL_TEXTURE_2D, GL_TEXTURE_BORDER_COLOR, borderDepth);
	glFramebufferTexture2D(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_TEXTURE_2D, depthTexture, 0);
	glDrawBuffer(GL_NONE);	// depth only, no colour output
	glReadBuffer(GL_NONE);
	if (glCheckFramebufferStatus(GL_FRAMEBUFFER) != GL_FRAMEBUFFER_COMPLETE)
		std::cerr << "Shadow map framebuffer is incomplete." << std::endl;
	glBindFramebuffer(GL_FRAMEBUFFER, 0);

	// Frame rate tracking (shown in the window title, as in Lab 4)
	double lastTime = glfwGetTime();
	float fpsTime = 0.0f;
	unsigned long frames = 0;
	float botTime = 0.0f;	// how long the character has been jogging

	// Camera setup
    glm::mat4 projectionMatrix;
	projectionMatrix = glm::perspective(glm::radians(FoV), (float)windowWidth / windowHeight, zNear, zFar);

	do
	{
		double currentTime = glfwGetTime();
		float deltaTime = float(currentTime - lastTime);
		lastTime = currentTime;

		if (resetCamera) {	// R key: back to the start of the world
			cameraPosition = startPosition;
			cameraYaw = startYaw;
			cameraPitch = startPitch;
			originRoomX = 0;
			originRoomZ = 0;
			generateWorld(blocks, spheres);
			resetCamera = false;
		}

		updateCamera(deltaTime);

		// Floating origin: if the camera has left the origin room, move it back by whole
		// rooms and make the room it walked into the new origin room. The scene looks
		// exactly the same, because the rooms are regenerated around the new origin.
		int shiftX = (int)floor(cameraPosition.x / roomSize + 0.5f);
		int shiftZ = (int)floor(cameraPosition.z / roomSize + 0.5f);
		if (shiftX != 0 || shiftZ != 0) {
			cameraPosition.x -= shiftX * roomSize;
			cameraPosition.z -= shiftZ * roomSize;
			originRoomX += shiftX;
			originRoomZ += shiftZ;
			generateWorld(blocks, spheres);
		}

		// The path tracer keeps its own copy of the rooms, updated with the OpenGL instances
		if (rebuildTraceScene) {
			tracer.buildScene(rooms, blocks, spheres);
			rebuildTraceScene = false;
		}

		// ---- Animate the character ----
		// Skeletal animation (the jogging clip), and object movement along the lap
		botTime += deltaTime;
		bot.update(botTime * botPlayback);
		glm::vec3 botDirection;
		glm::vec3 botPosition = jogPath(botStartDistance + botSpeed * botTime, botDirection);

		// Turn smoothly towards the direction of travel (instead of snapping 90 degrees at corners)
		float targetYaw = glm::degrees(atan2(botDirection.x, botDirection.z));
		if (!botYawSet) { botYaw = targetYaw; botYawSet = true; }
		float turn = targetYaw - botYaw;
		while (turn > 180.0f) turn -= 360.0f;	// turn the short way round
		while (turn < -180.0f) turn += 360.0f;
		float maxTurn = botTurnSpeed * deltaTime;
		botYaw += glm::clamp(turn, -maxTurn, maxTurn);

		// The path is in world-grid coordinates; move it into the floating-origin coordinates
		botPosition -= glm::vec3(originRoomX * roomSize, 0.0f, originRoomZ * roomSize);
		bot.modelMatrix = glm::translate(glm::mat4(1.0f), botPosition);
		bot.modelMatrix = glm::rotate(bot.modelMatrix, glm::radians(botYaw), glm::vec3(0.0f, 1.0f, 0.0f));
		bot.modelMatrix = glm::scale(bot.modelMatrix, glm::vec3(botScale));
		bot.modelMatrix = glm::translate(bot.modelMatrix, glm::vec3(0.0f, -botFootHeight, 0.0f));	// feet on the floor

		// ---- Pass 1: render depth from the nearby rooms' lights into their tiles of the atlas ----
		// All tiles after the world changed; otherwise only the tiles of the rooms the
		// character is in now (its new shadow) and was in last frame (to erase the old one).
		bool redrawTile[numShadowMaps];
		for (int i = 0; i < numShadowMaps; i++) redrawTile[i] = redrawAllShadows;
		markCharacterTiles(botPosition, botRadius, redrawTile);
		markCharacterTiles(lastBotPosition, botRadius, redrawTile);
		redrawAllShadows = false;
		lastBotPosition = botPosition;

		glBindFramebuffer(GL_FRAMEBUFFER, depthFBO);
		for (int tz = 0; tz < shadowRooms; tz++) {
			for (int tx = 0; tx < shadowRooms; tx++) {
				if (redrawTile[tz * shadowRooms + tx])
					renderShadowTile(tx, tz, room, blocks, spheres, bot);
			}
		}

		// ---- Pass 2: render the scene from the camera into the G-buffer, using the shadow maps ----
		post.beginScene();

		viewMatrix = glm::lookAt(cameraPosition, cameraPosition + getCameraFront(), up);
		glm::mat4 vp = projectionMatrix * viewMatrix;

		room.render(vp, depthTexture, rooms);
		blocks.render(vp, depthTexture);
		spheres.render(vp, depthTexture);
		bot.render(vp, depthTexture);

		// ---- Path tracing on the CPU threads (the GPU works on the passes above meanwhile) ----
		// The P / L keys fade the traced image in or out over half a second.
		// L and P trace at different sizes: when the size changes, make the image again.
		if (tracer.width != framebufferWidth / traceDivisor) {
			tracer.cleanup();
			tracer.initialize(framebufferWidth / traceDivisor, framebufferHeight / traceDivisor);
		}
		float traceTarget = pathTracingOn ? 1.0f : 0.0f;
		traceBlend += glm::clamp(traceTarget - traceBlend, -2.0f * deltaTime, 2.0f * deltaTime);
		if (traceBlend > 0.0f)
			tracer.traceFrame(vp, cameraPosition);

		// ---- Passes 3+: SSAO, bloom and the composite (with the traced image) onto the screen ----
		post.render(projectionMatrix, tracer.textureID, tracer.samples > 0 ? traceBlend : 0.0f);

		// FPS (and the room the camera is in) in the window title, updated every 2 seconds
		fpsTime += deltaTime;
		frames++;
		if (fpsTime > 2.0f) {
			std::string title = "Tracing the Unbounded World | Room (" + std::to_string(originRoomX) + ", " + std::to_string(originRoomZ)
				+ ") | FPS: " + std::to_string(int(frames / fpsTime + 0.5f));
			if (traceBlend > 0.0f)
				title += " | Path tracing: " + std::to_string(tracer.samples) + " samples per pixel";
			glfwSetWindowTitle(window, title.c_str());
			frames = 0;
			fpsTime = 0.0f;
		}

		if (saveDepth) {
            std::string filename = "depth_light.png";
            saveDepthTexture(depthFBO, filename);
            std::cout << "Depth texture saved to " << filename << std::endl;
            saveDepth = false;
        }

		// Swap buffers
		glfwSwapBuffers(window);
		glfwPollEvents();

	} // Check if the ESC key was pressed or the window was closed
	while (!glfwWindowShouldClose(window));

	// Clean up
	room.cleanup();
	blocks.cleanup();
	spheres.cleanup();
	bot.cleanup();
	post.cleanup();
	tracer.cleanup();
	glDeleteTextures(1, &patternTexture);
	glDeleteProgram(roomProgramID);
	glDeleteProgram(objectProgramID);
	glDeleteProgram(botProgramID);
	glDeleteFramebuffers(1, &depthFBO);
	glDeleteTextures(1, &depthTexture);

	// Close OpenGL window and terminate GLFW
	glfwTerminate();

	return 0;
}

static void key_callback(GLFWwindow *window, int key, int scancode, int action, int mode)
{
	// Reset the camera to the start position (handled in the main loop)
	if (key == GLFW_KEY_R && action == GLFW_PRESS)
	{
		resetCamera = true;
	}

	// Toggle the distance fog (to show the edge of the grid of rooms)
	if (key == GLFW_KEY_F && action == GLFW_PRESS)
	{
		fogOn = !fogOn;
	}

	// Toggles for the screen-space effects and shadows (to show each one in the video)
	if (key == GLFW_KEY_B && action == GLFW_PRESS)
		bloomOn = !bloomOn;
	if (key == GLFW_KEY_O && action == GLFW_PRESS)
		ssaoOn = !ssaoOn;
	if (key == GLFW_KEY_V && action == GLFW_PRESS)
		showAO = !showAO;
	if (key == GLFW_KEY_H && action == GLFW_PRESS)
		shadowsOn = !shadowsOn;
	// Path tracing: P at 1/2 resolution, L at 1/3 resolution. The same key again turns
	// it off; the other key switches resolution and keeps it on.
	if ((key == GLFW_KEY_P || key == GLFW_KEY_L) && action == GLFW_PRESS)
	{
		int divisor = (key == GLFW_KEY_P) ? 2 : 3;
		if (pathTracingOn && traceDivisor == divisor)
			pathTracingOn = false;
		else
		{
			pathTracingOn = true;
			traceDivisor = divisor;
		}
	}

	if (key == GLFW_KEY_SPACE && action == GLFW_PRESS)
	{
		saveDepth = true;
	}

	if (key == GLFW_KEY_ESCAPE && action == GLFW_PRESS)
		glfwSetWindowShouldClose(window, GL_TRUE);
}

// Mouse look while the right mouse button is held down (the cursor is not
// captured, so the window still behaves normally otherwise).
static void cursor_callback(GLFWwindow *window, double xpos, double ypos) {
	static double lastX = 0.0, lastY = 0.0;
	static bool dragging = false;

	if (glfwGetMouseButton(window, GLFW_MOUSE_BUTTON_RIGHT) != GLFW_PRESS) {
		dragging = false;
		return;
	}
	if (!dragging) {	// first movement after pressing: just remember where we are
		lastX = xpos;
		lastY = ypos;
		dragging = true;
		return;
	}

	cameraYaw += float(xpos - lastX) * mouseSensitivity;
	cameraPitch -= float(ypos - lastY) * mouseSensitivity;	// screen y goes down (updateCamera limits the pitch)
	lastX = xpos;
	lastY = ypos;
}

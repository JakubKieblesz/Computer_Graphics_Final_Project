#include <glad/gl.h>
#include <GLFW/glfw3.h>
#include <glm/glm.hpp>
#include <glm/gtc/matrix_transform.hpp>

#define STB_IMAGE_WRITE_IMPLEMENTATION
#include <stb/stb_image_write.h>

#include <render/shader.h>

#include <vector>
#include <random>
#include <algorithm>
#include <iostream>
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
const float textureTileSize = 140.0f;	// world units covered by one copy of a texture (roomSize / 4)
const int gridRadius = 4;				// rooms drawn around the camera's room: (2 * 4 + 1)^2 = 9 x 9 = 81

// ---------------------------------------------------------------------------
// Camera (free-fly)
// ---------------------------------------------------------------------------
// Start in the room in front of the home room, looking through the doorway into it
const glm::vec3 startPosition(0.0f, 200.0f, 760.0f);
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

// Lighting control (same light as Lab 3). Every room has this light at its ceiling centre.
const glm::vec3 wave500(0.0f, 255.0f, 146.0f);
const glm::vec3 wave600(255.0f, 190.0f, 0.0f);
const glm::vec3 wave700(205.0f, 0.0f, 0.0f);
static glm::vec3 lightIntensity = 5.0f * (8.0f * wave500 + 15.6f * wave600 + 18.4f * wave700);
static float lightHeight = 500.0f;
static glm::vec3 lightPosition(0.0f, lightHeight, 0.0f);	// light of the camera's room (the shadow-casting one)

// Fog
const glm::vec3 backgroundColor(0.05f, 0.05f, 0.08f);
static bool fogOn = true;
static float fogDensity = 1.0f / 1300.0f;	// fog factor exp(-(d * density)^2): ~5% visible at 2240 units (the grid edge)

// Shadow mapping
static glm::vec3 lightUp(0, 0, 1);
static int shadowMapWidth = 0;
static int shadowMapHeight = 0;

// Light-space frustum for the shadow map: the light looks straight down (-Y) from its position.
// 90 degrees covers the whole floor from the ceiling. Near/far are kept tight around the scene
// (the light is at most ~530 units above the floor) so the 24-bit depth buffer has good precision.
static float depthFoV = 90.f;
static float depthNear = 50.f;
static float depthFar = 700.f;

// Helper flag and function to save depth maps for debugging
static bool saveDepth = false;

// This function retrieves and stores the depth map of the default frame buffer
// or a particular frame buffer (indicated by FBO ID) to a PNG image.
static void saveDepthTexture(GLuint fbo, std::string filename) {
    int width = shadowMapWidth;
    int height = shadowMapHeight;
	if (shadowMapWidth == 0 || shadowMapHeight == 0) {
		width = windowWidth;
		height = windowHeight;
	}
    int channels = 3;

    std::vector<float> depth(width * height);
    glBindFramebuffer(GL_FRAMEBUFFER, fbo);
    glReadBuffer(GL_DEPTH_COMPONENT);
    glReadPixels(0, 0, width, height, GL_DEPTH_COMPONENT, GL_FLOAT, depth.data());
    glBindFramebuffer(GL_FRAMEBUFFER, 0);

    std::vector<unsigned char> img(width * height * 3);
    for (int i = 0; i < width * height; ++i) img[3*i] = img[3*i+1] = img[3*i+2] = (unsigned char)(depth[i] * 255);

    stbi_write_png(filename.c_str(), width, height, channels, img.data(), width * channels);
}

// ---------------------------------------------------------------------------
// Procedural textures (made in code like the road texture in Lab 2, so no
// image files are needed). Both are close to white, because the shader
// multiplies them with the surface colour: albedo = color * texture.
// ---------------------------------------------------------------------------
static GLuint createTextureFromPixels(int N, std::vector<uint8_t> &px) {
	GLuint texture;
	glGenTextures(1, &texture);
	glBindTexture(GL_TEXTURE_2D, texture);
	// To tile the texture over a big surface, we set wrapping to repeat
	glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_REPEAT);
	glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_REPEAT);
	glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR_MIPMAP_LINEAR);
	glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
	glPixelStorei(GL_UNPACK_ALIGNMENT, 1);
	glTexImage2D(GL_TEXTURE_2D, 0, GL_RGB, N, N, 0, GL_RGB, GL_UNSIGNED_BYTE, px.data());
	glGenerateMipmap(GL_TEXTURE_2D);
	return texture;
}

// Floor tiles: 2 x 2 tiles in a checker of two shades, with dark grout lines between them.
static GLuint createFloorTexture() {
	const int N = 512;
	std::vector<uint8_t> px(N * N * 3);
	std::mt19937 rng(3);
	std::uniform_int_distribution<int> noise(-6, 6);
	for (int y = 0; y < N; ++y) {
		for (int x = 0; x < N; ++x) {
			int tileX = x / (N / 2), tileY = y / (N / 2);	// which of the 2 x 2 tiles
			int inX = x % (N / 2), inY = y % (N / 2);		// position inside the tile
			int c = ((tileX + tileY) % 2 == 0) ? 245 : 205;	// checker
			if (inX < 6 || inY < 6) c = 120;				// grout line along two edges of each tile
			int n = noise(rng), i = (y * N + x) * 3;
			px[i]     = (uint8_t)std::min(255, std::max(0, c + n));
			px[i + 1] = (uint8_t)std::min(255, std::max(0, c + n));
			px[i + 2] = (uint8_t)std::min(255, std::max(0, c - 8 + n));	// slightly warm
		}
	}
	return createTextureFromPixels(N, px);
}

// Wall plaster: near white with soft blotches (two layers of noise at different scales).
static GLuint createPlasterTexture() {
	const int N = 256;
	const int G = 16;	// coarse noise grid, smoothly interpolated
	std::mt19937 rng(5);
	std::uniform_int_distribution<int> coarseNoise(-14, 14);
	std::uniform_int_distribution<int> fineNoise(-5, 5);
	std::vector<int> coarse(G * G);
	for (int i = 0; i < G * G; ++i) coarse[i] = coarseNoise(rng);

	std::vector<uint8_t> px(N * N * 3);
	for (int y = 0; y < N; ++y) {
		for (int x = 0; x < N; ++x) {
			// Bilinear interpolation of the coarse grid (wrapping, so the texture tiles)
			float gx = (float)x / N * G, gy = (float)y / N * G;
			int x0 = (int)gx, y0 = (int)gy;
			float fx = gx - x0, fy = gy - y0;
			int x1 = (x0 + 1) % G, y1 = (y0 + 1) % G;
			float top = coarse[y0 * G + x0] * (1 - fx) + coarse[y0 * G + x1] * fx;
			float bottom = coarse[y1 * G + x0] * (1 - fx) + coarse[y1 * G + x1] * fx;
			float blotch = top * (1 - fy) + bottom * fy;

			int c = 235 + (int)blotch + fineNoise(rng);
			int i = (y * N + x) * 3;
			px[i] = px[i + 1] = px[i + 2] = (uint8_t)std::min(255, std::max(0, c));
		}
	}
	return createTextureFromPixels(N, px);
}

// Uniforms shared by every object drawn with room.frag (lighting, shadows, fog).
// vp is projection * view of whoever is rendering (the camera, or the light in the shadow pass).
static void setSceneUniforms(GLuint programID, glm::mat4 vp, glm::mat4 lightSpaceMatrix, GLuint shadowTexture) {
	glUniformMatrix4fv(glGetUniformLocation(programID, "VP"), 1, GL_FALSE, &vp[0][0]);
	glUniform1f(glGetUniformLocation(programID, "roomSize"), roomSize);
	glUniform1f(glGetUniformLocation(programID, "lightHeight"), lightHeight);
	glUniform3fv(glGetUniformLocation(programID, "lightIntensity"), 1, &lightIntensity[0]);
	glUniform3fv(glGetUniformLocation(programID, "cameraPosition"), 1, &cameraPosition[0]);
	glUniform1f(glGetUniformLocation(programID, "fogDensity"), fogOn ? fogDensity : 0.0f);
	glUniform3fv(glGetUniformLocation(programID, "fogColor"), 1, &backgroundColor[0]);
	glUniform1f(glGetUniformLocation(programID, "textureTileSize"), textureTileSize);

	// Shadow map data (texture unit 0)
	glUniformMatrix4fv(glGetUniformLocation(programID, "lightSpaceMatrix"), 1, GL_FALSE, &lightSpaceMatrix[0][0]);
	glActiveTexture(GL_TEXTURE0);
	glBindTexture(GL_TEXTURE_2D, shadowTexture);
	glUniform1i(glGetUniformLocation(programID, "shadowMap"), 0);

	// Surface texture is on texture unit 1
	glUniform1i(glGetUniformLocation(programID, "textureSampler"), 1);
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
};

// Model matrix of a block standing on the floor: unit cube scaled to its size, rotated about Y
static glm::mat4 blockMatrix(glm::vec3 position, glm::vec3 size, float angleDegrees) {
	glm::mat4 model = glm::translate(glm::mat4(1.0f), position);
	model = glm::rotate(model, glm::radians(angleDegrees), glm::vec3(0.0f, 1.0f, 0.0f));
	model = glm::scale(model, size);
	return model;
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

	// The mesh is drawn in four parts (index ranges), so each part can have its own
	// texture or colour: floor | ceiling, front/back walls, light | left wall | right wall
	int floorEnd, plainEnd, leftWallEnd;

	// OpenGL buffers
	GLuint vertexArrayID;
	GLuint vertexBufferID;
	GLuint colorBufferID;
	GLuint normalBufferID;
	GLuint uvBufferID;
	GLuint indexBufferID;

	// Textures
	GLuint floorTextureID;
	GLuint wallTextureID;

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

		// UVs come from the position (planar mapping): floors/ceilings use (x, z),
		// walls use the horizontal direction along the wall and the height. Dividing by
		// the tile size makes the texture repeat (GL_REPEAT) at the same size everywhere.
		glm::vec2 uv;
		if (fabs(normal.y) > 0.5f)      uv = glm::vec2(p.x, p.z);
		else if (fabs(normal.x) > 0.5f) uv = glm::vec2(p.z, p.y);
		else                            uv = glm::vec2(p.x, p.y);
		uv /= textureTileSize;
		uv_buffer_data.push_back(uv.x);
		uv_buffer_data.push_back(uv.y);
	}

	// Adds a quad a-b-c-d (two triangles). The triangles must be counter-clockwise
	// when seen from the side the normal points to, otherwise back-face culling
	// removes them. So we check the winding against the normal and flip if needed.
	void addQuad(glm::vec3 a, glm::vec3 b, glm::vec3 c, glm::vec3 d, glm::vec3 normal, glm::vec3 color) {
		GLuint start = (GLuint)(vertex_buffer_data.size() / 3);
		addVertex(a, normal, color);
		addVertex(b, normal, color);
		addVertex(c, normal, color);
		addVertex(d, normal, color);

		glm::vec3 windingNormal = glm::cross(b - a, c - a);
		if (glm::dot(windingNormal, normal) > 0.0f) {
			index_buffer_data.push_back(start); index_buffer_data.push_back(start + 1); index_buffer_data.push_back(start + 2);
			index_buffer_data.push_back(start); index_buffer_data.push_back(start + 2); index_buffer_data.push_back(start + 3);
		} else {
			index_buffer_data.push_back(start); index_buffer_data.push_back(start + 2); index_buffer_data.push_back(start + 1);
			index_buffer_data.push_back(start); index_buffer_data.push_back(start + 3); index_buffer_data.push_back(start + 2);
		}
	}

	// A wall with a doorway in the middle, made of three quads:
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
	}

	void buildGeometry() {
		float s = roomSize / 2.0f;	// the room spans -s..s in x and z, 0..roomHeight in y
		float h = roomHeight;
		glm::vec3 one(1.0f);		// the left/right walls get their colour from the per-room tint

		// Floor (normals point into the room)
		addQuad(glm::vec3(-s, 0, -s), glm::vec3(s, 0, -s), glm::vec3(s, 0, s), glm::vec3(-s, 0, s), glm::vec3(0, 1, 0), white);
		floorEnd = (int)index_buffer_data.size();

		// Ceiling, back and front walls, light panel (always white)
		addQuad(glm::vec3(-s, h, -s), glm::vec3(s, h, -s), glm::vec3(s, h, s), glm::vec3(-s, h, s), glm::vec3(0, -1, 0), white);
		addWallWithDoor(glm::vec3(-s, 0, -s), glm::vec3(1, 0, 0), glm::vec3(0, 0, 1), white);	// back wall (z = -s)
		addWallWithDoor(glm::vec3(s, 0, s), glm::vec3(-1, 0, 0), glm::vec3(0, 0, -1), white);	// front wall (z = +s)
		float lx = 65.0f, lz = 52.5f;	// light panel, same size as the Cornell box light
		addQuad(glm::vec3(-lx, h - 1, -lz), glm::vec3(lx, h - 1, -lz), glm::vec3(lx, h - 1, lz), glm::vec3(-lx, h - 1, lz), glm::vec3(0, -1, 0), one);
		plainEnd = (int)index_buffer_data.size();

		// Left and right walls (coloured per room)
		addWallWithDoor(glm::vec3(-s, 0, s), glm::vec3(0, 0, -1), glm::vec3(1, 0, 0), one);	// left wall (x = -s)
		leftWallEnd = (int)index_buffer_data.size();
		addWallWithDoor(glm::vec3(s, 0, -s), glm::vec3(0, 0, 1), glm::vec3(-1, 0, 0), one);	// right wall (x = +s)
	}

	void initialize(GLuint program, GLuint floorTexture, GLuint wallTexture) {
		buildGeometry();
		programID = program;
		floorTextureID = floorTexture;
		wallTextureID = wallTexture;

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
	void render(glm::mat4 vp, glm::mat4 lightSpaceMatrix, GLuint shadowTexture, const std::vector<RoomInfo> &rooms) {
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

		setSceneUniforms(programID, vp, lightSpaceMatrix, shadowTexture);
		GLuint roomOffsetID = glGetUniformLocation(programID, "roomOffset");
		GLuint tintID = glGetUniformLocation(programID, "tint");
		glm::vec3 one(1.0f);

		glActiveTexture(GL_TEXTURE1);
		for (size_t i = 0; i < rooms.size(); i++) {
			glUniform3fv(roomOffsetID, 1, &rooms[i].offset[0]);

			// Floor with the tile texture
			glBindTexture(GL_TEXTURE_2D, floorTextureID);
			glUniform3fv(tintID, 1, &one[0]);
			drawRange(0, floorEnd);

			// Everything else with the plaster texture
			glBindTexture(GL_TEXTURE_2D, wallTextureID);
			drawRange(floorEnd, plainEnd);
			glUniform3fv(tintID, 1, &rooms[i].leftColor[0]);
			drawRange(plainEnd, leftWallEnd);
			glUniform3fv(tintID, 1, &rooms[i].rightColor[0]);
			drawRange(leftWallEnd, (int)index_buffer_data.size());
		}
		glActiveTexture(GL_TEXTURE0);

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
// and a list of per-instance model matrices and colours. All the blocks in
// all 81 rooms are drawn with a single glDrawElementsInstanced call.
// ---------------------------------------------------------------------------
struct InstancedMesh {
	std::vector<GLfloat> vertex_buffer_data;
	std::vector<GLfloat> normal_buffer_data;
	std::vector<GLuint> index_buffer_data;

	// Per-instance data, refilled whenever the camera moves into another room
	std::vector<glm::mat4> instanceModels;
	std::vector<glm::vec3> instanceColors;

	// OpenGL buffers
	GLuint vertexArrayID;
	GLuint vertexBufferID;
	GLuint normalBufferID;
	GLuint indexBufferID;
	GLuint modelBufferID;
	GLuint colorBufferID;

	GLuint textureID;
	GLuint programID;

	void addVertex(glm::vec3 p, glm::vec3 normal) {
		vertex_buffer_data.push_back(p.x);
		vertex_buffer_data.push_back(p.y);
		vertex_buffer_data.push_back(p.z);
		normal_buffer_data.push_back(normal.x);
		normal_buffer_data.push_back(normal.y);
		normal_buffer_data.push_back(normal.z);
	}

	// Quad with the winding fixed to match the normal (same idea as Room::addQuad)
	void addQuad(glm::vec3 a, glm::vec3 b, glm::vec3 c, glm::vec3 d, glm::vec3 normal) {
		GLuint start = (GLuint)(vertex_buffer_data.size() / 3);
		addVertex(a, normal); addVertex(b, normal); addVertex(c, normal); addVertex(d, normal);
		if (glm::dot(glm::cross(b - a, c - a), normal) > 0.0f) {
			index_buffer_data.push_back(start); index_buffer_data.push_back(start + 1); index_buffer_data.push_back(start + 2);
			index_buffer_data.push_back(start); index_buffer_data.push_back(start + 2); index_buffer_data.push_back(start + 3);
		} else {
			index_buffer_data.push_back(start); index_buffer_data.push_back(start + 2); index_buffer_data.push_back(start + 1);
			index_buffer_data.push_back(start); index_buffer_data.push_back(start + 3); index_buffer_data.push_back(start + 2);
		}
	}

	// Unit block standing on the floor: x and z in [-0.5, 0.5], y in [0, 1].
	// No bottom face, because it is never seen.
	void buildBlock() {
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
		for (int i = 0; i <= stacks; i++) {
			float phi = (float)M_PI * i / stacks;				// 0 at the top, pi at the bottom
			for (int j = 0; j <= slices; j++) {
				float theta = 2.0f * (float)M_PI * j / slices;	// around the y axis
				glm::vec3 p(sin(phi) * cos(theta), cos(phi), sin(phi) * sin(theta));
				addVertex(p, p);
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

	void initialize(GLuint program, GLuint texture) {
		programID = program;
		textureID = texture;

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

		// Instance buffers are filled later by updateInstances()
		glGenBuffers(1, &modelBufferID);
		glGenBuffers(1, &colorBufferID);
	}

	// Uploads the per-instance data (called when the grid of rooms changes)
	void updateInstances() {
		glBindBuffer(GL_ARRAY_BUFFER, modelBufferID);
		glBufferData(GL_ARRAY_BUFFER, instanceModels.size() * sizeof(glm::mat4), instanceModels.data(), GL_DYNAMIC_DRAW);
		glBindBuffer(GL_ARRAY_BUFFER, colorBufferID);
		glBufferData(GL_ARRAY_BUFFER, instanceColors.size() * sizeof(glm::vec3), instanceColors.data(), GL_DYNAMIC_DRAW);
	}

	void render(glm::mat4 vp, glm::mat4 lightSpaceMatrix, GLuint shadowTexture) {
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

		// Per-instance colour: the divisor of 1 means "advance once per instance, not per vertex"
		glEnableVertexAttribArray(1);
		glBindBuffer(GL_ARRAY_BUFFER, colorBufferID);
		glVertexAttribPointer(1, 3, GL_FLOAT, GL_FALSE, 0, 0);
		glVertexAttribDivisor(1, 1);

		// Per-instance model matrix: a mat4 attribute takes 4 locations (one vec4 column each)
		glBindBuffer(GL_ARRAY_BUFFER, modelBufferID);
		for (int c = 0; c < 4; c++) {
			glEnableVertexAttribArray(4 + c);
			glVertexAttribPointer(4 + c, 4, GL_FLOAT, GL_FALSE, sizeof(glm::mat4), (void*)(c * sizeof(glm::vec4)));
			glVertexAttribDivisor(4 + c, 1);
		}

		glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, indexBufferID);

		setSceneUniforms(programID, vp, lightSpaceMatrix, shadowTexture);
		glActiveTexture(GL_TEXTURE1);
		glBindTexture(GL_TEXTURE_2D, textureID);
		glActiveTexture(GL_TEXTURE0);

		// One draw call for all instances
		glDrawElementsInstanced(GL_TRIANGLES, (GLsizei)index_buffer_data.size(), GL_UNSIGNED_INT, (void*)0, (GLsizei)instanceModels.size());

		glDisableVertexAttribArray(0);
		glDisableVertexAttribArray(1);
		glDisableVertexAttribArray(2);
		for (int c = 0; c < 4; c++) glDisableVertexAttribArray(4 + c);
	}

	void cleanup() {
		glDeleteBuffers(1, &vertexBufferID);
		glDeleteBuffers(1, &normalBufferID);
		glDeleteBuffers(1, &indexBufferID);
		glDeleteBuffers(1, &modelBufferID);
		glDeleteBuffers(1, &colorBufferID);
		glDeleteVertexArrays(1, &vertexArrayID);
	}
};

// The rooms currently drawn (9 x 9 around the camera's room)
static std::vector<RoomInfo> rooms;

// Fills in one room's wall colours, blocks and sphere from its world grid coordinates
// (gx, gz). 'offset' is where the room is drawn, relative to the origin room.
static void generateRoom(int gx, int gz, glm::vec3 offset, InstancedMesh &blocks, InstancedMesh &spheres) {
	RoomInfo info;
	info.offset = offset;

	// Room (0, 0) of the world is the classic Cornell box (blocks from the Lab 3 data)
	if (gx == 0 && gz == 0) {
		info.leftColor = red;
		info.rightColor = green;
		rooms.push_back(info);
		blocks.instanceModels.push_back(blockMatrix(offset + glm::vec3(92.5f, 0.0f, 111.0f), glm::vec3(166.0f, 165.0f, 166.0f), -16.7f));	// short block
		blocks.instanceColors.push_back(white);
		blocks.instanceModels.push_back(blockMatrix(offset + glm::vec3(-90.5f, 0.0f, -71.0f), glm::vec3(166.0f, 330.0f, 166.0f), 17.2f));	// tall block
		blocks.instanceColors.push_back(white);
		return;
	}

	// The same room coordinates always give the same seed, so the same content
	std::mt19937 rng(hashRoom(gx, gz));

	int pair = rng() % numWallPairs;
	info.leftColor = wallPairs[pair][0];
	info.rightColor = wallPairs[pair][1];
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
		blocks.instanceColors.push_back(white);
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

		// Material: coloured, or a light grey / light cyan stand-in for the mirror and glass
		// spheres that the path tracer will render properly later
		int kind = rng() % 3;
		if (kind == 0)      spheres.instanceColors.push_back(sphereColors[rng() % numSphereColors]);
		else if (kind == 1) spheres.instanceColors.push_back(glm::vec3(0.9f, 0.9f, 0.9f));
		else                spheres.instanceColors.push_back(glm::vec3(0.75f, 0.9f, 0.9f));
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
}

// Keyboard movement is read every frame (not in key_callback) so that it is
// smooth and independent of the key-repeat rate: distance = speed * deltaTime.
static void updateCamera(float deltaTime) {
	// Turn left/right and look up/down with the arrow keys
	if (glfwGetKey(window, GLFW_KEY_LEFT) == GLFW_PRESS)  cameraYaw -= turnSpeed * deltaTime;
	if (glfwGetKey(window, GLFW_KEY_RIGHT) == GLFW_PRESS) cameraYaw += turnSpeed * deltaTime;
	if (glfwGetKey(window, GLFW_KEY_UP) == GLFW_PRESS)    cameraPitch += turnSpeed * deltaTime;
	if (glfwGetKey(window, GLFW_KEY_DOWN) == GLFW_PRESS)  cameraPitch -= turnSpeed * deltaTime;
	if (cameraPitch > 89.0f) cameraPitch = 89.0f;	// stop the view flipping over the top
	if (cameraPitch < -89.0f) cameraPitch = -89.0f;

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

	// Prepare shadow map size for shadow mapping. Usually this is the size of the window itself, but on some platforms like Mac this can be 2x the size of the window. Use glfwGetFramebufferSize to get the shadow map size properly.
    glfwGetFramebufferSize(window, &shadowMapWidth, &shadowMapHeight);

	// Background (the same colour as the fog)
	glClearColor(backgroundColor.r, backgroundColor.g, backgroundColor.b, 0.0f);

	glEnable(GL_DEPTH_TEST);
	glEnable(GL_CULL_FACE);

	// Shaders: room shells and instanced objects share the fragment shader
	GLuint roomProgramID = LoadShadersFromFile("../src/shader/room.vert", "../src/shader/room.frag");
	GLuint objectProgramID = LoadShadersFromFile("../src/shader/object.vert", "../src/shader/room.frag");
	if (roomProgramID == 0 || objectProgramID == 0)
	{
		std::cerr << "Failed to load shaders." << std::endl;
	}

	// Procedural textures
	GLuint floorTexture = createFloorTexture();
	GLuint plasterTexture = createPlasterTexture();

	// The room shell (one mesh for every room) and the instanced foreground objects
	Room room;
	room.initialize(roomProgramID, floorTexture, plasterTexture);

	InstancedMesh blocks;
	blocks.buildBlock();
	blocks.initialize(objectProgramID, plasterTexture);

	InstancedMesh spheres;
	spheres.buildSphere(24, 32);
	spheres.initialize(objectProgramID, plasterTexture);

	generateWorld(blocks, spheres);

	// The shadow pass only needs the room the camera is in
	std::vector<RoomInfo> cameraRoom(1);
	cameraRoom[0].offset = glm::vec3(0.0f);
	cameraRoom[0].leftColor = cameraRoom[0].rightColor = glm::vec3(1.0f);

	// Shadow map: a framebuffer object (FBO) whose only attachment is a depth texture.
	// Rendering the scene from the light into it stores, per texel, the depth of the
	// surface closest to the light.
	GLuint depthFBO, depthTexture;
	glGenFramebuffers(1, &depthFBO);
	glBindFramebuffer(GL_FRAMEBUFFER, depthFBO);
	glGenTextures(1, &depthTexture);
	glBindTexture(GL_TEXTURE_2D, depthTexture);
	glTexImage2D(GL_TEXTURE_2D, 0, GL_DEPTH_COMPONENT24, shadowMapWidth, shadowMapHeight, 0, GL_DEPTH_COMPONENT, GL_FLOAT, NULL);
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

	// Camera setup
    glm::mat4 viewMatrix, projectionMatrix;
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

		// ---- Pass 1: render depth from the light into the shadow map ----
		// The light looks straight down; lightUp (0,0,1) is any vector not parallel to that direction.
		glm::mat4 lightView = glm::lookAt(lightPosition, lightPosition + glm::vec3(0, -1, 0), lightUp);
		glm::mat4 lightProjection = glm::perspective(glm::radians(depthFoV), (float)shadowMapWidth / shadowMapHeight, depthNear, depthFar);
		glm::mat4 lightSpaceMatrix = lightProjection * lightView;

		glBindFramebuffer(GL_FRAMEBUFFER, depthFBO);
		glViewport(0, 0, shadowMapWidth, shadowMapHeight);
		glClear(GL_DEPTH_BUFFER_BIT);
		// texture 0: the shadow map must not be bound while it is being written
		room.render(lightSpaceMatrix, lightSpaceMatrix, 0, cameraRoom);
		blocks.render(lightSpaceMatrix, lightSpaceMatrix, 0);
		spheres.render(lightSpaceMatrix, lightSpaceMatrix, 0);

		// ---- Pass 2: render the scene from the camera, using the shadow map ----
		glBindFramebuffer(GL_FRAMEBUFFER, 0);
		glViewport(0, 0, shadowMapWidth, shadowMapHeight);	// shadow map size == window framebuffer size
		glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);

		viewMatrix = glm::lookAt(cameraPosition, cameraPosition + getCameraFront(), up);
		glm::mat4 vp = projectionMatrix * viewMatrix;

		room.render(vp, lightSpaceMatrix, depthTexture, rooms);
		blocks.render(vp, lightSpaceMatrix, depthTexture);
		spheres.render(vp, lightSpaceMatrix, depthTexture);

		// FPS (and the room the camera is in) in the window title, updated every 2 seconds
		fpsTime += deltaTime;
		frames++;
		if (fpsTime > 2.0f) {
			std::string title = "Tracing the Unbounded World | Room (" + std::to_string(originRoomX) + ", " + std::to_string(originRoomZ)
				+ ") | FPS: " + std::to_string(int(frames / fpsTime + 0.5f));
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
	glDeleteTextures(1, &floorTexture);
	glDeleteTextures(1, &plasterTexture);
	glDeleteProgram(roomProgramID);
	glDeleteProgram(objectProgramID);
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
	cameraPitch -= float(ypos - lastY) * mouseSensitivity;	// screen y goes down
	if (cameraPitch > 89.0f) cameraPitch = 89.0f;
	if (cameraPitch < -89.0f) cameraPitch = -89.0f;
	lastX = xpos;
	lastY = ypos;
}

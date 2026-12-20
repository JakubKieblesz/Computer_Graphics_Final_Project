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
// Camera (free-fly). Units are the Cornell box units from Lab 3 (roughly cm),
// so a room is ~560 wide and ~550 high.
// ---------------------------------------------------------------------------
// Start in front of the room looking in, like the Lab 3 Cornell box view. The walls are
// one-sided (back-face culling), so the front wall is invisible from outside.
const glm::vec3 startPosition(0.0f, 275.0f, 760.0f);
const float startYaw = -90.0f;		// degrees, -90 = looking down -Z
const float startPitch = 0.0f;		// degrees, up/down

static glm::vec3 cameraPosition = startPosition;
static float cameraYaw = startYaw;
static float cameraPitch = startPitch;
static glm::vec3 up(0.0f, 1.0f, 0.0f);
static float FoV = 60.0f;
static float zNear = 1.0f;
static float zFar = 5000.0f;

static float moveSpeed = 300.0f;		// units per second
static float turnSpeed = 90.0f;			// degrees per second (arrow keys)
static float mouseSensitivity = 0.15f;	// degrees per pixel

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

// Lighting control (same light as Lab 3)
const glm::vec3 wave500(0.0f, 255.0f, 146.0f);
const glm::vec3 wave600(255.0f, 190.0f, 0.0f);
const glm::vec3 wave700(205.0f, 0.0f, 0.0f);
static glm::vec3 lightIntensity = 5.0f * (8.0f * wave500 + 15.6f * wave600 + 18.4f * wave700);
static glm::vec3 lightPosition(0.0f, 500.0f, 0.0f);	// centre of the room, just under the ceiling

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

// ---------------------------------------------------------------------------
// Room dimensions. Every room is a Cornell box with a doorway in each wall,
// so later rooms can be placed next to each other in an endless grid.
// ---------------------------------------------------------------------------
const float roomSize = 560.0f;		// width and depth (x and z)
const float roomHeight = 550.0f;
const float doorWidth = 160.0f;
const float doorHeight = 280.0f;
const float textureTileSize = 140.0f;	// world units covered by one copy of a texture

// Cornell box style colours (same reflectances as smallpt uses)
const glm::vec3 white(0.75f, 0.75f, 0.75f);
const glm::vec3 red(0.75f, 0.25f, 0.25f);
const glm::vec3 green(0.25f, 0.75f, 0.25f);
const glm::vec3 lightPanelColor(1.0f, 1.0f, 1.0f);

struct Room {

	// Geometry is built in code (instead of a hard-coded array as in Lab 3)
	// because each wall has a doorway cut into it.
	std::vector<GLfloat> vertex_buffer_data;
	std::vector<GLfloat> color_buffer_data;
	std::vector<GLfloat> normal_buffer_data;
	std::vector<GLfloat> uv_buffer_data;
	std::vector<GLuint> index_buffer_data;
	int floorIndexCount;	// the floor is drawn first, with the floor texture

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

	// Shader variable IDs
	GLuint mvpMatrixID;
	GLuint lightPositionID;
	GLuint lightIntensityID;
	GLuint lightSpaceMatrixID;
	GLuint shadowMapID;
	GLuint textureSamplerID;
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

		// UVs come from the world position (planar mapping): floors/ceilings use (x, z),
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

	// A box standing on the floor: centre (x, z), size (sx, sy, sz), rotated about Y.
	// Like the Cornell box blocks; the bottom face is skipped because it is never seen.
	void addBox(glm::vec3 center, glm::vec3 size, float angleDegrees, glm::vec3 color) {
		glm::mat4 model = glm::translate(glm::mat4(1.0f), center);
		model = glm::rotate(model, glm::radians(angleDegrees), glm::vec3(0.0f, 1.0f, 0.0f));
		glm::mat3 rotation = glm::mat3(model);

		float x = size.x / 2.0f, y = size.y, z = size.z / 2.0f;
		// The 8 corners in box space, then moved into the room
		glm::vec3 p[8] = {
			glm::vec3(-x, 0, -z), glm::vec3(x, 0, -z), glm::vec3(x, 0, z), glm::vec3(-x, 0, z),	// bottom
			glm::vec3(-x, y, -z), glm::vec3(x, y, -z), glm::vec3(x, y, z), glm::vec3(-x, y, z)	// top
		};
		for (int i = 0; i < 8; i++) p[i] = glm::vec3(model * glm::vec4(p[i], 1.0f));

		addQuad(p[4], p[5], p[6], p[7], rotation * glm::vec3(0, 1, 0), color);	// top
		addQuad(p[0], p[1], p[5], p[4], rotation * glm::vec3(0, 0, -1), color);	// back
		addQuad(p[3], p[2], p[6], p[7], rotation * glm::vec3(0, 0, 1), color);	// front
		addQuad(p[0], p[3], p[7], p[4], rotation * glm::vec3(-1, 0, 0), color);	// left
		addQuad(p[1], p[2], p[6], p[5], rotation * glm::vec3(1, 0, 0), color);	// right
	}

	void buildGeometry() {
		float s = roomSize / 2.0f;	// the room spans -s..s in x and z, 0..roomHeight in y
		float h = roomHeight;

		// Floor first, so it can be drawn with its own texture (normals point into the room)
		addQuad(glm::vec3(-s, 0, -s), glm::vec3(s, 0, -s), glm::vec3(s, 0, s), glm::vec3(-s, 0, s), glm::vec3(0, 1, 0), white);
		floorIndexCount = (int)index_buffer_data.size();

		// Ceiling
		addQuad(glm::vec3(-s, h, -s), glm::vec3(s, h, -s), glm::vec3(s, h, s), glm::vec3(-s, h, s), glm::vec3(0, -1, 0), white);

		// Four walls, each with a doorway. Left is red and right is green, as in the Cornell box.
		addWallWithDoor(glm::vec3(-s, 0, s), glm::vec3(0, 0, -1), glm::vec3(1, 0, 0), red);	// left wall (x = -s)
		addWallWithDoor(glm::vec3(s, 0, -s), glm::vec3(0, 0, 1), glm::vec3(-1, 0, 0), green);	// right wall (x = +s)
		addWallWithDoor(glm::vec3(-s, 0, -s), glm::vec3(1, 0, 0), glm::vec3(0, 0, 1), white);	// back wall (z = -s)
		addWallWithDoor(glm::vec3(s, 0, s), glm::vec3(-1, 0, 0), glm::vec3(0, 0, -1), white);	// front wall (z = +s)

		// Ceiling light panel (same size as the Cornell box light), just under the ceiling
		float lx = 65.0f, lz = 52.5f;
		addQuad(glm::vec3(-lx, h - 1, -lz), glm::vec3(lx, h - 1, -lz), glm::vec3(lx, h - 1, lz), glm::vec3(-lx, h - 1, lz), glm::vec3(0, -1, 0), lightPanelColor);

		// The two Cornell box blocks, moved so the room is centred on the origin.
		// Positions/rotations are taken from the original Cornell box data used in Lab 3.
		addBox(glm::vec3(92.5f, 0.0f, 111.0f), glm::vec3(166.0f, 165.0f, 166.0f), -16.7f, white);	// short block
		addBox(glm::vec3(-90.5f, 0.0f, -71.0f), glm::vec3(166.0f, 330.0f, 166.0f), 17.2f, white);	// tall block
	}

	void initialize() {
		buildGeometry();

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

		// Procedural textures
		floorTextureID = createFloorTexture();
		wallTextureID = createPlasterTexture();

		// Create and compile our GLSL program from the shaders
		programID = LoadShadersFromFile("../src/shader/room.vert", "../src/shader/room.frag");
		if (programID == 0)
		{
			std::cerr << "Failed to load shaders." << std::endl;
		}

		// Get handles for the uniforms
		mvpMatrixID = glGetUniformLocation(programID, "MVP");
		lightPositionID = glGetUniformLocation(programID, "lightPosition");
		lightIntensityID = glGetUniformLocation(programID, "lightIntensity");
		lightSpaceMatrixID = glGetUniformLocation(programID, "lightSpaceMatrix");
		shadowMapID = glGetUniformLocation(programID, "shadowMap");
		textureSamplerID = glGetUniformLocation(programID, "textureSampler");
	}

	// cameraMatrix: projection * view of whoever is rendering (the camera, or the light in the shadow pass).
	// lightSpaceMatrix / shadowTexture: used by the fragment shader to look up shadows.
	void render(glm::mat4 cameraMatrix, glm::mat4 lightSpaceMatrix, GLuint shadowTexture) {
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

		// Set model-view-projection matrix (the room is already in world space)
		glm::mat4 mvp = cameraMatrix;
		glUniformMatrix4fv(mvpMatrixID, 1, GL_FALSE, &mvp[0][0]);

		// Set light data
		glUniform3fv(lightPositionID, 1, &lightPosition[0]);
		glUniform3fv(lightIntensityID, 1, &lightIntensity[0]);

		// Shadow map data (texture unit 0)
		glUniformMatrix4fv(lightSpaceMatrixID, 1, GL_FALSE, &lightSpaceMatrix[0][0]);
		glActiveTexture(GL_TEXTURE0);
		glBindTexture(GL_TEXTURE_2D, shadowTexture);
		glUniform1i(shadowMapID, 0);

		// Surface texture (texture unit 1): the floor first, then everything else
		glActiveTexture(GL_TEXTURE1);
		glUniform1i(textureSamplerID, 1);

		glBindTexture(GL_TEXTURE_2D, floorTextureID);
		glDrawElements(GL_TRIANGLES, floorIndexCount, GL_UNSIGNED_INT, (void*)0);

		glBindTexture(GL_TEXTURE_2D, wallTextureID);
		glDrawElements(GL_TRIANGLES, (GLsizei)index_buffer_data.size() - floorIndexCount, GL_UNSIGNED_INT,
			(void*)(floorIndexCount * sizeof(GLuint)));	// byte offset into the index buffer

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
		glDeleteTextures(1, &floorTextureID);
		glDeleteTextures(1, &wallTextureID);
		glDeleteProgram(programID);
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

	// Background (seen through the doorways for now)
	glClearColor(0.05f, 0.05f, 0.08f, 0.0f);

	glEnable(GL_DEPTH_TEST);
	glEnable(GL_CULL_FACE);

	// One Cornell box room with a doorway in each wall
	Room room;
	room.initialize();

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

		updateCamera(deltaTime);

		// ---- Pass 1: render depth from the light into the shadow map ----
		// The light looks straight down; lightUp (0,0,1) is any vector not parallel to that direction.
		glm::mat4 lightView = glm::lookAt(lightPosition, lightPosition + glm::vec3(0, -1, 0), lightUp);
		glm::mat4 lightProjection = glm::perspective(glm::radians(depthFoV), (float)shadowMapWidth / shadowMapHeight, depthNear, depthFar);
		glm::mat4 lightSpaceMatrix = lightProjection * lightView;

		glBindFramebuffer(GL_FRAMEBUFFER, depthFBO);
		glViewport(0, 0, shadowMapWidth, shadowMapHeight);
		glClear(GL_DEPTH_BUFFER_BIT);
		room.render(lightSpaceMatrix, lightSpaceMatrix, 0);	// texture 0: the shadow map must not be bound while it is being written

		// ---- Pass 2: render the scene from the camera, using the shadow map ----
		glBindFramebuffer(GL_FRAMEBUFFER, 0);
		glViewport(0, 0, shadowMapWidth, shadowMapHeight);	// shadow map size == window framebuffer size
		glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);

		viewMatrix = glm::lookAt(cameraPosition, cameraPosition + getCameraFront(), up);
		glm::mat4 vp = projectionMatrix * viewMatrix;

		room.render(vp, lightSpaceMatrix, depthTexture);

		// FPS in the window title, updated every 2 seconds
		fpsTime += deltaTime;
		frames++;
		if (fpsTime > 2.0f) {
			std::string title = "Tracing the Unbounded World | FPS: " + std::to_string(int(frames / fpsTime + 0.5f));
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
	glDeleteFramebuffers(1, &depthFBO);
	glDeleteTextures(1, &depthTexture);

	// Close OpenGL window and terminate GLFW
	glfwTerminate();

	return 0;
}

static void key_callback(GLFWwindow *window, int key, int scancode, int action, int mode)
{
	// Reset the camera to the start position
	if (key == GLFW_KEY_R && action == GLFW_PRESS)
	{
		cameraPosition = startPosition;
		cameraYaw = startYaw;
		cameraPitch = startPitch;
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

# Tracing the Unbounded World

CSU44052 Computer Graphics final project: a C++ / OpenGL 3.3 application set in an endless grid of Cornell box rooms, with a skinned character jogging laps through the rooms around the home room. The floors are chessboards, every room has its own wall pattern, and the blocks and spheres are patterned, mirror or glass. It is built on the module's lab code base.

## Build and run (Windows, Visual Studio 2022)

```powershell
cmake -S . -B build -DBUILD_SHARED_LIBS=OFF   # configure once
cmake --build build --config Release          # build (use Release for performance)
cd build
.\Release\main.exe                            # run from inside build/: shaders load from ../src/shader/
```

## Controls

| Key / mouse | Action |
|---|---|
| W / S | Move forward / back |
| A / D | Move left / right (strafe) |
| E / Q | Move up / down |
| Left / Right arrows | Turn left / right |
| Up / Down arrows | Look up / down |
| Right mouse button + drag | Look around |
| Left Shift (hold) | Move 3× faster |
| R | Reset the camera to the start view (next to the home room) |
| F | Toggle distance fog (shows the edge of the room grid) |
| B | Toggle bloom (glow around the ceiling lights) |
| O | Toggle screen-space ambient occlusion (SSAO) |
| V | Show the raw ambient occlusion buffer |
| H | Toggle shadows |
| P | Fade the path traced image (global illumination: mirror and glass spheres and blocks, colour bleeding, soft shadows) in or out, traced at half the window resolution (about 4-7 FPS). Hold the camera still and it converges. |
| L | The same at 1/3 of the window resolution: softer, but about twice as fast (about 10-14 FPS) and quicker to converge. L/P switch between the two; the same key again turns it off. |
| Space | Save the shadow map atlas (5×5 rooms) to `depth_light.png` |
| Esc | Quit |

The window title shows the frame rate and the grid coordinates of the room the camera is in. While path tracing is on, it also shows the number of samples per pixel so far.

## Libraries and assets

GLFW 3.1.2, glad (OpenGL 3.3 loader), GLM 0.9.7.1, stb (image writing) and tinygltf 2.9.3, all from the lab code base, in `external/`.

The jogging character (`src/model/bot/`) is the glTF bot model and animation provided with Lab 4. All surface patterns are generated in code, so there are no image files.

The CPU path tracer follows the structure of smallpt by Kevin Beason (http://www.kevinbeason.com/smallpt/), as taught in Tutorial 8: the ray-sphere test, cosine-weighted diffuse bounces, mirror and glass (Fresnel, Russian roulette) and explicit light sampling. It was rewritten for this scene with rectangular lights, boxes and a room-grid acceleration structure.

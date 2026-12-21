# Tracing the Unbounded World

CSU44052 Computer Graphics final project: a C++ / OpenGL 3.3 application set in an endless grid of Cornell box rooms, with a skinned character jogging laps through the rooms around the home room. It is built on the module's lab code base.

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
| Space | Save the shadow map atlas (5×5 rooms) to `depth_light.png` |
| Esc | Quit |

The window title shows the frame rate and the grid coordinates of the room the camera is in.

## Libraries and assets

GLFW 3.1.2, glad (OpenGL 3.3 loader), GLM 0.9.7.1, stb (image writing) and tinygltf 2.9.3, all from the lab code base, in `external/`.

The jogging character (`src/model/bot/`) is the glTF bot model and animation provided with Lab 4.

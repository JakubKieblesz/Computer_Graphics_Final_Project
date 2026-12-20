# Tracing the Unbounded World

CSU44052 Computer Graphics final project: a C++ / OpenGL 3.3 application set in an endless grid of Cornell box rooms. It is built on the module's lab code base.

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
| Arrow keys | Move the camera (up/down/left/right) |
| Mouse | Move the light (x/y) |
| W / S | Move the light back / forward |
| R | Reset the camera and the light |
| Space | Save the shadow map to `depth_light.png` |
| Esc | Quit |

The frame rate is shown in the window title.

## Libraries

GLFW 3.1.2, glad (OpenGL 3.3 loader), GLM 0.9.7.1, stb (image writing) and tinygltf 2.9.3, all from the lab code base, in `external/`.

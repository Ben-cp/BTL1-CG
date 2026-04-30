# btl_p1.1

Mini graphics engine demo built on GLFW + PyOpenGL and aligned with the sample project structure.

## Run

```bash
cd btl_p1.1
python viewer.py
```

## Dependencies

- numpy
- glfw
- PyOpenGL
- opencv-python
- trimesh
- tkinter

## Startup Behavior

The editor now starts with an empty scene:
- The OpenGL viewport is cleared to black with no default objects.
- The Scene Objects list is empty until you create or load something.
- All geometry is added manually through the Tkinter controls.

## Controls

- `Tab`: switch active camera
- `W/A/S/D`: move free camera
- `E/C`: move free camera up/down
- `Mouse Left`: rotate active camera
- `Mouse Right`: pan active camera
- `Mouse Wheel`: zoom
- `F`: wireframe
- `G`: depth map view
- `M`: cycle render mode
- `1..4`: toggle lights

A separate Tkinter control window opens for creating primitives, loading `.obj`/`.ply` files, selecting objects, and applying transforms.

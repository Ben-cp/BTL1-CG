from __future__ import annotations

import os
import numpy as np

from geometry.shapes2d import shape_library as shape2d_library
from geometry.shapes3d import shape_library as shape3d_library
from geometry.surface import mathematical_surface
from loaders.model_loader import load_mesh
from .materials import MaterialState
from .render_object import SceneObject, make_checker_texture

SURFACE_OBJECT_NAME = 'surface_z=f(x,y)'
DEFAULT_SURFACE_EXPRESSION = 'sin(x) * cos(y) + 0.25 * sin(3*x)'


def _gradient_texture(width=256, height=256):
    x = np.linspace(0.0, 1.0, width, dtype=np.float32)
    y = np.linspace(0.0, 1.0, height, dtype=np.float32)
    X, Y = np.meshgrid(x, y)
    image = np.stack(
        [(0.1 + 0.9 * X), (0.2 + 0.8 * (1.0 - Y)),
         (0.35 + 0.65 * (0.5 * np.sin(X * np.pi * 8.0) + 0.5))],
        axis=-1,
    )
    return np.clip(image * 255.0, 0, 255).astype(np.uint8)


class SceneCatalog:
    def __init__(self, objects: dict[str, SceneObject], groups: dict[str, list[str]]):
        self.objects = objects
        self.groups = groups


def _set_pose(obj: SceneObject, position=(0.0, 0.0, 0.0),
              rotation=(0.0, 0.0, 0.0), scaling=(1.0, 1.0, 1.0)) -> SceneObject:
    obj.position = np.array(position, dtype=np.float32)
    obj.rotation = np.array(rotation, dtype=np.float32)
    obj.scaling = np.array(scaling, dtype=np.float32)
    return obj


def create_scene_object(name: str, mesh, shader_dir: str, material: MaterialState,
                        object_type: str, position=(0.0, 0.0, 0.0),
                        rotation=(0.0, 0.0, 0.0), scaling=(1.0, 1.0, 1.0)) -> SceneObject:
    obj = SceneObject(name, mesh, shader_dir, material, object_type=object_type).setup()
    return _set_pose(obj, position=position, rotation=rotation, scaling=scaling)


def build_empty_scene():
    from .scene_editor import SceneEditor
    return SceneEditor()


def build_surface_object(shader_dir: str, expression: str) -> SceneObject:
    return create_scene_object(
        SURFACE_OBJECT_NAME,
        mathematical_surface(expression, resolution=72),
        shader_dir,
        MaterialState(texture_image=_gradient_texture()),
        object_type='surface',
        position=(0.0, -0.55, 0.0),
        scaling=(0.9, 0.9, 0.9),
    )


def replace_surface_object(scene_catalog: SceneCatalog, shader_dir: str, expression: str):
    scene_catalog.objects[SURFACE_OBJECT_NAME] = build_surface_object(shader_dir, expression)
    if SURFACE_OBJECT_NAME not in scene_catalog.groups['surface']:
        scene_catalog.groups['surface'].append(SURFACE_OBJECT_NAME)


def load_render_object(shader_dir: str, path: str) -> SceneObject:
    basename = os.path.basename(path)
    mesh = load_mesh(path)
    return create_scene_object(
        basename,
        mesh,
        shader_dir,
        MaterialState(texture_image=make_checker_texture()),
        object_type='file',
    )


def load_imported_model(scene_catalog: SceneCatalog, shader_dir: str, path: str) -> str:
    basename = os.path.basename(path)
    key = f'import:{basename}'
    mesh = load_mesh(path)
    scene_catalog.objects[key] = create_scene_object(
        key,
        mesh,
        shader_dir,
        MaterialState(texture_image=make_checker_texture()),
        object_type='file',
    )
    if key not in scene_catalog.groups['imported']:
        scene_catalog.groups['imported'].append(key)
    return key


def build_demo_scene(shader_dir: str, asset_dir: str) -> SceneCatalog:
    objects: dict[str, SceneObject] = {}
    groups = {'2d': [], '3d': [], 'imported': [], 'surface': []}

    for name, factory in shape2d_library().items():
        objects[name] = create_scene_object(
            name,
            factory(),
            shader_dir,
            MaterialState(texture_image=_gradient_texture(), double_sided=True),
            object_type='2d',
        )
        groups['2d'].append(name)

    for name, factory in shape3d_library().items():
        objects[name] = create_scene_object(
            name,
            factory(),
            shader_dir,
            MaterialState(texture_image=make_checker_texture()),
            object_type='3d',
        )
        groups['3d'].append(name)

    objects[SURFACE_OBJECT_NAME] = build_surface_object(shader_dir, DEFAULT_SURFACE_EXPRESSION)
    groups['surface'].append(SURFACE_OBJECT_NAME)

    for file_name in ('sample_pyramid.obj', 'sample_colored.ply'):
        path = os.path.join(asset_dir, 'models', file_name)
        key = f'import:{file_name}'
        objects[key] = create_scene_object(
            key,
            load_mesh(path),
            shader_dir,
            MaterialState(texture_image=make_checker_texture()),
            object_type='file',
            scaling=(0.9, 0.9, 0.9),
        )
        groups['imported'].append(key)

    return SceneCatalog(objects=objects, groups=groups)


def make_primitive_object(shader_dir: str, category: str, name: str,
                          expression: str = DEFAULT_SURFACE_EXPRESSION) -> SceneObject:
    if category == '2d':
        library = shape2d_library()
        if name not in library:
            raise ValueError(f"Unknown 2D shape: '{name}'")
        return create_scene_object(
            name,
            library[name](),
            shader_dir,
            MaterialState(texture_image=_gradient_texture(), double_sided=True),
            object_type='2d',
        )

    if category == '3d':
        library = shape3d_library()
        if name not in library:
            raise ValueError(f"Unknown 3D shape: '{name}'")
        return create_scene_object(
            name,
            library[name](),
            shader_dir,
            MaterialState(texture_image=make_checker_texture()),
            object_type='3d',
        )

    if category == 'surface':
        return build_surface_object(shader_dir, expression)

    raise ValueError(f"Unknown category: '{category}'")

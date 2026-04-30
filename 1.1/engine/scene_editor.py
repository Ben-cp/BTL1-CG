from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .render_object import SceneObject


class SceneEditor:
    """Owns the list of scene objects and tracks selection."""

    def __init__(self):
        self.objects: list[SceneObject] = []
        self.selected_index: int | None = None

    def add(self, obj: SceneObject) -> None:
        self.objects.append(obj)
        self.selected_index = len(self.objects) - 1

    def remove_selected(self) -> None:
        if self.selected_index is None:
            return
        self.remove_at(self.selected_index)

    def remove_at(self, index: int) -> None:
        if not (0 <= index < len(self.objects)):
            return
        obj = self.objects.pop(index)
        obj.cleanup()
        if not self.objects:
            self.selected_index = None
        else:
            self.selected_index = min(index, len(self.objects) - 1)

    def clear_selection(self) -> None:
        self.selected_index = None

    def clear(self) -> None:
        while self.objects:
            self.objects.pop().cleanup()
        self.selected_index = None

    def set_selected(self, index: int | None) -> None:
        if index is None:
            self.selected_index = None
        elif 0 <= index < len(self.objects):
            self.selected_index = index

    def get_selected(self) -> SceneObject | None:
        if self.selected_index is None:
            return None
        if not (0 <= self.selected_index < len(self.objects)):
            self.selected_index = None
            return None
        return self.objects[self.selected_index]

    def display_names(self) -> list[str]:
        prefix = {'2d': '[2D]', '3d': '[3D]', 'surface': '[SRF]', 'file': '[OBJ]'}
        return [f"{prefix.get(obj.object_type, '[?]')} {obj.name}" for obj in self.objects]

    def find_surface(self) -> int | None:
        for i, obj in enumerate(self.objects):
            if obj.object_type == 'surface':
                return i
        return None

    def __len__(self) -> int:
        return len(self.objects)

from __future__ import annotations

import ast
import numpy as np

from .mesh import MeshData

ALLOWED_FUNCS = {
    'sin': np.sin,
    'cos': np.cos,
    'tan': np.tan,
    'sqrt': np.sqrt,
    'exp': np.exp,
    'log': np.log,
    'abs': np.abs,
    'pi': np.pi,
    'minimum': np.minimum,
    'maximum': np.maximum,
}
ALLOWED_AST = (
    ast.Expression, ast.BinOp, ast.UnaryOp, ast.Call, ast.Name, ast.Load,
    ast.Constant, ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow, ast.USub,
    ast.UAdd, ast.Mod,
)


def compile_surface_expression(expression: str):
    expr = expression.split('=', 1)[-1].strip()
    if not expr:
        raise ValueError('Surface function is empty.')
    tree = ast.parse(expr, mode='eval')
    for node in ast.walk(tree):
        if not isinstance(node, ALLOWED_AST):
            raise ValueError(f'Unsupported expression node: {type(node).__name__}')
        if isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name) or node.func.id not in ALLOWED_FUNCS:
                raise ValueError('Only safe math functions are allowed.')
        if isinstance(node, ast.Name) and node.id not in ALLOWED_FUNCS and node.id not in {'x', 'y'}:
            raise ValueError(f'Unsupported symbol: {node.id}')
    code = compile(tree, '<surface>', 'eval')

    def evaluator(x, y):
        scope = {'__builtins__': {}}
        scope.update(ALLOWED_FUNCS)
        scope.update({'x': x, 'y': y})
        try:
            result = eval(code, scope, {})
        except Exception as exc:
            raise ValueError(f'Could not evaluate function: {exc}') from exc
        return result

    return evaluator


def mathematical_surface(expression: str = 'sin(x) * cos(y)', resolution: int = 72, domain=(-2.5, 2.5, -2.5, 2.5)) -> MeshData:
    evaluator = compile_surface_expression(expression)
    x0, x1, y0, y1 = domain
    xs = np.linspace(x0, x1, resolution, dtype=np.float32)
    ys = np.linspace(y0, y1, resolution, dtype=np.float32)
    X, Y = np.meshgrid(xs, ys)

    try:
        Z = np.asarray(evaluator(X, Y), dtype=np.float32)
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError(f'Invalid function output: {exc}') from exc

    if Z.shape == ():
        Z = np.full_like(X, float(Z), dtype=np.float32)
    if Z.shape != X.shape:
        raise ValueError(f'Function must return a scalar field with shape {X.shape}, got {Z.shape}.')
    if not np.all(np.isfinite(Z)):
        raise ValueError('Function produced NaN or infinite values on the sampling grid.')

    positions = np.stack([X, Z, Y], axis=-1).reshape(-1, 3)
    mins = positions.min(axis=0)
    maxs = positions.max(axis=0)
    span = np.maximum(maxs - mins, 1e-6)
    colors = ((positions - mins) / span)[:, [1, 2, 0]].astype(np.float32)
    texcoords = np.stack([
        (X - x0) / max(x1 - x0, 1e-6),
        (Y - y0) / max(y1 - y0, 1e-6),
    ], axis=-1).reshape(-1, 2)

    indices = []
    for row in range(resolution - 1):
        for col in range(resolution - 1):
            a = row * resolution + col
            b = a + 1
            c = a + resolution
            d = c + 1
            indices.extend([a, c, b, b, c, d])

    return MeshData(
        positions,
        colors,
        None,
        texcoords.astype(np.float32),
        np.asarray(indices, dtype=np.uint32),
    ).finalized()
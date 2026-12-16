"""
Python source for ObjectBuilder specs: the objects the engine's YAML loaders
build, written as the constructor calls a person would type.

Each form ObjectBuilder.build accepts has its source form:

    {Class: {arg: value}}   -> Class(arg=value), Class imported from the module defining it
    '$key'                  -> the expression the caller gives for key (e.g. specs.n_classes)
    '=floor($sfreq * 0.1)'  -> floor(specs.sfreq * 0.1), floor imported from math
    '<Conv1d>'              -> nn.Conv1d; a project class or function is imported by name
    list, dict, scalar      -> the same literal, its items written the same way

A spec is first turned into a small tree (Code) so it can be laid out within a
line width: a call, list or dict that does not fit is broken one item per line.
"""
from __future__ import annotations

import ast
import builtins
import keyword
import math
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Set, Tuple

from torch import nn

from src.registry.expressions import EXPRESSION_PREFIX, FUNCTIONS
from src.registry.object_builder import (
    is_class_name,
    is_object_reference,
    reference_name,
    resolve_class,
    resolve_reference,
)
from src.registry.object_checker import join_path

LINE_WIDTH: int = 100
INDENT: int = 4

_VARIABLE: re.Pattern[str] = re.compile(r'\$([A-Za-z_]\w*)')


# ── layout ───────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class Code:
    """A piece of source: an atom, or a bracketed list of parts that can be broken over lines."""
    opening: str
    parts:   Tuple[Tuple[str, 'Code'], ...] = ()   # (what precedes the part, e.g. 'lr=', the part)
    closing: str = ''

    def flat(self) -> str:
        if not self.closing:
            return self.opening
        return self.opening + ', '.join(lead + part.flat() for lead, part in self.parts) + self.closing

    def render(self, indent: int = 0, column: int = 0) -> str:
        """The source, starting at column, its broken lines indented from indent."""
        flat = self.flat()
        if not self.parts or column + len(flat) <= LINE_WIDTH:
            return flat
        inner = indent + INDENT
        lines = [' ' * inner + lead + part.render(inner, inner + len(lead)) + ',' for lead, part in self.parts]
        return self.opening + '\n' + '\n'.join(lines) + '\n' + ' ' * indent + self.closing


def atom(text: str) -> Code:
    return Code(text)


def call(callee: str, args: List[Tuple[str, Code]]) -> Code:
    """callee(name=value, ...); a name that is not a Python identifier goes in a trailing **{...}."""
    keywords = [(f'{name}=', value) for name, value in args if name.isidentifier() and not keyword.iskeyword(name)]
    others   = [(f'{name!r}: ', value) for name, value in args if not (name.isidentifier() and not keyword.iskeyword(name))]
    if others:
        keywords.append(('**', Code('{', tuple(others), '}')))
    return Code(f'{callee}(', tuple(keywords), ')')


def sequence(items: List[Code]) -> Code:
    return Code('[', tuple(('', item) for item in items), ']')


def mapping(items: List[Tuple[Any, Code]]) -> Code:
    return Code('{', tuple((f'{key!r}: ', value) for key, value in items), '}')


def literal(value: Any) -> Code:
    """A scalar as written in Python; a float that is not finite has no literal."""
    if isinstance(value, float) and not math.isfinite(value):
        return atom(f"float('{value}')")
    return atom(repr(value))


def plain(value: Any) -> Code:
    """A value passed as it is (no spec forms): lists and dicts as literals, item by item."""
    if isinstance(value, list):
        return sequence([plain(item) for item in value])
    if isinstance(value, dict):
        return mapping([(key, plain(item)) for key, item in value.items()])
    return literal(value)


# ── imports ──────────────────────────────────────────────────────────────────

class Imports:
    """
    The names a source file binds by import, each to one object. A second object
    wanting a name already bound gets the name with a numeric suffix.
    """

    def __init__(self, reserved: Set[str]) -> None:
        self._reserved: Set[str] = set(reserved)
        self._bound:    Dict[str, Tuple[str, str]] = {}     # local name -> (module, attribute)
        self._by_target: Dict[Tuple[str, str], str] = {}

    def name(self, module: str, attribute: str) -> str:
        """The local name for `from module import attribute`, binding one if needed."""
        target = (module, attribute)
        if target in self._by_target:
            return self._by_target[target]
        local, n = attribute, 2
        while local in self._bound or local in self._reserved:
            local, n = f'{attribute}_{n}', n + 1
        self._bound[local] = target
        self._by_target[target] = local
        return local

    def lines(self, project_prefix: str) -> Tuple[List[str], List[str]]:
        """(import lines of other modules, import lines of the project), each sorted by module."""
        by_module: Dict[str, List[str]] = {}
        for local, (module, attribute) in self._bound.items():
            by_module.setdefault(module, []).append(attribute if local == attribute else f'{attribute} as {local}')
        others, project = [], []
        for module in sorted(by_module):
            line = f'from {module} import {", ".join(sorted(by_module[module]))}'
            (project if module == project_prefix or module.startswith(project_prefix + '.') else others).append(line)
        return others, project


def object_source(obj: Any, imports: Imports) -> str:
    """How source refers to a class or function: nn.X for torch.nn, else its own name imported from its module."""
    name = obj.__name__
    if getattr(nn, name, None) is obj:
        return f'{imports.name("torch", "nn")}.{name}'
    if getattr(nn.init, name, None) is obj:
        return f'{imports.name("torch", "nn")}.init.{name}'
    top, _, rest = obj.__qualname__.partition('.')
    local = imports.name(obj.__module__, top)
    return f'{local}.{rest}' if rest else local


# ── specs ────────────────────────────────────────────────────────────────────

class SpecError(Exception):
    """A spec the builder would fail on (an unknown class, a '$' variable not available there), at its YAML path."""

    def __init__(self, path: str, message: str, code: str = 'invalid_value') -> None:
        super().__init__(f'{path}: {message}')
        self.path:    str = path
        self.message: str = message
        self.code:    str = code                     # an IssueCollector issue code


class SpecSource:
    """
    Writes ObjectBuilder specs as source. variables gives the source of each
    '$' variable the specs may use, e.g. {'specs': 'specs', 'n_classes':
    'specs.n_classes'}; a variable it lacks is an error, as it is for the builder.
    """

    def __init__(self, imports: Imports, variables: Optional[Mapping[str, str]] = None) -> None:
        self._imports:   Imports            = imports
        self._variables: Mapping[str, str]  = variables or {}

    def write(self, spec: Any, path: str) -> Code:
        """
        The source of what ObjectBuilder(context).build(spec) returns (same branches, same order).
        path is where spec is in the YAML; SpecError reports it.
        """
        if isinstance(spec, str) and spec.startswith('$'):
            return atom(self._variable(spec[1:], path))
        if isinstance(spec, str) and spec.startswith(EXPRESSION_PREFIX):
            return atom(self._expression(spec, path))
        if is_object_reference(spec):
            try:
                return atom(object_source(resolve_reference(reference_name(spec)), self._imports))
            except TypeError as e:
                raise SpecError(path, str(e), 'unknown_class') from e
        if isinstance(spec, dict):
            if len(spec) == 1:
                name, args = next(iter(spec.items()))
                if is_class_name(name) and (args is None or isinstance(args, dict)):
                    return self.instance(name, args or {}, join_path(path, name))
            return mapping([(key, self.write(value, join_path(path, str(key)))) for key, value in spec.items()])
        if isinstance(spec, list):
            return sequence([self.write(item, join_path(path, i)) for i, item in enumerate(spec)])
        return literal(spec)

    def instance(self, class_name: str, args: Mapping[str, Any], path: str) -> Code:
        try:
            cls = resolve_class(class_name)
        except TypeError as e:
            raise SpecError(path, str(e).split('\n')[0], 'unknown_class') from e
        return call(object_source(cls, self._imports),
                    [(str(key), self.write(value, join_path(path, str(key)))) for key, value in args.items()])

    def _variable(self, name: str, path: str) -> str:
        if name not in self._variables:
            available = ', '.join(f'${v}' for v in sorted(self._variables)) or 'none'
            raise SpecError(path, f'${name} is not available here (available: {available}).')
        return self._variables[name]

    def _expression(self, expr: str, path: str) -> str:
        """'=floor($sfreq * 0.1)' -> 'floor(specs.sfreq * 0.1)', its math functions imported."""
        body = expr[len(EXPRESSION_PREFIX):].strip()
        for node in ast.walk(ast.parse(_VARIABLE.sub(r'\1', body), mode='eval')):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                function = node.func.id
                if function not in FUNCTIONS:
                    raise SpecError(path, f'Expression {expr!r}: {function} is not a function expressions may use.')
                if getattr(builtins, function, None) is not FUNCTIONS[function]:
                    if self._imports.name('math', function) != function:
                        raise SpecError(path, f'Expression {expr!r}: the name {function} is taken in this file.')
        return _VARIABLE.sub(lambda match: self._variable(match.group(1), path), body)

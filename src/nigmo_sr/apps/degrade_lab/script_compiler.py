"""Translate a linear lab filter script into a training degradation preset.

Pure Python (no Tk): parses the script with ``ast``, maps known filter calls to
preset steps, and upserts the result into ``presets/training.py`` while keeping
the rest of that file byte-for-byte intact.
"""
import ast
from pathlib import Path


def _static_value(node):
    """Evaluate numeric/string literals and simple constant arithmetic."""
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, ast.Name) and node.id in {"True", "False", "None"}:
        return {"True": True, "False": False, "None": None}[node.id]
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        value = _static_value(node.operand)
        if not isinstance(value, (int, float)):
            raise ValueError("Unary operator requires a number.")
        return value if isinstance(node.op, ast.UAdd) else -value
    if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.FloorDiv, ast.Pow)):
        left = _static_value(node.left)
        right = _static_value(node.right)
        if not isinstance(left, (int, float)) or not isinstance(right, (int, float)):
            raise ValueError("Constant arithmetic requires numbers.")
        if isinstance(node.op, ast.Add):
            return left + right
        if isinstance(node.op, ast.Sub):
            return left - right
        if isinstance(node.op, ast.Mult):
            return left * right
        if isinstance(node.op, ast.Div):
            return left / right
        if isinstance(node.op, ast.FloorDiv):
            return left // right
        return left ** right
    if isinstance(node, ast.List):
        return [_static_value(item) for item in node.elts]
    if isinstance(node, ast.Tuple):
        return tuple(_static_value(item) for item in node.elts)
    if isinstance(node, ast.Attribute):
        # Image.Resampling.LANCZOS and similar enums become their preset spelling.
        return node.attr.lower()
    raise ValueError("Parameter must be a literal value or simple constant arithmetic.")


def _call_basename(call):
    if not isinstance(call, ast.Call):
        return None
    if isinstance(call.func, ast.Name):
        return call.func.id
    if isinstance(call.func, ast.Attribute):
        return call.func.attr
    return None


def _arguments_for_call(call, parameter_names, defaults, skip_first_positional=True):
    values = dict(defaults)
    positional = list(call.args[1:] if skip_first_positional else call.args)
    if len(positional) > len(parameter_names):
        raise ValueError("Too many positional parameters.")
    for name, node in zip(parameter_names, positional):
        values[name] = _static_value(node)
    for kw in call.keywords:
        if kw.arg is None:
            raise ValueError("**kwargs cannot be exported.")
        if kw.arg not in parameter_names:
            raise ValueError(f"Unsupported parameter: {kw.arg}")
        values[kw.arg] = _static_value(kw.value)
    return values


def _fixed_range(value):
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return (value, value)
    return value


def _make_step(op, values, categorical=(), scalar=()):
    step = {"op": op}
    for key, value in values.items():
        if key in scalar:
            step[key] = value
        elif key in categorical:
            if isinstance(value, (list, tuple)):
                step[key] = list(value)
            else:
                step[key] = [value]
        else:
            step[key] = _fixed_range(value)
    step["probability"] = 1.0
    return step


_HELPER_EXPORT_SPECS = {
    "apply_echo_effect": {
        "op": "echo",
        "params": ("echo_radius", "echo_opacity", "darken_opacity"),
        "defaults": {"echo_radius": 5, "echo_opacity": 1.2, "darken_opacity": 0.35},
    },
    "apply_lighten_bloom": {
        "op": "lighten_bloom",
        "params": ("blur_radius", "strength"),
        "defaults": {"blur_radius": 1.9, "strength": 1.1},
    },
    "degrade_chroma": {
        "op": "chroma",
        "params": ("blur_radius", "axis", "shift"),
        "defaults": {"blur_radius": 1.5, "axis": "h", "shift": 2},
        "categorical": ("axis",),
    },
    "apply_chroma_overshoot": {
        "op": "chroma_overshoot",
        "params": ("edge_threshold", "edge_radius", "saturation_boost"),
        "defaults": {"edge_threshold": 24, "edge_radius": 2.0, "saturation_boost": 1.8},
    },
    "vertical_smear": {
        "op": "vertical_smear",
        "params": ("radius",),
        "defaults": {"radius": 2},
    },
    "horizontal_smear": {
        "op": "horizontal_smear",
        "params": ("radius",),
        "defaults": {"radius": 2},
    },
    "directional_emboss": {
        "op": "emboss",
        "params": ("direction", "strength"),
        "defaults": {"direction": "right", "strength": 0.6},
        "categorical": ("direction",),
    },
    "directional_halo": {
        "op": "directional_halo",
        "params": ("direction", "blur_radius", "shift", "strength", "clip_value", "darken", "brighten"),
        "defaults": {"direction": "left", "blur_radius": 1.8, "shift": 2.0, "strength": 0.5, "clip_value": 24.0, "darken": 1.0, "brighten": 1.0},
        "categorical": ("direction",),
    },
    "apply_chromatic_aberration": {
        "op": "chromatic_aberration",
        "params": ("channel", "axis", "strength", "compensation_ratio"),
        "defaults": {"channel": "r", "axis": "x", "strength": 1.0, "compensation_ratio": 1.0 / 3.0},
        "categorical": ("channel", "axis"),
    },
    "ghost_layer": {
        "op": "ghost_layer",
        "params": ("x_shift", "y_shift", "opacity", "blend_mode"),
        "defaults": {"x_shift": 4, "y_shift": 0, "opacity": 0.35, "blend_mode": "normal"},
        "categorical": ("blend_mode",),
    },
    "jpeg_roundtrip": {
        "op": "jpeg",
        "params": ("quality",),
        "defaults": {"quality": 65},
    },
    "resize_for_degrade": {
        "op": "resize",
        "params": ("scale_factor", "resample"),
        "defaults": {"scale_factor": 2, "resample": "lanczos"},
        "categorical": ("resample",),
        "scalar": ("scale_factor",),
    },
}


def _target_names(stmt):
    if isinstance(stmt, ast.Assign):
        targets = stmt.targets
    elif isinstance(stmt, ast.AnnAssign):
        targets = [stmt.target]
    else:
        return set()
    names = set()
    for target in targets:
        if isinstance(target, ast.Name):
            names.add(target.id)
        elif isinstance(target, (ast.Tuple, ast.List)):
            names.update(item.id for item in target.elts if isinstance(item, ast.Name))
    return names


def _looks_like_image_call(call):
    if not isinstance(call, ast.Call):
        return False
    if call.args and isinstance(call.args[0], ast.Name) and call.args[0].id in {"img", "src_img", "out_img", "base"}:
        return True
    if isinstance(call.func, ast.Attribute) and call.func.attr in {"filter", "resize"}:
        return True
    return False


def _infer_resize_factor(size_node):
    if not isinstance(size_node, (ast.Tuple, ast.List)) or len(size_node.elts) != 2:
        return None
    factors = []
    dimensions = []
    for item in size_node.elts:
        if not isinstance(item, ast.BinOp) or not isinstance(item.op, (ast.Div, ast.FloorDiv)):
            return None
        if not isinstance(item.left, ast.Attribute) or item.left.attr not in {"width", "height"}:
            return None
        try:
            factor = _static_value(item.right)
        except Exception:
            return None
        dimensions.append(item.left.attr)
        factors.append(factor)
    if set(dimensions) != {"width", "height"} or factors[0] != factors[1]:
        return None
    if not isinstance(factors[0], (int, float)) or factors[0] <= 0:
        return None
    return factors[0]


def _extract_step_from_call(call):
    name = _call_basename(call)
    if name in _HELPER_EXPORT_SPECS:
        spec = _HELPER_EXPORT_SPECS[name]
        values = _arguments_for_call(call, spec["params"], spec["defaults"], skip_first_positional=True)
        return _make_step(
            spec["op"],
            values,
            categorical=spec.get("categorical", ()),
            scalar=spec.get("scalar", ()),
        )

    if isinstance(call.func, ast.Attribute) and call.func.attr == "filter":
        if len(call.args) != 1 or not isinstance(call.args[0], ast.Call):
            raise ValueError("Only ImageFilter.GaussianBlur(...) and UnsharpMask(...) can be exported.")
        filter_call = call.args[0]
        filter_name = _call_basename(filter_call)
        if filter_name == "GaussianBlur":
            values = _arguments_for_call(filter_call, ("radius",), {"radius": 2}, skip_first_positional=False)
            return _make_step("gaussian_blur", values)
        if filter_name == "UnsharpMask":
            values = _arguments_for_call(
                filter_call,
                ("radius", "percent", "threshold"),
                {"radius": 2, "percent": 150, "threshold": 3},
                skip_first_positional=False,
            )
            return _make_step("unsharp_mask", values)
        raise ValueError(f"ImageFilter.{filter_name or '?'} is not supported by the degradation preset engine.")

    if isinstance(call.func, ast.Attribute) and call.func.attr == "resize":
        if not call.args:
            raise ValueError("resize() is missing its target size.")
        factor = _infer_resize_factor(call.args[0])
        if factor is None:
            raise ValueError(
                "Cannot infer a scale factor from resize(). Use "
                "resize_for_degrade(img, scale_factor=2, resample='lanczos') instead."
            )
        resample = "lanczos"
        if len(call.args) >= 2:
            resample = _static_value(call.args[1])
        for kw in call.keywords:
            if kw.arg == "resample":
                resample = _static_value(kw.value)
        return _make_step(
            "resize",
            {"scale_factor": factor, "resample": resample},
            categorical=("resample",),
            scalar=("scale_factor",),
        )

    return None


def _nested_input_call(call):
    if not isinstance(call, ast.Call):
        return None
    if isinstance(call.func, ast.Attribute) and call.func.attr in {"filter", "resize"}:
        return call.func.value if isinstance(call.func.value, ast.Call) else None
    if call.args and isinstance(call.args[0], ast.Call):
        return call.args[0]
    return None


def _extract_call_chain(call, steps, warnings):
    nested = _nested_input_call(call)
    if nested is not None:
        _extract_call_chain(nested, steps, warnings)
    try:
        step = _extract_step_from_call(call)
    except Exception as exc:
        warnings.append(f"Line {getattr(call, 'lineno', '?')}: {exc}")
        return
    if step is not None:
        steps.append(step)


def script_to_degrade_steps(script):
    """Convert a linear Image Script Lab stack to degradation-preset steps."""
    tree = ast.parse(script, filename="<image-script>")
    body = tree.body
    process_functions = [node for node in body if isinstance(node, ast.FunctionDef) and node.name == "process"]
    if process_functions:
        body = process_functions[-1].body

    steps = []
    warnings = []
    for stmt in body:
        value = None
        if isinstance(stmt, (ast.Assign, ast.AnnAssign)):
            value = stmt.value
        elif isinstance(stmt, ast.Return):
            value = stmt.value
        if not isinstance(value, ast.Call):
            continue

        before = len(steps)
        _extract_call_chain(value, steps, warnings)
        if len(steps) == before and _looks_like_image_call(value):
            name = _call_basename(value) or "unknown call"
            warnings.append(f"Line {getattr(value, 'lineno', '?')}: {name} was not exported.")

    return steps, warnings


def _format_step(step, indent="            "):
    parts = []
    for key, value in step.items():
        parts.append(f"{key!r}: {value!r}")
    return indent + "{" + ", ".join(parts) + "},"


def format_degrade_preset_entry(name, description, steps, key_indent="    "):
    lines = [f"{key_indent}{name!r}: {{"]
    lines.append(f"{key_indent}    'description': {description!r},")
    lines.append(f"{key_indent}    'steps': [")
    for step in steps:
        lines.append(_format_step(step, indent=key_indent + "        "))
    lines.append(f"{key_indent}    ],")
    lines.append(f"{key_indent}}},")
    return "\n".join(lines) + "\n"


def _line_start_offsets(source):
    offsets = [0]
    for index, char in enumerate(source):
        if char == "\n":
            offsets.append(index + 1)
    return offsets


def _absolute_offset(offsets, lineno, col_offset):
    return offsets[lineno - 1] + col_offset


def upsert_degrade_preset(path, name, description, steps):
    """Insert or replace one PRESETS entry while preserving the rest of the file."""
    path = Path(path)
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("PRESETS = {\n}\n", encoding="utf-8")

    source = path.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(path))
    presets_dict = None
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(isinstance(target, ast.Name) and target.id == "PRESETS" for target in node.targets):
            if not isinstance(node.value, ast.Dict):
                raise ValueError("PRESETS must be a dictionary literal.")
            presets_dict = node.value
            break
    if presets_dict is None:
        raise ValueError("Could not find a top-level PRESETS dictionary.")

    if not name:
        raise ValueError("Preset name cannot be empty.")
    if "\n" in name or "\r" in name:
        raise ValueError("Preset name cannot contain a newline.")

    offsets = _line_start_offsets(source)
    replacement = format_degrade_preset_entry(name, description, steps)
    existing_index = None
    for index, key_node in enumerate(presets_dict.keys):
        if isinstance(key_node, ast.Constant) and key_node.value == name:
            existing_index = index
            break

    if existing_index is not None:
        key_node = presets_dict.keys[existing_index]
        value_node = presets_dict.values[existing_index]
        start = offsets[key_node.lineno - 1]
        end = _absolute_offset(offsets, value_node.end_lineno, value_node.end_col_offset)
        while end < len(source) and source[end] in " \t":
            end += 1
        if end < len(source) and source[end] == ",":
            end += 1
        if end < len(source) and source[end] == "\r":
            end += 1
        if end < len(source) and source[end] == "\n":
            end += 1
        new_source = source[:start] + replacement + source[end:]
        action = "replaced"
    else:
        dict_start = _absolute_offset(offsets, presets_dict.lineno, presets_dict.col_offset)
        dict_end = _absolute_offset(offsets, presets_dict.end_lineno, presets_dict.end_col_offset)
        closing = source.rfind("}", dict_start, dict_end)
        if closing < 0:
            raise ValueError("Could not locate the closing brace of PRESETS.")
        prefix = source[:closing]
        if prefix and not prefix.endswith("\n"):
            prefix += "\n"
        new_source = prefix + replacement + source[closing:]
        action = "added"

    ast.parse(new_source, filename=str(path))
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(new_source, encoding="utf-8")
    tmp.replace(path)
    return action

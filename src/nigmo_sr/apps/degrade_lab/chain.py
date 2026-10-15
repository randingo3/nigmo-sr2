"""Two-way mapping between a lab filter script and an editable filter chain.

The script stays the source of truth: the Controls tab edits a ``Chain`` and
writes it back with ``to_script``; editing the script re-parses it with
``parse_script``. Pure Python (no Tk), so it is unit-tested.

How a script maps to blocks:

* ``img = degrade_chroma(img, blur_radius=1.5)``,
  ``img = img.filter(ImageFilter.GaussianBlur(radius=2))``,
  ``img = img.resize((720, 540), Image.BILINEAR)``       -> FilterBlock
* the same line commented out (``#img = ...``)             -> FilterBlock, enabled=False
* comment lines directly above a block (``#chroma blur``)  -> that block's label
* ``img = src_img`` / ``out_img = img``                    -> structural (hidden in Controls)
* anything else (any Python statement)                     -> CodeBlock, kept verbatim

A chain is *linear* when every active block is a filter feeding the next one.
Linear chains are written in one canonical layout (``img = src_img``, one
``img = f(img, ...)`` per filter, ``out_img = img``), so they can be freely
reordered. Non-linear scripts keep each block's own variable names and code.

The variable names and the available filters come from a ``Dialect``: ``IMAGE``
(``img``/``src_img``/``out_img``, image filters) is the default; the video lab
uses ``clip``/``src_clip``/``out_clip`` with image + temporal filters.
"""
import ast
import itertools
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple, Union

from ...sisr.degradation.filter_specs import FILTER_SPECS, FilterSpec

_uid = itertools.count(1)

_RESAMPLE_ATTRS = {"NEAREST": "nearest", "BOX": "box", "BILINEAR": "bilinear", "HAMMING": "hamming",
                   "BICUBIC": "bicubic", "LANCZOS": "lanczos", "ANTIALIAS": "lanczos"}
PIL_RESIZE_DEFAULT = "bicubic"


@dataclass(frozen=True, eq=False)
class Dialect:
    """Variable names + filter registry of one kind of lab script."""
    name: str
    work: str                    # running variable ("img")
    source: str                  # input variable ("src_img")
    out: str                     # result variable ("out_img")
    specs: Tuple[FilterSpec, ...]

    def __post_init__(self):
        object.__setattr__(self, "by_key", {s.key: s for s in self.specs})
        object.__setattr__(self, "call_specs", {s.func: s for s in self.specs if s.kind == "call"})
        object.__setattr__(self, "pil_specs", {s.func: s for s in self.specs if s.kind == "pil"})


IMAGE = Dialect("image", "img", "src_img", "out_img", tuple(FILTER_SPECS))


@dataclass(eq=False)
class FilterBlock:
    spec_key: str
    params: Dict[str, object]
    present: List[str]                    # params written explicitly, in order
    enabled: bool = True
    label: List[str] = field(default_factory=list)
    target: str = "img"
    source: str = "img"
    inline_comment: str = ""
    uid: int = field(default_factory=lambda: next(_uid))
    spec_obj: Optional[FilterSpec] = None

    @property
    def spec(self) -> FilterSpec:
        return self.spec_obj if self.spec_obj is not None else IMAGE.by_key[self.spec_key]

    def set_param(self, name: str, value):
        self.params[name] = value
        if name not in self.present:
            self.present.append(name)

    def signature(self):
        return ("filter", self.spec_key, tuple((k, self.params[k]) for k in self.present), self.enabled,
                tuple(self.label), self.target, self.source, self.inline_comment)


@dataclass(eq=False)
class CodeBlock:
    code: str
    enabled: bool = True
    label: List[str] = field(default_factory=list)
    role: str = ""                         # "" | "source" | "out"
    uid: int = field(default_factory=lambda: next(_uid))

    def signature(self):
        return ("code", self.code, self.enabled, tuple(self.label), self.role)


Block = Union[FilterBlock, CodeBlock]


@dataclass
class Chain:
    blocks: List[Block] = field(default_factory=list)
    trailing: List[str] = field(default_factory=list)   # comment lines after the last block
    dialect: Dialect = IMAGE

    # ------------------------------------------------------------- views
    @property
    def visible(self) -> List[Block]:
        """Blocks shown in the Controls tab (structural lines hidden)."""
        return [b for b in self.blocks if not (isinstance(b, CodeBlock) and b.role)]

    @property
    def is_linear(self) -> bool:
        d = self.dialect
        current = d.source
        finished = False
        for b in self.blocks:
            if not b.enabled:
                continue
            if isinstance(b, CodeBlock):
                if b.role == "source":
                    if finished:
                        return False
                    current = d.work
                    continue
                if b.role == "out":
                    finished = True
                    continue
                return False
            if finished or b.source != current:
                return False
            if b.target == d.out:
                finished = True
            elif b.target == d.work:
                current = d.work
            else:
                return False
        return True

    def signature(self):
        return (tuple(b.signature() for b in self.blocks), tuple(self.trailing))

    def canonicalize(self):
        """For linear chains: every filter reads/writes ``img`` and the chain is
        bracketed by ``img = src_img`` ... ``out_img = img``. Then filters can be
        added, removed and reordered freely (e.g. a script whose last line is
        ``out_img = some_filter(img)`` can still get filters appended)."""
        if not self.is_linear:
            return self
        d = self.dialect
        for b in self.blocks:
            if isinstance(b, FilterBlock):
                b.target = b.source = d.work
        roles = [b.role for b in self.blocks if isinstance(b, CodeBlock) and b.enabled]
        if "source" not in roles:
            self.blocks.insert(0, CodeBlock(f"{d.work} = {d.source}", role="source"))
        if "out" not in roles:
            self.blocks.append(CodeBlock(f"{d.out} = {d.work}", role="out"))
        return self

    # ------------------------------------------------------------- edits (indices refer to .visible)
    def _abs(self, visible_index: int) -> int:
        return self.blocks.index(self.visible[visible_index])

    def add_filter(self, spec_key: str, overrides: Optional[Dict[str, object]] = None) -> FilterBlock:
        spec = self.dialect.by_key[spec_key]
        params = spec.defaults()
        params.update(overrides or {})
        w = self.dialect.work
        block = FilterBlock(spec_key, params, [p.name for p in spec.params], target=w, source=w, spec_obj=spec)
        # insert before a trailing "out" line if the script has one
        pos = len(self.blocks)
        for i in range(len(self.blocks) - 1, -1, -1):
            b = self.blocks[i]
            if isinstance(b, CodeBlock) and b.role == "out":
                pos = i
                break
        self.blocks.insert(pos, block)
        return block

    def remove(self, visible_index: int):
        del self.blocks[self._abs(visible_index)]

    def duplicate(self, visible_index: int) -> FilterBlock:
        i = self._abs(visible_index)
        src = self.blocks[i]
        if isinstance(src, FilterBlock):
            w = self.dialect.work
            copy = FilterBlock(src.spec_key, dict(src.params), list(src.present), src.enabled,
                               list(src.label), w, w, src.inline_comment, spec_obj=src.spec)
        else:
            copy = CodeBlock(src.code, src.enabled, list(src.label))
        self.blocks.insert(i + 1, copy)
        return copy

    def move(self, visible_from: int, visible_to: int):
        vis = self.visible
        if not (0 <= visible_from < len(vis)) or not (0 <= visible_to < len(vis)) or visible_from == visible_to:
            return
        block = vis[visible_from]
        anchor = vis[visible_to]
        self.blocks.remove(block)
        j = self.blocks.index(anchor)
        self.blocks.insert(j + 1 if visible_to > visible_from else j, block)


# =============================================================== parsing

def _literal(node):
    try:
        return ast.literal_eval(node)
    except Exception:
        raise ValueError("not a literal")


def _resample_name(node) -> str:
    # Image.BILINEAR, Image.Resampling.BILINEAR, or a string
    if isinstance(node, ast.Attribute) and node.attr.upper() in _RESAMPLE_ATTRS:
        return _RESAMPLE_ATTRS[node.attr.upper()]
    value = _literal(node)
    if isinstance(value, str) and value.lower() in _RESAMPLE_ATTRS.values():
        return value.lower()
    raise ValueError("unknown resample")


def _bind(spec: FilterSpec, args, keywords) -> Tuple[Dict[str, object], List[str]]:
    names = [p.name for p in spec.params]
    params = spec.defaults()
    present: List[str] = []
    if len(args) > len(names):
        raise ValueError("too many positional args")
    for name, node in zip(names, args):
        params[name] = _literal(node)
        present.append(name)
    for kw in keywords:
        if kw.arg not in names or kw.arg in present:
            raise ValueError("unknown or repeated keyword")
        params[kw.arg] = _literal(kw.value)
        present.append(kw.arg)
    return params, present


def _classify_call(value, d: Dialect) -> Optional[Tuple[FilterSpec, Dict[str, object], List[str], str]]:
    """Recognise a filter call. Returns (spec, params, present, source_var) or None."""
    if not isinstance(value, ast.Call):
        return None
    func = value.func
    try:
        # degrade_chroma(img, ...)
        if isinstance(func, ast.Name) and func.id in d.call_specs:
            if not value.args or not isinstance(value.args[0], ast.Name) or any(k.arg is None for k in value.keywords):
                return None
            spec = d.call_specs[func.id]
            params, present = _bind(spec, value.args[1:], value.keywords)
            return spec, params, present, value.args[0].id
        if isinstance(func, ast.Attribute) and isinstance(func.value, ast.Name):
            src = func.value.id
            # img.filter(ImageFilter.GaussianBlur(...))
            if func.attr == "filter" and len(value.args) == 1 and not value.keywords:
                inner = value.args[0]
                if (isinstance(inner, ast.Call) and isinstance(inner.func, ast.Attribute)
                        and isinstance(inner.func.value, ast.Name) and inner.func.value.id == "ImageFilter"
                        and inner.func.attr in d.pil_specs):
                    spec = d.pil_specs[inner.func.attr]
                    params, present = _bind(spec, inner.args, inner.keywords)
                    return spec, params, present, src
                return None
            # img.resize((w, h), Image.BILINEAR)
            if func.attr == "resize" and "resize" in d.by_key:
                spec = d.by_key["resize"]
                args, kws = list(value.args), {k.arg: k.value for k in value.keywords}
                if any(k is None for k in kws) or set(kws) - {"size", "resample"}:
                    return None
                size_node = args.pop(0) if args else kws.pop("size", None)
                size = _literal(size_node) if size_node is not None else None
                if not (isinstance(size, (tuple, list)) and len(size) == 2 and all(isinstance(v, int) for v in size)):
                    return None
                params = {"width": size[0], "height": size[1], "resample": PIL_RESIZE_DEFAULT}
                present = ["width", "height"]
                res_node = args.pop(0) if args else kws.pop("resample", None)
                if args:
                    return None
                if res_node is not None:
                    params["resample"] = _resample_name(res_node)
                    present.append("resample")
                return spec, params, present, src
    except ValueError:
        return None
    return None


def _classify_statement(stmt, d: Dialect) -> Optional[Block]:
    """FilterBlock / structural CodeBlock for recognised statements, else None."""
    if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
        target = stmt.targets[0].id
        if target == d.work and isinstance(stmt.value, ast.Name) and stmt.value.id == d.source:
            return CodeBlock(f"{d.work} = {d.source}", role="source")
        if target == d.out and isinstance(stmt.value, ast.Name) and stmt.value.id == d.work:
            return CodeBlock(f"{d.out} = {d.work}", role="out")
        if target in (d.work, d.out):
            hit = _classify_call(stmt.value, d)
            if hit:
                spec, params, present, src = hit
                return FilterBlock(spec.key, params, present, target=target, source=src, spec_obj=spec)
    return None


def _commented_code(text: str) -> Optional[ast.stmt]:
    """If a comment's text is a single code-like statement, return it."""
    try:
        tree = ast.parse(text.strip())
    except SyntaxError:
        return None
    if len(tree.body) != 1:
        return None
    stmt = tree.body[0]
    if isinstance(stmt, (ast.Assign, ast.AugAssign, ast.AnnAssign)):
        return stmt
    if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Call):
        return stmt
    return None


def parse_script(script: str, dialect: Dialect = IMAGE) -> Chain:
    """Script -> Chain. Raises SyntaxError for scripts that don't parse."""
    tree = ast.parse(script)
    lines = script.splitlines()
    starts = {}
    for stmt in tree.body:
        start = min([stmt.lineno] + [d.lineno for d in getattr(stmt, "decorator_list", [])])
        starts[start] = (stmt, stmt.end_lineno)

    chain = Chain(dialect=dialect)
    pending: List[str] = []
    i = 1
    while i <= len(lines):
        if i in starts:
            stmt, end = starts[i]
            text = "\n".join(lines[i - 1:end])
            inline = ""
            tail = lines[end - 1].encode("utf-8")[stmt.end_col_offset:].decode("utf-8", "replace").strip()
            if tail.startswith("#"):
                inline = tail[1:]
            block = _classify_statement(stmt, dialect)
            if isinstance(block, FilterBlock):
                block.inline_comment = inline
            elif block is None:
                block = CodeBlock(text)
            block.label = pending
            pending = []
            chain.blocks.append(block)
            i = end + 1
            continue
        stripped = lines[i - 1].strip()
        if stripped.startswith("#"):
            body = stripped[1:]
            stmt = _commented_code(body)
            if stmt is not None:
                block = _classify_statement(stmt, dialect) or CodeBlock(body.strip())
                block.enabled = False
                block.label = pending
                pending = []
                chain.blocks.append(block)
            else:
                pending.append(body)
        i += 1
    chain.trailing = pending
    return chain.canonicalize()


# =============================================================== code generation

def _fmt(value) -> str:
    # repr keeps floats exact (0.41263657808303833 stays as written) and "2.0" a float
    return repr(value)


def call_text(block: FilterBlock, source: str) -> str:
    spec = block.spec
    kw = ", ".join(f"{k}={_fmt(block.params[k])}" for k in block.present)
    if spec.kind == "call":
        return f"{spec.func}({source}{', ' + kw if kw else ''})"
    if spec.kind == "pil":
        return f"{source}.filter(ImageFilter.{spec.func}({kw}))"
    if spec.kind == "resize":
        w, h = int(block.params["width"]), int(block.params["height"])
        text = f"{source}.resize(({w}, {h})"
        if "resample" in block.present:
            text += f", Image.{str(block.params['resample']).upper()}"
        return text + ")"
    raise ValueError(spec.kind)


def _emit(out: List[str], block: Block, code: str):
    out.extend(f"#{line}" for line in block.label)
    if block.enabled:
        out.append(code)
    else:
        out.extend(f"#{line}" for line in code.splitlines())


def to_script(chain: Chain) -> str:
    """Chain -> script. Linear chains get the canonical layout."""
    d = chain.dialect
    linear = chain.is_linear
    if linear:
        role_label = {b.role: b.label for b in chain.blocks if isinstance(b, CodeBlock) and b.role and b.enabled}
        groups: List[List[str]] = [[f"#{line}" for line in role_label.get("source", [])] + [f"{d.work} = {d.source}"]]
        for b in chain.blocks:
            g: List[str] = []
            if isinstance(b, CodeBlock):
                if b.role and b.enabled:
                    continue
                _emit(g, b, b.code)
            else:
                code = f"{d.work} = {call_text(b, d.work)}"
                if b.inline_comment:
                    code += f"  #{b.inline_comment}"
                _emit(g, b, code)
            groups.append(g)
        groups.append([f"#{line}" for line in role_label.get("out", [])] + [f"{d.out} = {d.work}"])
    else:
        groups = []
        for b in chain.blocks:
            g = []
            if isinstance(b, CodeBlock):
                _emit(g, b, b.code)
            else:
                code = f"{b.target} = {call_text(b, b.source)}"
                if b.inline_comment:
                    code += f"  #{b.inline_comment}"
                _emit(g, b, code)
            groups.append(g)
    if chain.trailing:
        groups.append([f"#{line}" for line in chain.trailing])
    return "\n\n".join("\n".join(g) for g in groups if g) + "\n"


def normalize(script: str, dialect: Dialect = IMAGE) -> str:
    return to_script(parse_script(script, dialect))

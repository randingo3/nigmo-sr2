"""Video lab script dialect: ``clip = src_clip`` ... ``out_clip = clip``."""
import io
import re
import tokenize

from ...vsr.degradation.filter_specs import VIDEO_FILTER_SPECS
from ..degrade_lab.chain import Dialect

VIDEO = Dialect("video", "clip", "src_clip", "out_clip", tuple(VIDEO_FILTER_SPECS))

_RENAMES = {"img": "clip", "src_img": "src_clip", "out_img": "out_clip"}
_COMMENT_RE = re.compile(r"\b(src_img|out_img|img)\b")


def image_script_to_video(script: str) -> str:
    """Rename img/src_img/out_img -> clip/src_clip/out_clip (also in commented-out code).

    Image filters work on clips unchanged, so linear image presets run as-is.
    """
    edits = []
    for tok in tokenize.generate_tokens(io.StringIO(script).readline):
        if tok.type == tokenize.NAME and tok.string in _RENAMES:
            edits.append((tok.start, tok.end, _RENAMES[tok.string]))
        elif tok.type == tokenize.COMMENT:
            new = _COMMENT_RE.sub(lambda m: _RENAMES[m.group(1)], tok.string)
            if new != tok.string:
                edits.append((tok.start, tok.end, new))
    lines = script.splitlines(keepends=True)
    for (sr, sc), (er, ec), text in reversed(edits):
        assert sr == er, "renamed tokens are single-line"
        line = lines[sr - 1]
        lines[sr - 1] = line[:sc] + text + line[ec:]
    return "".join(lines)

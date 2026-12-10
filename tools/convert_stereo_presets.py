#!/usr/bin/env python3
"""Convert legacy stereo presets in a wiz3D profile file to the clip-space form.

Legacy:  <Preset Index="n">
             <One_div_ZPS Value="r"/> <StereoBase Value="S"/>
             <AutoFocusEnable Value="0|1"/> [<One_div_ZPS_Saved .../>]
         </Preset>
         plus an optional <SeparationScale Value="scale"/> on the profile.

New:     <Preset Index="n">
             <Convergence Value="1/r"/>         (r*r for VertexShaderModificationMethod 2)
             [<DepthAssist Value="AutoFocus"/>] (absent = AutoConvergence)
         </Preset>
         plus <Separation Value="0"/> on the profile (or engine block) when every legacy preset
         it holds has StereoBase 0.

The rule is the one in docs/stereo_controls_migration_plan.md, "Converting legacy presets", and
S3DAPI/ReadData.cpp's reader: convergence keeps its sign; the legacy separation is discarded (the
game's separation is one value, rendered with the sign of the active preset's convergence), except
that a container whose legacy presets all have StereoBase 0 gets a per-game separation of 0.
<SeparationScale> no longer means anything and is removed.

The file is edited as text, not through an XML library: BaseProfile.xml is not well-formed for
a strict parser ("--" inside comments), mixes tab and space indentation, and has to come back
byte for byte except for the lines this script means to change. Comments are masked before
anything is matched, so presets and profiles inside <!-- --> are left alone (and counted).

Values a profile takes from the <Engine Name="..."> block it names with <Engine Value="..."/>
(S3DAPI/ReadData.cpp, EngineNode) are honoured: the profile's own element wins, else the
engine's. Presets inside an <Engine> block are converted too (ReadProfilePart2Data recurses
into the engine block, ReadInputData included).

A preset that sets only one of StereoBase / One_div_ZPS (a partial override; six in BaseProfile.xml)
is completed from the legacy Config.xml <DefaultProfile> presets (S = 0.16, r = 0.1, autofocus off),
which is what the legacy reader, layering element by element, rendered with. --leave-partial skips them.

Usage:
    python tools/convert_stereo_presets.py [--check] [--leave-partial] [file]
    (default file: S3DDriverSetup/Content/BaseProfile.xml, relative to the repo root)

--check prints the same summary and writes nothing; its exit status is 1 if the file still
has live legacy presets to convert, else 0. Running the conversion twice changes nothing.
"""

import argparse
import decimal
import os
import re
import statistics
import struct
import sys

LEGACY_IN_PRESET = ("StereoBase", "One_div_ZPS", "AutoFocusEnable", "One_div_ZPS_Saved")
# The legacy <DefaultProfile> presets in S3DDriverSetup/Content/Config.xml (all three indices), which
# the legacy reader loads before BaseProfile.xml. A preset that sets only one of the pair takes the
# other from here. Fixed in the script because Config.xml itself is converted separately.
CONFIG_DEFAULT_S = 0.16
CONFIG_DEFAULT_R = 0.1

TAG_RE = re.compile(r"<(/?)([A-Za-z_][\w.:-]*)((?:\s+[^\s=/>]+\s*=\s*(?:\"[^\"]*\"|'[^']*'))*)\s*(/?)>")
ATTR_RE = re.compile(r"([^\s=/>]+)\s*=\s*(\"([^\"]*)\"|'([^']*)')")
COMMENT_RE = re.compile(r"<!--.*?-->", re.S)
OTHER_MARKUP_RE = re.compile(r"<\?.*?\?>|<!\[CDATA\[.*?\]\]>|<!DOCTYPE[^>]*>", re.S)


class Elem:
    def __init__(self, name, attrs, start, end, self_closing, parent):
        self.name = name
        self.attrs = attrs
        self.start = start            # offset of '<' of the start tag
        self.tag_end = end            # offset just past the start tag's '>'
        self.end = end                # offset just past the end tag (set when closed)
        self.self_closing = self_closing
        self.parent = parent
        self.children = []

    def child(self, name):
        found = [c for c in self.children if c.name == name]
        return found

    def first(self, name):
        found = self.child(name)
        return found[0] if found else None

    def label(self):
        if "Name" in self.attrs:
            return '%s "%s"' % (self.name, self.attrs["Name"])
        return self.name


def parse_attrs(text):
    out = {}
    for m in ATTR_RE.finditer(text):
        out[m.group(1)] = m.group(3) if m.group(3) is not None else m.group(4)
    return out


def mask(text, regex):
    """Blank out every match (keeping newlines) so offsets stay valid."""
    def blank(m):
        return re.sub(r"[^\n]", " ", m.group(0))
    return regex.sub(blank, text)


def build_tree(masked):
    root = Elem("#document", {}, 0, 0, False, None)
    stack = [root]
    problems = []
    for m in TAG_RE.finditer(masked):
        closing, name, attr_text, slash = m.group(1), m.group(2), m.group(3), m.group(4)
        if closing:
            if stack[-1].name != name:
                line = masked.count("\n", 0, m.start()) + 1
                problems.append("line %d: </%s> closes <%s>" % (line, name, stack[-1].name))
                # Recover: pop to the matching element if there is one.
                if any(e.name == name for e in stack[1:]):
                    while stack[-1].name != name:
                        stack.pop()
                else:
                    continue
            stack[-1].end = m.end()
            stack.pop()
            continue
        e = Elem(name, parse_attrs(attr_text), m.start(), m.end(), bool(slash), stack[-1])
        stack[-1].children.append(e)
        if not slash:
            stack.append(e)
    if len(stack) != 1:
        problems.append("unclosed at end of file: " + ", ".join("<%s>" % e.name for e in stack[1:]))
    return root, problems


def walk(e):
    yield e
    for c in e.children:
        yield from walk(c)


def to_float(s):
    return float(s.strip())


def f32(x):
    return struct.unpack("<f", struct.pack("<f", x))[0]


def fmt(x):
    """Shortest decimal (at most 9 significant digits) that reads back as the same float32 the
    reader will store; fixed-point, never an exponent, no trailing zeros."""
    target = f32(x)
    for digits in range(1, 10):
        s = "%.*g" % (digits, x)
        if f32(float(s)) == target:
            break
    d = decimal.Decimal(s)
    out = format(d, "f")
    if "." in out:
        out = out.rstrip("0").rstrip(".")
    if out in ("-0", ""):
        out = "0"
    return out


def line_bounds(text, start, end):
    """Bounds of the full lines holding [start, end), and whether the span is alone on them."""
    ls = text.rfind("\n", 0, start) + 1
    le = text.find("\n", end)
    le = len(text) if le < 0 else le + 1
    before = text[ls:start]
    after = text[end:le].rstrip("\r\n")
    alone = before.strip() == "" and after.strip() == ""
    return ls, le, before, alone


def removal_span(text, e):
    ls, le, _, alone = line_bounds(text, e.start, e.end)
    if alone:
        return (ls, le)
    return (e.start, e.end)


def element_style(text, e):
    """(quote char, closing '/>' or ' />') of a self-closing element as written."""
    raw = text[e.start:e.end]
    quote = "'" if re.search(r"=\s*'", raw) and not re.search(r'=\s*"', raw) else '"'
    close = " />" if raw.rstrip().endswith(" />") else "/>"
    return quote, close


def inherited(container, name, engines):
    """The element a container's reader sees for `name`: its own last one, else its engine's."""
    own = container.child(name)
    if own:
        return own[-1], container
    if container.name == "Profile":
        use = container.first("Engine")
        if use is not None and "Value" in use.attrs:
            eng = engines.get(use.attrs["Value"])
            if eng is not None:
                theirs = eng.child(name)
                if theirs:
                    return theirs[-1], eng
    return None, None


def convert(text, fill_partial=True):
    masked = mask(text, COMMENT_RE)
    masked = mask(masked, OTHER_MARKUP_RE)
    root, problems = build_tree(masked)

    report = {
        "problems": problems, "converted": [], "skipped": [], "partial": [],
        "scale_removed": [], "zero_separation": [], "edits": [],
    }
    elems = list(walk(root))
    report["profiles"] = sum(1 for e in elems if e.name == "Profile")
    report["engines"] = [e for e in elems if e.name == "Engine" and "Name" in e.attrs]
    hist = {}
    for e in elems:
        if e.name == "Profile" or (e.name == "Engine" and "Name" in e.attrs):
            n = sum(len(ps.child("Preset")) for ps in e.child("Presets"))
            hist[n] = hist.get(n, 0) + 1
    report["preset_hist"] = hist
    engines = {}
    for e in report["engines"]:
        engines.setdefault(e.attrs["Name"], e)   # the reader takes the first match

    # Legacy elements inside comments, for the report.
    commented = {"Preset": 0, "legacy_presets": 0, "Profile": 0, "SeparationScale": 0,
                 "VertexShaderModificationMethod": 0}
    for cm in COMMENT_RE.finditer(text):
        body = cm.group(0)
        commented["Profile"] += len(re.findall(r"<Profile\s+Name\s*=", body))
        commented["SeparationScale"] += len(re.findall(r"<SeparationScale\b", body))
        commented["VertexShaderModificationMethod"] += len(re.findall(r"<VertexShaderModificationMethod\b", body))
        for pm in re.finditer(r"<Preset\b[^>]*>(.*?)</Preset>", body, re.S):
            commented["Preset"] += 1
            if re.search(r"<(StereoBase|One_div_ZPS)\b", pm.group(1)):
                commented["legacy_presets"] += 1
    report["commented"] = commented

    edits = []            # (start, end, replacement)
    # Per container (Profile or Engine block): its legacy presets (the reader's: StereoBase, One_div_ZPS or
    # AutoFocusEnable and no Convergence), and how many of them have StereoBase 0.
    zero_base = {}        # id(container) -> [container, legacy presets, with StereoBase 0, first StereoBase 0 elem]

    for p in elems:
        if p.name != "Preset":
            continue
        presets = p.parent
        container = presets.parent if presets is not None and presets.name == "Presets" else None
        cname = container.label() if container is not None else "(no container)"
        legacy = {n: p.child(n) for n in LEGACY_IN_PRESET}
        if not any(legacy.values()):
            continue
        sb, zps = legacy["StereoBase"], legacy["One_div_ZPS"]
        if container is not None and (sb or zps or legacy["AutoFocusEnable"]) and not p.child("Convergence"):
            z = zero_base.setdefault(id(container), [container, 0, 0, None])
            z[1] += 1
            if sb and to_float(sb[0].attrs.get("Value", "0")) == 0.0:
                z[2] += 1
                if z[3] is None:
                    z[3] = sb[0]
        idx = p.attrs.get("Index", "?")
        line = text.count("\n", 0, p.start) + 1
        where = "%s, Preset %s (line %d)" % (cname, idx, line)
        filled = []
        if not sb or not zps:
            # The legacy reader layers element by element: what a preset leaves out is what
            # Config.xml's DefaultProfile preset set (read first, ReadConfig -> ReadProfilePart2Data).
            if not fill_partial:
                report["partial"].append(where + ": has " + ", ".join(n for n in LEGACY_IN_PRESET if legacy[n]))
                continue
            if not sb:
                filled.append("StereoBase=%g" % CONFIG_DEFAULT_S)
            if not zps:
                filled.append("One_div_ZPS=%g" % CONFIG_DEFAULT_R)
        if len(sb) > 1 or len(zps) > 1:
            report["problems"].append(where + ": duplicate StereoBase/One_div_ZPS; the reader takes the first")
        S = to_float(sb[0].attrs.get("Value", "0")) if sb else CONFIG_DEFAULT_S
        r = to_float(zps[0].attrs.get("Value", "0")) if zps else CONFIG_DEFAULT_R
        if r == 0.0:
            report["skipped"].append(where + ": One_div_ZPS is 0")
            continue

        method = 0
        if container is not None:
            me, _ = inherited(container, "VertexShaderModificationMethod", engines)
            if me is not None:
                method = int(to_float(me.attrs.get("Value", "0")))

        conv = r * r if method == 2 else 1.0 / r
        afe = legacy["AutoFocusEnable"]
        autofocus = False
        if afe:
            v = afe[0].attrs.get("Value", "0").strip().lower()
            autofocus = v in ("1", "true")

        # Lay the new elements out where the first legacy element was, with its indentation.
        all_legacy = sorted((e for n in LEGACY_IN_PRESET for e in legacy[n]), key=lambda e: e.start)
        first = all_legacy[0]
        ls, le, indent, alone = line_bounds(text, first.start, first.end)
        nl = "\r\n" if text[first.end:le].endswith("\r\n") else "\n"
        new = []
        q, c = element_style(text, (zps or all_legacy)[0])
        conv_s = fmt(conv)
        new.append('<Convergence Value=%s%s%s%s' % (q, conv_s, q, c))
        if autofocus:
            q, c = element_style(text, afe[0])
            new.append('<DepthAssist Value=%sAutoFocus%s%s' % (q, q, c))

        for e in all_legacy:
            s, t = removal_span(text, e)
            if e is first:
                if alone:
                    edits.append((s, t, "".join(indent + n + nl for n in new)))
                else:
                    edits.append((s, t, "".join(new)))
            else:
                edits.append((s, t, ""))

        report["converted"].append({
            "where": where, "container": cname, "S": S, "r": r,
            "method": method, "conv": conv, "conv_s": conv_s,
            "autofocus": autofocus, "new": new, "line": line, "filled": filled,
        })

    # A container whose legacy presets all have StereoBase 0 rendered no depth: a per-game
    # <Separation Value="0"/>, where the reader reads it (a child of the Profile or Engine block),
    # on its own line just above the container's first <Presets>, in that line's indentation.
    for container, count, zeros, sb0 in zero_base.values():
        if not count or zeros != count:
            continue
        presets = container.first("Presets")
        if container.child("Separation"):
            report["problems"].append("%s: has a <Separation> already; no zero added" % container.label())
            continue
        ls, le, indent, alone = line_bounds(text, presets.start, presets.tag_end)
        nl = "\r\n" if text[presets.tag_end:le].endswith("\r\n") else "\n"
        q, c = element_style(text, sb0)
        elem = '<Separation Value=%s0%s%s' % (q, q, c)
        if alone or text[ls:presets.start].strip() == "":
            edits.append((ls, ls, indent + elem + nl))
        else:
            edits.append((presets.start, presets.start, elem))
        report["zero_separation"].append((container.label(), text.count("\n", 0, presets.start) + 1))

    # SeparationScale: a strength trim with no meaning for the clip-space pair (the separation's
    # sign follows the convergence's). Every live one on a Profile or Engine block is removed.
    for e in elems:
        if e.name != "SeparationScale" or e.parent is None or e.parent.name not in ("Profile", "Engine"):
            continue
        s, t = removal_span(text, e)
        edits.append((s, t, ""))
        report["scale_removed"].append((e.parent.label(), e.attrs.get("Value"),
                                        text.count("\n", 0, e.start) + 1))

    edits.sort()
    for a, b in zip(edits, edits[1:]):
        if a[1] > b[0]:
            raise SystemExit("overlapping edits at offsets %d and %d" % (a[0], b[0]))
    out = []
    pos = 0
    for s, t, rep in edits:
        out.append(text[pos:s])
        out.append(rep)
        pos = t
    out.append(text[pos:])
    report["edits"] = edits
    return "".join(out), report


def print_report(rep, path, wrote):
    conv = rep["converted"]
    print("File: %s" % path)
    for p in rep["problems"]:
        print("  STRUCTURE: %s" % p)
    print("Profiles (live): %d; engine blocks: %s" % (
        rep["profiles"], ", ".join(e.attrs["Name"] for e in rep["engines"]) or "none"))
    ph = rep["preset_hist"]
    print("Live <Preset> elements per Profile/Engine: %s (total %d)" % (
        ", ".join("%d presets x %d" % (n, ph[n]) for n in sorted(ph)), sum(n * ph[n] for n in ph)))
    per_container = {}
    for c in conv:
        per_container[c["container"]] = per_container.get(c["container"], 0) + 1
    hist = {}
    for n in per_container.values():
        hist[n] = hist.get(n, 0) + 1
    print("Live legacy presets converted: %d (in %d containers; presets per container: %s)" % (
        len(conv), len(per_container), ", ".join("%d x %d" % (n, hist[n]) for n in sorted(hist))))
    if conv:
        vals = [abs(c["conv"]) for c in conv if c["method"] != 2]
        if vals:
            print("  |Convergence| = |1/r|: min %s, median %s, max %s" % (
                fmt(min(vals)), fmt(statistics.median(vals)), fmt(max(vals))))
    filled = [c for c in conv if c["filled"]]
    print("  with both StereoBase and One_div_ZPS: %d; completed from the Config.xml defaults: %d" % (
        len(conv) - len(filled), len(filled)))
    print("  negative One_div_ZPS: %d" % sum(1 for c in conv if c["r"] < 0))
    print("  StereoBase 0:         %d" % sum(1 for c in conv if c["S"] == 0))
    print("  autofocus on:         %d" % sum(1 for c in conv if c["autofocus"]))
    print("  method 2 (r*r):       %d" % sum(1 for c in conv if c["method"] == 2))
    for s in rep["skipped"]:
        print("  SKIPPED (r = 0): %s" % s)
    for s in rep["partial"]:
        print("  NOT CONVERTED (incomplete pair): %s" % s)
    print("Per-game Separation 0 added (every legacy preset there has StereoBase 0): %d" % len(rep["zero_separation"]))
    for name, line in rep["zero_separation"]:
        print("  %s (above line %d)" % (name, line))
    print("SeparationScale removed: %d" % len(rep["scale_removed"]))
    for name, v, line in rep["scale_removed"]:
        print("  %s = %s (line %d)" % (name, v, line))
    special = [c for c in conv if c["r"] < 0 or c["S"] == 0 or c["autofocus"]
               or c["method"] == 2 or c["filled"]]
    if special:
        print("Special cases:")
        for c in special:
            print("  %s: S=%g r=%g%s%s -> %s" % (
                c["where"], c["S"], c["r"], " method=2" if c["method"] == 2 else "",
                " (filled from Config.xml: %s)" % ", ".join(c["filled"]) if c["filled"] else "",
                " ".join(c["new"])))
    cm = rep["commented"]
    print("Inside comments (left as they are): %d presets (%d with legacy elements), %d profiles, "
          "%d SeparationScale, %d VertexShaderModificationMethod" % (
              cm["Preset"], cm["legacy_presets"], cm["Profile"], cm["SeparationScale"],
              cm["VertexShaderModificationMethod"]))
    print("Text edits: %d. %s" % (len(rep["edits"]), "Written." if wrote else
                                   ("Nothing to write." if not rep["edits"] else "Not written (--check).")))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("file", nargs="?", default=None)
    ap.add_argument("--check", "--dry-run", action="store_true", help="print the summary, write nothing")
    ap.add_argument("--leave-partial", action="store_true",
                    help="leave presets that set only one of StereoBase / One_div_ZPS unconverted "
                         "(default: complete them from the Config.xml defaults, S=0.16 r=0.1)")
    args = ap.parse_args()
    path = args.file or os.path.join(os.path.dirname(os.path.abspath(__file__)), "..",
                                     "S3DDriverSetup", "Content", "BaseProfile.xml")
    path = os.path.normpath(path)
    with open(path, "rb") as f:
        raw = f.read()
    bom = b"\xef\xbb\xbf" if raw.startswith(b"\xef\xbb\xbf") else b""
    m = re.match(rb"<\?xml[^>]*encoding\s*=\s*[\"']([^\"']+)", raw[len(bom):])
    encoding = "utf-8" if bom or not m else m.group(1).decode("ascii")
    text = raw[len(bom):].decode(encoding)          # strict: fail rather than guess

    new_text, rep = convert(text, fill_partial=not args.leave_partial)
    wrote = False
    if new_text != text and not args.check:
        with open(path, "wb") as f:
            f.write(bom + new_text.encode(encoding))
        wrote = True
    print_report(rep, path, wrote)
    if args.check and rep["converted"]:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

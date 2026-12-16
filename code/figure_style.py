"""
Shared look of the paper's figures: fonts, team colors and the drawing helpers. Figures are laid out in points at
their printed size.
"""

import atexit
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch

from release_data import FIGURES

# team_id -> short team name
TEAM_NAME = {1: "experts", 3: "gearheads", 6: "journeymen", 5: "vibe engineers", 4: "generalists",
             2: "apprentices"}
# team names are set in small capitals, as in the paper: pass fontfamily=TEAM_FAMILY wherever one is drawn
# ("P052 SC", the synthetic small caps of P052 registered in setup())
TEAM_FAMILY = "P052 SC"
TEAM_FONT_FILE = Path(__file__).parent / "fonts" / "P052SC-Roman.otf"
# display order (final placement): experts, gearheads, journeymen, vibe engineers, generalists, apprentices
TEAM_ORDER = [1, 3, 6, 5, 4, 2]
TEAM_RANK = {tid: i + 1 for i, tid in enumerate(TEAM_ORDER)}

TEAM_COLOR = {  
    1: "#EFAD00",
    3: "#AD3C3B",
    6: "#72C0EB",
    5: "#3673B4",
    4: "#B0B0B0",
    2: "#4B4B4B",
}
# number/text drawn on a team-colored bubble
TEAM_TEXT = {1: "black", 3: "white", 6: "black", 5: "white", 4: "black", 2: "white"}
# light tints used for the team bands in Figures 1 and 5
TEAM_TINT = {1: "#FEDEA6", 3: "#EBC5B7", 6: "#C1E2F6", 5: "#B5C3E0", 4: "#D7D7D7", 2: "#AAAAAA"}

GRID = "#B5B5B5"         # drawn 0.25 pt wide
GUIDE_GREEN = "#8FC89B"  # week lines / radar grid
GREEN_FILL = "#CBE3CC"
AXIAL = "#D4CE00"
RADIAL = "#59A86F"
MIXED = "#C58BB5"        # mixed-flow
COMBUSTOR = "#D6E0E6"

TICK_FS = 8
LABEL_FS = 10
BUBBLE_D = 10.5          # pt
BUBBLE_S = BUBBLE_D ** 2  # scatter size (pt^2)


def add_palatino_faces():
    """macOS ships Palatino as one .ttc file, of which Matplotlib reads only the regular face. Unpack the italic
    and bold faces into a temporary folder and register them too."""
    import tempfile
    import logging
    from fontTools.ttLib import TTCollection
    from matplotlib import font_manager
    logging.getLogger("fontTools").setLevel(logging.ERROR)  # no notes about Apple's private font tables
    ttc = Path("/System/Library/Fonts/Palatino.ttc")
    if not ttc.exists():
        return
    folder = Path(tempfile.mkdtemp(prefix="palatino_"))
    atexit.register(shutil.rmtree, folder, ignore_errors=True)
    for i, face in enumerate(TTCollection(str(ttc))):
        face.save(folder / f"{i}.ttf")
        font_manager.fontManager.addfont(str(folder / f"{i}.ttf"))


def setup():
    """Register the fonts and set the rcParams; call before creating figures."""
    from matplotlib import font_manager
    font_manager.fontManager.addfont(str(TEAM_FONT_FILE))
    add_palatino_faces()
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Palatino", "Palatino Linotype", "P052", "TeX Gyre Pagella", "DejaVu Serif"],
        "font.size": TICK_FS,
        "axes.linewidth": 0.5,
        "axes.edgecolor": "black",
        "axes.labelsize": LABEL_FS,
        "axes.labelcolor": "black",
        "xtick.labelsize": TICK_FS,
        "ytick.labelsize": TICK_FS,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.top": True,
        "ytick.right": True,
        "xtick.major.width": 0.5,
        "ytick.major.width": 0.5,
        "xtick.minor.width": 0.5,
        "ytick.minor.width": 0.5,
        "xtick.major.size": 4,
        "ytick.major.size": 4,
        "xtick.minor.size": 2,
        "ytick.minor.size": 2,
        "xtick.major.pad": 3,
        "ytick.major.pad": 3,
        "legend.frameon": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.dpi": 300,
    })


def bubble(ax, x, y, tid, label=None, zorder=5, d=BUBBLE_D, fontsize=TICK_FS, **kw):
    """Team-colored circle with a 1 pt black outline and (optionally) a number inside."""
    ax.scatter([x], [y], s=d ** 2, color=TEAM_COLOR[tid], edgecolor="black", linewidth=1, zorder=zorder,
               clip_on=False, **kw)
    if label is not None:
        ax.text(x, y, str(label), ha="center", va="center_baseline", fontsize=fontsize, color=TEAM_TEXT[tid],
                zorder=zorder + 1, clip_on=False)


def week_arrow(ax, xy0, xy1, color, shrink=BUBBLE_D / 2 + 1.2, rad=0.0, zorder=3, lw=1.5, head=(4.5, 2.4)):
    """lw-pt (default 1.5) dotted arrow between two bubbles (stops at the bubble outlines), solid filled head
    of head = (length, half-width) pt."""
    head_len, head_w = head
    conn = f"arc3,rad={rad}"
    shaft = FancyArrowPatch(xy0, xy1, arrowstyle="-", connectionstyle=conn, shrinkA=shrink,
                            shrinkB=shrink + head_len * 0.8, color=color, lw=lw, linestyle=(0, (1, 1)),
                            capstyle="butt", zorder=zorder, clip_on=False)
    # same path, drawn with no stroke: only the filled head shows
    head = FancyArrowPatch(xy0, xy1, arrowstyle=f"-|>,head_length={head_len},head_width={head_w}",
                           connectionstyle=conn, shrinkA=shrink, shrinkB=shrink, mutation_scale=1,
                           facecolor=color, edgecolor="none", lw=0, zorder=zorder, clip_on=False)
    ax.add_patch(shaft)
    ax.add_patch(head)
    return shaft


def box_axes(ax, grid=True):
    """Black box, inward ticks on all sides, light grid behind the data."""
    for s in ax.spines.values():
        s.set_visible(True)
        s.set_linewidth(0.5)
        s.set_color("black")
    ax.tick_params(which="both", direction="in", top=True, right=True, colors="black")
    if grid:
        ax.grid(True, color=GRID, lw=0.25)
        ax.set_axisbelow(True)


def clean_fonts(pdf: Path):
    """Rewrite a matplotlib PDF with Ghostscript (if installed). Matplotlib embeds an OpenType/CFF font
    such as P052 under a TrueType header (pdf.fonttype 42), which some viewers and journal checkers reject;
    Ghostscript re-embeds it as a proper CFF (Type 0C) font. Vector content is unchanged."""
    import subprocess
    if not shutil.which("gs"):
        return
    tmp = pdf.with_suffix(".gs.pdf")
    subprocess.run(["gs", "-q", "-dSAFER", "-dNOPAUSE", "-dBATCH", "-sDEVICE=pdfwrite", "-dAutoRotatePages=/None",
                    "-dCompatibilityLevel=1.6", f"-sOutputFile={tmp}", str(pdf)], check=True)
    tmp.replace(pdf)


def save(fig, name: str):
    """Write output/figures/<name>.pdf and .png, cropped to the drawing plus 0.04 in."""
    FIGURES.mkdir(parents=True, exist_ok=True)
    out = FIGURES / f"{name}.pdf"
    fig.savefig(out, bbox_inches="tight", pad_inches=0.04)
    clean_fonts(out)
    fig.savefig(out.with_suffix(".png"), bbox_inches="tight", pad_inches=0.04, dpi=300)
    plt.close(fig)
    print(f"Saved output/figures/{name}.pdf (+ .png)")

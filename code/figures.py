"""Bilingual 150 mm figures, drawn directly from scores and survey summaries."""
import warnings
import numpy as np
import matplotlib as mpl
mpl.use("Agg")
from matplotlib import pyplot as plt, font_manager as fm
from matplotlib.patches import Rectangle
from matplotlib.lines import Line2D
from matplotlib.text import Text

INK = "#132836"
BLUE = "#1a577a"
GREEN = "#00695d"
GUIDE = "#d6dee1"
MARKS = (dict(marker="o", mfc=INK, mec=INK, mew=.8),
         dict(marker="s", mfc="white", mec=GREEN, mew=1.25))


def language(zh):
    return (lambda en, cn: cn if zh else en)


def setup(zh):
    faces = {f.name for f in fm.fontManager.ttflist}
    names = ["Arial" if "Arial" in faces else "DejaVu Sans"]
    if zh:
        families = ("Arial Unicode MS", "Noto Sans CJK SC", "Source Han Sans SC",
                    "Microsoft YaHei", "SimHei", "Hiragino Sans GB", "PingFang SC")
        match = next((f for f in families if f in faces), None)
        if not match:
            raise RuntimeError("A Chinese font is required. See README or use --english-only.")
        names.append(match)
    mpl.rcParams.update({"font.family": names, "font.size": 9, "axes.labelsize": 9,
                         "axes.linewidth": .65, "axes.labelcolor": INK, "text.color": INK,
                         "xtick.labelsize": 8.5, "ytick.labelsize": 8.5,
                         "xtick.color": INK, "ytick.color": INK, "axes.edgecolor": INK,
                         "pdf.fonttype": 42, "pdf.use14corefonts": False,
                         "figure.facecolor": "white", "savefig.facecolor": "white",
                         "axes.spines.top": False, "axes.spines.right": False})


def title(j, tr):
    return ("(a)  A   " + tr("Individual peak", "逐次峰流量"),
            "(b)  B   " + tr("Shared peak", "共用峰流量"))[j]


def agreement(s, scores, zh):
    tr = language(zh)
    fig = plt.figure(figsize=(150/25.4, 105/25.4), dpi=144)
    for j, left in enumerate((.103, .570)):
        ax = fig.add_axes([left, .451, .41, .476])
        ax.set_title(title(j, tr), loc="left", pad=6, size=10.5, weight="bold")
        x, y = scores[:, j].T
        pts = ax.scatter((x+y)/2, y-x, s=4.2, c=BLUE, alpha=.43,
                         edgecolors="none", rasterized=False, zorder=2)
        np.testing.assert_array_equal(pts.get_offsets(), np.column_stack([(x+y)/2, y-x]))
        if (min((x+y)/2) < 0 or max((x+y)/2) > .85 or max(abs(y-x)) > 1.5
                or len(x) != s["flow"]["included"]):
            raise ValueError("Scatter limits or population do not match")
        ax.set(xlim=(0, .85), ylim=(-1.5, 1.5), xticks=np.arange(0, .81, .2),
               yticks=np.arange(-1.5, 1.6, .5))
        ax.tick_params(length=2.3, pad=2.8)
        ax.grid(lw=.45, c=GUIDE, zorder=0)
        if not j:
            ax.set_ylabel(tr("Difference (pair 2 − pair 1)", "评分差值（第二对减第一对）"), labelpad=4)
        ax.set_xlabel(tr("Mean of the two scores", "两对评分的均值"), labelpad=3)
        ref = s["agreement"]["AB"[j]]
        for quant in ref["central_95"]:
            ax.axhline(quant, ls=(0, (4, 2.6)), lw=1, color="#984824", zorder=4)
        ax.axhline(ref["mean_signed"], lw=1, color="#101a20", zorder=4)
    fig.add_artist(Line2D([.018, .984], [.332, .332], color="#9caeb5",
                          lw=.6, transform=fig.transFigure))
    fig.text(.018, .275, "(c)  " + tr("95th percentile of absolute differences",
                                      "评分绝对差异的第 95 百分位数"), weight="bold", size=10)
    ax = fig.add_axes([.36, .070, .397, .177])
    ax.set(xlim=(.20, .36), ylim=(-.45, 2.45), yticks=[], xticks=np.arange(.2, .37, .04))
    ax.spines["left"].set_visible(False)
    ax.grid(axis="x", lw=.45, color=GUIDE)
    ax.tick_params(length=2, pad=2.6)
    col = [.834, .953]
    for j in range(2):
        fig.add_artist(Line2D([col[j]-.022], [.286], **MARKS[j], markersize=5.2,
                              transform=fig.transFigure))
        fig.text(col[j]+.009, .286, "AB"[j], va="center", ha="center", size=9.5, weight="bold")
    labels = [tr("Full sample", "全样本"), tr("Discrepancy ≤20%", "最大容积偏差≤20%"),
              tr("Discrepancy ≤10%", "最大容积偏差≤10%")]
    for i, name in enumerate(("full", "within_20", "within_10")):
        row = s["volume"][name]
        v = row["p95"]
        y = 2-i
        fy = .07 + .177*(y+.45)/2.9
        fig.text(.018, fy, labels[i], ha="left", va="center", size=8.5)
        fig.text(.320, fy, f'n = {row["n"]:,}', ha="right", va="center", size=8.5)
        ax.plot(v, [y, y], c="#6c7b83", lw=1.5, zorder=2)
        for j, value in enumerate(v):
            ax.plot(value, y, **MARKS[j], ms=5.4, zorder=3)
            fig.text(col[j], fy, f"{value:.3f}", ha="center", va="center", size=9)
    return fig


def movement(s, zh):
    tr = language(zh)
    fig = plt.figure(figsize=(150/25.4, 70/25.4), dpi=144)
    for j, left in enumerate((.088, .59)):
        ax = fig.add_axes([left, .031, .394, .678])
        ax.axis("off")
        ax.set(xlim=(0, 4), ylim=(4, 0))
        fig.text(left+.197, .934, title(j, tr), ha="center", size=10.5, weight="bold")
        fig.text(left+.197, .835, tr("Second pair", "第二对评分"), ha="center", size=9)
        fig.text(left-.067, .370, tr("First pair", "第一对评分"), ha="center", va="center",
                 rotation=90, size=9)
        for i in range(4):
            ax.text(i+.5, -.225, f"Q{i+1}", ha="center", va="center", weight="bold")
            ax.text(-.28, i+.5, f"Q{i+1}", ha="center", va="center", weight="bold")
        matrix = np.asarray(s["transitions"]["AB"[j]])
        for (r, c), probability in np.ndenumerate(matrix):
            # Both panels use a common continuous scale. The labels are the primary encoding.
            value = 100*probability
            f = np.clip((value-12)/26, 0, 1)
            rgb = ((1-f)*np.array([246, 249, 250]) + f*np.array([1, 70, 82]))/255
            linear = np.where(rgb <= .04045, rgb/12.92, ((rgb+.055)/1.055)**2.4)
            lum = linear @ [.2126, .7152, .0722]
            colour = "black" if lum > .179 else "white"
            ax.add_patch(Rectangle((c+.025, r+.03), .95, .94, fc=rgb,
                                   ec=INK if r == c else "none", lw=1.25))
            ax.text(c+.5, r+.5, f"{value:.1f}%", ha="center", va="center",
                    color=colour, size=9.2, weight="bold" if r == c else "normal")
    return fig


def save_all(directory, s, a, english_only=False):
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message="Glyph .* missing.*")
        for lang in (["en"] if english_only else ["en", "zh"]):
            zh = lang == "zh"
            setup(zh)
            for number, fig in enumerate((agreement(s, a, zh), movement(s, zh)), start=1):
                base = directory / f"Figure_{number}_{lang}"
                fig.canvas.draw()
                renderer = fig.canvas.get_renderer()
                for obj in fig.findobj(Text):
                    if not obj.get_visible() or not obj.get_text():
                        continue
                    bb = obj.get_window_extent(renderer)
                    if not 8 <= obj.get_size() <= 12:
                        raise ValueError(f"Unexpected type size in {base}")
                    if bb.x0 < -1 or bb.y0 < -1 or bb.x1 > fig.bbox.x1+1 or bb.y1 > fig.bbox.y1+1:
                        raise ValueError(f"Label outside {base}: {obj.get_text()}")
                fig.savefig(base.with_suffix(".png"), dpi=600)
                fig.savefig(base.with_suffix(".pdf"), metadata={"CreationDate": None})
                plt.close(fig)

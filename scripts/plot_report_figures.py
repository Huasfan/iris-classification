import argparse
import json
from pathlib import Path

import joblib
import matplotlib as mpl
import numpy as np
import pandas as pd

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import FancyBboxPatch, PathPatch, Polygon, Rectangle
from matplotlib.path import Path as DrawingPath
from matplotlib.ticker import NullLocator

ROOT = Path(__file__).resolve().parents[1]
NAMES = ["山鸢尾", "变色鸢尾", "维吉尼亚鸢尾"]
COLORS = ["#009A91", "#2F61A4", "#D85A58"]
TINTS = ["#DCF4EE", "#E1ECFA", "#FBE7E3"]
INK = "#45576A"
WIDTH = 448


def configure(fonts):
    for path in fonts.glob("*.ttf"):
        font_manager.fontManager.addfont(path)
    for name in ["Times New Roman", "FangSong"]:
        font_manager.findfont(name, fallback_to_default=False)
    mpl.rcParams.update({
        "font.family": ["Times New Roman", "FangSong"],
        "font.size": 12, "axes.labelsize": 12, "xtick.labelsize": 10.5,
        "ytick.labelsize": 10.5, "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": INK, "axes.linewidth": 0.7, "axes.axisbelow": True,
        "xtick.major.size": 3, "ytick.major.size": 3, "text.color": "black",
        "svg.fonttype": "path", "svg.hashsalt": "iris", "path.simplify": False,
    })


def canvas(h):
    fig = plt.figure(figsize=(WIDTH/72, h/72), dpi=144)
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, WIDTH), ylim=(h, 0))
    ax.set_axis_off()
    return fig, ax


def save(fig, directory, key, title, desc):
    fig.savefig(directory / f"{key}.png", dpi=432, facecolor="white")
    vector = directory / f"{key}.svg"
    fig.savefig(vector, metadata={"Date": None}, facecolor="white")
    data = vector.read_text()
    start = data.index("<svg ")
    end = data.index(">", start)
    data = (data[start:end] + f' role="img" aria-labelledby="{key}-title {key}-desc">'
            f'<title id="{key}-title">{title}</title><desc id="{key}-desc">{desc}</desc>'
            + data[data.index("<defs>", end):])
    vector.write_text(data)
    plt.close(fig)


def label(ax, x, y, text, fs=12, **kwargs):
    ax.text(x, y, text, va="center", ha="center", fontsize=fs, **kwargs)


def distribution(df, directory):
    h = 204
    fig, base = canvas(h)
    markers = ["o", "^", "s"]
    for k, (name, x) in enumerate(zip(NAMES, (115, 206, 315))):
        base.scatter(x-12-len(name)*5.5, 191, s=29, c=COLORS[k], marker=markers[k])
        label(base, x, 191, name, 11)
    for k, (organ, xlim, ylim, xt, yt) in enumerate([
        ("花萼", (4, 8.1), (1.9, 4.5), [4, 5, 6, 7, 8], np.arange(2, 4.6, .5)),
        ("花瓣", (.7, 7.2), (0, 2.65), range(1, 8), np.arange(0, 2.6, .5)),
    ]):
        ax = fig.add_axes([(43+226*k)/WIDTH, 64/h, 172/WIDTH, 132/h])
        ax.set(xlim=xlim, ylim=ylim, xticks=list(xt), yticks=yt,
               xlabel=f"{organ}长度（cm）", ylabel=f"{organ}宽度（cm）")
        ax.grid(lw=.45, color="#E4E9EF")
        for j, g in df.groupby("target"):
            ax.scatter(g.iloc[:, 2*k], g.iloc[:, 2*k+1], marker=markers[j], s=17,
                       facecolor=COLORS[j], edgecolor="white", linewidths=.35, alpha=.83)
        if k:
            ax.add_patch(Rectangle((4.5, 1.4), .6, .4, ec="black", fill=False,
                                   lw=.9, ls=(0, (3, 2)), zorder=5))
    save(fig, directory, "distribution", "鸢尾花的花萼与花瓣分布",
         "花瓣长宽将山鸢尾与另外两类分开，虚线框标出另外两类取值范围的交集。")


def box(ax, x, y, w, h, fill, edge):
    ax.add_patch(FancyBboxPatch((x-w/2, y-h/2), w, h, boxstyle="round,pad=0,rounding_size=4",
                                facecolor=fill, edgecolor=edge, lw=.9))


def network(model, directory):
    fig, ax = canvas(112)
    dims = [model.n_features_in_, *model.hidden_layer_sizes, model.n_outputs_]
    assert dims == [4, 16, 8, 3] and model.out_activation_ == "softmax"
    assert [a.shape for a in model.coefs_] == list(zip(dims, dims[1:]))
    for x in [88, 208, 328]:
        ax.annotate("", (x+32, 56), (x, 56), arrowprops=dict(
            arrowstyle="-|>", lw=1, color=INK, shrinkA=0, shrinkB=1, mutation_scale=11))
    for j, (x, title, detail) in enumerate(zip([44, 164, 284, 404],
            ["输入层", "第一隐藏层", "第二隐藏层", "输出层"],
            ["标准化特征", "ReLU", "ReLU", "Softmax"])):
        box(ax, x, 56, 88 if j in (1, 2) else 84, 104,
            ["#F6F8FA", "#E5EFF9", "#E5EFF9", "#DCF4EE"][j], [INK, COLORS[1], COLORS[1], COLORS[0]][j])
        label(ax, x, 20, title)
        n = dims[j]
        for i in range(n):
            row, col = divmod(i, 8)
            cx = x + (col-(min(n, 8)-1)/2)*9
            cy = 48 + (row-.5)*11 if n == 16 else 48
            ax.scatter(cx, cy, s=33, color=[INK, COLORS[1], COLORS[1], COLORS[0]][j])
        label(ax, x, 75, [f"{n}项测量", f"{n}个单元", f"{n}个单元", f"{n}类概率"][j], 11)
        label(ax, x, 94, detail, 11)
    save(fig, directory, "network", "多层感知机的层间连接",
         "四个输入经十六单元和八单元的两个全连接隐藏层传入三单元输出层。")


def tree(model, directory):
    t = model.tree_
    assert t.node_count == 9 and t.max_depth == 3
    coords = [(168, 24), (72, 104), (264, 104), (112, 184), (56, 264),
              (168, 264), (336, 184), (280, 264), (392, 264)]
    fig, ax = canvas(288)
    for i, (x, y) in enumerate(coords):
        if t.children_left[i] == -1:
            continue
        for sign, child, text in [(-1, t.children_left[i], "是"), (1, t.children_right[i], "否")]:
            cx, cy = coords[child]
            a, b, z, e = x+sign*16, y+20, y+43, cy-20
            r = 6
            pts = [(a, b), (a, z-r), (a, z), (a+sign*r, z),
                   (cx-sign*r, z), (cx, z), (cx, z+r), (cx, e-4)]
            ax.add_patch(PathPatch(DrawingPath(pts, [1, 2, 3, 3, 2, 3, 3, 2]),
                                   fill=False, lw=1, ec=INK))
            ax.add_patch(Polygon([(cx-3, e-6), (cx+3, e-6), (cx, e-.3)], fc=INK))
            label(ax, (a+cx)/2, z-12, text, 10, bbox=dict(fc="white", ec="none", pad=0))
    for i, (x, y) in enumerate(coords):
        count = t.n_node_samples[i]
        counts = np.rint(t.value[i, 0] / t.value[i, 0].sum() * count).astype(int)
        leaf = t.children_left[i] == -1
        if leaf:
            k = int(np.argmax(counts))
            title = NAMES[k]
            box(ax, x, y, 104, 40, TINTS[k], COLORS[k])
        else:
            feature = {2: "花瓣长度", 3: "花瓣宽度"}[t.feature[i]]
            title = f"{feature}≤{t.threshold[i]:.2f}cm"
            box(ax, x, y, 136, 40, "#F4F7FA", INK)
        label(ax, x, y-8, title)
        label(ax, x, y+9, f"{count}例（{counts[0]}，{counts[1]}，{counts[2]}）", 10.5)
    save(fig, directory, "tree", "决策树的分支条件与叶节点预测",
         "根节点按花瓣长度划分，右支再按花瓣宽度与长度划分，共四个分支节点、五个叶节点。")


def loss_curve(model, directory):
    loss = np.asarray(model.loss_curve_)
    fig, _ = canvas(202)
    ax = fig.add_axes([56/WIDTH, 40/202, 380/WIDTH, 153/202])
    ax.set(yscale="log", xlim=(-4, 352), ylim=(.0038, 1.7),
           xlabel="迭代轮次", ylabel="训练损失（对数刻度）")
    ax.set_xticks([1, 50, 100, 150, 200, 250, 300, len(loss)])
    ticks = [.005, .01, .02, .05, .1, .2, .5, 1]
    ax.set_yticks(ticks, labels=[f"{val:g}" for val in ticks])
    ax.yaxis.set_minor_locator(NullLocator())
    ax.grid(axis="y", color="#DBE3EA", lw=.6)
    ax.plot(np.arange(1, len(loss)+1), loss, color=COLORS[1], lw=1.6)
    for pos, dx, dy in [(1, 9, 1), (50, 6, 7), (200, 0, 10), (343, -2, 18)]:
        v = loss[pos-1]
        ax.scatter(pos, v, s=26, color=COLORS[1], ec="white", lw=.55, zorder=4)
        ax.annotate(f"{v:.4f}", (pos, v), (dx, dy), textcoords="offset points",
                    ha="right" if pos == 343 else "center" if pos == 200 else "left",
                    va="center", fontsize=11, bbox=dict(fc="white", ec="none", pad=.35))
    save(fig, directory, "loss", "多层感知机的训练损失",
         "按对数刻度显示全部迭代的训练损失，从第一轮的1.1575降至第343轮的0.0050。")


def confusion(metrics, directory):
    fig, ax = canvas(180)
    for y, name in zip([48, 84, 120], NAMES):
        label(ax, 40, y, name, 11)
    for panel, (key, title) in enumerate([("decision_tree", "决策树"), ("mlp", "多层感知机")]):
        matrix = np.asarray(metrics[key]["confusion_matrix"])
        start = 80+188*panel
        label(ax, start+87, 13, title)
        for j, name in enumerate(NAMES):
            x = start+29+j*58
            label(ax, x, 151, name, 9.5)
            for i in range(3):
                val = matrix[i, j]
                fill = {0: "#F4F6F8", 1: "#F9C3BB", 9: "#D1EAE6", 10: "#B7E1DB"}[int(val)]
                ax.add_patch(Rectangle((x-28, 31+36*i), 56, 34, ec="none", fc=fill))
                label(ax, x, 48+36*i, str(val), 14)
        label(ax, start+87, 171, "预测类别", 11)
    label(ax, 40, 13, "真实类别", 11)
    save(fig, directory, "confusion", "两个模型的测试集混淆矩阵",
         "行表示真实类别，列表示预测类别。决策树出现一次误判，多层感知机出现两次误判。")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--fonts", type=Path, default=Path.home()/".codex/fontconfig/fonts")
    args = parser.parse_args()
    configure(args.fonts)
    args.output.mkdir(parents=True, exist_ok=True)
    metrics = json.loads((ROOT/"outputs/metrics.json").read_text())
    dt = joblib.load(ROOT/"models/decision_tree.joblib")["model"]
    mlp = joblib.load(ROOT/"models/mlp.joblib")["model"]
    distribution(pd.read_csv(ROOT/"data/iris.csv"), args.output)
    network(mlp, args.output)
    tree(dt, args.output)
    loss_curve(mlp, args.output)
    confusion(metrics, args.output)


if __name__ == "__main__":
    main()

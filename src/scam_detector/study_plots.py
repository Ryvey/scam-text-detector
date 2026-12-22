"""Report exhibits. Reads the same study records as the interactive lab."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .study import read_json
from .evaluate import ROOT

OUT = ROOT / "figures"
TEAL, RUST, INK, GRAY = "#00776F", "#B34A2B", "#152943", "#56667A"
OPTIONS = {"font.family": "DejaVu Sans", "font.size": 10, "axes.grid": False,
           "axes.spines.top": False, "axes.spines.left": False,
           "axes.spines.right": False, "axes.spines.bottom": False,
           "text.color": INK, "xtick.color": GRAY, "ytick.color": INK}


@plt.rc_context(OPTIONS)
def plot_links():
    d = read_json("link_effect")
    fig, ax = plt.subplots(figsize=(8.1, 2.9))
    ax.set_xlim(-.025, 1.06)
    ax.set_ylim(-.6, 5.75)
    ax.set_xticks(np.arange(6)/5, [f"{v}%" for v in range(0,101,20)])
    ax.grid(True, axis="x", color="#E1E7EF", linewidth=.7)
    ax.set_axisbelow(True)
    ax.tick_params(length=0, pad=6)
    ax.set_yticks([5,4,3,2,1,0], ["Logistic  ·  historical","Logistic  ·  updated",
                                  "BiLSTM  ·  historical","BiLSTM  ·  updated",
                                  "DistilBERT  ·  historical","DistilBERT  ·  updated"])
    for j, model in enumerate(["baseline","lstm","bert"]):
        for i, suffix in enumerate(["", "_updated_synth"]):
            y = 5 - 2*j - i
            row = d[model + suffix]
            a, b = row["before"]/row["n"], row["after"]/row["n"]
            ax.plot([b,a],[y,y],color="#B8C6D6",lw=3)
            for x, c, ha, offset in [(a,TEAL,"left",.02),(b,RUST,"right",-.02)]:
                ax.scatter(x, y, s=55, color=c, zorder=3, edgecolor="white", linewidth=.7)
                ax.text(x+offset, y, f"{x:.1%}", va="center", ha=ha, fontsize=9.3, color=c, weight="bold")
    ax.set_title("Share of 66 scams flagged",loc="left",weight="bold",fontsize=12,pad=7)
    ax.scatter([],[],s=45,color=TEAL,label="Original")
    ax.scatter([],[],s=45,color=RUST,label="Link removed")
    ax.legend(loc="lower right",bbox_to_anchor=(1.02,1.0),ncol=2,frameon=False,handletextpad=.3,borderaxespad=0)
    OUT.mkdir(exist_ok=True)
    fig.savefig(OUT/"fig7_links.png",bbox_inches="tight",dpi=220)
    plt.close(fig)


@plt.rc_context(OPTIONS)
def plot_trials():
    df = pd.DataFrame(read_json("robustness"))
    fig, axes = plt.subplots(1,2,figsize=(8.1, 2.8))
    for ax, metric, color, title, limit in zip(axes, ["stripped_recall","false_alarm_rate"],
              [TEAL,RUST],["Edited scams caught","Legitimate texts flagged"],[1,.2]):
        values = df.pivot(index="seed",columns="arm",values=metric)[["intact","remove_half"]]
        ax.plot([0,1],values.values.T, color=color, marker="o", ms=4, alpha=.34, lw=1.5)
        means = values.mean().values
        ax.plot([0,1],means,color=color, lw=2.5, marker="o", ms=7)
        ax.set_title(title,loc="left",fontsize=11.5,weight="bold",pad=12)
        ax.set_xlim(-.38,1.38)
        ax.set_ylim(0,limit*1.04)
        ax.set_xticks([0,1],["Intact training","Fewer links"])
        ax.set_yticks(np.linspace(0,limit,5),[f"{v:.0%}" for v in np.linspace(0,limit,5)])
        ax.tick_params(length=0,labelsize=9)
        ax.grid(True, axis="y", color="#E1E7EF")
        for j, v in enumerate(means):
            ax.text(j+(.05 if j else -.05),v,f"{v:.1%}",color=color,weight="bold",
                    ha="left" if j else "right",va="center")
    fig.subplots_adjust(wspace=.28)
    OUT.mkdir(exist_ok=True)
    fig.savefig(OUT/"fig8_trials.png",bbox_inches="tight",dpi=220)
    plt.close(fig)


@plt.rc_context(OPTIONS)
def plot_linked_normal():
    """Average counts before and after adding 60 normal texts with links to training."""
    df = pd.DataFrame(read_json("linked_legit_retrain"))
    fig, axes = plt.subplots(1, 2, figsize=(8.1, 2.2), sharey=True)
    for ax, col, total, title in zip(axes, ["linked_normal_flagged", "linked_scams_caught"], [40, 66],
            ["Normal texts wrongly flagged", "Scams caught"]):
        means = df.groupby(["model", "arm"])[col].mean().unstack() / total
        for y, model in zip([2, 1, 0], ["baseline", "lstm", "bert"]):
            a, b = means.loc[model, "updated"], means.loc[model, "plus_linked_normal"]
            ax.plot([a, b], [y, y], color="#B8C6D6", lw=3)
            sign = 1 if a >= b else -1
            for x, c, side in [(a, RUST, sign), (b, TEAL, -sign)]:
                ax.scatter(x, y, s=55, color=c, zorder=3, edgecolor="white", linewidth=.7)
                ax.text(x + side*.035, y, f"{x:.0%}", va="center", ha="left" if side > 0 else "right",
                        fontsize=9.3, color=c, weight="bold")
        ax.set_xlim(-.1, 1.16)
        ax.set_ylim(-.55, 2.5)
        ax.set_xticks(np.arange(5)/4, [f"{v}%" for v in range(0, 101, 25)])
        ax.set_yticks([2, 1, 0], ["Logistic", "BiLSTM", "DistilBERT"])
        ax.grid(True, axis="x", color="#E1E7EF", linewidth=.7)
        ax.set_axisbelow(True)
        ax.tick_params(length=0, pad=6)
        ax.set_title(title, loc="left", weight="bold", fontsize=11, pad=8)
    handles = [plt.Line2D([], [], marker="o", ls="", color=c, label=t) for c, t in
               [(RUST, "Updated training"), (TEAL, "Plus 60 normal texts with links")]]
    fig.legend(handles=handles, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(.5, -.2))
    fig.subplots_adjust(wspace=.12)
    fig.savefig(OUT/"fig9_linked_normal.png", bbox_inches="tight", dpi=220)
    plt.close(fig)


if __name__=="__main__":
    plot_links()
    plot_trials()
    plot_linked_normal()

#!/usr/bin/env python3
"""Plot the figures in the paper from the saved numerical results."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from scipy.stats import binom


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
from plot_style import apply_paper_style  # noqa: E402
from result_bundle import load_result_bundle  # noqa: E402

DATA_ROOT = ROOT / "results" / "recomputed" / "plot_data"
DATA_BUNDLE = None


ZERO_X = 3.3e-5
FOUR_ORDER = ("depolarizing", "bitflip", "phase_damp", "ampl_damp")
FOUR_LABELS = {
    "depolarizing": "Depolarizing",
    "bitflip": "Bit flip",
    "phase_damp": "Phase damping",
    "ampl_damp": "Amplitude damping",
}
FOUR_COLORS = {
    "depolarizing": "#0072B2",
    "bitflip": "#CC79A7",
    "phase_damp": "#009E73",
    "ampl_damp": "#D55E00",
}
FOUR_MARKERS = {
    "depolarizing": "o",
    "bitflip": "s",
    "phase_damp": "^",
    "ampl_damp": "D",
}

MOLECULAR_COLORS = {
    "qm9_bf_n80": "#3B5BA5",
    "qm9_bf_n160": "#D47A2C",
    "qm9_bf_n320": "#2A8F72",
    "qm9_dp_n160": "#7651A8",
    "pcqm_bf_n80": "#3E8E70",
}
MOLECULAR_MARKERS = {
    "qm9_bf_n80": "o",
    "qm9_bf_n160": "o",
    "qm9_bf_n320": "o",
    "qm9_dp_n160": "s",
    "pcqm_bf_n80": "^",
}
MOLECULAR_LABELS = {
    "qm9_bf_n80": r"QM9 BF, $n=80$",
    "qm9_bf_n160": r"QM9 BF, $n=160$",
    "qm9_bf_n320": r"QM9 BF, $n=320$",
    "qm9_dp_n160": r"QM9 DP, $n=160$",
    "pcqm_bf_n80": r"PCQM BF, $n=80$",
}


def read_table(relative: str) -> pd.DataFrame:
    if DATA_BUNDLE is not None:
        if relative not in DATA_BUNDLE:
            raise KeyError(f"Missing table in results bundle: {relative}")
        return DATA_BUNDLE[relative].copy()
    return pd.read_csv(DATA_ROOT / relative)


def save(fig: plt.Figure, output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, bbox_inches="tight")
    plt.close(fig)
    print(output)


def beta_x(values) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    return np.where(np.isclose(values, 0), ZERO_X, values)


def style_beta_axis(ax: plt.Axes, xmax: float = 0.56) -> None:
    ax.set_xscale("log")
    ax.set_xlim(2.7e-5, xmax)
    ticks = [ZERO_X, 1e-3, 1e-2, 1e-1, 0.5]
    labels = ["0", r"$10^{-3}$", r"$10^{-2}$", "0.1", "0.5"]
    if xmax > 0.8:
        ticks.append(1.0)
        labels.append("1")
    ax.set_xticks(ticks, labels)
    ax.set_xlabel(r"Noise rate $\beta$")
    ax.grid(True, which="major", color="0.88", linestyle=":", linewidth=0.65)
    ax.grid(False, which="minor")
    ax.tick_params(direction="out", length=3.5, width=0.8)
    ax.spines["top"].set_visible(True)
    ax.spines["right"].set_visible(True)


def summarize(frame: pd.DataFrame, value: str) -> pd.DataFrame:
    return (
        frame.groupby("beta")[value]
        .agg(["mean", "std", "count"])
        .reset_index()
        .sort_values("beta")
    )


def sector_purity(beta: np.ndarray, g: int) -> np.ndarray:
    beta = np.asarray(beta, dtype=float)
    orders = np.arange(g + 1)
    return np.asarray([
        1.0 if b <= 0.0 or b >= 1.0
        else np.square(binom.pmf(orders, g, b)).sum()
        for b in beta
    ])


def figure1(output: Path) -> None:
    data = read_table("four_qubit/fig01/summary.csv")
    fig = plt.figure(figsize=(9.2, 4.35))
    outer = fig.add_gridspec(1, 2, width_ratios=(1.0, 1.16), wspace=0.25)
    left = outer[0, 0].subgridspec(2, 2, wspace=0.20, hspace=0.27)
    axes = [fig.add_subplot(left[i // 2, i % 2]) for i in range(4)]
    gap_ax = fig.add_subplot(outer[0, 1])
    train_color, test_color = "#4C78A8", "#F58518"
    for i, (ax, noise) in enumerate(zip(axes, FOUR_ORDER)):
        f = data.loc[data.noise_type.eq(noise)].sort_values("beta")
        ax.plot(f.beta, f.train_mean, "o-", color=train_color, ms=2.8, label="Train")
        ax.fill_between(f.beta, f.train_mean-f.train_std, f.train_mean+f.train_std, color=train_color, alpha=.13, linewidth=0)
        ax.plot(f.beta, f.test_mean, "o-", color=test_color, markerfacecolor="white", ms=3.0, label="Test")
        ax.fill_between(f.beta, f.test_mean-f.test_std, f.test_mean+f.test_std, color=test_color, alpha=.13, linewidth=0)
        ax.set_xscale("symlog", linthresh=1e-4)
        ax.grid(True, color="0.88", linestyle=":", linewidth=.6)
        ax.set_title(f"({chr(97+i)})", loc="left", fontweight="bold")
        ax.text(.04, .07, FOUR_LABELS[noise], transform=ax.transAxes, fontsize=9.5)
        if i >= 2: ax.set_xlabel(r"Noise rate $\beta$")
        else: ax.tick_params(labelbottom=False)
        if i % 2 == 0: ax.set_ylabel("MSE")
    for noise in FOUR_ORDER:
        f = data.loc[data.noise_type.eq(noise)].sort_values("beta")
        gap_ax.plot(f.beta, f.gap_mean_norm, color=FOUR_COLORS[noise], marker=FOUR_MARKERS[noise], ms=3.5, label=FOUR_LABELS[noise])
        gap_ax.fill_between(f.beta, f.gap_mean_norm-f.gap_std_norm, f.gap_mean_norm+f.gap_std_norm, color=FOUR_COLORS[noise], alpha=.10, linewidth=0)
    dense = np.r_[0.0, np.geomspace(1e-6, .5, 700)]
    gap_ax.plot(dense, sector_purity(dense, 126), "--", color="0.25", label="Surrogate prediction")
    gap_ax.set_xscale("symlog", linthresh=1e-4)
    gap_ax.set_xlabel(r"Noise rate $\beta$")
    gap_ax.set_ylabel(r"Normalized generalization gap $\Delta(\beta)/\Delta(0)$")
    gap_ax.set_title("(e)", loc="left", fontweight="bold")
    gap_ax.grid(True, color="0.88", linestyle=":", linewidth=.6)
    gap_ax.legend(loc="upper right", fontsize=8.5)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(.27, -.015), ncol=2, frameon=False)
    fig.subplots_adjust(left=.07, right=.985, top=.95, bottom=.19)
    save(fig, output)


def effective_complexity(kind: str, output: Path) -> None:
    data = read_table(f"four_qubit/fig02/{kind}_summary.csv")
    fig, axes = plt.subplots(1, 2, figsize=(7.5, 3.25))
    order = ("depolarizing", "bitflip", "ampl_damp", "phase_damp")
    for noise in order:
        f = data.loc[data.noise_type.eq(noise)].sort_values("beta")
        c = FOUR_COLORS[noise]
        axes[0].plot(f.beta, f.d_eff_mean, color=c, marker=FOUR_MARKERS[noise], ms=3.8, label=FOUR_LABELS[noise])
        axes[0].fill_between(f.beta, f.d_eff_mean-f.d_eff_std, f.d_eff_mean+f.d_eff_std, color=c, alpha=.12, linewidth=0)
        axes[1].errorbar(f.s2_g_eff, f.normalized_mean, yerr=f.normalized_std, color=c, marker=FOUR_MARKERS[noise], markerfacecolor="white", linestyle="none", ms=3.8, elinewidth=.55, capsize=1)
    axes[0].set_xscale("symlog", linthresh=1e-4)
    axes[0].set_xlabel(r"Noise rate $\beta$")
    axes[0].set_ylabel(r"Effective model complexity $d_{\rm eff}$")
    guide = np.linspace(0, 1, 200)
    axes[1].plot(guide, guide, "--", color=".45", lw=1)
    axes[1].set_xlabel(r"$s_2(\beta,g_{\rm eff})$")
    axes[1].set_ylabel(r"Normalized $d_{\rm eff}$")
    axes[1].set_xlim(-.03, 1.03); axes[1].set_ylim(-.03, 1.08)
    for letter, ax in zip("ab", axes):
        ax.set_title(f"({letter})", loc="left", fontweight="bold")
        ax.grid(True, color=".88", linestyle=":", linewidth=.65)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(.5, -.01), ncol=4, frameon=True)
    fig.subplots_adjust(left=.10, right=.98, top=.92, bottom=.27, wspace=.31)
    save(fig, output)


def figure3(output: Path) -> None:
    profiles = read_table("four_qubit/fig03/parameter_gradient_profiles.csv")
    norms = read_table("four_qubit/fig03/normalized_gradient_norm.csv")
    betas = sorted(profiles.beta.unique())
    cmap = plt.get_cmap("viridis")
    profile_colors = [cmap(x) for x in np.linspace(.05, .78, len(betas)-1)] + ["#D55E00"]
    profile_markers = ["o", "s", "D", "^", "P", "<"]
    fig = plt.figure(figsize=(9.2, 4.4))
    gs = fig.add_gridspec(2, 3, width_ratios=(1, 1, 1.3), wspace=.28, hspace=.30)
    axes = [fig.add_subplot(gs[i//2, i%2]) for i in range(4)]
    right = fig.add_subplot(gs[:,2])
    for i, (ax, noise) in enumerate(zip(axes, FOUR_ORDER)):
        for beta, color, marker in zip(betas, profile_colors, profile_markers):
            f = profiles.loc[profiles.noise_type.eq(noise) & profiles.beta.eq(beta)].sort_values("parameter_i")
            ax.plot(f.parameter_i+1, f.gamma_mean, color=color, marker=marker, markerfacecolor="white", markeredgewidth=.7, ms=2.7, lw=.7, label=rf"$\beta={beta:g}$")
        ax.set_yscale("log"); ax.set_xlim(.5, 72.5)
        ax.yaxis.set_major_locator(ticker.LogLocator(base=10, numticks=3))
        ax.yaxis.set_minor_locator(ticker.NullLocator())
        ax.grid(True, color=".88", linewidth=.55)
        ax.set_title(f"({chr(97+i)}) {FOUR_LABELS[noise]}", loc="left", fontweight="bold")
        if i >= 2: ax.set_xlabel(r"Parameter index, $i$")
        else: ax.tick_params(labelbottom=False)
        if i % 2 == 0: ax.set_ylabel(r"Gradient norm $\gamma_i(\beta)$")
    for noise in FOUR_ORDER:
        f=norms.loc[norms.noise_type.eq(noise)].sort_values("beta")
        right.plot(f.beta, f.normalized_G, color=FOUR_COLORS[noise], marker=FOUR_MARKERS[noise], ms=3.5, label=FOUR_LABELS[noise])
    right.axvspan(1e-6, 1e-3, color="#56B4E9", alpha=.10)
    right.axvspan(1e-3, .1, color="#009E73", alpha=.08)
    right.axvspan(.1, .5, color="#D55E00", alpha=.06)
    right.set_xscale("log"); right.set_xlim(1e-6, .5); right.set_ylim(-.05, 1.08)
    right.set_xlabel(r"Noise rate $\beta$"); right.set_ylabel(r"Normalized gradient norm $G(\beta)/G(0)$")
    right.set_title("(e)", loc="left", fontweight="bold")
    right.grid(True, color=".88", linestyle=":", linewidth=.6)
    for x, label in ((2e-4,"I"),(.01,"II"),(.22,"III")): right.text(x,1.02,label,ha="center",va="top")
    right.legend(fontsize=8)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(.31,-.02), ncol=6, fontsize=8.5, frameon=True)
    fig.subplots_adjust(left=.075, right=.985, top=.93, bottom=.20)
    save(fig, output)


def figure4(output: Path) -> None:
    data = read_table("four_qubit/fig04/programming_landscape.csv")
    positive = np.sort(data.beta.unique())
    x_edges = np.r_[positive[0]/np.sqrt(positive[1]/positive[0]), np.sqrt(positive[:-1]*positive[1:]), positive[-1]*np.sqrt(positive[-1]/positive[-2])]
    k_values = sorted(int(k) for k in data.k.unique() if str(k) != "none" and pd.notna(k))
    row_labels = [str(k) for k in k_values] + ["none"]
    fig, axes = plt.subplots(1, 4, figsize=(9.4, 2.75), sharey=True)
    mesh=None
    for i,(ax,noise) in enumerate(zip(axes,FOUR_ORDER)):
        f=data.loc[data.noise_type.eq(noise)].copy()
        f["row"] = f.k.astype(str).map({**{str(k):j for j,k in enumerate(k_values)},"none":len(k_values)})
        matrix=f.pivot(index="row",columns="beta",values="test_mse_mean").reindex(index=range(len(row_labels)),columns=positive).to_numpy()
        y_edges=np.arange(len(row_labels)+1)-.5
        mesh=ax.pcolormesh(x_edges,y_edges,matrix,shading="auto",cmap="viridis",rasterized=True)
        ax.hlines(y_edges[1:-1],x_edges[0],x_edges[-1],colors=(1,1,1,.18),linewidth=.35)
        ax.set_xscale("log"); ax.set_xlabel(r"Native noise $\beta$")
        ax.set_title(f"({chr(97+i)}) {FOUR_LABELS[noise]}",loc="left",fontweight="bold",fontsize=9.5)
        ax.set_yticks(range(len(row_labels)),row_labels)
        if i==0: ax.set_ylabel(r"Programming level $k$, $\sigma=2^{-k}$")
    cbar=fig.colorbar(mesh,ax=axes,pad=.015,fraction=.025); cbar.set_label("Testing MSE")
    fig.subplots_adjust(left=.075,right=.91,top=.90,bottom=.22,wspace=.18)
    save(fig,output)


def molecular_curve(ax, data, setting, value, label) -> None:
    stats=summarize(data.loc[data.setting.eq(setting)],value)
    x=beta_x(stats.beta); mean=stats["mean"].to_numpy(); std=stats["std"].fillna(0).to_numpy()
    ax.plot(x,mean,color=MOLECULAR_COLORS[setting],marker=MOLECULAR_MARKERS[setting],ms=3.9,label=label)
    ax.fill_between(x,mean-std,mean+std,color=MOLECULAR_COLORS[setting],alpha=.12,linewidth=0)


def fit_geff(frame: pd.DataFrame) -> int:
    target=summarize(frame,"normalized_deff")
    losses=[np.mean((sector_purity(target.beta.to_numpy(),g)-target["mean"].to_numpy())**2) for g in range(1,1001)]
    return int(np.argmin(losses)+1)


def figure5(output: Path) -> None:
    data=read_table("molecular/processed/main_per_run.csv")
    settings=("qm9_bf_n80","qm9_bf_n160","qm9_dp_n160","pcqm_bf_n80")
    fig,axes=plt.subplots(2,3,figsize=(9.4,5.95)); a,b,c,d,e,f=axes.flat
    for setting,label in (("qm9_bf_n80",r"$n=80$"),("qm9_bf_n160",r"$n=160$")): molecular_curve(a,data,setting,"test_mse",label)
    for setting,label in (("qm9_bf_n160","Bit flip"),("qm9_dp_n160","Depolarizing")): molecular_curve(b,data,setting,"test_mse",label)
    for setting,label in (("qm9_bf_n80","QM9"),("pcqm_bf_n80","PCQM")): molecular_curve(c,data,setting,"test_mse",label)
    for setting in settings: molecular_curve(d,data,setting,"train_mse",MOLECULAR_LABELS[setting])
    for ax,title in zip((a,b,c,d),("(a) Across training-set sizes","(b) Across noise models","(c) Across datasets","(d) Training error")):
        ax.set_title(title,loc="left",fontweight="bold"); style_beta_axis(ax)
    a.set_ylabel(r"Testing MSE (eV$^2$)"); d.set_ylabel(r"Training MSE (eV$^2$)"); d.set_yscale("log")
    for ax in (a,b,c): ax.legend(fontsize=8)
    pooled_x=[]; pooled_y=[]
    for setting in settings:
        frame=data.loc[data.setting.eq(setting)]
        stats=frame.groupby("beta").agg(x=("normalized_deff","mean"),xs=("normalized_deff","std"),y=("normalized_gap","mean"),ys=("normalized_gap","std")).reset_index()
        e.errorbar(stats["x"],stats["y"],xerr=stats["xs"],yerr=stats["ys"],color=MOLECULAR_COLORS[setting],marker=MOLECULAR_MARKERS[setting],markerfacecolor="white",linestyle="none",ms=3.8,elinewidth=.5,capsize=1)
        pooled_x.extend(stats["x"]); pooled_y.extend(stats["y"])
        geff=fit_geff(frame)
        f.errorbar(sector_purity(stats.beta.to_numpy(),geff),stats["x"],yerr=stats["xs"],color=MOLECULAR_COLORS[setting],marker=MOLECULAR_MARKERS[setting],markerfacecolor="white",linestyle="none",ms=3.8,elinewidth=.5,capsize=1)
    slope,intercept=np.polyfit(pooled_x,pooled_y,1); guide=np.linspace(-.03,1.07,100)
    e.plot(guide,slope*guide+intercept,color=".45"); f.plot(guide,guide,"--",color=".45")
    e.set(xlabel=r"Normalized $d_{\rm eff}$",ylabel=r"Normalized $\Delta_{\rm gen}$",title=r"(e) $\Delta_{\rm gen}$ vs $d_{\rm eff}$")
    f.set(xlabel=r"$s_2(\beta,g_{\rm eff})$",ylabel=r"Normalized $d_{\rm eff}$",title=r"(f) $d_{\rm eff}$ vs $s_2$")
    for ax in (e,f):
        ax.title.set_fontweight("bold"); ax.title.set_position((0,1)); ax.title.set_ha("left"); ax.grid(True,color=".88",linestyle=":",linewidth=.65); ax.set_xlim(-.03,1.07)
    handles=[Line2D([0],[0],color=MOLECULAR_COLORS[s],marker=MOLECULAR_MARKERS[s],markerfacecolor="white",label=MOLECULAR_LABELS[s]) for s in settings]
    fig.legend(handles=handles,loc="lower center",bbox_to_anchor=(.5,.01),ncol=4,frameon=True,fontsize=9)
    fig.subplots_adjust(left=.075,right=.992,top=.92,bottom=.20,hspace=.43,wspace=.28)
    save(fig,output)


def figure6(output: Path) -> None:
    main=read_table("molecular/processed/main_per_run.csv")
    n1000=read_table("molecular/processed/qm9_n1000_per_run.csv")
    frames={80:main.loc[main.setting.eq("qm9_bf_n80")],160:main.loc[main.setting.eq("qm9_bf_n160")],320:main.loc[main.setting.eq("qm9_bf_n320")],1000:n1000}
    colors={80:"#3B5BA5",160:"#D47A2C",320:"#2A8F72",1000:"#7651A8"}
    fig,axes=plt.subplots(1,3,figsize=(9.4,3.35))
    panels=(("train_mse","(a) Training error",r"Training MSE (eV$^2$)"),("test_mse","(b) Testing error",r"Testing MSE (eV$^2$)"),("generalization_gap","(c) Generalization gap",r"$\Delta_{\rm gen}$ (eV$^2$)"))
    for ax,(value,title,ylabel) in zip(axes,panels):
        for size,frame in frames.items():
            stats=summarize(frame,value); x=beta_x(stats.beta); mean=stats["mean"].to_numpy(); std=stats["std"].fillna(0).to_numpy()
            ax.plot(x,mean,color=colors[size],marker="o",ms=3.9,label=rf"$n={size}$"); ax.fill_between(x,mean-std,mean+std,color=colors[size],alpha=.12,linewidth=0)
        style_beta_axis(ax); ax.set_title(title,loc="left",fontweight="bold"); ax.set_ylabel(ylabel)
    axes[2].axhline(0,color=".5",lw=.8)
    handles,labels=axes[0].get_legend_handles_labels(); fig.legend(handles,labels,loc="lower center",bbox_to_anchor=(.5,-.02),ncol=4,frameon=True)
    fig.subplots_adjust(left=.07,right=.99,top=.91,bottom=.28,wspace=.30)
    save(fig,output)


def appendix_s2(output: Path) -> None:
    frames={80:read_table("molecular/processed/qm9_n80_variable_epoch_per_run.csv"),160:read_table("molecular/processed/qm9_n160_variable_epoch_per_run.csv")}
    colors={100:"#3B5BA5",200:"#D47A2C",300:"#2A8F72"}
    fig,axes=plt.subplots(2,3,figsize=(9.4,5.6),sharex=True)
    panels=(("train_mse","Training error"),("test_mse","Testing error"),("generalization_gap","Generalization gap"))
    for row,size in enumerate((80,160)):
        for col,(value,title) in enumerate(panels):
            ax=axes[row,col]
            for epoch in (100,200,300):
                stats=summarize(frames[size].loc[frames[size].epoch.eq(epoch)],value); x=beta_x(stats.beta); mean=stats["mean"].to_numpy(); std=stats["std"].fillna(0).to_numpy()
                ax.plot(x,mean,color=colors[epoch],marker="o",ms=3.6,label=rf"{epoch} epochs"); ax.fill_between(x,mean-std,mean+std,color=colors[epoch],alpha=.12,linewidth=0)
            style_beta_axis(ax); ax.set_title(f"({chr(97+3*row+col)}) {title}",loc="left",fontweight="bold")
        axes[row,0].set_ylabel(rf"$n={size}$"+"\nMSE")
    handles,labels=axes[0,0].get_legend_handles_labels(); fig.legend(handles,labels,loc="lower center",bbox_to_anchor=(.5,.005),ncol=3,frameon=True)
    fig.subplots_adjust(left=.08,right=.99,top=.94,bottom=.16,hspace=.35,wspace=.28)
    save(fig,output)


def appendix_s3(output: Path) -> None:
    data=read_table("molecular/processed/classical_readout_per_run.csv")
    colors={"Linear":"#3B5BA5","MLP-128":"#D47A2C"}; markers={"Linear":"o","MLP-128":"^"}
    fig=plt.figure(figsize=(9.4,5.95)); grid=fig.add_gridspec(2,6,hspace=.47,wspace=.78)
    axes=[fig.add_subplot(grid[0,0:2]),fig.add_subplot(grid[0,2:4]),fig.add_subplot(grid[0,4:6]),fig.add_subplot(grid[1,1:3]),fig.add_subplot(grid[1,3:5])]
    panels=(("train_mse","(a) Training error",r"Training MSE (eV$^2$)"),("test_mse","(b) Testing error",r"Testing MSE (eV$^2$)"),("generalization_gap","(c) Generalization gap",r"$\Delta_{\rm gen}$ (eV$^2$)"),("deff_full_predictor","(d) Full-model effective complexity",r"$d_{\rm eff}$"),("deff_quantum_only","(e) Quantum effective complexity",r"$d_{\rm eff}$"))
    for ax,(value,title,ylabel) in zip(axes,panels):
        for readout in ("Linear","MLP-128"):
            stats=summarize(data.loc[data.readout.eq(readout)],value); x=beta_x(stats.beta); mean=stats["mean"].to_numpy(); std=stats["std"].fillna(0).to_numpy()
            ax.plot(x,mean,color=colors[readout],marker=markers[readout],ms=4,label=readout); ax.fill_between(x,mean-std,mean+std,color=colors[readout],alpha=.13,linewidth=0)
        style_beta_axis(ax); ax.set_title(title,loc="left",fontweight="bold"); ax.set_ylabel(ylabel)
    axes[0].set_yscale("log"); axes[2].axhline(0,color=".5",lw=.8)
    handles,labels=axes[0].get_legend_handles_labels(); fig.legend(handles,labels,loc="lower center",bbox_to_anchor=(.5,.025),ncol=2,frameon=True,fontsize=11)
    fig.subplots_adjust(left=.075,right=.992,top=.92,bottom=.18)
    save(fig,output)


def appendix_s4(output: Path) -> None:
    data=read_table("molecular/processed/noise_models_per_run.csv")
    style={"bit_flip":("Bit flip","#D47A2C","o"),"depolarizing":("Depolarizing","#3B5BA5","s"),"amplitude_damping":("Amplitude damping","#7651A8","D"),"phase_damping":("Phase damping","#2A8F72","v")}
    fig,axes=plt.subplots(2,2,figsize=(7.4,5.8))
    panels=(("test_mse","(a) Testing error",r"Testing MSE (eV$^2$)"),("train_mse","(b) Training error",r"Training MSE (eV$^2$)"),("generalization_gap","(c) Generalization gap",r"$\Delta_{\rm gen}$ (eV$^2$)"),("normalized_deff","(d) Effective model complexity",r"Normalized $d_{\rm eff}$"))
    for ax,(value,title,ylabel) in zip(axes.flat,panels):
        for noise,(label,color,marker) in style.items():
            stats=summarize(data.loc[data.noise_model.eq(noise)].dropna(subset=[value]),value); x=beta_x(stats.beta); mean=stats["mean"].to_numpy(); std=stats["std"].fillna(0).to_numpy()
            ax.plot(x,mean,color=color,marker=marker,ms=3.9,label=label); ax.fill_between(x,mean-std,mean+std,color=color,alpha=.13,linewidth=0)
        style_beta_axis(ax,xmax=1.08); ax.set_title(title,loc="left",fontweight="bold"); ax.set_ylabel(ylabel)
    axes.flat[1].set_yscale("log"); axes.flat[2].axhline(0,color=".5",lw=.8)
    handles,labels=axes.flat[0].get_legend_handles_labels(); fig.legend(handles,labels,loc="lower center",bbox_to_anchor=(.5,.01),ncol=4,frameon=True)
    fig.subplots_adjust(left=.10,right=.98,top=.94,bottom=.17,hspace=.43,wspace=.30)
    save(fig,output)


def appendix_s5(output: Path) -> None:
    data = read_table(
        "molecular/processed/phase_damping_measurement_basis_per_run.csv"
    )
    styles = {
        "z_basis": ("Z-basis measurement", "#2A8F72", "o"),
        "x_basis": ("X-basis measurement", "#E9822B", "s"),
    }
    panels = (
        ("train_mse", "(a) Training error", r"Training MSE (eV$^2$)"),
        ("test_mse", "(b) Testing error", r"Testing MSE (eV$^2$)"),
        ("generalization_gap", "(c) Generalization gap", r"$\Delta_{\rm gen}$ (eV$^2$)"),
        ("normalized_deff", "(d) Effective model complexity", r"Normalized $d_{\rm eff}$"),
    )
    fig, axes = plt.subplots(2, 3, figsize=(9.4, 5.95))
    for ax, (value, title, ylabel) in zip(axes.flat[:4], panels):
        for basis, (label, color, marker) in styles.items():
            stats = summarize(data.loc[data.basis.eq(basis)], value)
            x = beta_x(stats.beta)
            mean = stats["mean"].to_numpy()
            std = stats["std"].fillna(0).to_numpy()
            ax.plot(x, mean, color=color, marker=marker, ms=3.9, label=label)
            lower = np.maximum(mean - std, 1e-5) if value == "train_mse" else mean - std
            ax.fill_between(x, lower, mean + std, color=color, alpha=.10, linewidth=0)
        style_beta_axis(ax, xmax=1.08)
        ax.set_title(title, loc="left", fontweight="bold")
        ax.set_ylabel(ylabel)
        if value == "train_mse":
            ax.set_yscale("log")
        if value == "generalization_gap":
            ax.axhline(0, color=".5", linewidth=.8)
        if value == "normalized_deff":
            ax.set_ylim(bottom=-.03)

    gap_ax, purity_ax = axes.flat[4], axes.flat[5]
    for basis, (_, color, marker) in styles.items():
        frame = data.loc[data.basis.eq(basis)]
        stats = (
            frame.groupby("beta")
            .agg(
                deff_mean=("normalized_deff", "mean"),
                deff_std=("normalized_deff", "std"),
                gap_mean=("normalized_gap", "mean"),
                gap_std=("normalized_gap", "std"),
            )
            .reset_index()
            .sort_values("beta")
        )
        gap_ax.errorbar(
            stats.deff_mean,
            stats.gap_mean,
            xerr=stats.deff_std.fillna(0),
            yerr=stats.gap_std.fillna(0),
            color=color,
            marker=marker,
            markerfacecolor="white",
            linestyle="none",
            ms=3.8,
            markeredgewidth=.9,
            elinewidth=.55,
            capsize=1,
        )
        geff = fit_geff(frame)
        purity_ax.errorbar(
            sector_purity(stats.beta.to_numpy(), geff),
            stats.deff_mean,
            yerr=stats.deff_std.fillna(0),
            color=color,
            marker=marker,
            markerfacecolor="white",
            linestyle="none",
            ms=3.8,
            markeredgewidth=.9,
            elinewidth=.55,
            capsize=1,
        )

    guide = np.linspace(0, 1.05, 100)
    gap_ax.plot(guide, guide, "--", color=".45", linewidth=1)
    purity_ax.plot(guide, guide, "--", color=".45", linewidth=1)
    gap_ax.set(
        xlim=(-.03, 1.07),
        ylim=(-.18, 1.72),
        xlabel=r"Normalized $d_{\rm eff}$",
        ylabel=r"$\Delta_{\rm gen}(\beta)/\Delta_{\rm gen}(0)$",
        title=r"(e) Normalized $\Delta_{\rm gen}$ vs $d_{\rm eff}$",
    )
    purity_ax.set(
        xlim=(-.03, 1.07),
        ylim=(-.03, 1.10),
        xlabel=r"$s_2(\beta,g_{\rm eff})$",
        ylabel=r"Normalized $d_{\rm eff}$",
        title=r"(f) $d_{\rm eff}$ vs $s_2$",
    )
    for ax in (gap_ax, purity_ax):
        ax.title.set_fontweight("bold")
        ax.title.set_position((0, 1))
        ax.title.set_ha("left")
        ax.grid(True, color=".88", linestyle=":", linewidth=.65)
        ax.spines["top"].set_visible(True)
        ax.spines["right"].set_visible(True)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        bbox_to_anchor=(.5, .01),
        ncol=2,
        frameon=True,
        columnspacing=1.7,
        handletextpad=.6,
    )
    fig.subplots_adjust(
        left=.075,
        right=.992,
        top=.93,
        bottom=.19,
        hspace=.43,
        wspace=.30,
    )
    save(fig, output)


def main() -> None:
    global DATA_ROOT, DATA_BUNDLE
    parser=argparse.ArgumentParser()
    parser.add_argument("--output-dir",type=Path,default=ROOT/"reproduced_figures")
    parser.add_argument(
        "--data-root",
        type=Path,
        default=DATA_ROOT,
        help="Plotting tables generated by assemble_recomputed_results.py.",
    )
    parser.add_argument(
        "--data-json",
        type=Path,
        help="Read every plotting table from one compact JSON bundle.",
    )
    parser.add_argument("--only",choices=("all","four_qubit","molecular"),default="all")
    args=parser.parse_args(); DATA_ROOT=args.data_root.resolve()
    if args.data_json is not None:
        DATA_BUNDLE=load_result_bundle(args.data_json.resolve())
    apply_paper_style(); out=args.output_dir
    if args.only in ("all","four_qubit"):
        figure1(out/"fig01_nonmonotonic_response.pdf")
        effective_complexity("actual",out/"fig02_effective_complexity.pdf")
        figure3(out/"fig03_gradient_regimes.pdf")
        figure4(out/"fig04_noise_programming.pdf")
        effective_complexity("surrogate",out/"figS01_surrogate_complexity.pdf")
    if args.only in ("all","molecular"):
        figure5(out/"fig05_molecular_qml.pdf")
        figure6(out/"fig06_training_size.pdf")
        appendix_s2(out/"figS02_optimization_endpoint.pdf")
        appendix_s3(out/"figS03_classical_readout.pdf")
        appendix_s4(out/"figS04_noise_models.pdf")
        appendix_s5(out/"figS05_measurement_basis.pdf")


if __name__ == "__main__":
    main()

"""
生成单套储层-盖层机理研究《模型几何与网格示意图.png》
展示内容:
  (a) 统一三层“三明治”基准几何、丽水 36-1 实测物性标注与边界条件 (1A封闭 vs 1B开放)
  (b) 近井与盖层垂向局部加密 QUAD4 网格局部放大
  (c) 第 1 组盖层倾角变化几何示意 (0° / 2° / 5° / 10°)
  (d) 第 3 组盖层厚度自适应网格对比 (4 m / 16 m / 60 m / 100 m)
"""

import os
import sys
import tempfile
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
from matplotlib.patches import Patch

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE_DIR)
import common_engine as ce


def get_mesh_polys(cfg):
    with tempfile.TemporaryDirectory() as tmp:
        dom, meta = ce.build_case_mesh(tmp, cfg)
        pts = dom.points[:, :2]
        raw = dom.cells.reshape(-1, 5)[:, 1:5]
        polys = pts[raw]
        mids = np.asarray(dom.cell_data["MaterialIDs"], dtype=np.int32)
        return polys, mids, meta


def main():
    ce.setup_cn_font()
    fig = plt.figure(figsize=(15.5, 9.6), dpi=180)
    gs = fig.add_gridspec(2, 2, height_ratios=[1.15, 1.0], width_ratios=[1.35, 1.0],
                          hspace=0.32, wspace=0.22)

    colors_mat = {
        2: "#f6d58b",  # 储层 5 (砂岩黄)
        1: "#7f8c8d",  # 盖层 (泥岩灰)
        0: "#a9cce3",  # 上覆监测砂层 (浅蓝)
    }

    # --- (a) 基准模型几何与边界条件全景 ---
    ax0 = fig.add_subplot(gs[0, 0])
    cfg_base = {"case_id": "base", "dip_deg": 0.0, "h_cap": 16.0}
    polys_b, mids_b, meta_b = get_mesh_polys(cfg_base)
    fc_b = [colors_mat[int(m)] for m in mids_b]
    pc0 = PolyCollection(polys_b, facecolors=fc_b, edgecolors="#2c3e50", linewidths=0.22, alpha=0.92)
    ax0.add_collection(pc0)

    # 突出显示注入边界、顶边界、右边界
    z0 = ce.Z_BOT_LEFT
    z_top = z0 + ce.H_RES_DEFAULT + 16.0 + ce.H_OV_DEFAULT
    ax0.plot([0, 0], [z0, z0 + ce.H_INJ_DEFAULT], color="#d62728", lw=4.5, zorder=6, label="注入边界 (bc_inj: 10 m, ΔP=1.5 MPa)")
    ax0.plot([0, ce.LX_DEFAULT], [z_top, z_top], color="#1f77b4", lw=3.0, zorder=6, label="顶边界 (bc_top: 开放静水压)")
    ax0.plot([ce.LX_DEFAULT, ce.LX_DEFAULT], [z0, z_top], color="#8e44ad", lw=3.2, ls="--", zorder=6, label="右边界 (1A/2/3: 封闭无流 | 1B: 开放静水压)")

    # 层位标注
    ax0.text(760, z0 + 25.0, "储层 (MatID=2, 丽水储层5): H_r = 52.12 m, k_r = 362 mD, φ = 0.23, p_b = 0.011 MPa",
             ha="center", va="center", fontsize=8.8, fontweight="bold",
             bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#b7950b", alpha=0.90))
    ax0.text(760, z0 + ce.H_RES_DEFAULT + 8.0, "目标盖层 (MatID=1): 基准 H_c = 16 m, k_c = 0.005 mD, p_b = 0.30 MPa (第2/3组扫描对象)",
             ha="center", va="center", fontsize=8.4, fontweight="bold", color="#1b2631",
             bbox=dict(boxstyle="round,pad=0.20", fc="white", ec="#566573", alpha=0.92))
    ax0.text(760, z0 + ce.H_RES_DEFAULT + 16.0 + 22.0, "上覆监测砂层 (MatID=0, 瓯一段): H_ov = 40 m, k = 826 mD, φ = 0.302",
             ha="center", va="center", fontsize=8.6, fontweight="bold", color="#154360",
             bbox=dict(boxstyle="round,pad=0.20", fc="white", ec="#2980b9", alpha=0.90))

    ax0.annotate("CO2 定超压注入\nΔP = 1.5 MPa\n(30天爬坡)", xy=(12, z0 + 5.0), xytext=(140, z0 - 26),
                 arrowprops=dict(arrowstyle="->", color="#d62728", lw=1.6),
                 fontsize=8.3, fontweight="bold", color="#c0392b",
                 bbox=dict(boxstyle="round,pad=0.2", fc="#fdedec", ec="#d62728", alpha=0.92))
    ax0.text(750, z0 - 11, "底边界 & 左边界非注入段: 天然无流 (Neumann = 0)", ha="center", va="top", fontsize=8.2, color="#444444")

    ax0.set_xlim(-35, ce.LX_DEFAULT + 45)
    ax0.set_ylim(z0 - 38, z_top + 36)
    ax0.set_xlabel("横向距离 x (m) [对标丽水 36-1 单断块尺度 1.2–1.5 km]", fontsize=9.8)
    ax0.set_ylabel("海拔高程 z (m)", fontsize=9.8)
    ax0.set_title(f"(a) 第1组 2D 平面三层基准几何与边界条件 ({meta_b['nx']}×{meta_b['nz']} = {meta_b['n_cells']} QUAD4 单元)",
                  fontsize=10.5, fontweight="bold")
    ax0.legend(loc="upper right", fontsize=7.6, framealpha=0.93)

    # --- (b) 近井与盖层垂向局部加密网格放大 ---
    ax1 = fig.add_subplot(gs[0, 1])
    cfg_ax = {"case_id": "ax_base", "axially_symmetric": True, "dip_deg": 0.0, "h_cap": 16.0}
    polys_ax, mids_ax, meta_ax = get_mesh_polys(cfg_ax)
    fc_ax = [colors_mat[int(m)] for m in mids_ax]
    pc1 = PolyCollection(polys_ax, facecolors=fc_ax, edgecolors="#1c2833", linewidths=0.45, alpha=0.92)
    ax1.add_collection(pc1)
    ax1.plot([ce.RW_DEFAULT, ce.RW_DEFAULT], [z0, z0 + ce.H_INJ_DEFAULT], color="#d62728", lw=4.5, zorder=6)
    ax1.set_xscale("log")
    ax1.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda x, _: f"{x:g}"))
    ax1.set_xlim(0.09, ce.LX_DEFAULT * 1.08)
    ax1.set_ylim(z0 - 8, z_top + 10)
    ax1.set_xlabel("径向距离 r (m, 对数坐标: r_w = 0.11 m → R = 1500 m)", fontsize=9.6)
    ax1.set_ylabel("海拔高程 z (m)", fontsize=9.8)
    ax1.set_title(f"(b) 第2/3组 2D 轴对称径向对数加密网 ({meta_ax['nx']}×{meta_ax['nz']}={meta_ax['n_cells']} 单元)",
                  fontsize=10.3, fontweight="bold")
    ax1.text(8.0, z0 + 5.0, "井筒注入段 r_w=0.11m\n(近井 dr_0≈0.02m)", fontsize=8.0, color="#c0392b", fontweight="bold",
             bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="#d62728", alpha=0.92))
    ax1.text(12.0, z0 + ce.H_RES_DEFAULT + 8.0, f"盖层加密: {meta_ax['nz_c']}层 (dz={meta_ax['dz_cap']:.1f}m)",
             fontsize=8.1, color="#1b2631", fontweight="bold",
             bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="#566573", alpha=0.92))

    # --- (c) 第 1 组: 盖层倾角变化几何轮廓 (0° / 2° / 5° / 10°) ---
    ax2 = fig.add_subplot(gs[1, 0])
    dip_styles = [
        (0.0,  "#2c3e50", "-",  "θ = 0° (水平基准)"),
        (2.0,  "#2980b9", "--", "θ = 2° (右端抬升 +52 m)"),
        (5.0,  "#e67e22", "-.", "θ = 5° (右端抬升 +131 m)"),
        (10.0, "#c0392b", "-",  "θ = 10° (右端抬升 +264 m)"),
    ]
    x_line = np.array([0.0, ce.LX_DEFAULT])
    for deg, col, ls, lbl in dip_styles:
        td = np.tan(np.deg2rad(deg))
        zb_cap = z0 + ce.H_RES_DEFAULT + x_line * td
        zt_cap = zb_cap + 16.0
        ax2.fill_between(x_line, zb_cap, zt_cap, color=col, alpha=0.16)
        ax2.plot(x_line, zb_cap, color=col, ls=ls, lw=1.9, label=lbl)
        ax2.plot(x_line, zt_cap, color=col, ls=ls, lw=1.1, alpha=0.75)
    ax2.annotate("第1组: 对比 1A(右封闭) vs 1B(右开放)\n扫描 θ = 0°, 0.4°, 2°, 5°, 10°",
                 xy=(900, -1490), xytext=(55, -1355),
                 fontsize=8.6, fontweight="bold", color="#1b2631",
                 bbox=dict(boxstyle="round,pad=0.25", fc="#fef9e7", ec="#d4ac0d", alpha=0.95))
    ax2.set_xlim(-30, ce.LX_DEFAULT + 40)
    ax2.set_ylim(-1610, -1245)
    ax2.set_xlabel("横向距离 x (m)", fontsize=9.8)
    ax2.set_ylabel("盖层高程位置 z (m)", fontsize=9.8)
    ax2.set_title("(c) 第 1 组：盖层倾角 θ = 0° → 10° 几何构造变化示意（仅示盖层带）", fontsize=10.5, fontweight="bold")
    ax2.legend(loc="lower right", fontsize=8.0, framealpha=0.93)
    ax2.grid(alpha=0.28, ls=":")

    # --- (d) 第 3 组: 盖层厚度 4 m → 100 m 自适应垂向剖分对比 ---
    ax3 = fig.add_subplot(gs[1, 1])
    hc_samples = [4.0, 16.0, 35.0, 60.0, 100.0]
    x_pos = np.arange(len(hc_samples))
    bar_w = 0.56
    for idx, hc in enumerate(hc_samples):
        _, _, m_hc = get_mesh_polys({"case_id": f"hc{hc}", "dip_deg": 0.0, "h_cap": hc})
        z_rel = np.array(m_hc["z_rel"])
        nz_r, nz_c = m_hc["nz_r"], m_hc["nz_c"]
        # 画储层、盖层、上覆层三个块及内部网格线
        ax3.bar(idx, ce.H_RES_DEFAULT, width=bar_w, bottom=0, color=colors_mat[2], edgecolor="#2c3e50", lw=0.9)
        ax3.bar(idx, hc, width=bar_w, bottom=ce.H_RES_DEFAULT, color=colors_mat[1], edgecolor="#1b2631", lw=1.0)
        ax3.bar(idx, ce.H_OV_DEFAULT, width=bar_w, bottom=ce.H_RES_DEFAULT + hc, color=colors_mat[0], edgecolor="#2c3e50", lw=0.9)
        for zv in z_rel[nz_r : nz_r + nz_c + 1]:
            ax3.plot([idx - bar_w / 2, idx + bar_w / 2], [zv, zv], color="white", lw=0.55, alpha=0.85)
        ax3.text(idx, ce.H_RES_DEFAULT + hc + ce.H_OV_DEFAULT + 4,
                 f"{nz_c}层\ndz={m_hc['dz_cap']:.1f}m", ha="center", va="bottom", fontsize=7.6, fontweight="bold")

    ax3.set_xticks(x_pos)
    ax3.set_xticklabels([f"H_c={int(h)}m" for h in hc_samples], fontsize=8.8)
    ax3.set_ylim(0, ce.H_RES_DEFAULT + 100 + ce.H_OV_DEFAULT + 26)
    ax3.set_ylabel("相对储层底面垂向高度 (m)", fontsize=9.8)
    ax3.set_title("(d) 第 3 组：盖层厚度 H_c = 4–100 m 自适应垂向网格剖分", fontsize=10.5, fontweight="bold")
    legend_p = [
        Patch(facecolor=colors_mat[0], edgecolor="#2c3e50", label="上覆监测砂 (40 m)"),
        Patch(facecolor=colors_mat[1], edgecolor="#1b2631", label="目标盖层 (4–100 m)"),
        Patch(facecolor=colors_mat[2], edgecolor="#2c3e50", label="储层 5 (52.12 m)"),
    ]
    ax3.legend(handles=legend_p, loc="upper left", fontsize=7.8, framealpha=0.93)
    ax3.grid(axis="y", alpha=0.28, ls=":")

    fig.suptitle(
        "丽水 36-1 瓯江组单套储层–盖层 CO2 突破机理研究：模型几何、边界条件与网格剖分示意图\n"
        "(基于 OGS6 官方 TwoPhaseFlowPP / Liakopoulos 拓展 | 选项A: 组1用2D平面斜坡, 组2/3用2D轴对称单井 r_w=0.11 m)",
        fontsize=12.0, fontweight="bold", y=0.985,
    )
    out_path = os.path.join(BASE_DIR, "模型几何与网格示意图.png")
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved geometry & mesh schematic: {out_path}")


if __name__ == "__main__":
    main()

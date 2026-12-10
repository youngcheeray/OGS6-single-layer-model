"""
第 3 组：不同盖层厚度 (H_c = 4, 8, 12, 16, 22, 35, 60, 100 m, 共 8 算例) 对 CO2 突破机理的影响
===============================================================================================
公共基准: 选项 A — 2D 径向轴对称单井模型 (axially_symmetric="true", r_w = 0.11 m -> R = 1500 m,
          右端完全封闭无流 + 水平 θ = 0°, k_c = 0.005 mD, p_b,c = 0.30 MPa, ΔP_inj = 1.5 MPa, T_end = 300 年)
输出单位: 真实单井 3D 垂向渗漏速率 [万吨/年]、累计逸散与盖层孔隙滞留质量 [万吨]
工程跨度: 覆盖丽水瓯三段净泥岩 (4m) -> 盖层4/5 (8m) -> 盖层1/2净泥岩 (12m) -> 盖层3基准 (16m)
          -> 主力盖层1/2总厚 (22m) -> 中厚泥岩 (35-60m) -> 明月峰组/Sleipner 超厚区域盖层 (100m)
定量聚焦: 精确拟合穿顶突破时间幂律 t_bt = A * H_c^alpha, 量化盖层内部海绵滞留体积与渗漏速率 1/H_c 衰减规律。
"""

import os
import sys
import csv
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
from matplotlib.colors import PowerNorm

GROUP_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(GROUP_DIR)
sys.path.insert(0, ROOT_DIR)
import common_engine as ce

HC_LIST = [4.0, 8.0, 12.0, 16.0, 22.0, 35.0, 60.0, 100.0]


def build_jobs():
    jobs = []
    for idx, hc in enumerate(HC_LIST, 1):
        cid = f"G3_{idx:02d}_Hc{int(hc):03d}m"
        cdir = os.path.join(GROUP_DIR, cid)
        cfg = {
            "case_id": cid,
            "label": f"H_c = {int(hc)} m",
            "group": "组3_盖层厚度影响",
            "subgroup": "盖层厚度扫描",
            "axially_symmetric": True,
            "dip_deg": 0.0,
            "right_bc": "closed",
            "h_cap": hc,
            "dp_inj_MPa": 1.50,
            "t_end_yr": 300.0,
            "epsilons": "50.0 5.0" if abs(hc - 22.0) < 0.1 else "10.0 1.0",
            "initial_dt_s": 7200.0 if abs(hc - 22.0) < 0.1 else 86400.0,
            "damping": 0.70 if abs(hc - 22.0) < 0.1 else 0.80,
        }
        jobs.append((cdir, cfg))
    return jobs


def save_csv(summaries, path):
    fields = [
        "case_id", "h_cap_m", "n_cells", "t_entry_yr", "t_bt_yr",
        "dp_max_iface_MPa", "end_pen_pct", "end_sg_cap_bot", "end_sg_cap_top",
        "end_q_leak", "cum_leak_end", "end_store_res", "end_store_cap",
    ]
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for s in summaries:
            w.writerow({k: s.get(k) for k in fields})


def plot_group3(jobs, summaries):
    ce.setup_cn_font()
    fig_dir = os.path.join(GROUP_DIR, "figures")
    os.makedirs(fig_dir, exist_ok=True)
    s_map = {s["case_id"]: s for s in summaries}

    hcs = np.array([s["h_cap_m"] for s in summaries], dtype=float)
    t_ents = np.array([s["t_entry_yr"] if s["t_entry_yr"] is not None else np.nan for s in summaries], dtype=float)
    t_bts = np.array([s["t_bt_yr"] if s["t_bt_yr"] is not None else np.nan for s in summaries], dtype=float)
    q_ends = np.array([s["end_q_leak_t_m_yr"] for s in summaries], dtype=float)
    cum_leaks = np.array([s["cum_leak_end_t_m"] for s in summaries], dtype=float)
    v_caps = np.array([s["end_v_cap_m2"] for s in summaries], dtype=float)

    # 拟合穿顶突破时间幂律 t_bt = A * H_c^alpha
    valid = ~np.isnan(t_bts) & (t_bts > 0)
    alpha, coef_a, r2_fit = None, None, None
    if np.sum(valid) >= 3:
        lx, ly = np.log(hcs[valid]), np.log(t_bts[valid])
        slope, intercept = np.polyfit(lx, ly, 1)
        alpha = float(slope)
        coef_a = float(np.exp(intercept))
        ly_pred = slope * lx + intercept
        r2_fit = float(1.0 - np.sum((ly - ly_pred) ** 2) / np.sum((ly - ly.mean()) ** 2))

    # ------------------------------------------------------------------
    # 图 1: 盖层厚度 4-100 m 突破时间幂律拟合、穿层速度、海绵滞留与渗漏速率衰减
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(2, 2, figsize=(13.8, 9.4), dpi=170)

    # (a) 突破时间 vs H_c (双对数 + 幂律拟合)
    ax = axes[0, 0]
    ax.loglog(hcs[valid], t_bts[valid], "o", color="#c0392b", ms=8, zorder=5, label="OGS6 实测穿顶突破时刻 t_bt")
    ax.loglog(hcs, t_ents, "^--", color="#2980b9", lw=1.6, ms=6.5, label="底面侵入时刻 t_entry (基本不随 H_c 变)")
    if alpha is not None:
        h_fit = np.geomspace(hcs.min() * 0.9, hcs.max() * 1.05, 100)
        ax.loglog(h_fit, coef_a * (h_fit ** alpha), "-", color="#c0392b", lw=2.2,
                  label=f"幂律拟合: t_bt = {coef_a:.3f} · H_c^{alpha:.2f} (R^2={r2_fit:.4f})")
    for h, tb in zip(hcs, t_bts):
        if not np.isnan(tb):
            ax.annotate(f"{tb:.1f}a", (h, tb), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8, color="#922b21")
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda x, _: f"{x:g}"))
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda x, _: f"{x:g}"))
    ax.set_xlabel("盖层厚度 H_c (m)", fontsize=10)
    ax.set_ylabel("时间 (年)", fontsize=10)
    ax.set_title("(a) 突破时间 vs 盖层厚度 (双对数幂律拟合)", fontsize=10.8, fontweight="bold")
    ax.legend(fontsize=8.0, loc="upper left")
    ax.grid(True, which="both", alpha=0.28, ls=":")

    # (b) 稳态垂向渗漏速率 (左轴) 与 盖层内部海绵滞留质量 (右轴)
    ax = axes[0, 1]
    l1 = ax.plot(hcs, q_ends, "o-", color="#c0392b", lw=2.2, ms=7, label="300年稳态渗漏速率 q_leak (万吨/年)")
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda x, _: f"{x:g}"))
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda x, _: f"{x:g}"))
    ax.set_xlabel("盖层厚度 H_c (m)", fontsize=10)
    ax.set_ylabel("单井3D垂向渗漏速率 q_leak (万吨/年)", fontsize=10, color="#c0392b")
    ax.tick_params(axis="y", labelcolor="#c0392b")
    ax2 = ax.twinx()
    l2 = ax2.plot(hcs, v_caps, "s--", color="#16a085", lw=2.2, ms=7, label="盖层内部孔隙滞留 CO2 质量 (万吨)")
    ax2.set_ylabel("盖层内部孔隙滞留 CO2 质量 (万吨)", fontsize=10, color="#16a085")
    ax2.tick_params(axis="y", labelcolor="#16a085")
    lines = l1 + l2
    ax.legend(lines, [l.get_label() for l in lines], fontsize=8.0, loc="center right")
    ax.set_title("(b) 盖层增厚的双重屏障效应：渗漏速率衰减 vs 孔隙滞留增强", fontsize=10.4, fontweight="bold")
    ax.grid(alpha=0.3, ls=":")

    # (c) CO2 锋面在盖层内的穿透深度 (m) 演化曲线
    ax = axes[1, 0]
    cols = plt.cm.viridis(np.linspace(0.05, 0.92, len(summaries)))
    for col, s in zip(cols, summaries):
        tb_s = f"{s['t_bt_yr']:.1f}a" if s["t_bt_yr"] is not None else ">300a"
        ax.plot(s["series"]["t_yr"], s["series"]["pen_depth_m"], "-", color=col, lw=2.0,
                label=f"H_c={int(s['h_cap_m']):3d}m (t_bt={tb_s})")
    ax.set_xlabel("注入时间 t (年)", fontsize=10)
    ax.set_ylabel("CO2 锋面进入盖层垂向深度 (m)", fontsize=10)
    ax.set_title("(c) 不同厚度盖层内 CO2 垂向穿透深度时程曲线", fontsize=10.6, fontweight="bold")
    ax.legend(fontsize=7.6, ncol=2, loc="upper left")
    ax.grid(alpha=0.3, ls=":")

    # (d) 300 年累计穿层逸散质量演化曲线
    ax = axes[1, 1]
    for col, s in zip(cols, summaries):
        ax.plot(s["series"]["t_yr"], s["series"]["cum_leak"], "-", color=col, lw=2.0,
                label=f"H_c={int(s['h_cap_m']):3d}m (终态 {s['cum_leak_end']:.1f} 万吨)")
    ax.set_xlabel("注入时间 t (年)", fontsize=10)
    ax.set_ylabel("单井3D累计穿层逸散 CO2 质量 (万吨)", fontsize=10)
    ax.set_title("(d) 300 年累计穿层逸散质量随盖层厚度变化对比", fontsize=10.6, fontweight="bold")
    ax.legend(fontsize=7.6, loc="upper left")
    ax.grid(alpha=0.3, ls=":")

    fig.suptitle("第 3 组 (2D轴对称单井 r_w=0.11m)：盖层厚度 H_c (4–100 m) 突破时间幂律与封堵屏障对比",
                 fontsize=12.4, fontweight="bold", y=0.99)
    plt.tight_layout(rect=[0, 0, 1, 0.965])
    fig.savefig(os.path.join(fig_dir, "组3_盖层厚度突破规律与幂律拟合.png"), dpi=170)
    plt.close(fig)

    # ------------------------------------------------------------------
    # 图 2: 同时间截面 (t = 50 年 & t = 150 年) 8 档厚度突破形态对比 (4×2 网格)
    # ------------------------------------------------------------------
    cmap_sg = ce.make_plume_cmap()
    norm_sg = PowerNorm(gamma=0.55, vmin=0.0, vmax=0.80)
    for target_yr, tag in [(50.0, "50年"), (150.0, "150年")]:
        fig, axes = plt.subplots(4, 2, figsize=(15.0, 12.0), dpi=165, sharex=True)
        for idx, (cdir, cfg) in enumerate(jobs):
            ax = axes[idx // 2, idx % 2]
            s = s_map[cfg["case_id"]]
            hc = cfg["h_cap"]
            act_yr, polys, sg_cell, mids, pts = ce.load_snapshot_sg_field(cdir, cfg, target_yr)
            pc = PolyCollection(polys, array=sg_cell, cmap=cmap_sg, norm=norm_sg, edgecolors="none")
            ax.add_collection(pc)
            xl = np.array([0.0, ce.LX_DEFAULT])
            zb_c = ce.Z_BOT_LEFT + ce.H_RES_DEFAULT
            ax.plot(xl, [zb_c, zb_c], color="#111111", lw=1.0, ls="--")
            ax.plot(xl, [zb_c + hc, zb_c + hc], color="#111111", lw=1.0, ls="--")
            ax.set_xlim(0, ce.LX_DEFAULT)
            ax.set_ylim(pts[:, 1].min() - 4, pts[:, 1].max() + 4)
            bt_str = f"t_bt={s['t_bt_yr']:.1f}a" if s["t_bt_yr"] is not None else ">300a"
            ax.set_title(f"H_c = {int(hc)} m | t={act_yr:.0f}年 | {bt_str} | 300a逸散={s['cum_leak_end']:.1f} 万吨",
                         fontsize=9.4, fontweight="bold")
            if idx % 2 == 0:
                ax.set_ylabel("海拔 z (m)", fontsize=8.8)
            if idx >= 6:
                ax.set_xlabel("径向距离 r (m)", fontsize=9.2)
        cbar_ax = fig.add_axes([0.925, 0.14, 0.016, 0.72])
        cb = fig.colorbar(pc, cax=cbar_ax)
        cb.set_label("CO2 饱和度 Sg (-)", fontsize=10)
        fig.suptitle(f"第 3 组 (2D轴对称单井)：不同盖层厚度 (4–100 m) 在 t = {tag} 时刻突破形态对比",
                     fontsize=12.4, fontweight="bold", y=0.985)
        plt.tight_layout(rect=[0, 0, 0.915, 0.965])
        fig.savefig(os.path.join(fig_dir, f"组3_盖层厚度突破形态对比_{tag}.png"), dpi=165)
        plt.close(fig)

    return {"alpha": alpha, "coef_a": coef_a, "r2": r2_fit}


def main():
    print("=== 运行第 3 组：盖层厚度 H_c (4–100 m, 共 8 算例) ===", flush=True)
    jobs = build_jobs()
    summaries = ce.run_batch(jobs, max_workers=3, omp_threads=2)
    save_csv(summaries, os.path.join(GROUP_DIR, "group3_summary.csv"))
    with open(os.path.join(GROUP_DIR, "group3_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summaries, f, ensure_ascii=False, indent=2)
    fit_info = plot_group3(jobs, summaries)
    with open(os.path.join(GROUP_DIR, "power_law_fit.json"), "w", encoding="utf-8") as f:
        json.dump(fit_info, f, ensure_ascii=False, indent=2)
    print(f"=== 第 3 组全部完成! 幂律拟合: {fit_info} ===", flush=True)


if __name__ == "__main__":
    main()

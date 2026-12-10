"""
第 1 组：不同盖层倾角 (θ = 0°, 0.4°, 2°, 5°, 10°) 对 CO2 羽流突破机理的影响
============================================================================
子组设计:
  - 1A_封闭右界 (5 算例): 右端完全封闭无流边界 (模拟断控圈闭), 考察上倾汇聚对突破位置/时间的调控
  - 1B_开放右界 (5 算例): 右端开放静水压边界 (模拟无限开放含水层), 考察上倾侧向排泄对突破的抑制/分流效应
统一条件: 方案 1 (ΔP_inj = 1.5 MPa 持续恒定注入, T_end = 300 年, H_c = 16 m, k_c = 0.005 mD, p_b,c = 0.30 MPa)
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

DIPS = [0.0, 0.4, 2.0, 5.0, 10.0]


def build_jobs():
    jobs = []
    for sub, rbc, sub_cn in [
        ("1A_封闭右界", "closed", "1A 封闭右界"),
        ("1B_开放右界", "open",   "1B 开放右界"),
    ]:
        for idx, deg in enumerate(DIPS, 1):
            d_str = f"{deg:g}"
            cid = f"{sub[:2]}_{idx:02d}_dip{d_str}"
            cdir = os.path.join(GROUP_DIR, sub, cid)
            cfg = {
                "case_id": cid,
                "label": f"{sub_cn} θ={d_str}°",
                "group": "组1_盖层倾角影响",
                "subgroup": sub,
                "dip_deg": deg,
                "right_bc": rbc,
                "h_cap": 16.0,
                "dp_inj_MPa": 1.50,
                "t_end_yr": 300.0,
            }
            jobs.append((cdir, cfg))
    return jobs


def save_csv(summaries, path):
    fields = [
        "case_id", "subgroup", "dip_deg", "right_bc", "t_entry_yr", "t_bt_yr",
        "x_bt_m", "bt_width_end_m", "dp_max_iface_MPa", "end_pen_pct",
        "end_sg_cap_bot", "end_sg_cap_top", "end_q_leak_t_m_yr", "cum_leak_end_t_m",
        "end_x_plume_m", "end_v_res_m2", "end_v_cap_m2",
    ]
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for s in summaries:
            w.writerow({k: s.get(k) for k in fields})


def plot_group1(jobs, summaries):
    ce.setup_cn_font()
    fig_dir = os.path.join(GROUP_DIR, "figures")
    os.makedirs(fig_dir, exist_ok=True)
    s_map = {s["case_id"]: s for s in summaries}
    s_1a = [s for s in summaries if s["subgroup"] == "1A_封闭右界"]
    s_1b = [s for s in summaries if s["subgroup"] == "1B_开放右界"]

    # ------------------------------------------------------------------
    # 图 1: 突破时间、突破展布宽度、累计渗漏量与界面超压 vs 倾角 θ
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.2), dpi=170)
    dips = [s["dip_deg"] for s in s_1a]

    # (a) 侵入时间与穿顶突破时间
    ax = axes[0, 0]
    ax.plot(dips, [s["t_bt_yr"] if s["t_bt_yr"] is not None else np.nan for s in s_1a],
            "o-", color="#c0392b", lw=2.2, ms=7, label="1A 封闭右界: 穿顶突破 t_bt")
    ax.plot(dips, [s["t_bt_yr"] if s["t_bt_yr"] is not None else np.nan for s in s_1b],
            "s--", color="#2980b9", lw=2.2, ms=7, label="1B 开放右界: 穿顶突破 t_bt")
    ax.plot(dips, [s["t_entry_yr"] if s["t_entry_yr"] is not None else np.nan for s in s_1a],
            "^:", color="#e67e22", lw=1.6, ms=6, label="1A 封闭右界: 底面侵入 t_entry")
    ax.plot(dips, [s["t_entry_yr"] if s["t_entry_yr"] is not None else np.nan for s in s_1b],
            "v:", color="#16a085", lw=1.6, ms=6, label="1B 开放右界: 底面侵入 t_entry")
    for x, s in zip(dips, s_1a):
        if s["t_bt_yr"] is not None:
            ax.annotate(f"{s['t_bt_yr']:.2f}a", (x, s["t_bt_yr"]), textcoords="offset points", xytext=(0, -14), ha="center", fontsize=7.8, color="#c0392b")
    for x, s in zip(dips, s_1b):
        if s["t_bt_yr"] is not None:
            ax.annotate(f"{s['t_bt_yr']:.2f}a", (x, s["t_bt_yr"]), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=7.8, color="#2980b9")
    ax.set_ylim(1.5, 7.2)
    ax.set_xlabel("盖层倾角 θ (°)", fontsize=10)
    ax.set_ylabel("时间 (年)", fontsize=10)
    ax.set_title("(a) 盖层底面侵入与顶面穿透时刻 vs 倾角 θ", fontsize=10.8, fontweight="bold")
    ax.legend(fontsize=8.2)
    ax.grid(alpha=0.3, ls=":")

    # (b) 终态累计穿层渗漏量 & 突破横向展布宽度
    ax = axes[0, 1]
    l1 = ax.plot(dips, [s["cum_leak_end_t_m"] for s in s_1a], "o-", color="#c0392b", lw=2.2, ms=7, label="1A 封闭: 300年累计渗漏量 (t/m)")
    l2 = ax.plot(dips, [s["cum_leak_end_t_m"] for s in s_1b], "s--", color="#2980b9", lw=2.2, ms=7, label="1B 开放: 300年累计渗漏量 (t/m)")
    ax.set_xlabel("盖层倾角 θ (°)", fontsize=10)
    ax.set_ylabel("300年累计穿层渗漏量 (t/m)", fontsize=10)
    ax2 = ax.twinx()
    l3 = ax2.plot(dips, [s["bt_width_end_m"] for s in s_1a], "^:", color="#8e44ad", lw=1.7, ms=6, label="1A 封闭: 终态突破展布宽 (m)")
    l4 = ax2.plot(dips, [s["bt_width_end_m"] for s in s_1b], "v:", color="#27ae60", lw=1.7, ms=6, label="1B 开放: 终态突破展布宽 (m)")
    ax2.set_ylabel("盖层顶面有效突破横向宽度 (m)", fontsize=10)
    lines = l1 + l2 + l3 + l4
    ax.set_ylim(12000, 82000)
    ax2.set_ylim(1468, 1506)
    ax.legend(lines, [l.get_label() for l in lines], fontsize=7.6, loc="center left")
    ax.set_title("(b) 300年累计垂向渗漏量与有效突破宽度 vs 倾角 θ", fontsize=10.8, fontweight="bold")
    ax.grid(alpha=0.3, ls=":")

    # (c) 实时垂向渗漏速率时程曲线 (1A vs 1B)
    ax = axes[1, 0]
    cmap_c = plt.cm.plasma(np.linspace(0.08, 0.85, len(DIPS)))
    for col, s in zip(cmap_c, s_1a):
        ax.plot(s["series"]["t_yr"], s["series"]["q_leak_t_m_yr"], "-", color=col, lw=1.9, label=f"1A θ={s['dip_deg']:g}°")
    for col, s in zip(cmap_c, s_1b):
        ax.plot(s["series"]["t_yr"], s["series"]["q_leak_t_m_yr"], "--", color=col, lw=1.5, alpha=0.85, label=f"1B θ={s['dip_deg']:g}°")
    ax.set_xlabel("注入时间 t (年)", fontsize=10)
    ax.set_ylabel("单宽垂向 CO2 渗漏速率 (t/(m·yr))", fontsize=10)
    ax.set_title("(c) 跨盖层垂向渗漏速率随时间演化 (实线1A封闭 / 虚线1B开放)", fontsize=10.5, fontweight="bold")
    ax.legend(fontsize=7.4, ncol=2, loc="lower right")
    ax.grid(alpha=0.3, ls=":")

    # (d) 储盖界面最大超压演化 (实线1A / 虚线1B)
    ax = axes[1, 1]
    for col, s in zip(cmap_c, s_1a):
        ax.plot(s["series"]["t_yr"], s["series"]["dp_iface_max"], "-", color=col, lw=1.9, label=f"1A θ={s['dip_deg']:g}° (峰{s['dp_max_iface_MPa']:.2f} MPa)")
    for col, s in zip(cmap_c, s_1b):
        ax.plot(s["series"]["t_yr"], s["series"]["dp_iface_max"], "--", color=col, lw=1.5, alpha=0.85, label=f"1B θ={s['dip_deg']:g}° (峰{s['dp_max_iface_MPa']:.2f} MPa)")
    ax.axhline(2.1, color="#c0392b", ls=":", lw=1.4, label="断层活化预警红线 (2.1 MPa)")
    ax.set_xlabel("注入时间 t (年)", fontsize=10)
    ax.set_ylabel("储盖界面最大水相超压 ΔP_max (MPa)", fontsize=10)
    ax.set_title("(d) 储盖界面最大超压时程对比 (1A封闭 vs 1B开放)", fontsize=10.5, fontweight="bold")
    ax.legend(fontsize=7.1, ncol=2, loc="lower right")
    ax.grid(alpha=0.3, ls=":")

    fig.suptitle("第 1 组：盖层倾角 θ (0°–10°) 与右边界条件 (1A封闭 vs 1B开放) 对 CO2 突破规律定量对比",
                 fontsize=12.5, fontweight="bold", y=0.99)
    plt.tight_layout(rect=[0, 0, 1, 0.965])
    fig.savefig(os.path.join(fig_dir, "组1_倾角突破规律定量对比.png"), dpi=170)
    plt.close(fig)

    # ------------------------------------------------------------------
    # 图 2: 同时间截面 (t = 50 年 & t = 300 年) 羽流与盖层突破形态多联图 (1A 左 / 1B 右)
    # ------------------------------------------------------------------
    cmap_sg = ce.make_plume_cmap()
    norm_sg = PowerNorm(gamma=0.55, vmin=0.0, vmax=0.80)
    for target_yr, tag_name in [(30.0, "30年"), (300.0, "300年")]:
        fig, axes = plt.subplots(len(DIPS), 2, figsize=(15.0, 11.8), dpi=165, sharex=True)
        for row, deg in enumerate(DIPS):
            for col_i, sub in enumerate(["1A_封闭右界", "1B_开放右界"]):
                ax = axes[row, col_i]
                cdir, cfg = next((d, c) for d, c in jobs if c["subgroup"] == sub and abs(c["dip_deg"] - deg) < 1e-6)
                s = s_map[cfg["case_id"]]
                act_yr, polys, sg_cell, mids, pts = ce.load_snapshot_sg_field(cdir, cfg, target_yr)
                pc = PolyCollection(polys, array=sg_cell, cmap=cmap_sg, norm=norm_sg, edgecolors="none")
                ax.add_collection(pc)
                # 叠加盖层上下界面黑线
                td = np.tan(np.deg2rad(deg))
                xl = np.array([0.0, ce.LX_DEFAULT])
                zb_c = ce.Z_BOT_LEFT + ce.H_RES_DEFAULT + xl * td
                ax.plot(xl, zb_c, color="#111111", lw=1.0, ls="--")
                ax.plot(xl, zb_c + 16.0, color="#111111", lw=1.0, ls="--")
                ax.set_xlim(0, ce.LX_DEFAULT)
                ax.set_ylim(pts[:, 1].min() - 6, pts[:, 1].max() + 6)
                bt_str = f"t_bt={s['t_bt_yr']:.1f}a" if s["t_bt_yr"] is not None else "未穿顶"
                ax.set_title(f"{cfg['label']} | t={act_yr:.0f}年 | {bt_str} | 300a渗漏={s['cum_leak_end_t_m']:.1f} t/m",
                             fontsize=9.3, fontweight="bold")
                if col_i == 0:
                    ax.set_ylabel("海拔 z (m)", fontsize=8.8)
                if row == len(DIPS) - 1:
                    ax.set_xlabel("横向距离 x (m)", fontsize=9.2)
        cbar_ax = fig.add_axes([0.925, 0.14, 0.016, 0.72])
        cb = fig.colorbar(pc, cax=cbar_ax)
        cb.set_label("CO2 饱和度 Sg (-)", fontsize=10)
        fig.suptitle(f"第 1 组：不同盖层倾角 (0°–10°) 在 t = {tag_name} 时刻 CO2 羽流与盖层突破形态对比 (左:1A封闭 / 右:1B开放)",
                     fontsize=12.2, fontweight="bold", y=0.985)
        plt.tight_layout(rect=[0, 0, 0.915, 0.965])
        fig.savefig(os.path.join(fig_dir, f"组1_倾角突破形态对比_{tag_name}.png"), dpi=165)
        plt.close(fig)


def main():
    print("=== 运行第 1 组：不同盖层倾角 (1A 封闭 + 1B 开放, 共 10 算例) ===", flush=True)
    jobs = build_jobs()
    summaries = ce.run_batch(jobs, max_workers=3, omp_threads=2)
    save_csv(summaries, os.path.join(GROUP_DIR, "group1_summary.csv"))
    with open(os.path.join(GROUP_DIR, "group1_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summaries, f, ensure_ascii=False, indent=2)
    plot_group1(jobs, summaries)
    print("=== 第 1 组全部完成! ===", flush=True)


if __name__ == "__main__":
    main()

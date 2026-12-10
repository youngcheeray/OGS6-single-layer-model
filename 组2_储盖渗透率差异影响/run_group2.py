"""
第 2 组：不同储层-盖层渗透率差异 (2A 解耦 vs 2B Leverett 耦合) 对 CO2 羽流突破机理的影响
==========================================================================================
公共基准: 选项 A — 2D 径向轴对称单井模型 (axially_symmetric="true", r_w = 0.11 m -> R = 1500 m,
          右端完全封闭无流 + 水平 θ = 0°, H_c = 16 m, 储层 5 k_r = 362 mD, ΔP_inj = 1.5 MPa)
输出单位: 真实单井 3D 垂向渗漏速率 [万吨/年] 与 300 年累计逸散质量 [万吨]
子组设计 (全部锚定丽水 36-1 与恩平 15-1 实测泥岩区间):
  - 2A_渗透率解耦 (6 算例): 固定 p_b,c = 0.30 MPa, 扫描 k_c = 0.05, 0.02, 0.005(基准), 0.002, 0.0005, 0.0001 mD
  - 2B_Leverett耦合 (7 算例): 按 Leverett 标度 p_b,c = 0.30*sqrt(0.005/k_c) 联动 (0.095 ~ 2.121 MPa),
                              并增补丽水 36-1 主力纯泥岩盖层 1-2 实测点 (k_c=0.002 mD, p_b,c=1.00 MPa, φ=0.05, Swr=0.35)
注: 最致密算例 k_c = 0.0001 mD 自动跑至 500 年以尽量捕捉穿顶时刻; 其余统一 300 年。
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

KC_LIST = [0.05, 0.02, 0.005, 0.002, 0.0005, 0.0001]


def build_jobs():
    jobs = []
    # 2A: 固定 pb = 0.30 MPa
    for idx, kc in enumerate(KC_LIST, 1):
        cid = f"2A_{idx:02d}_kc{kc:g}"
        cdir = os.path.join(GROUP_DIR, "2A_渗透率解耦", cid)
        t_end = 500.0 if kc <= 0.00015 else 300.0
        cfg = {
            "case_id": cid,
            "label": f"2A k_c={kc:g}mD (p_b=0.30)",
            "group": "组2_储盖渗透率差异影响",
            "subgroup": "2A_渗透率解耦",
            "axially_symmetric": True,
            "dip_deg": 0.0,
            "right_bc": "closed",
            "h_cap": 16.0,
            "cap_props": {"k_mD": kc, "pb_Pa": 3.0e5},
            "dp_inj_MPa": 1.50,
            "t_end_yr": t_end,
        }
        jobs.append((cdir, cfg))

    # 2B: Leverett J-function 耦合 + 丽水主力盖层 1-2 实测点
    b_specs = []
    for kc in KC_LIST:
        pb_mpa = round(0.30 * np.sqrt(0.005 / kc), 3)
        b_specs.append((kc, pb_mpa, 0.060, 0.30, f"k_c={kc:g}mD, p_b={pb_mpa:.3g}MPa", False))
        if abs(kc - 0.002) < 1e-9:
            b_specs.append((0.002, 1.000, 0.050, 0.35, "丽水主力盖层1-2 (0.002mD, 1.0MPa)", True))

    for idx, (kc, pb_mpa, phi_c, swr_c, desc, is_lisui) in enumerate(b_specs, 1):
        tag = "lisui_main" if is_lisui else f"kc{kc:g}_pb{pb_mpa:.3g}"
        cid = f"2B_{idx:02d}_{tag}"
        cdir = os.path.join(GROUP_DIR, "2B_Leverett耦合", cid)
        t_end = 300.0
        cfg = {
            "case_id": cid,
            "label": f"2B {desc}",
            "group": "组2_储盖渗透率差异影响",
            "subgroup": "2B_Leverett耦合",
            "is_lisui_main": is_lisui,
            "axially_symmetric": True,
            "dip_deg": 0.0,
            "right_bc": "closed",
            "h_cap": 16.0,
            "cap_props": {"k_mD": kc, "pb_Pa": pb_mpa * 1e6, "phi": phi_c, "swr": swr_c},
            "dp_inj_MPa": 1.50,
            "t_end_yr": t_end,
            "max_dt_days": 180.0 if kc <= 0.00015 else 90.0,
            "abstol_pg": 500.0,
            "abstol_pc": 400.0,
            "epsilons": "100.0 100.0" if kc <= 0.00015 else "10.0 1.0",
            "damping": 0.65 if kc <= 0.00015 else 0.80,
            "initial_dt_s": 3600.0 if kc <= 0.00015 else 86400.0,
            "max_iter": 25 if kc <= 0.00015 else 30,
        }
        jobs.append((cdir, cfg))
    return jobs


def save_csv(summaries, path):
    fields = [
        "case_id", "subgroup", "k_cap_mD", "k_ratio", "pb_cap_MPa",
        "t_entry_yr", "t_bt_yr", "dp_max_iface_MPa", "end_pen_pct",
        "end_sg_cap_bot", "end_sg_cap_top", "end_q_leak", "cum_leak_end",
        "end_store_res", "end_store_cap", "t_end_yr",
    ]
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for s in summaries:
            w.writerow({k: s.get(k) for k in fields})


def plot_group2(jobs, summaries):
    ce.setup_cn_font()
    fig_dir = os.path.join(GROUP_DIR, "figures")
    os.makedirs(fig_dir, exist_ok=True)
    s_map = {s["case_id"]: s for s in summaries}
    s_2a = [s for s in summaries if s["subgroup"] == "2A_渗透率解耦"]
    s_2b_lev = [s for s in summaries if s["subgroup"] == "2B_Leverett耦合" and "lisui_main" not in s["case_id"]]
    s_lisui = next(s for s in summaries if "lisui_main" in s["case_id"])

    # ------------------------------------------------------------------
    # 图 1: 2A (解耦) vs 2B (Leverett 耦合) 突破时间、渗漏速率与剥离对比
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(2, 2, figsize=(13.8, 9.4), dpi=170)

    # (a) 穿顶突破时间 t_bt vs 储盖渗透率比 k_r / k_c (双对数)
    ax = axes[0, 0]
    kr_2a = [s["k_ratio"] for s in s_2a if s["t_bt_yr"] is not None]
    tb_2a = [s["t_bt_yr"] for s in s_2a if s["t_bt_yr"] is not None]
    kr_2b = [s["k_ratio"] for s in s_2b_lev if s["t_bt_yr"] is not None]
    tb_2b = [s["t_bt_yr"] for s in s_2b_lev if s["t_bt_yr"] is not None]

    ax.loglog(kr_2a, tb_2a, "o-", color="#2980b9", lw=2.3, ms=7.5, label="2A 解耦 (固定 p_b,c=0.30 MPa)")
    ax.loglog(kr_2b, tb_2b, "s--", color="#c0392b", lw=2.3, ms=7.5, label="2B Leverett 耦合 (p_b 随 k_c 联动)")
    if s_lisui["t_bt_yr"] is not None:
        ax.loglog([s_lisui["k_ratio"]], [s_lisui["t_bt_yr"]], "*", color="#8e44ad", ms=14, zorder=6,
                  label=f"丽水主力盖层1-2实测 (0.002mD, 1.0MPa): {s_lisui['t_bt_yr']:.1f}a")
    else:
        ax.annotate(f"丽水主力盖层1-2 (1.0 MPa)\n300a 穿透 {s_lisui['end_pen_pct']:.0f}% (未穿顶)",
                    xy=(s_lisui["k_ratio"], 260), xytext=(s_lisui["k_ratio"] * 0.18, 220),
                    arrowprops=dict(arrowstyle="->", color="#8e44ad"), fontsize=8, color="#6c3483",
                    bbox=dict(boxstyle="round,pad=0.2", fc="#f5eef8", ec="#8e44ad"))
    # 标出未穿顶点
    for s in s_2b_lev:
        if s["t_bt_yr"] is None:
            ax.scatter([s["k_ratio"]], [s["t_end_yr"]], marker="^", s=90, color="#c0392b", facecolors="none", lw=2)
            note = (f"绝对毛细封堵!\np_b={s['pb_cap_MPa']:.2f}MPa\n>{s['dp_inj_MPa']:.1f}MPa"
                    if s["pb_cap_MPa"] > s["dp_inj_MPa"]
                    else f"憋压自封堵!\np_b={s['pb_cap_MPa']:.2f}MPa\n300a零穿顶")
            ax.annotate(note,
                        xy=(s["k_ratio"], s["t_end_yr"]), xytext=(s["k_ratio"] * 0.22, s["t_end_yr"] * 0.50),
                        arrowprops=dict(arrowstyle="->", color="#c0392b"), fontsize=7.6, color="#922b21",
                        bbox=dict(boxstyle="round,pad=0.2", fc="#fdedec", ec="#c0392b"))
    for x, y in zip(kr_2a, tb_2a):
        ax.annotate(f"{y:.1f}a", (x, y), textcoords="offset points", xytext=(0, -13), ha="center", fontsize=7.8, color="#1f618d")
    for x, y in zip(kr_2b, tb_2b):
        ax.annotate(f"{y:.1f}a", (x, y), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=7.8, color="#922b21")
    ax.set_xlabel("储盖渗透率比 k_r / k_c (-)", fontsize=10)
    ax.set_ylabel("穿顶突破时间 t_bt (年)", fontsize=10)
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda x, _: f"{x:.0e}" if x >= 1e3 else f"{x:g}"))
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda x, _: f"{x:g}"))
    ax.set_title("(a) 穿顶突破时间 vs 渗透率比 (2A解耦 vs 2B耦合)", fontsize=10.8, fontweight="bold")
    ax.legend(fontsize=7.8, loc="upper left")
    ax.grid(True, which="both", alpha=0.28, ls=":")

    # (b) 终态垂向 CO2 渗漏速率 vs k_c (双对数)
    ax = axes[0, 1]
    kc_a = [s["k_cap_mD"] for s in s_2a]
    ql_a = [max(s["end_q_leak_t_m_yr"], 1e-4) for s in s_2a]
    kc_b = [s["k_cap_mD"] for s in s_2b_lev]
    ql_b = [max(s["end_q_leak_t_m_yr"], 1e-4) for s in s_2b_lev]
    ax.loglog(kc_a, ql_a, "o-", color="#2980b9", lw=2.3, ms=7.5, label="2A 解耦 (固定 p_b=0.30 MPa)")
    ax.loglog(kc_b, ql_b, "s--", color="#c0392b", lw=2.3, ms=7.5, label="2B Leverett 耦合")
    ax.loglog([s_lisui["k_cap_mD"]], [max(s_lisui["end_q_leak"], 1e-4)], "*", color="#8e44ad", ms=14,
              label=f"丽水主力盖层1-2 ({s_lisui['end_q_leak']:.3f} 万吨/年)")
    ax.invert_xaxis()
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda x, _: f"{x:g}"))
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda x, _: f"{x:g}"))
    ax.set_xlabel("盖层渗透率 k_c (mD) [由右向左更致密 -> 反转轴]", fontsize=10)
    ax.set_ylabel("单井3D稳态垂向渗漏速率 q_leak (万吨/年)", fontsize=10)
    ax.set_title("(b) 突破后稳态垂向渗漏速率随盖层渗透率衰减规律", fontsize=10.8, fontweight="bold")
    ax.legend(fontsize=8.0, loc="lower left")
    ax.grid(True, which="both", alpha=0.28, ls=":")

    # (c) 2A 盖层穿透进度 (%) 时程曲线
    ax = axes[1, 0]
    cols = plt.cm.viridis(np.linspace(0.08, 0.90, len(s_2a)))
    for col, s in zip(cols, s_2a):
        ax.plot(s["series"]["t_yr"], s["series"]["pen_frac_pct"], "-", color=col, lw=2.0,
                label=f"k_c={s['k_cap_mD']:g}mD (t_bt={s['t_bt_yr'] or '>'+str(int(s['t_end_yr']))}a)")
    ax.set_xlim(0, 300)
    ax.set_ylim(-3, 106)
    ax.set_xlabel("注入时间 t (年)", fontsize=10)
    ax.set_ylabel("盖层垂向穿透进度 (%)", fontsize=10)
    ax.set_title("(c) 2A 解耦组：不同 k_c 下 CO2 穿层进度演化", fontsize=10.6, fontweight="bold")
    ax.legend(fontsize=7.6, loc="lower right")
    ax.grid(alpha=0.3, ls=":")

    # (d) 2B 盖层穿透进度 (%) 时程曲线 (含丽水主力盖层 1-2)
    ax = axes[1, 1]
    cols_b = plt.cm.magma(np.linspace(0.10, 0.85, len(s_2b_lev)))
    for col, s in zip(cols_b, s_2b_lev):
        tb_t = f"{s['t_bt_yr']:.1f}a" if s["t_bt_yr"] is not None else "封堵/未穿顶"
        ax.plot(s["series"]["t_yr"], s["series"]["pen_frac_pct"], "-", color=col, lw=2.0,
                label=f"k_c={s['k_cap_mD']:g}, p_b={s['pb_cap_MPa']:.2f} ({tb_t})")
    tb_l = f"{s_lisui['t_bt_yr']:.1f}a" if s_lisui["t_bt_yr"] is not None else f"{s_lisui['end_pen_pct']:.0f}%"
    ax.plot(s_lisui["series"]["t_yr"], s_lisui["series"]["pen_frac_pct"], "--", color="#16a085", lw=2.4,
            label=f"丽水主力1-2 (0.002, 1.0MPa: {tb_l})")
    ax.set_xlim(0, 300)
    ax.set_ylim(-3, 106)
    ax.set_xlabel("注入时间 t (年)", fontsize=10)
    ax.set_ylabel("盖层垂向穿透进度 (%)", fontsize=10)
    ax.set_title("(d) 2B Leverett 耦合组：渗透率–毛细门槛协同阻滞演化", fontsize=10.6, fontweight="bold")
    ax.legend(fontsize=7.3, loc="center right")
    ax.grid(alpha=0.3, ls=":")

    fig.suptitle("第 2 组 (2D轴对称单井 r_w=0.11m)：储盖渗透率差异 (2A解耦 vs 2B耦合) 突破规律定量对比",
                 fontsize=12.4, fontweight="bold", y=0.99)
    plt.tight_layout(rect=[0, 0, 1, 0.965])
    fig.savefig(os.path.join(fig_dir, "组2_渗透率差异2A与2B定量对比.png"), dpi=170)
    plt.close(fig)

    # ------------------------------------------------------------------
    # 图 2: t = 50 年 & t = 300 年同时间截面突破形态多联对比 (左 2A / 右 2B)
    # ------------------------------------------------------------------
    cmap_sg = ce.make_plume_cmap()
    norm_sg = PowerNorm(gamma=0.55, vmin=0.0, vmax=0.80)
    for target_yr, tag in [(50.0, "50年"), (300.0, "300年")]:
        fig, axes = plt.subplots(len(KC_LIST), 2, figsize=(15.0, 13.0), dpi=160, sharex=True)
        for row, kc in enumerate(KC_LIST):
            for col_i, sub in enumerate(["2A_渗透率解耦", "2B_Leverett耦合"]):
                ax = axes[row, col_i]
                cdir, cfg = next(
                    (d, c) for d, c in jobs
                    if c["subgroup"] == sub and (not c.get("is_lisui_main", False)) and abs(c["cap_props"]["k_mD"] - kc) < 1e-9
                )
                s = s_map[cfg["case_id"]]
                act_yr, polys, sg_cell, mids, pts = ce.load_snapshot_sg_field(cdir, cfg, target_yr)
                pc = PolyCollection(polys, array=sg_cell, cmap=cmap_sg, norm=norm_sg, edgecolors="none")
                ax.add_collection(pc)
                xl = np.array([0.0, ce.LX_DEFAULT])
                zb_c = ce.Z_BOT_LEFT + ce.H_RES_DEFAULT
                ax.plot(xl, [zb_c, zb_c], color="#111111", lw=1.0, ls="--")
                ax.plot(xl, [zb_c + 16.0, zb_c + 16.0], color="#111111", lw=1.0, ls="--")
                ax.set_xlim(0, ce.LX_DEFAULT)
                ax.set_ylim(pts[:, 1].min() - 4, pts[:, 1].max() + 4)
                bt_str = f"t_bt={s['t_bt_yr']:.1f}a" if s["t_bt_yr"] is not None else f"未穿顶({s['end_pen_pct']:.0f}%)"
                ax.set_title(f"{cfg['label']} | k_r/k_c={s['k_ratio']:.1e} | {bt_str}", fontsize=9.0, fontweight="bold")
                if col_i == 0:
                    ax.set_ylabel("海拔 z (m)", fontsize=8.5)
                if row == len(KC_LIST) - 1:
                    ax.set_xlabel("径向距离 r (m)", fontsize=9.2)
        cbar_ax = fig.add_axes([0.925, 0.14, 0.016, 0.72])
        cb = fig.colorbar(pc, cax=cbar_ax)
        cb.set_label("CO2 饱和度 Sg (-)", fontsize=10)
        fig.suptitle(f"第 2 组 (2D轴对称单井)：不同储盖渗透率差异在 t = {tag} 时刻突破形态对比 (左:2A / 右:2B耦合)",
                     fontsize=12.2, fontweight="bold", y=0.985)
        plt.tight_layout(rect=[0, 0, 0.915, 0.965])
        fig.savefig(os.path.join(fig_dir, f"组2_渗透率突破形态对比_{tag}.png"), dpi=160)
        plt.close(fig)


def main():
    print("=== 运行第 2 组：储盖渗透率差异 (2A 6算例 + 2B 7算例, 共 13 算例) ===", flush=True)
    jobs = build_jobs()
    summaries = ce.run_batch(jobs, max_workers=3, omp_threads=2)
    save_csv(summaries, os.path.join(GROUP_DIR, "group2_summary.csv"))
    with open(os.path.join(GROUP_DIR, "group2_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summaries, f, ensure_ascii=False, indent=2)
    plot_group2(jobs, summaries)
    print("=== 第 2 组全部完成! ===", flush=True)


if __name__ == "__main__":
    main()

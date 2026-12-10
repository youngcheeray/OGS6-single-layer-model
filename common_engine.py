"""
丽水 36-1 气田瓯江组单套储层-盖层 CO2 羽流突破机理研究 — 统一参数化 OGS6 引擎
==================================================================================
母本基准: OpenGeoSys 6 官方 Parabolic/TwoPhaseFlowPP/Liakopoulos (2D QUAD4 重力两相流基准)
物理过程: TWOPHASE_FLOW_PP (主变量: gas_pressure, capillary_pressure; 恒温 337 K)
维度分工 (选项 A — 物理零失真规范设计):
  - 第 1 组 (盖层倾角 0°–10°): 2D 平面剖面 (axially_symmetric="false", x ∈ [0, 1500] m)
  - 第 2 组 (储盖渗透率差异) & 第 3 组 (盖层厚度 4–100 m):
    2D 径向轴对称单井模型 (axially_symmetric="true", r ∈ [0.11, 1500] m, 对数加密)
注入模式: 方案 1 — 左下角 10 m 井段恒定超压持续注入 (前 30 天平滑爬坡至 ΔP_inj = 1.5 MPa)
地层锚定: 丽水 36-1 实测物性 (储层 5 + 盖层 3-5 基准 + 瓯一段上覆监测砂层)
跨平台:   全面适配 macOS / Windows (自动解析 ogs / identifySubdomains / checkMesh,
          屏蔽外接盘 AppleDouble '._*' 隐藏文件, 自动加载 macOS 系统中文无衬线字体)
"""

import os
import re
import sys
import json
import time
import shutil
import subprocess
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pyvista as pv
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

# ------------------------------------------------------------------------------
# 1. 全局物理与基准参数 (锚定丽水 36-1 场地 1 瓯江组)
# ------------------------------------------------------------------------------
SEC_PER_YEAR = 365.25 * 86400.0
MD_TO_M2 = 9.869233e-16

LX_DEFAULT = 1500.0        # 横向/径向跨度 [m] (对标场地 1 单断块尺度 1.2~1.5 km)
RW_DEFAULT = 0.11          # 轴对称真实井筒半径 [m] (8.5 英寸井眼)
H_RES_DEFAULT = 52.12      # 储层厚度 [m] (丽水 36-1 储层 5 实测均值)
H_CAP_DEFAULT = 16.0       # 基准盖层厚度 [m] (对标盖层 3 实测 16.18 m & 恩平 15-1 均值)
H_OV_DEFAULT = 40.0        # 上覆监测砂层厚度 [m] (瓯一段高渗缓冲区)
H_INJ_DEFAULT = 10.0       # 左下角注入井段高度 [m] (2 层垂直单元)
Z_BOT_LEFT = -1619.34      # 储层 5 底面左端海拔 [m] (LS36-1-1 实测)

RHO_W = 1013.0             # [kg/m3]
MU_W = 4.7e-4              # [Pa·s]
RHO_G = 550.0              # [kg/m3] (可研 P22/P52 统一基准)
MU_G = 4.2e-5              # [Pa·s]
G_ACC = 9.81               # [m/s2]
T_GEOTHERM = 337.0         # [K]

RES_PROPS_DEFAULT = dict(phi=0.230, k_mD=362.0, swr=0.20, vg_m=0.65, pb_Pa=1.1e4)
CAP_PROPS_DEFAULT = dict(phi=0.060, k_mD=0.005, swr=0.30, vg_m=0.65, pb_Pa=3.0e5)
OV_PROPS_DEFAULT  = dict(phi=0.302, k_mD=826.0, swr=0.20, vg_m=0.65, pb_Pa=6.0e3)

DP_INJ_DEFAULT_MPA = 1.50  # 井底恒定注入超压 [MPa] (严格低于 2.1 MPa 断层红线)
PC_INJ_PA = 4.0e4          # 注入井壁毛细压力 [Pa] (对应储层 5 井壁 Sg ≈ 0.78)
RAMP_DAYS = 30.0           # 注入爬坡时长 [天]
PC_INIT_PA = 100.0         # 初始静水背景毛细压 [Pa]
T_END_DEFAULT_YR = 300.0   # 默认统一持续注入时长 [年]


def setup_cn_font():
    """跨平台设置中文字体 (macOS 优先 PingFang SC / Hiragino Sans GB)."""
    plt.rcParams["font.sans-serif"] = [
        "PingFang SC", "Hiragino Sans GB", "Heiti TC", "Arial Unicode MS",
        "SimHei", "Microsoft YaHei", "DejaVu Sans",
    ]
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["mathtext.fontset"] = "dejavusans"


def resolve_ogs_tools():
    """跨平台解析 ogs / identifySubdomains / checkMesh 绝对路径."""
    ext = ".exe" if os.name == "nt" else ""
    py_dir = os.path.dirname(os.path.abspath(sys.executable))
    ogs_cand = os.path.join(py_dir, "ogs" + ext)
    ogs_exe = ogs_cand if os.path.exists(ogs_cand) else (shutil.which("ogs") or "ogs")

    bin_dirs = [py_dir]
    try:
        from ogs._internal.get_bin_dir import get_bin_dir
        bin_dirs.insert(0, str(get_bin_dir()))
    except Exception:
        pass

    def find_tool(name):
        for bd in bin_dirs:
            p = os.path.join(bd, name + ext)
            if os.path.exists(p):
                return p
        return shutil.which(name) or (name + ext)

    return ogs_exe, find_tool("identifySubdomains"), find_tool("checkMesh")


def vg_sg(pc_arr, swr, m, pb):
    """按 OGS6 SaturationVanGenuchten 精确计算 CO2 饱和度 Sg."""
    pc_p = np.maximum(np.asarray(pc_arr, dtype=np.float64), 0.0)
    n = 1.0 / (1.0 - m)
    se = (1.0 + (pc_p / pb) ** n) ** (-m)
    return (1.0 - swr) * (1.0 - se)


def vg_krg(pc_arr, swr, m, pb, min_krg=1e-11):
    """按 OGS6 RelativePermeabilityNonWettingPhaseVanGenuchtenMualem 精确计算气相相对渗透率 k_rg."""
    pc_p = np.maximum(np.asarray(pc_arr, dtype=np.float64), 0.0)
    n = 1.0 / (1.0 - m)
    se = (1.0 + (pc_p / pb) ** n) ** (-m)
    se_c = np.clip(se, 1e-12, 1.0 - 1e-12)
    krg = np.sqrt(1.0 - se_c) * ((1.0 - se_c ** (1.0 / m)) ** (2.0 * m))
    return np.maximum(krg, min_krg)


def hydrostatic_pw(z_arr):
    """丽水 36-1 海域水深 84.5 m 静水孔隙水压 [Pa]."""
    return 101325.0 + 1025.0 * G_ACC * 84.5 + RHO_W * G_ACC * (-np.asarray(z_arr, dtype=np.float64) - 84.5)


def make_output_years(t_end_yr):
    """前密后疏输出时间节点: 0-50 年每年 1 帧, 50-t_end 每 5 年 1 帧."""
    yrs = list(range(1, min(50, int(t_end_yr)) + 1))
    if t_end_yr > 50:
        yrs += list(range(55, int(t_end_yr) + 1, 5))
    if int(t_end_yr) not in yrs:
        yrs.append(int(t_end_yr))
    return yrs


# ------------------------------------------------------------------------------
# 2. 参数化三层“三明治”网格生成器 (兼容 2D 平面 & 2D 径向轴对称对数加密)
# ------------------------------------------------------------------------------
def build_case_mesh(case_dir, cfg):
    """
    生成 2D 三层结构化 QUAD4 网格及 3 个边界子网格:
      - axially_symmetric=False (第1组): x ∈ [0, 1500] m, 双端加密 (dx_min ≈ 8 m), 支持倾角 θ=0°~10°
      - axially_symmetric=True  (第2/3组): r ∈ [0.11, 1500] m, 井周严格对数加密 (dr_0 ≈ 0.03 m -> 远场 ~180 m)
    """
    axisym = bool(cfg.get("axially_symmetric", False))
    lx = float(cfg.get("lx", LX_DEFAULT))
    rw = float(cfg.get("rw", RW_DEFAULT)) if axisym else 0.0
    hr = float(cfg.get("h_res", H_RES_DEFAULT))
    hc = float(cfg.get("h_cap", H_CAP_DEFAULT))
    hov = float(cfg.get("h_ov", H_OV_DEFAULT))
    h_inj = float(cfg.get("h_inj", H_INJ_DEFAULT))
    dip_deg = float(cfg.get("dip_deg", 0.0))
    tan_d = np.tan(np.deg2rad(dip_deg))

    if axisym:
        # 52 列径向对数分布: r_w = 0.11 m -> R = 1500 m (单步公比约 1.20, 精确解析 ln(r) 井周压降!)
        nx = int(cfg.get("nx", 52))
        xs = np.geomspace(rw, lx, nx + 1)
        xs[0] = rw
        xs[-1] = lx
    else:
        # 48 列双端加密: 近井 (dx ~ 8 m) + 上倾右端 (dx ~ 12 m)
        nx = int(cfg.get("nx", 48))
        t_mid = (np.arange(nx) + 0.5) / nx
        w_x = 0.0055 * (1.0 - t_mid) + 0.0085 * t_mid + 0.024 * (np.sin(np.pi * t_mid) ** 1.2)
        w_x /= np.sum(w_x)
        xs = np.concatenate([[0.0], np.cumsum(w_x)]) * lx
        xs[-1] = lx

    # 储层垂向 8 层: 底部 2 层严格共 10.0 m 注入井段, 向上朝储盖界面平滑加密
    rem_r = hr - h_inj
    wr = np.array([1.35, 1.25, 1.10, 0.95, 0.80, 0.60])
    wr = wr / wr.sum() * rem_r
    zr = np.concatenate([[0.0, 0.5 * h_inj, h_inj], h_inj + np.cumsum(wr)])
    zr[-1] = hr
    nz_r = len(zr) - 1

    # 盖层垂向自适应加密
    if hc <= 8.5:
        nz_c = 6
    elif hc <= 16.5:
        nz_c = 8
    elif hc <= 25.0:
        nz_c = int(round(hc / 2.0))
    elif hc <= 45.0:
        nz_c = int(round(hc / 2.2))
    elif hc <= 70.0:
        nz_c = int(round(hc / 2.5))
    else:
        nz_c = int(round(hc / 2.78))
    nz_c = max(6, nz_c)
    zc = hr + np.linspace(0.0, hc, nz_c + 1)[1:]
    zc[-1] = hr + hc

    # 上覆监测砂层垂向 4 层
    wov = np.array([0.35, 0.75, 1.20, 1.70])
    wov = wov / wov.sum() * hov
    zov = hr + hc + np.cumsum(wov)
    zov[-1] = hr + hc + hov
    nz_ov = len(zov)

    z_rel = np.concatenate([zr, zc, zov])
    nz = len(z_rel) - 1

    pts = np.empty(((nz + 1) * (nx + 1), 3), dtype=np.float64)
    idx = 0
    for j in range(nz + 1):
        for i in range(nx + 1):
            x = xs[i]
            pts[idx] = (x, Z_BOT_LEFT + z_rel[j] + (x - rw) * tan_d, 0.0)
            idx += 1

    cells = []
    mids = []
    for j in range(nz):
        mid = 2 if j < nz_r else (1 if j < nz_r + nz_c else 0)
        for i in range(nx):
            n0 = j * (nx + 1) + i
            cells.extend([4, n0, n0 + 1, n0 + nx + 2, n0 + nx + 1])
            mids.append(mid)

    mesh_dir = os.path.join(case_dir, "mesh")
    os.makedirs(mesh_dir, exist_ok=True)
    dom = pv.UnstructuredGrid(
        np.array(cells, dtype=np.int64),
        np.full(nx * nz, pv.CellType.QUAD, dtype=np.uint8),
        pts,
    )
    dom.cell_data["MaterialIDs"] = np.array(mids, dtype=np.int32)
    dom.save(os.path.join(mesh_dir, "domain.vtu"), binary=False)

    def save_line(nids, fn):
        sp = pts[nids]
        ns = len(nids) - 1
        c = np.empty(ns * 3, dtype=np.int64)
        for s in range(ns):
            c[3 * s : 3 * s + 3] = [2, s, s + 1]
        g = pv.UnstructuredGrid(c, np.full(ns, pv.CellType.LINE, dtype=np.uint8), sp)
        g.save(os.path.join(mesh_dir, fn), binary=False)

    save_line([0, nx + 1, 2 * (nx + 1)], "bc_inj.vtu")
    save_line([j * (nx + 1) + nx for j in range(nz + 1)], "bc_right.vtu")
    save_line([nz * (nx + 1) + i for i in range(nx + 1)], "bc_top.vtu")

    _, id_exe, chk_exe = resolve_ogs_tools()
    subprocess.run(
        [id_exe, "-m", "domain.vtu", "-o", "", "--", "bc_inj.vtu", "bc_right.vtu", "bc_top.vtu"],
        cwd=mesh_dir, check=True, capture_output=True, text=True,
    )
    chk = subprocess.run([chk_exe, "-v", "domain.vtu"], cwd=mesh_dir, capture_output=True, text=True)
    if chk.returncode != 0:
        raise RuntimeError(f"checkMesh failed in {case_dir}: {chk.stdout}\n{chk.stderr}")

    meta = {
        "axially_symmetric": axisym, "rw": rw, "lx": lx,
        "nx": nx, "nz": nz, "nz_r": nz_r, "nz_c": nz_c, "nz_ov": nz_ov,
        "n_cells": int(dom.n_cells), "n_points": int(dom.n_points),
        "xs": xs.tolist(), "z_rel": z_rel.tolist(),
        "dx_min": float(np.diff(xs).min()), "dx_max": float(np.diff(xs).max()),
        "dz_cap": float(hc / nz_c),
    }
    return dom, meta


# ------------------------------------------------------------------------------
# 3. 参数化 OGS6 项目文件生成器 (基于 TwoPhaseFlowPP/Liakopoulos 拓展)
# ------------------------------------------------------------------------------
def build_case_prj(case_dir, cfg):
    """生成基于 OGS6 官方 TwoPhaseFlowPP/Liakopoulos 拓展的 sim.prj."""
    axisym = bool(cfg.get("axially_symmetric", False))
    res_p = {**RES_PROPS_DEFAULT, **cfg.get("res_props", {})}
    cap_p = {**CAP_PROPS_DEFAULT, **cfg.get("cap_props", {})}
    ov_p  = {**OV_PROPS_DEFAULT,  **cfg.get("ov_props", {})}

    right_bc = cfg.get("right_bc", "closed")
    dp_inj_mpa = float(cfg.get("dp_inj_MPa", DP_INJ_DEFAULT_MPA))
    t_end_yr = float(cfg.get("t_end_yr", T_END_DEFAULT_YR))
    t_end_s = t_end_yr * SEC_PER_YEAR
    ramp_s = float(cfg.get("ramp_days", RAMP_DAYS)) * 86400.0
    init_dt_s = float(cfg.get("initial_dt_s", 86400.0))
    max_dt_s = float(cfg.get("max_dt_days", 90.0)) * 86400.0
    damping = float(cfg.get("damping", 0.80))
    max_iter = int(cfg.get("max_iter", 30))
    abstol_pg = float(cfg.get("abstol_pg", 500.0))
    abstol_pc = float(cfg.get("abstol_pc", 400.0))
    num_iters = cfg.get("num_iters", "1 6 11 17 24")
    multipliers = cfg.get("multipliers", "1.4 1.2 1.05 0.85 0.6")
    epsilons = cfg.get("epsilons", "10.0 1.0")

    out_yrs = make_output_years(t_end_yr)
    fixed_str = "\n".join(f"        {y * SEC_PER_YEAR:.1f}" for y in out_yrs)

    ax_attr = ' axially_symmetric="true"' if axisym else ""
    mats = [(0, "Overburden_E2o1", ov_p), (1, "Caprock_target", cap_p), (2, "Reservoir_Res5", res_p)]
    media_blocks = []
    for mid, mname, mp in mats:
        k_m2 = mp["k_mD"] * MD_TO_M2
        media_blocks.append(f"""    <!-- MatID {mid}: {mname} (phi={mp['phi']}, k={mp['k_mD']} mD, p_b={mp['pb_Pa']/1e6:.4f} MPa) -->
    <medium id="{mid}">
      <phases>
        <phase>
          <type>AqueousLiquid</type>
          <properties>
            <property><name>density</name><type>Constant</type><value>{RHO_W}</value></property>
            <property><name>viscosity</name><type>Constant</type><value>{MU_W}</value></property>
          </properties>
        </phase>
        <phase>
          <type>Gas</type>
          <properties>
            <property><name>density</name><type>Constant</type><value>{RHO_G}</value></property>
            <property><name>viscosity</name><type>Constant</type><value>{MU_G}</value></property>
            <property><name>molar_mass</name><type>Constant</type><value>0.04401</value></property>
          </properties>
        </phase>
      </phases>
      <properties>
        <property><name>permeability</name><type>Constant</type><value>{k_m2:.6e}</value></property>
        <property><name>porosity</name><type>Constant</type><value>{mp['phi']}</value></property>
        <property>
          <name>saturation</name>
          <type>SaturationVanGenuchten</type>
          <residual_liquid_saturation>{mp['swr']}</residual_liquid_saturation>
          <residual_gas_saturation>0.0</residual_gas_saturation>
          <exponent>{mp['vg_m']}</exponent>
          <p_b>{mp['pb_Pa']:.1f}</p_b>
        </property>
        <property>
          <name>relative_permeability</name>
          <type>RelativePermeabilityVanGenuchten</type>
          <residual_liquid_saturation>{mp['swr']}</residual_liquid_saturation>
          <residual_gas_saturation>0.0</residual_gas_saturation>
          <minimum_relative_permeability_liquid>1e-8</minimum_relative_permeability_liquid>
          <exponent>{mp['vg_m']}</exponent>
        </property>
        <property>
          <name>relative_permeability_nonwetting_phase</name>
          <type>RelativePermeabilityNonWettingPhaseVanGenuchtenMualem</type>
          <residual_liquid_saturation>{mp['swr']}</residual_liquid_saturation>
          <residual_gas_saturation>0.0</residual_gas_saturation>
          <exponent>{mp['vg_m']}</exponent>
          <min_relative_permeability>1e-11</min_relative_permeability>
          <enhancement_factor>1.0</enhancement_factor>
        </property>
      </properties>
    </medium>""")
    media_xml = "\n".join(media_blocks)

    bc_right_pg = (
        "        <boundary_condition><mesh>bc_right</mesh><type>Dirichlet</type><parameter>pg_hydrostatic</parameter></boundary_condition>"
        if right_bc == "open" else ""
    )
    bc_right_pc = (
        "        <boundary_condition><mesh>bc_right</mesh><type>Dirichlet</type><parameter>pc_initial</parameter></boundary_condition>"
        if right_bc == "open" else ""
    )

    prj_xml = f"""<?xml version="1.0" encoding="utf-8"?>
<OpenGeoSysProject>
  <meshes>
    <mesh{ax_attr}>mesh/domain.vtu</mesh>
    <mesh{ax_attr}>mesh/bc_inj.vtu</mesh>
    <mesh{ax_attr}>mesh/bc_right.vtu</mesh>
    <mesh{ax_attr}>mesh/bc_top.vtu</mesh>
  </meshes>
  <processes>
    <process>
      <name>TWOPHASE_FLOW_PP</name>
      <type>TWOPHASE_FLOW_PP</type>
      <integration_order>2</integration_order>
      <jacobian_assembler>
        <type>CentralDifferences</type>
        <epsilons>{epsilons}</epsilons>
      </jacobian_assembler>
      <process_variables>
        <gas_pressure>gas_pressure</gas_pressure>
        <capillary_pressure>capillary_pressure</capillary_pressure>
      </process_variables>
      <secondary_variables>
        <secondary_variable internal_name="saturation" output_name="saturation"/>
        <secondary_variable internal_name="pressure_wet" output_name="pressure_wet"/>
      </secondary_variables>
      <specific_body_force>0 -9.81</specific_body_force>
      <mass_lumping>true</mass_lumping>
      <temperature>T_geotherm</temperature>
    </process>
  </processes>
  <media>
{media_xml}
  </media>
  <time_loop>
    <processes>
      <process ref="TWOPHASE_FLOW_PP">
        <nonlinear_solver>basic_newton</nonlinear_solver>
        <convergence_criterion>
          <type>PerComponentDeltaX</type>
          <norm_type>NORM2</norm_type>
          <abstols>{abstol_pg:.1f} {abstol_pc:.1f}</abstols>
        </convergence_criterion>
        <time_discretization>
          <type>BackwardEuler</type>
        </time_discretization>
        <time_stepping>
          <type>IterationNumberBasedTimeStepping</type>
          <t_initial>0.0</t_initial>
          <t_end>{t_end_s:.1f}</t_end>
          <initial_dt>{init_dt_s:.1f}</initial_dt>
          <minimum_dt>1.0</minimum_dt>
          <maximum_dt>{max_dt_s:.1f}</maximum_dt>
          <number_iterations>{num_iters}</number_iterations>
          <multiplier>{multipliers}</multiplier>
        </time_stepping>
      </process>
    </processes>
    <output>
      <type>VTK</type>
      <prefix>sim_out</prefix>
      <timesteps>
        <pair>
          <repeat>1</repeat>
          <each_steps>1000000</each_steps>
        </pair>
      </timesteps>
      <fixed_output_times>
{fixed_str}
      </fixed_output_times>
      <variables>
        <variable>gas_pressure</variable>
        <variable>capillary_pressure</variable>
        <variable>saturation</variable>
        <variable>pressure_wet</variable>
      </variables>
    </output>
  </time_loop>
  <parameters>
    <parameter><name>T_geotherm</name><type>Constant</type><value>{T_GEOTHERM}</value></parameter>
    <parameter><name>pc_initial</name><type>Constant</type><value>{PC_INIT_PA:.1f}</value></parameter>
    <parameter>
      <name>pg_hydrostatic</name>
      <type>Function</type>
      <expression>101325.0 + 1025.0*9.81*84.5 + 1013.0*9.81*(-y - 84.5) + {PC_INIT_PA:.1f}</expression>
    </parameter>
    <parameter>
      <name>pg_inj_dp</name>
      <type>Function</type>
      <expression>101325.0 + 1025.0*9.81*84.5 + 1013.0*9.81*(-y - 84.5) + {PC_INIT_PA:.1f} + {dp_inj_mpa*1e6:.1f}*min(1.0, t/{ramp_s:.1f})</expression>
    </parameter>
    <parameter>
      <name>pc_inj_dp</name>
      <type>Function</type>
      <expression>{PC_INIT_PA:.1f} + {PC_INJ_PA - PC_INIT_PA:.1f}*min(1.0, t/{ramp_s:.1f})</expression>
    </parameter>
  </parameters>
  <process_variables>
    <process_variable>
      <name>gas_pressure</name><components>1</components><order>1</order>
      <initial_condition>pg_hydrostatic</initial_condition>
      <boundary_conditions>
        <boundary_condition><mesh>bc_inj</mesh><type>Dirichlet</type><parameter>pg_inj_dp</parameter></boundary_condition>
{bc_right_pg}
        <boundary_condition><mesh>bc_top</mesh><type>Dirichlet</type><parameter>pg_hydrostatic</parameter></boundary_condition>
      </boundary_conditions>
    </process_variable>
    <process_variable>
      <name>capillary_pressure</name><components>1</components><order>1</order>
      <initial_condition>pc_initial</initial_condition>
      <boundary_conditions>
        <boundary_condition><mesh>bc_inj</mesh><type>Dirichlet</type><parameter>pc_inj_dp</parameter></boundary_condition>
{bc_right_pc}
        <boundary_condition><mesh>bc_top</mesh><type>Dirichlet</type><parameter>pc_initial</parameter></boundary_condition>
      </boundary_conditions>
    </process_variable>
  </process_variables>
  <nonlinear_solvers>
    <nonlinear_solver>
      <name>basic_newton</name><type>Newton</type>
      <max_iter>{max_iter}</max_iter><damping>{damping}</damping>
      <linear_solver>ls</linear_solver>
    </nonlinear_solver>
  </nonlinear_solvers>
  <linear_solvers>
    <linear_solver>
      <name>ls</name>
      <eigen><solver_type>SparseLU</solver_type><scaling>true</scaling></eigen>
    </linear_solver>
  </linear_solvers>
</OpenGeoSysProject>
"""
    prj_path = os.path.join(case_dir, "sim.prj")
    with open(prj_path, "w", encoding="utf-8") as f:
        f.write(prj_xml)
    return prj_path


# ------------------------------------------------------------------------------
# 4. 单算例求解与定量突破分析 (自动区分 2D 平面单宽 vs 2D 轴对称真实 3D 万吨量级)
# ------------------------------------------------------------------------------
def list_vtu_snapshots(res_dir):
    """严格屏蔽 AppleDouble '._*' 隐藏文件, 按物理时间升序返回 (t_yr, ts, filepath)."""
    pat = re.compile(r"^sim_out_ts_(\d+)_t_([0-9.eE+-]+)\.vtu$")
    recs = []
    if not os.path.isdir(res_dir):
        return recs
    for fn in os.listdir(res_dir):
        if fn.startswith("._"):
            continue
        m = pat.match(fn)
        if m:
            t_s = float(m.group(2))
            recs.append((t_s / SEC_PER_YEAR, int(m.group(1)), os.path.join(res_dir, fn)))
    recs.sort(key=lambda r: (r[0], r[1]))
    return recs


def _interp_crossing(ts, vals, thresh):
    for i in range(1, len(ts)):
        if vals[i] >= thresh and vals[i - 1] < thresh:
            frac = (thresh - vals[i - 1]) / max(vals[i] - vals[i - 1], 1e-12)
            return float(ts[i - 1] + frac * (ts[i] - ts[i - 1]))
        if vals[i] >= thresh and i == 1 and vals[0] >= thresh:
            return float(ts[0])
    return None


def analyze_case(case_dir, cfg, meta):
    """
    提取全套定量突破指标:
      - 2D 平面模式 (axisym=False):
          q_leak 单位: t/(m·yr) [单宽年渗漏质量]; cum_leak: t/m; v_res/v_cap: m² (单宽体积)
      - 2D 轴对称模式 (axisym=True):
          q_leak 单位: 万吨/年 (1e4 t/yr, 真实单井 3D 环形总渗漏速率!)
          cum_leak: 万吨 (1e4 t, 真实单井 3D 累计穿层逸散量!)
          v_res/v_cap: 万吨 (储层/盖层内滞留 CO2 质量, 直观对标封存量!)
    """
    dom = pv.read(os.path.join(case_dir, "mesh", "domain.vtu"))
    res_dir = os.path.join(case_dir, "results")
    snaps = list_vtu_snapshots(res_dir)
    if len(snaps) < 2:
        raise RuntimeError(f"No snapshots found in {res_dir}")

    axisym = bool(meta.get("axially_symmetric", False))
    rw = float(meta.get("rw", 0.0))
    res_p = {**RES_PROPS_DEFAULT, **cfg.get("res_props", {})}
    cap_p = {**CAP_PROPS_DEFAULT, **cfg.get("cap_props", {})}
    hr = float(cfg.get("h_res", H_RES_DEFAULT))
    hc = float(cfg.get("h_cap", H_CAP_DEFAULT))
    dip_deg = float(cfg.get("dip_deg", 0.0))
    tan_d = np.tan(np.deg2rad(dip_deg))
    k_cap_m2 = cap_p["k_mD"] * MD_TO_M2

    nx = meta["nx"]
    nz_r = meta["nz_r"]
    nz_c = meta["nz_c"]
    xs = np.array(meta["xs"])
    dx_arr = np.diff(xs)
    # 轴对称模式每环面积 = pi*(r_{i+1}^2 - r_i^2) [m²]; 平面模式每列单宽面积 = dx [m]
    ring_area_arr = np.pi * (xs[1:] ** 2 - xs[:-1] ** 2) if axisym else dx_arr

    pts = dom.points
    pw0 = hydrostatic_pw(pts[:, 1])
    z_local = pts[:, 1] - (pts[:, 0] - rw) * tan_d - Z_BOT_LEFT

    def row_idx(j):
        return np.arange(j * (nx + 1), (j + 1) * (nx + 1))

    j_cap_bot = nz_r
    j_cap_top = nz_r + nz_c
    j_cap_subtop = j_cap_top - 1
    j_flux_hi = j_cap_subtop
    j_flux_lo = max(j_cap_bot, j_cap_subtop - 1)

    bot_ids = row_idx(j_cap_bot)
    subtop_ids = row_idx(j_cap_subtop)
    flux_lo_ids = row_idx(j_flux_lo)
    flux_hi_ids = row_idx(j_flux_hi)
    dz_flux = float(meta["z_rel"][j_flux_hi] - meta["z_rel"][j_flux_lo])

    cap_inner_ids = np.concatenate([row_idx(j) for j in range(j_cap_bot, j_cap_top)])
    cap_inner_h = z_local[cap_inner_ids] - hr

    areas = np.asarray(dom.compute_cell_sizes().cell_data["Area"], dtype=np.float64)
    ctrs_x = np.asarray(dom.cell_centers().points[:, 0], dtype=np.float64)
    # 轴对称单元 3D 体积 [m³] = 2*pi*r_c * Area; 平面单宽体积 [m²] = Area
    cell_vol = (2.0 * np.pi * ctrs_x * areas) if axisym else areas

    mids = np.asarray(dom.cell_data["MaterialIDs"], dtype=np.int32)
    raw_cells = dom.cells.reshape(-1, 5)[:, 1:5]
    res_cells = np.where(mids == 2)[0]
    cap_cells = np.where(mids == 1)[0]

    ts_yr, sg_bot_max, sg_subtop_max = [], [], []
    pen_depth_m, pen_frac_pct, dp_iface_max = [], [], []
    q_leak_series, x_plume_res, bt_width_series = [], [], []
    store_res_series, store_cap_series = [], []
    x_bt_first = None

    for t_yr, _, fp in snaps:
        m = pv.read(fp)
        pc = np.asarray(m.point_data["capillary_pressure"], dtype=np.float64)
        pg = np.asarray(m.point_data["gas_pressure"], dtype=np.float64)
        pw = pg - pc
        dp_mpa = (pw - pw0) / 1e6

        sg_bot = vg_sg(pc[bot_ids], cap_p["swr"], cap_p["vg_m"], cap_p["pb_Pa"])
        sg_st = vg_sg(pc[subtop_ids], cap_p["swr"], cap_p["vg_m"], cap_p["pb_Pa"])
        sg_in = vg_sg(pc[cap_inner_ids], cap_p["swr"], cap_p["vg_m"], cap_p["pb_Pa"])

        s_bmax = float(sg_bot.max())
        s_tmax = float(sg_st.max())
        ts_yr.append(t_yr)
        sg_bot_max.append(s_bmax)
        sg_subtop_max.append(s_tmax)
        dp_iface_max.append(float(dp_mpa[bot_ids].max()))

        if s_tmax > 0.02:
            p_m, p_pct = hc, 100.0
        else:
            hit = sg_in > 0.02
            p_m = float(cap_inner_h[hit].max()) if np.any(hit) else 0.0
            p_pct = min(100.0, p_m / hc * 100.0)
        pen_depth_m.append(p_m)
        pen_frac_pct.append(p_pct)

        if x_bt_first is None and s_tmax > 0.02:
            x_bt_first = float(xs[int(np.argmax(sg_st))])

        st_mid = 0.5 * (sg_st[:-1] + sg_st[1:])
        bt_width_series.append(float(np.sum(dx_arr[st_mid > 0.02])))

        pg_lo = 0.5 * (pg[flux_lo_ids[:-1]] + pg[flux_lo_ids[1:]])
        pg_hi = 0.5 * (pg[flux_hi_ids[:-1]] + pg[flux_hi_ids[1:]])
        pc_mid = 0.25 * (pc[flux_lo_ids[:-1]] + pc[flux_lo_ids[1:]] + pc[flux_hi_ids[:-1]] + pc[flux_hi_ids[1:]])
        krg_mid = vg_krg(pc_mid, cap_p["swr"], cap_p["vg_m"], cap_p["pb_Pa"])
        sg_mid = vg_sg(pc_mid, cap_p["swr"], cap_p["vg_m"], cap_p["pb_Pa"])
        dpg_dz = (pg_hi - pg_lo) / dz_flux
        v_gz = np.where(sg_mid > 0.005, -(k_cap_m2 * krg_mid / MU_G) * (dpg_dz + RHO_G * G_ACC), 0.0)
        v_gz = np.maximum(v_gz, 0.0)
        # 轴对称: kg/s -> 万吨/年 (÷ 1e7); 平面: kg/(m·s) -> t/(m·yr) (÷ 1e3)
        q_kg_s = float(np.sum(v_gz * ring_area_arr)) * RHO_G
        q_unit = (q_kg_s * SEC_PER_YEAR / 1e7) if axisym else (q_kg_s * SEC_PER_YEAR / 1e3)
        q_leak_series.append(q_unit)

        sg_res_top = vg_sg(pc[bot_ids], res_p["swr"], res_p["vg_m"], res_p["pb_Pa"])
        x_plume_res.append(float(xs[sg_res_top > 0.02].max()) if np.any(sg_res_top > 0.02) else 0.0)

        sg_rc = vg_sg(pc[raw_cells[res_cells]], res_p["swr"], res_p["vg_m"], res_p["pb_Pa"]).mean(axis=1)
        sg_cc = vg_sg(pc[raw_cells[cap_cells]], cap_p["swr"], cap_p["vg_m"], cap_p["pb_Pa"]).mean(axis=1)
        vol_r = float(np.sum(cell_vol[res_cells] * res_p["phi"] * sg_rc))
        vol_c = float(np.sum(cell_vol[cap_cells] * cap_p["phi"] * sg_cc))
        # 轴对称转为万吨 (vol * RHO_G / 1e7); 平面保持单宽体积 m²
        store_res_series.append((vol_r * RHO_G / 1e7) if axisym else vol_r)
        store_cap_series.append((vol_c * RHO_G / 1e7) if axisym else vol_c)

    ts_arr = np.array(ts_yr)
    q_arr = np.array(q_leak_series)
    cum_leak = np.zeros_like(ts_arr)
    for i in range(1, len(ts_arr)):
        cum_leak[i] = cum_leak[i - 1] + 0.5 * (q_arr[i] + q_arr[i - 1]) * (ts_arr[i] - ts_arr[i - 1])

    t_entry = _interp_crossing(ts_yr, sg_bot_max, 0.02)
    t_bt = _interp_crossing(ts_yr, sg_subtop_max, 0.02)

    summary = {
        "case_id": cfg["case_id"],
        "label": cfg["label"],
        "group": cfg["group"],
        "subgroup": cfg.get("subgroup", ""),
        "axially_symmetric": axisym,
        "flux_unit": "wt/yr" if axisym else "t/(m*yr)",
        "cum_unit": "wt" if axisym else "t/m",
        "dip_deg": dip_deg,
        "right_bc": cfg.get("right_bc", "closed"),
        "h_cap_m": hc,
        "k_cap_mD": cap_p["k_mD"],
        "k_ratio": res_p["k_mD"] / cap_p["k_mD"],
        "pb_cap_MPa": cap_p["pb_Pa"] / 1e6,
        "dp_inj_MPa": float(cfg.get("dp_inj_MPa", DP_INJ_DEFAULT_MPA)),
        "t_end_yr": float(ts_yr[-1]),
        "n_cells": meta["n_cells"],
        "t_entry_yr": round(t_entry, 2) if t_entry is not None else None,
        "t_bt_yr": round(t_bt, 2) if t_bt is not None else None,
        "x_bt_m": round(x_bt_first, 2) if x_bt_first is not None else None,
        "bt_width_end_m": round(bt_width_series[-1], 1),
        "dp_max_iface_MPa": round(float(max(dp_iface_max)), 3),
        "end_sg_cap_bot": round(sg_bot_max[-1], 4),
        "end_sg_cap_top": round(sg_subtop_max[-1], 4),
        "end_pen_pct": round(pen_frac_pct[-1], 1),
        "end_q_leak": round(float(q_leak_series[-1]), 4),
        "cum_leak_end": round(float(cum_leak[-1]), 3),
        "end_x_plume_m": round(x_plume_res[-1], 1),
        "end_store_res": round(store_res_series[-1], 2),
        "end_store_cap": round(store_cap_series[-1], 2),
        # 兼容别名
        "end_q_leak_t_m_yr": round(float(q_leak_series[-1]), 4),
        "cum_leak_end_t_m": round(float(cum_leak[-1]), 3),
        "end_v_res_m2": round(store_res_series[-1], 2),
        "end_v_cap_m2": round(store_cap_series[-1], 2),
        "series": {
            "t_yr": ts_yr,
            "sg_bot_max": sg_bot_max,
            "sg_subtop_max": sg_subtop_max,
            "pen_depth_m": pen_depth_m,
            "pen_frac_pct": pen_frac_pct,
            "dp_iface_max": dp_iface_max,
            "q_leak": q_leak_series,
            "q_leak_t_m_yr": q_leak_series,
            "cum_leak": cum_leak.tolist(),
            "cum_leak_t_m": cum_leak.tolist(),
            "bt_width_m": bt_width_series,
            "x_plume_res_m": x_plume_res,
        },
    }
    with open(os.path.join(case_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    return summary


def run_single_case(case_dir, cfg, omp_threads=2, force_rerun=False):
    sum_path = os.path.join(case_dir, "summary.json")
    if (not force_rerun) and os.path.exists(sum_path):
        with open(sum_path, "r", encoding="utf-8") as f:
            prev = json.load(f)
        if (prev.get("t_end_yr", 0) >= cfg.get("t_end_yr", T_END_DEFAULT_YR) - 1.0
                and bool(prev.get("axially_symmetric", False)) == bool(cfg.get("axially_symmetric", False))):
            return prev, 0.0, True

    os.makedirs(case_dir, exist_ok=True)
    res_dir = os.path.join(case_dir, "results")
    os.makedirs(res_dir, exist_ok=True)
    for fn in os.listdir(res_dir):
        if fn.startswith("._"):
            continue
        p = os.path.join(res_dir, fn)
        if os.path.isfile(p):
            os.remove(p)

    with open(os.path.join(case_dir, "config.json"), "w", encoding="utf-8") as f:
        json.dump(cfg, f, ensure_ascii=False, indent=2)

    _, meta = build_case_mesh(case_dir, cfg)
    prj_path = build_case_prj(case_dir, cfg)
    ogs_exe, _, _ = resolve_ogs_tools()

    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = str(omp_threads)
    t0 = time.time()
    attempts = [
        cfg,
        {**cfg, "initial_dt_s": 3600.0, "damping": 0.65, "max_iter": 40, "max_dt_days": 45.0},
        {**cfg, "initial_dt_s": 600.0,  "damping": 0.55, "max_iter": 50, "max_dt_days": 30.0, "ramp_days": 60.0},
    ]
    r = None
    for att_i, att_cfg in enumerate(attempts):
        if att_i > 0:
            for fn in os.listdir(res_dir):
                if fn.startswith("._"):
                    continue
                p = os.path.join(res_dir, fn)
                if os.path.isfile(p):
                    os.remove(p)
            prj_path = build_case_prj(case_dir, att_cfg)
        r = subprocess.run(
            [ogs_exe, os.path.basename(prj_path), "-o", "results"],
            cwd=case_dir, env=env, capture_output=True, text=True,
        )
        if r.returncode == 0:
            break
    dt_wall = time.time() - t0
    with open(os.path.join(case_dir, "ogs_run.log"), "w", encoding="utf-8") as f:
        f.write(r.stdout + "\n--- STDERR ---\n" + r.stderr)
    if r.returncode != 0:
        raise RuntimeError(f"OGS6 failed for {cfg['case_id']} ({dt_wall:.1f}s):\n{r.stdout[-600:]}")

    summary = analyze_case(case_dir, cfg, meta)
    summary["wall_time_s"] = round(dt_wall, 1)
    with open(sum_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    return summary, dt_wall, False


def _worker_entry(args):
    case_dir, cfg, omp_threads, force_rerun = args
    return run_single_case(case_dir, cfg, omp_threads=omp_threads, force_rerun=force_rerun)


def run_batch(jobs, max_workers=3, omp_threads=2, force_rerun=False):
    results = {}
    if max_workers <= 1:
        for cdir, cfg in jobs:
            s, dt, cached = run_single_case(cdir, cfg, omp_threads=omp_threads, force_rerun=force_rerun)
            tag = "CACHED" if cached else f"{dt:5.1f}s"
            u = s["flux_unit"]
            print(f"  [OK {tag}] {cfg['case_id']:28s} | t_ent={str(s['t_entry_yr']):>6s}a | t_bt={str(s['t_bt_yr']):>6s}a | r/x_bt={str(s['x_bt_m']):>6s}m | q_end={s['end_q_leak']:7.3f} {u} | dP={s['dp_max_iface_MPa']:.2f} MPa", flush=True)
            results[cfg["case_id"]] = s
        return [results[cfg["case_id"]] for _, cfg in jobs]

    with ProcessPoolExecutor(max_workers=max_workers) as ex:
        fut_map = {
            ex.submit(_worker_entry, (cdir, cfg, omp_threads, force_rerun)): cfg
            for cdir, cfg in jobs
        }
        for fut in as_completed(fut_map):
            cfg = fut_map[fut]
            s, dt, cached = fut.result()
            tag = "CACHED" if cached else f"{dt:5.1f}s"
            u = s["flux_unit"]
            print(f"  [OK {tag}] {cfg['case_id']:28s} | t_ent={str(s['t_entry_yr']):>6s}a | t_bt={str(s['t_bt_yr']):>6s}a | r/x_bt={str(s['x_bt_m']):>6s}m | q_end={s['end_q_leak']:7.3f} {u} | dP={s['dp_max_iface_MPa']:.2f} MPa", flush=True)
            results[cfg["case_id"]] = s
    return [results[cfg["case_id"]] for _, cfg in jobs]


def load_snapshot_sg_field(case_dir, cfg, target_yr):
    dom = pv.read(os.path.join(case_dir, "mesh", "domain.vtu"))
    snaps = list_vtu_snapshots(os.path.join(case_dir, "results"))
    best = min(snaps, key=lambda r: abs(r[0] - target_yr))
    actual_yr, _, fp = best
    m = pv.read(fp)
    pc = np.asarray(m.point_data["capillary_pressure"], dtype=np.float64)

    res_p = {**RES_PROPS_DEFAULT, **cfg.get("res_props", {})}
    cap_p = {**CAP_PROPS_DEFAULT, **cfg.get("cap_props", {})}
    ov_p  = {**OV_PROPS_DEFAULT,  **cfg.get("ov_props", {})}
    mat_map = {0: ov_p, 1: cap_p, 2: res_p}

    pts = dom.points[:, :2]
    mids = np.asarray(dom.cell_data["MaterialIDs"], dtype=np.int32)
    raw = dom.cells.reshape(-1, 5)[:, 1:5]
    polys = pts[raw]
    sg_cell = np.zeros(dom.n_cells, dtype=np.float64)
    for mid, mp in mat_map.items():
        mask = mids == mid
        if np.any(mask):
            vids = raw[mask]
            pc_v = pc[vids]
            sg_v = vg_sg(pc_v, mp["swr"], mp["vg_m"], mp["pb_Pa"])
            sg_c = vg_sg(pc_v.mean(axis=1), mp["swr"], mp["vg_m"], mp["pb_Pa"])
            sg_cell[mask] = 0.5 * (sg_v.mean(axis=1) + sg_c)
    return actual_yr, polys, sg_cell, mids, dom.points


def make_plume_cmap():
    return LinearSegmentedColormap.from_list(
        "co2_plume", ["#f7fbff", "#c6dbef", "#6baed6", "#2171b5", "#fd8d3c", "#d94701", "#7f2704"]
    )

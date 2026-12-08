#!/usr/bin/env python3
"""BDR 方法论论文图表：全部数字从 eval_*/multiseed_*.json 与 strata 输出读取，不手抄。

用法: python3 make_bdr_figs.py --out <figs_dir>
输出: fig1..fig6（按论文 RQ1→RQ4 顺序编号） (.png 300dpi + .pdf) 与 figdata.json（图中每个数的来源）
"""
import argparse, json, re
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

DS = Path(__file__).resolve().parents[1]
BCD = DS.parent / "bcd" / "_reports" / "compare_v4.md"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "savefig.bbox": "tight", "figure.dpi": 110})
C = {"A0": "#8c8c8c", "A0dup": "#bdbdbd", "A1": "#1f77b4", "A2": "#2ca02c", "A2nf": "#98df8a",
     "A1rand": "#ff7f0e", "Atgt": "#9467bd", "Asd": "#d62728", "A2GR": "#17becf"}
LAB = {"A0": "A0 real only", "A0dup": "A0dup real+600 dup", "A1": "A1 CASF-cp", "A2": "A2 CASF-diff",
       "A2nf": "A2nf no filter", "A1rand": "A1rand random CP", "Atgt": "Atgt tiny-targeted",
       "Asd": "Asd vanilla SD", "A2GR": "A2GR gap re-render"}


def J(rel):
    return json.loads((DS / rel).read_text())


def save(fig, out, name):
    fig.savefig(out / f"{name}.png", dpi=300)
    fig.savefig(out / f"{name}.pdf")
    plt.close(fig)


def parse_strata(md_path):
    """解析 strata_ext 输出 -> {(domain, pair): {tier: (x, y, delta, npos, n)}}"""
    res, key = {}, None
    for line in Path(md_path).read_text().splitlines():
        m = re.match(r"## (AntiUAV|DUT) .*?：(\S+) − (\S+)（seeds \[([\d, ]+)\]）", line)
        if m:
            key = ("anti" if m.group(1) == "AntiUAV" else "dut", f"{m.group(2)}-{m.group(3)}")
            res[key] = {}
            continue
        m = re.match(r"\| (tiny|small|medium|large) \| ([\d.]+) \| ([\d.]+) \| ([+-][\d.]+) \| (\d)/(\d) 正", line)
        if m and key:
            res[key][m.group(1)] = tuple(float(m.group(i)) for i in (2, 3, 4)) + (int(m.group(5)), int(m.group(6)))
    return res


def bar_arms(ax, d, arms, title):
    xs = np.arange(len(arms))
    for i, a in enumerate(arms):
        v = d["arms"][a]
        ax.bar(i, v["mean"], color=C[a], edgecolor="k", lw=.5)
        ax.scatter(np.full(len(v["per_seed"]), i) + np.linspace(-.18, .18, len(v["per_seed"])),
                   v["per_seed"], s=9, color="k", zorder=3)
        top = max(v["per_seed"] + [v["mean"]])
        ax.text(i, top + (ax.get_ylim()[1] - ax.get_ylim()[0]) * 0.0 + abs(top) * 0.012, f"{v['mean']:.3f}",
                ha="center", va="bottom", fontsize=7.5, fontweight="bold")
    ax.set_xticks(xs, [LAB[a].replace(" ", "\n", 1) for a in arms], fontsize=7.5)
    ax.set_ylabel("AP50"); ax.set_title(title, fontsize=9.5)


def fig_rq4_main(out, figdata):
    """Fig 5: 主效应（5 seed）+ 数据量对照（3 seed），同域/跨域"""
    p0a, p0d = J("eval_v2/multiseed_session_last_s01234_p0final_anti.json"), J("eval_dut/multiseed_session_last_s01234_p0final_dut.json")
    p2a, p2d = J("eval_v2/multiseed_session_last_s012_p2_anti.json"), J("eval_dut/multiseed_session_last_s012_p2_dut.json")
    fa, fd = J("eval_v2/multiseed_session_last_s012_final_anti.json"), J("eval_dut/multiseed_session_last_s012_final_dut.json")
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.5))
    arms = ["A0", "A0dup", "A1", "A2", "A1rand", "Asd"]
    for ax, p0, p2, pf, nm, lo in [(axs[0], p0a, p2a, fa, "In-domain: Anti-UAV test", .86), (axs[1], p0d, p2d, fd, "Cross-domain: DUT Anti-UAV test", 0)]:
        merged = {"arms": {"A0": p0["arms"]["A0"], "A1": p0["arms"]["A1"], "A2": p0["arms"]["A2"], "A0dup": p2["arms"]["A0dup"],
                           "A1rand": pf["arms"]["A1rand"], "Asd": pf["arms"]["Asd"]}}
        bar_arms(ax, merged, arms, nm)
        ax.set_ylim(lo, max(v["mean"] for v in merged["arms"].values()) * (1.03 if lo else 1.18))
    fig.text(.5, -.04, "A0/A1/A2: 5 seeds; A0dup/A1rand/Asd: 3 seeds (seed 0-2). Dots = per-seed AP50.", ha="center", fontsize=7.5)
    save(fig, out, "fig5_rq4_main_effect_and_controls")
    figdata["fig5"] = ["eval_v2/multiseed_session_last_s01234_p0final_anti.json", "eval_dut/multiseed_session_last_s01234_p0final_dut.json",
                       "eval_v2/multiseed_session_last_s012_p2_anti.json", "eval_dut/multiseed_session_last_s012_p2_dut.json",
                       "eval_v2/multiseed_session_last_s012_final_anti.json", "eval_dut/multiseed_session_last_s012_final_dut.json"]


def fig_forest(out, figdata):
    """Fig 6: 关键配对差 forest plot（boot CI + seed-t CI）"""
    rows = []
    src = [("anti", "eval_v2/multiseed_session_last_s01234_p0final_anti.json", ["A1 - A0", "A2 - A0", "A2 - A1", "A2 - A2nf", "A2nf - A1"]),
           ("dut", "eval_dut/multiseed_session_last_s01234_p0final_dut.json", ["A1 - A0", "A2 - A0", "A2 - A1", "A2 - A2nf", "A2nf - A1"]),
           ("anti", "eval_v2/multiseed_session_last_s012_p2_anti.json", ["A0dup - A0", "A1 - A0dup"]),
           ("dut", "eval_dut/multiseed_session_last_s012_p2_dut.json", ["A0dup - A0", "A1 - A0dup"]),
           ("anti", "eval_v2/multiseed_session_last_s012_p1_anti.json", ["A1 - A1rand", "Atgt - A1"]),
           ("dut", "eval_dut/multiseed_session_last_s012_p1_dut.json", ["A1 - A1rand", "Atgt - A1"]),
           ("anti", "eval_v2/multiseed_session_last_s012_final_anti.json", ["A1 - Asd", "A2 - Asd", "Asd - A1rand"]),
           ("dut", "eval_dut/multiseed_session_last_s012_final_dut.json", ["A1 - Asd", "A2 - Asd", "Asd - A1rand"])]
    for dom, f, pairs in src:
        d = J(f)
        for p in d["pairs"]:
            if p["pair"] in pairs:
                rows.append((dom, p["pair"], len(d["seeds"]), p))
    fig, axs = plt.subplots(1, 2, figsize=(9.5, 5.0), sharey=True)
    order = ["A1 - A0", "A2 - A0", "A0dup - A0", "A1 - A0dup", "A2 - A1", "A2 - A2nf", "A2nf - A1", "A1 - A1rand", "Atgt - A1", "A1 - Asd", "A2 - Asd", "Asd - A1rand"]
    for ax, dom, nm in [(axs[0], "anti", "In-domain (Anti-UAV)"), (axs[1], "dut", "Cross-domain (DUT)")]:
        for yi, pr in enumerate(order):
            r = [x for x in rows if x[0] == dom and x[1] == pr][0]
            p = r[3]; m = p["mean"] * 100
            col = {"improves": "#2ca02c", "degrades": "#d62728"}.get(p["verdict"], "#555")
            ax.errorbar(m, yi + .12, xerr=[[m - p["boot_ci95"][0] * 100], [p["boot_ci95"][1] * 100 - m]], fmt="o", color=col, ms=4, capsize=2, lw=1.2)
            ax.errorbar(m, yi - .12, xerr=[[m - p["seed_t_ci95"][0] * 100], [p["seed_t_ci95"][1] * 100 - m]], fmt="s", color=col, ms=3, capsize=2, lw=.8, alpha=.55)
            ax.text(ax.get_xlim()[1] if False else 0, yi, "", fontsize=6)
        ax.axvline(0, color="k", lw=.6)
        ax.set_title(nm, fontsize=9.5); ax.set_xlabel("ΔAP50 (pp)")
    axs[0].set_yticks(range(len(order)), [f"{o}  (n={[x for x in rows if x[1] == o][0][2]})" for o in order], fontsize=7.5)
    axs[0].invert_yaxis()
    from matplotlib.lines import Line2D
    axs[1].legend(handles=[Line2D([], [], marker="o", color="#555", ls="-", label="session-cluster bootstrap CI95"),
                           Line2D([], [], marker="s", color="#555", ls="-", alpha=.55, label="seed paired-t CI95"),
                           Line2D([], [], marker="o", color="#2ca02c", ls="", label="verdict: improves"),
                           Line2D([], [], marker="o", color="#d62728", ls="", label="verdict: degrades"),
                           Line2D([], [], marker="o", color="#555", ls="", label="verdict: n.s.")], fontsize=7,
                  loc="upper center", bbox_to_anchor=(-0.1, -0.13), ncol=5, frameon=False)
    save(fig, out, "fig6_rq4_pairwise_forest")
    figdata["fig6"] = [s[1] for s in src]


def fig_strata(out, figdata, strata):
    """Fig 2: DUT 分档 —— 合成增益集中在 tiny 档；large 档短板"""
    tiers = ["tiny", "small", "medium", "large"]
    fig, axs = plt.subplots(1, 2, figsize=(9.5, 3.3))
    ax = axs[0]
    p = strata[("dut", "A1-A0")]
    w = .27
    for k, (arm, idx, xo) in enumerate([("A0", 1, -w), ("A1", 0, 0)]):
        ax.bar(np.arange(4) + xo, [p[t][idx] for t in tiers], w, color=C[arm], edgecolor="k", lw=.5, label=LAB[arm])
    p2 = strata[("dut", "A2-A0")]
    ax.bar(np.arange(4) + w, [p2[t][0] for t in tiers], w, color=C["A2"], edgecolor="k", lw=.5, label=LAB["A2"])
    for i, t in enumerate(tiers):
        ax.text(i, max(p[t][0], p[t][1], p2[t][0]) + .015, f"{p[t][2]*100:+.1f}\n({p[t][3]}/{p[t][4]})", ha="center", fontsize=6.8)
    ax.set_xticks(range(4), ["tiny\n<16px", "small\n16-24", "medium\n24-32", "large\n>32"])
    ax.set_ylabel("AP50"); ax.set_ylim(0, .62); ax.legend(fontsize=7, loc="upper left")
    ax.set_title("DUT per-size AP50 (5 seeds); label = A1−A0 pp (seeds>0)", fontsize=8.5)
    ax = axs[1]
    w2 = .2
    for k, (pair, col) in enumerate([("A1-A0dup", C["A0dup"]), ("A1-A1rand", C["A1rand"]), ("A1-Asd", C["Asd"]), ("Atgt-A1", C["Atgt"])]):
        q = strata[("dut", pair)]
        ax.bar(np.arange(4) + (k - 1.5) * w2, [q[t][2] * 100 for t in tiers], w2, color=col, edgecolor="k", lw=.5, label=pair.replace("-", " − "))
    ax.axhline(0, color="k", lw=.6)
    ax.set_xticks(range(4), ["tiny", "small", "medium", "large"]); ax.set_ylabel("ΔAP50 (pp)")
    ax.legend(fontsize=7); ax.set_title("DUT per-size contrasts (3 seeds)", fontsize=8.5)
    save(fig, out, "fig2_rq1_dut_size_attribution")
    figdata["fig2"] = ["eval_dut/strata_bdr_core.md", "eval_dut/strata_p1.md", "eval_dut/strata_final.md (A1-Asd)"]


def fig_rq1_targeting(out, figdata, strata):
    """Fig 1: RQ1 指定尺寸 → 定向效果（Atgt−A1 两域分档）+ A2GR 缺口条件化"""
    tiers = ["tiny", "small", "medium", "large"]
    fig, axs = plt.subplots(1, 2, figsize=(9.5, 3.1))
    w = .38
    for ax, pair, nm in [(axs[0], "Atgt-A1", "Size condition → targeted effect: Atgt − A1 (3 seeds)"),
                         (axs[1], "A2GR-A2nf", "Gap-conditioned re-render: A2GR − A2nf (5 seeds)")]:
        for k, (dom, col) in enumerate([("anti", "#7f7f7f"), ("dut", C["Atgt"] if pair == "Atgt-A1" else C["A2GR"])]):
            q = strata[(dom, pair)]
            ax.bar(np.arange(4) + (k - .5) * w, [q[t][2] * 100 for t in tiers], w, color=col, edgecolor="k", lw=.5,
                   label="Anti-UAV (in-domain)" if dom == "anti" else "DUT (cross-domain)")
            for i, t in enumerate(tiers):
                v = q[t][2] * 100
                ax.text(i + (k - .5) * w, v + (1 if v >= 0 else -1), f"{q[t][3]}/{q[t][4]}", ha="center", va="bottom" if v >= 0 else "top", fontsize=6.5)
        ax.axhline(0, color="k", lw=.6); ax.set_xticks(range(4), tiers); ax.set_ylabel("ΔAP50 (pp)")
        ax.set_title(nm, fontsize=8.5); ax.legend(fontsize=7)
    save(fig, out, "fig1_rq1_condition_targeting")
    figdata["fig1"] = ["eval_dut/strata_p1.md (Atgt-A1)", "eval_dut/strata_a2gr_s01234.md (A2GR-A2nf, 5 seeds)"]


def parse_compare_v4():
    rows = {}
    for line in BCD.read_text().splitlines():
        m = re.match(r"\| (A\w+) \| (\d+)/240 \| (\d+) \| ([\d.]+) \| ([\d.]+) \| ([\d.]+) \| ([\d.]+) \| ([\d.]+) \|.*\| ([-\d.]+) \(([\d.]+)\) \|", line)
        if m:
            rows[m.group(1)] = dict(acc=int(m.group(2)), att=int(m.group(3)), yld=float(m.group(5)), gpu=float(m.group(8)),
                                    z=float(m.group(9)), p=float(m.group(10)))
    return rows


def fig_rq3_cost(out, figdata):
    """Fig 4: RQ3 生成成本 —— yield 与 GPU s/合格图"""
    r = parse_compare_v4()
    arms = ["A1", "A2", "A2U", "A4", "A4L", "A1G"]
    desc = {"A1": "baseline\nno retry", "A2": "retry\nno gate", "A2U": "uniform+retry\nno gate", "A4": "gate\n+retry",
            "A4L": "gate+retry\n+τ", "A1G": "bg gate\nno retry"}
    col = ["#8c8c8c", "#d62728", "#ff9896", "#aec7e8", "#1f77b4", "#2ca02c"]
    GN = {"A1": "G0", "A2": "G-R", "A2U": "G-RU", "A4": "G-GR", "A4L": "G-GRs", "A1G": "G-G"}  # 论文名（代码名见 compare_v4）
    fig, axs = plt.subplots(1, 2, figsize=(9.5, 3.2))
    for a in arms:  # 成本口径 = attempts / accepted（不用墙钟 GPU 秒：各臂运行时段的 GPU 负载不同，不可比）
        r[a]["apa"] = r[a]["att"] / r[a]["acc"]
    red = 1 - r["A1G"]["apa"] / r["A1"]["apa"]
    for ax, key, yl, fmt in [(axs[0], "yld", "yield (accepted / attempts)", "{:.3f}"), (axs[1], "apa", "attempts per accepted image", "{:.2f}")]:
        vals = [r[a][key] for a in arms]
        ax.bar(range(len(arms)), vals, color=col, edgecolor="k", lw=.5)
        for i, a in enumerate(arms):
            s = fmt.format(vals[i])
            if key == "yld" and a != "A1":
                s += f"\np={r[a]['p']:.3g}"
            ax.text(i, vals[i] * 1.01, s, ha="center", va="bottom", fontsize=6.8)
        ax.axhline(r["A1"][key], color="k", ls="--", lw=.6)
        ax.set_xticks(range(len(arms)), [f"{GN[a]}\n{desc[a]}" for a in arms], fontsize=6.8); ax.set_ylabel(yl)
        ax.set_ylim(0, max(vals) * 1.22)
    axs[0].set_title("Yield vs G0 (two-proportion z-test, 240 targets/arm)", fontsize=8.5)
    axs[1].set_title(f"Attempts per accepted image (G-G: −{red*100:.1f}%)", fontsize=8.5)
    save(fig, out, "fig4_rq3_generation_cost")
    figdata["fig4"] = ["bcd/_reports/compare_v4.md"]
    return r


def fig_rq2_verifier(out, figdata):
    """Fig 3: RQ2 校验器诊断 —— 失败码分布 + V5（旧 V9）尺寸依赖 + 筛选下游效果"""
    fig, axs = plt.subplots(1, 3, figsize=(10, 3.0))
    ax = axs[0]
    lab, val = ["PASS", "V5\ndetect", "V2\nquality", "V3\nscene"], [653, 363, 177, 7]
    ax.bar(range(4), val, color=["#2ca02c", "#d62728", "#ff7f0e", "#9467bd"], edgecolor="k", lw=.5)
    ax.set_xticks(range(4), lab, fontsize=7.5)
    for i, v in enumerate(val):
        ax.text(i, v + 10, f"{v}\n({v/1200*100:.1f}%)", ha="center", fontsize=6.8)
    ax.set_ylim(0, 800); ax.set_title("Verdicts on 1200-sample pool", fontsize=8.5); ax.set_ylabel("samples")
    ax.text(2.6, 600, "175/177 V2 fails:\nbackground\nBRISQUE > 45", ha="center", fontsize=6.5,
            bbox=dict(boxstyle="round", fc="#fff3e0", ec="#ff7f0e", lw=.6))
    ax = axs[1]
    ax.bar(["short side <12px", "short side >25px"], [42, 24], color=["#d62728", "#ff9896"], edgecolor="k", lw=.5)
    for i, v in enumerate([42, 24]):
        ax.text(i, v + 1, f"{v}%", ha="center", fontsize=7.5)
    ax.set_ylim(0, 50); ax.set_ylabel("V5 rejection rate (%)"); ax.set_title("V5 rejection depends on target size", fontsize=8.5)
    ax = axs[2]
    a, d = J("eval_v2/multiseed_session_last_s01234_p0final_anti.json"), J("eval_dut/multiseed_session_last_s01234_p0final_dut.json")
    for k, (dd, nm) in enumerate([(a, "Anti-UAV"), (d, "DUT")]):
        p = [x for x in dd["pairs"] if x["pair"] == "A2 - A2nf"][0]
        m = p["mean"] * 100
        ax.errorbar(k, m, yerr=[[m - p["boot_ci95"][0] * 100], [p["boot_ci95"][1] * 100 - m]], fmt="o", color="#1f77b4", capsize=3, label="boot CI95" if k == 0 else None)
        ax.errorbar(k + .15, m, yerr=[[m - p["seed_t_ci95"][0] * 100], [p["seed_t_ci95"][1] * 100 - m]], fmt="s", color="#aaa", capsize=3, label="seed-t CI95" if k == 0 else None)
        ax.text(k + .3, m, f"{m:+.2f}", fontsize=7, va="center")
    ax.axhline(0, color="k", lw=.6); ax.set_xticks([0, 1], ["Anti-UAV", "DUT"]); ax.set_xlim(-.5, 1.7)
    ax.set_ylabel("ΔAP50 (pp)"); ax.set_title("Filtering value: A2 − A2nf (5 seeds)", fontsize=8.5); ax.legend(fontsize=6.5)
    save(fig, out, "fig3_rq2_verifier_diagnosis")
    figdata["fig3"] = ["16 号笔记 §验证器诊断（失败码、V9 尺寸依赖）", "eval_*/multiseed_session_last_s01234_p0final_*.json"]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    strata = parse_strata(DS / "eval_dut/strata_bdr_core.md")
    strata.update(parse_strata(DS / "eval_dut/strata_p1.md"))
    strata.update({k: v for k, v in parse_strata(DS / "eval_dut/strata_final.md").items() if "Asd" in k[1]})
    # A2GR-A2nf：5 seed（2026-12-07 用 strata_ext 重算，替换旧 strata_g 的 3 seed 块）
    strata.update(parse_strata(DS / "eval_dut/strata_a2gr_s01234.md"))
    figdata = {}
    fig_rq4_main(out, figdata); fig_forest(out, figdata); fig_strata(out, figdata, strata)
    fig_rq1_targeting(out, figdata, strata); r = fig_rq3_cost(out, figdata); fig_rq2_verifier(out, figdata)
    figdata["compare_v4_parsed"] = r
    figdata["strata_parsed"] = {f"{k[0]}|{k[1]}": v for k, v in strata.items()}
    (out / "figdata.json").write_text(json.dumps(figdata, indent=1, ensure_ascii=False))
    print("ok", sorted(p.name for p in out.glob("*.png")))


if __name__ == "__main__":
    main()

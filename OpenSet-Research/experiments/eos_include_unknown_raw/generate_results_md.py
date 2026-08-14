#!/usr/bin/env python3
"""生成 experiments/results.md (新格式)"""
import json, os

SCENARIOS = {
    "include_ns2_raw":  "ns-2 known, zwy-5 unknown",
    "include_zwy5_raw": "zwy-5 known, ns-2 unknown",
}
TPRS = [0.95, 0.90, 0.85, 0.80]
METHODS = ["msp", "entropy", "energy"]
MODELS = ["CE", "EOS"]
OUT_BASE = "experiments/eos_include_unknown_raw"
OUTPUT = "experiments/results.md"

HEADER = """# Open Set 实验结果

## 实验设置

| 场景 | known 类 | unknown 类 |
|------|----------|------------|
| include_zwy5_raw | 12 类 + zwy-5 | ns-2 |

**per-type 说明**: "manual" 和 "pam" 指的是 unknown 测试数据的采集方式:
- `manual`: 手持录音设备采集的 unknown 样本 (近距离、高质量)
- `pam`: PAM 设备自动采集的 unknown 样本 (远距离、可能含环境噪声)

**注意**: 所有指标均为 **5 折交叉验证的均值 ± 标准差**。

**指标说明**:
- **AUROC**: Area Under the ROC Curve (threshold-independent)
- **AU_OSCR**: Open Set Classification Rate (AUROC variant with rejection)
- **FPR95**: False Positive Rate at 95% TPR (越小越好)
- **KRR**: Known Reject Rate (已知类被拒率)
- **URR**: Unknown Reject Rate (未知类拒识率)
- **known_acc_w/rej**: 已知类准确率 (含拒识)
- **manual AUROC**: unknown 中 manual 类型样本的 AUROC
- **pam AUROC**: unknown 中 PAM 类型样本的 AUROC
- **manual rej**: unknown 中 manual 类型样本的拒识率
- **pam rej**: unknown 中 PAM 类型样本的拒识率

---

"""

def fmt_val(v):
    """format a value to 4 decimal places"""
    return f"{v:.4f}"

def fmt_mean_std(summary, model, key):
    """get mean±std string from summary JSON"""
    r = summary.get("results", {}).get(model, {})
    if key in r:
        mean = r[key]["mean"]
        std = r[key]["std"]
        return f"{mean:.4f}±{std:.4f}"
    return "-"

def build_table(scenario, label):
    lines = []
    lines.append(f"### {label}\n")
    lines.append("| TPR | Method | AUROC | AU_OSCR | FPR95 | KRR | URR | known_acc_w/rej | manual AUROC | pam AUROC | manual rej | pam rej |")
    lines.append("|-----|--------|-------|---------|-------|-----|-----|-----------------|--------------|-----------|------------|---------|")

    for tpr in TPRS:
        sp = os.path.join(OUT_BASE, scenario, f"summary_tpr{tpr:.2f}.json")
        if not os.path.isfile(sp):
            lines.append(f"| {tpr:.2f} | — | 数据缺失 | | | | | | | | |")
            continue
        with open(sp) as f:
            summary = json.load(f)

        for model in MODELS:
            for method in METHODS:
                method_label = f"{model}_{method}"
                row = (
                    f"| {tpr:.2f} | {method_label:>12}"
                    f" | {fmt_mean_std(summary, model, f'{method}_AUROC')}"
                    f" | {fmt_mean_std(summary, model, f'{method}_AU_OSCR')}"
                    f" | {fmt_mean_std(summary, model, f'{method}_FPR95')}"
                    f" | {fmt_mean_std(summary, model, f'{method}_known_reject_rate')}"
                    f" | {fmt_mean_std(summary, model, f'{method}_unknown_reject_rate')}"
                    f" | {fmt_mean_std(summary, model, f'{method}_known_acc_with_reject')}"
                    f" | {fmt_mean_std(summary, model, f'{method}_manual_AUROC')}"
                    f" | {fmt_mean_std(summary, model, f'{method}_pam_AUROC')}"
                    f" | {fmt_mean_std(summary, model, f'{method}_manual_reject_rate')}"
                    f" | {fmt_mean_std(summary, model, f'{method}_pam_reject_rate')}"
                    f" |"
                )
                lines.append(row)

    lines.append("")
    return "\n".join(lines)

def main():
    sections = []
    sections.append(HEADER)

    sections.append(build_table("include_zwy5_raw", "include_zwy5_raw (zwy-5 known, ns-2 unknown)"))

    output = "\n".join(sections)

    out_path = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), OUTPUT)
    with open(out_path, 'w') as f:
        f.write(output)
    print(f"✅ 已生成: {out_path}")

if __name__ == '__main__':
    main()
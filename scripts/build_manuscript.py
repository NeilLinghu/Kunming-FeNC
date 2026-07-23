#!/usr/bin/env python3
"""Build the editable Chinese manuscript and publication figures from Stage 3 artifacts."""

from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.style import WD_STYLE_TYPE
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK, WD_LINE_SPACING
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor


ROOT = Path(__file__).resolve().parents[1]
RESULT_DIR = ROOT / "outputs" / "stage3_repeated_resampling"
MANUSCRIPT_DIR = ROOT / "manuscript"
FIGURE_DIR = MANUSCRIPT_DIR / "figures"
OUTPUT_DOCX = MANUSCRIPT_DIR / "Kunming_FeNC_ML_manuscript.docx"
BOOTSTRAP_SEED = 20260723
BOOTSTRAP_ITERATIONS = 10_000

MODEL_ORDER = ["XGB", "GBR", "KNR", "RFR", "ABR"]
MODEL_NAMES = {
    "XGB": "极端梯度提升回归",
    "GBR": "梯度提升回归",
    "KNR": "K近邻回归",
    "RFR": "随机森林回归",
    "ABR": "AdaBoost回归",
}
MODEL_COLORS = {
    "XGB": "#C0392B",
    "GBR": "#2874A6",
    "KNR": "#148F77",
    "RFR": "#7D3C98",
    "ABR": "#B9770E",
}


def set_run_font(run, latin: str = "Times New Roman", east_asia: str = "宋体", size: float = 10.5, bold: bool = False) -> None:
    run.font.name = latin
    run.font.size = Pt(size)
    run.font.bold = bold
    run._element.rPr.rFonts.set(qn("w:eastAsia"), east_asia)
    run._element.rPr.rFonts.set(qn("w:ascii"), latin)
    run._element.rPr.rFonts.set(qn("w:hAnsi"), latin)


def set_cell_shading(cell, fill: str) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = tc_pr.find(qn("w:shd"))
    if shd is None:
        shd = OxmlElement("w:shd")
        tc_pr.append(shd)
    shd.set(qn("w:fill"), fill)


def set_cell_text(cell, text: str, bold: bool = False, size: float = 9.0, align=WD_ALIGN_PARAGRAPH.CENTER) -> None:
    cell.text = ""
    paragraph = cell.paragraphs[0]
    paragraph.alignment = align
    paragraph.paragraph_format.space_after = Pt(0)
    paragraph.paragraph_format.line_spacing = 1.0
    run = paragraph.add_run(str(text))
    set_run_font(run, size=size, bold=bold)
    cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER


def set_table_borders(table) -> None:
    """Apply a journal-style three-line table border."""
    tbl_pr = table._tbl.tblPr
    old = tbl_pr.find(qn("w:tblBorders"))
    if old is not None:
        tbl_pr.remove(old)
    borders = OxmlElement("w:tblBorders")
    for edge, value, size in (
        ("top", "single", "12"),
        ("left", "nil", "0"),
        ("bottom", "single", "12"),
        ("right", "nil", "0"),
        ("insideH", "nil", "0"),
        ("insideV", "nil", "0"),
    ):
        element = OxmlElement(f"w:{edge}")
        element.set(qn("w:val"), value)
        element.set(qn("w:sz"), size)
        element.set(qn("w:color"), "000000")
        borders.append(element)
    tbl_pr.append(borders)

    header_bottom = OxmlElement("w:tcBorders")
    bottom = OxmlElement("w:bottom")
    bottom.set(qn("w:val"), "single")
    bottom.set(qn("w:sz"), "8")
    bottom.set(qn("w:color"), "000000")
    header_bottom.append(bottom)
    for cell in table.rows[0].cells:
        tc_pr = cell._tc.get_or_add_tcPr()
        tc_pr.append(header_bottom)


def configure_styles(document: Document) -> None:
    styles = document.styles
    normal = styles["Normal"]
    normal.font.name = "Times New Roman"
    normal.font.size = Pt(10.5)
    normal._element.rPr.rFonts.set(qn("w:eastAsia"), "宋体")
    normal.paragraph_format.first_line_indent = Cm(0.74)
    normal.paragraph_format.line_spacing_rule = WD_LINE_SPACING.ONE_POINT_FIVE
    normal.paragraph_format.space_after = Pt(0)
    normal.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY

    for name, size, east_asia in (
        ("Title", 18, "黑体"),
        ("Heading 1", 14, "黑体"),
        ("Heading 2", 12, "黑体"),
        ("Heading 3", 10.5, "黑体"),
    ):
        style = styles[name]
        style.font.name = "Times New Roman"
        style.font.size = Pt(size)
        style.font.bold = True
        style._element.rPr.rFonts.set(qn("w:eastAsia"), east_asia)
        style.paragraph_format.keep_with_next = True
        style.paragraph_format.space_before = Pt(10 if name != "Title" else 0)
        style.paragraph_format.space_after = Pt(6)
        style.paragraph_format.first_line_indent = Cm(0)

    if "Caption CN" not in styles:
        caption = styles.add_style("Caption CN", WD_STYLE_TYPE.PARAGRAPH)
    else:
        caption = styles["Caption CN"]
    caption.font.name = "Times New Roman"
    caption.font.size = Pt(9)
    caption._element.rPr.rFonts.set(qn("w:eastAsia"), "宋体")
    caption.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
    caption.paragraph_format.first_line_indent = Cm(0)
    caption.paragraph_format.space_before = Pt(3)
    caption.paragraph_format.space_after = Pt(6)
    caption.paragraph_format.keep_with_next = True

    if "Abstract CN" not in styles:
        abstract = styles.add_style("Abstract CN", WD_STYLE_TYPE.PARAGRAPH)
    else:
        abstract = styles["Abstract CN"]
    abstract.font.name = "Times New Roman"
    abstract.font.size = Pt(10)
    abstract._element.rPr.rFonts.set(qn("w:eastAsia"), "宋体")
    abstract.paragraph_format.line_spacing = 1.15
    abstract.paragraph_format.first_line_indent = Cm(0)
    abstract.paragraph_format.space_after = Pt(4)
    abstract.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY


def add_page_number(paragraph) -> None:
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = paragraph.add_run("第 ")
    set_run_font(run, size=9)
    fld_char1 = OxmlElement("w:fldChar")
    fld_char1.set(qn("w:fldCharType"), "begin")
    instr_text = OxmlElement("w:instrText")
    instr_text.set(qn("xml:space"), "preserve")
    instr_text.text = " PAGE "
    fld_char2 = OxmlElement("w:fldChar")
    fld_char2.set(qn("w:fldCharType"), "end")
    run._r.extend([fld_char1, instr_text, fld_char2])
    run2 = paragraph.add_run(" 页")
    set_run_font(run2, size=9)


def add_paragraph(document: Document, text: str, *, bold_prefix: str | None = None, style: str | None = None) -> None:
    paragraph = document.add_paragraph(style=style)
    if bold_prefix and text.startswith(bold_prefix):
        prefix = paragraph.add_run(bold_prefix)
        set_run_font(prefix, bold=True)
        body = paragraph.add_run(text[len(bold_prefix) :])
        set_run_font(body)
    else:
        run = paragraph.add_run(text)
        set_run_font(run, size=10 if style == "Abstract CN" else 10.5)


def add_note(document: Document, text: str) -> None:
    paragraph = document.add_paragraph()
    paragraph.paragraph_format.first_line_indent = Cm(0)
    paragraph.paragraph_format.line_spacing = 1.0
    run = paragraph.add_run("注：" + text)
    set_run_font(run, size=9)


def add_caption(document: Document, text: str) -> None:
    paragraph = document.add_paragraph(style="Caption CN")
    run = paragraph.add_run(text)
    set_run_font(run, size=9)


def add_equation(document: Document, equation: str) -> None:
    paragraph = document.add_paragraph()
    paragraph.paragraph_format.first_line_indent = Cm(0)
    paragraph.paragraph_format.space_before = Pt(3)
    paragraph.paragraph_format.space_after = Pt(3)
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = paragraph.add_run(equation)
    set_run_font(run, size=10.5)


def add_table(document: Document, headers: list[str], rows: list[list[str]], widths: list[float] | None = None) -> None:
    table = document.add_table(rows=1, cols=len(headers))
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False
    for idx, header in enumerate(headers):
        set_cell_text(table.rows[0].cells[idx], header, bold=True)
        if widths:
            table.rows[0].cells[idx].width = Cm(widths[idx])
    for row in rows:
        cells = table.add_row().cells
        for idx, value in enumerate(row):
            align = WD_ALIGN_PARAGRAPH.LEFT if idx == 0 else WD_ALIGN_PARAGRAPH.CENTER
            set_cell_text(cells[idx], value, align=align)
            if widths:
                cells[idx].width = Cm(widths[idx])
    set_table_borders(table)


def metric_triplet(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[float, float, float]:
    errors = y_true - y_pred
    rmse = float(np.sqrt(np.mean(errors**2)))
    denominator = float(np.sum((y_true - y_true.mean()) ** 2))
    r2 = float(1.0 - np.sum(errors**2) / denominator) if denominator > 0 else math.nan
    mae = float(np.mean(np.abs(errors)))
    return rmse, r2, mae


def bootstrap_intervals(predictions: pd.DataFrame) -> tuple[dict[str, dict[str, tuple[float, float]]], tuple[float, float, float], float]:
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    intervals: dict[str, dict[str, tuple[float, float]]] = {}
    for model in MODEL_ORDER:
        subset = predictions[predictions["model"] == model].sort_values("row_index_zero_based")
        y_true = subset["eta_ORR_true_V"].to_numpy(float)
        y_pred = subset["eta_ORR_crossfit_mean_predicted_V"].to_numpy(float)
        indices = rng.integers(0, len(y_true), size=(BOOTSTRAP_ITERATIONS, len(y_true)))
        values = np.asarray([metric_triplet(y_true[index], y_pred[index]) for index in indices])
        intervals[model] = {
            "rmse": tuple(np.quantile(values[:, 0], [0.025, 0.975])),
            "r2": tuple(np.quantile(values[:, 1], [0.025, 0.975])),
            "mae": tuple(np.quantile(values[:, 2], [0.025, 0.975])),
        }

    xgb = predictions[predictions["model"] == "XGB"].sort_values("row_index_zero_based")
    gbr = predictions[predictions["model"] == "GBR"].sort_values("row_index_zero_based")
    y_true = xgb["eta_ORR_true_V"].to_numpy(float)
    xgb_pred = xgb["eta_ORR_crossfit_mean_predicted_V"].to_numpy(float)
    gbr_pred = gbr["eta_ORR_crossfit_mean_predicted_V"].to_numpy(float)
    indices = rng.integers(0, len(y_true), size=(BOOTSTRAP_ITERATIONS, len(y_true)))
    differences = np.asarray(
        [metric_triplet(y_true[index], xgb_pred[index])[0] - metric_triplet(y_true[index], gbr_pred[index])[0] for index in indices]
    )
    difference_ci = tuple(np.quantile(differences, [0.025, 0.5, 0.975]))
    probability_xgb_lower = float(np.mean(differences < 0))
    return intervals, difference_ci, probability_xgb_lower


def configure_matplotlib() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Noto Sans CJK SC", "Microsoft YaHei", "DejaVu Sans"],
            "axes.unicode_minus": False,
            "font.size": 9,
            "axes.linewidth": 0.8,
            "savefig.dpi": 600,
        }
    )


def save_figure(fig, filename: str) -> Path:
    path = FIGURE_DIR / filename
    fig.savefig(path, dpi=600, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


def build_figures(metrics: pd.DataFrame, predictions: pd.DataFrame) -> dict[str, Path]:
    configure_matplotlib()
    figures: dict[str, Path] = {}

    fig, ax = plt.subplots(figsize=(9.0, 3.2))
    ax.axis("off")
    boxes = [
        (0.01, "28 systems\n8 descriptors"),
        (0.21, "Outer CV\n5 folds × 4 repeats"),
        (0.41, "Inner CV\n3 folds × 2 repeats"),
        (0.61, "Top-5 ensemble\ntraining data only"),
        (0.81, "Strict OOF means\nRMSE · R² · MAE"),
    ]
    for x, text in boxes:
        color = "#FDEDEC" if x == 0.81 else "#EBF5FB"
        ax.add_patch(plt.Rectangle((x, 0.30), 0.17, 0.42, facecolor=color, edgecolor="#2C3E50", linewidth=1.1))
        ax.text(x + 0.085, 0.51, text, ha="center", va="center", fontsize=9.5)
    for x in (0.18, 0.38, 0.58, 0.78):
        ax.annotate("", xy=(x + 0.025, 0.51), xytext=(x, 0.51), arrowprops={"arrowstyle": "->", "lw": 1.3, "color": "#2C3E50"})
    ax.text(0.50, 0.88, "Balanced repeated nested cross-validation", ha="center", va="center", weight="bold", fontsize=11)
    ax.text(0.50, 0.12, "Every system is held out exactly four times; no outer-test information enters model selection.", ha="center", va="center", fontsize=8.5, color="#555555")
    figures["workflow"] = save_figure(fig, "figure1_workflow.png")

    ordered = metrics.set_index("model").loc[MODEL_ORDER].reset_index()
    colors = [MODEL_COLORS[model] for model in MODEL_ORDER]
    fig, axes = plt.subplots(1, 2, figsize=(8.8, 3.8))
    bars = axes[0].bar(ordered["model"], ordered["crossfit_rmse"], color=colors, edgecolor="black", linewidth=0.5)
    axes[0].set_ylabel("Cross-fitted RMSE (V)")
    axes[0].set_ylim(0, 0.22)
    axes[0].set_title("(a) Prediction error (lower is better)")
    for bar, value in zip(bars, ordered["crossfit_rmse"]):
        axes[0].text(bar.get_x() + bar.get_width() / 2, value + 0.004, f"{value:.3f}", ha="center", va="bottom", fontsize=8)
    bars = axes[1].bar(ordered["model"], ordered["crossfit_r2"], color=colors, edgecolor="black", linewidth=0.5)
    axes[1].axhline(0, color="black", linewidth=0.8)
    axes[1].set_ylabel("Cross-fitted R²")
    axes[1].set_ylim(-0.03, 0.23)
    axes[1].set_title("(b) Explained variance (higher is better)")
    for bar, value in zip(bars, ordered["crossfit_r2"]):
        axes[1].text(bar.get_x() + bar.get_width() / 2, value + 0.008, f"{value:.3f}", ha="center", va="bottom", fontsize=8)
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color="#DDDDDD", linewidth=0.6, alpha=0.7)
        ax.set_axisbelow(True)
    fig.tight_layout(w_pad=2.4)
    figures["comparison"] = save_figure(fig, "figure2_model_comparison.png")

    xgb = predictions[predictions["model"] == "XGB"].copy().sort_values("eta_ORR_true_V")
    x = xgb["eta_ORR_true_V"].to_numpy(float)
    y = xgb["eta_ORR_crossfit_mean_predicted_V"].to_numpy(float)
    yerr = xgb["eta_ORR_crossfit_prediction_std_V"].to_numpy(float)
    fig, ax = plt.subplots(figsize=(5.5, 5.0))
    ax.errorbar(x, y, yerr=yerr, fmt="o", ms=5.5, color=MODEL_COLORS["XGB"], ecolor="#AAB7B8", elinewidth=1, capsize=2, alpha=0.92)
    low = min(x.min(), y.min()) - 0.05
    high = max(x.max(), y.max()) + 0.05
    ax.plot([low, high], [low, high], linestyle="--", color="#2C3E50", linewidth=1, label="Ideal: predicted = observed")
    largest = xgb.assign(abs_residual=xgb["residual_true_minus_crossfit_predicted_V"].abs()).nlargest(5, "abs_residual")
    for _, row in largest.iterrows():
        ax.annotate(row["System"], (row["eta_ORR_true_V"], row["eta_ORR_crossfit_mean_predicted_V"]), xytext=(4, 4), textcoords="offset points", fontsize=7.5)
    ax.set_xlim(low, high)
    ax.set_ylim(low, high)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("Observed ORR overpotential (V)")
    ax.set_ylabel("Repeated OOF mean prediction (V)")
    ax.set_title("XGB strictly out-of-fold predictions")
    ax.text(0.04, 0.95, "RMSE = 0.176 V\nR² = 0.189\nMAE = 0.129 V", transform=ax.transAxes, va="top", fontsize=9, bbox={"boxstyle": "round,pad=0.35", "facecolor": "white", "edgecolor": "#BBBBBB"})
    ax.legend(loc="lower right", frameon=False, fontsize=8)
    ax.grid(color="#E5E7E9", linewidth=0.6)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    figures["xgb_prediction"] = save_figure(fig, "figure3_xgb_oof_predictions.png")
    return figures


def add_title_block(document: Document) -> None:
    title = document.add_paragraph()
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    title.paragraph_format.space_after = Pt(8)
    run = title.add_run("基于平衡重复嵌套交叉验证的双层 Fe–N–C\n氧还原过电位机器学习预测")
    set_run_font(run, east_asia="黑体", size=18, bold=True)

    author = document.add_paragraph()
    author.alignment = WD_ALIGN_PARAGRAPH.CENTER
    author.paragraph_format.first_line_indent = Cm(0)
    author.paragraph_format.space_after = Pt(3)
    run = author.add_run("【作者姓名待补充】")
    set_run_font(run, east_asia="楷体", size=11, bold=True)

    affiliation = document.add_paragraph()
    affiliation.alignment = WD_ALIGN_PARAGRAPH.CENTER
    affiliation.paragraph_format.first_line_indent = Cm(0)
    affiliation.paragraph_format.space_after = Pt(8)
    run = affiliation.add_run("（【单位、城市、邮编待补充】）")
    set_run_font(run, east_asia="宋体", size=10)


def add_abstracts(document: Document) -> None:
    chinese = (
        "【摘要】目的：在仅含28个双层Fe–N–C体系的小样本条件下，建立避免训练—测试信息泄漏、测试覆盖均衡且可复核的氧还原反应（ORR）过电位回归流程，并比较五类常用机器学习算法。"
        "方法：选取8个几何、原子与局域电子结构描述符，比较极端梯度提升回归（XGB）、梯度提升回归（GBR）、AdaBoost回归（ABR）、K近邻回归（KNR）和随机森林回归（RFR）。外层采用5折、4次重复交叉验证，使每个体系恰好被留出4次；内层仅在外层训练数据上实施3折、2次重复随机搜索，并对内层RMSE最优的5组候选进行集成。主指标由每个体系4次严格样本外预测的均值计算。"
        "结果：XGB取得最低RMSE（0.176 V）和最高R²（0.189），MAE为0.129 V，相对外层训练均值基线的RMSE降低24.5%；其数值表现优于GBR（RMSE=0.182 V，R²=0.134）和KNR（RMSE=0.183 V，R²=0.119）。然而，基于固定交叉拟合预测的描述性bootstrap显示XGB的R²区间跨越0，且XGB与GBR的RMSE差值区间包含0。单个外层测试折仅含5–6个样本，四种模型的逐折平均R²仍为负。"
        "结论：XGB是当前数据与协议下的最佳数值模型，但尚无证据证明其统计上显著优于GBR或能够可靠外推至未知化学空间。进一步提高预测力需扩充样本，并引入金属—金属ICOHP、电场强度及自然二聚体距离等具有明确机理意义的描述符。"
    )
    add_paragraph(document, chinese, style="Abstract CN")
    add_paragraph(document, "【关键词】Fe–N–C；氧还原反应；过电位；XGBoost；嵌套交叉验证；小样本学习", style="Abstract CN")

    title = document.add_paragraph()
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    title.paragraph_format.first_line_indent = Cm(0)
    title.paragraph_format.space_before = Pt(8)
    title.paragraph_format.space_after = Pt(4)
    run = title.add_run("Machine-Learning Prediction of ORR Overpotential for Bilayer Fe–N–C Catalysts Using Balanced Repeated Nested Cross-Validation")
    set_run_font(run, size=13, bold=True)
    english = (
        "Abstract: A leakage-controlled and auditable regression workflow was developed for predicting oxygen reduction reaction (ORR) overpotential from a small data set of 28 bilayer Fe–N–C systems. Eight geometric, atomic, and local electronic descriptors were evaluated with extreme gradient boosting (XGB), gradient boosting (GBR), AdaBoost (ABR), k-nearest-neighbor regression (KNR), and random forest regression (RFR). A 5-fold outer cross-validation repeated four times ensured that every system was held out exactly four times. Hyperparameter search and top-five candidate ensembling were confined to repeated inner cross-validation. Primary metrics were calculated from the mean of four strictly out-of-fold predictions for each system. XGB achieved the lowest RMSE (0.176 V) and the highest R² (0.189), with an MAE of 0.129 V and a 24.5% RMSE improvement over the outer-training-mean baseline. The numerical margin over GBR was small and its descriptive bootstrap interval crossed zero. XGB is therefore the numerically best model under the present protocol, but not demonstrably superior in a statistical or extrapolative sense. Larger data sets and mechanistic descriptors, including metal–metal ICOHP, electric-field strength, and natural dimer distance, are required for confirmatory modeling."
    )
    add_paragraph(document, english, style="Abstract CN")
    add_paragraph(document, "Keywords: Fe–N–C; oxygen reduction reaction; overpotential; XGBoost; nested cross-validation; small-sample learning", style="Abstract CN")


def add_main_text(
    document: Document,
    metrics: pd.DataFrame,
    predictions: pd.DataFrame,
    metadata: dict,
    intervals: dict[str, dict[str, tuple[float, float]]],
    difference_ci: tuple[float, float, float],
    probability_xgb_lower: float,
    figures: dict[str, Path],
) -> None:
    document.add_heading("1 引言", level=1)
    add_paragraph(document, "氧还原反应是燃料电池和金属—空气电池阴极过程的核心反应，其多电子转移路径和吸附中间体耦合使反应动力学迟缓，通常需要高活性催化剂降低过电位[1–3]。铂基催化剂具有较高活性，但成本和资源约束推动了非贵金属M–N–C单原子催化剂的发展。Fe–N–C体系兼具成本与性能优势，但传统单层FeN₄模型的理论活性与实验观测之间仍可能存在明显偏差，限制了基于计算的理性筛选[1,4]。")
    add_paragraph(document, "近期研究提出，面对面堆叠的双层金属—金属耦合（metal–metal coupling, MMC）构型可能是影响Fe–N–C活性的关键结构单元[1]。该工作在单层与MMC混合体系中发现，耦合后金属间距、自然二聚体距离、金属—金属积分晶体轨道哈密顿布居（ICOHP）以及界面电场强度与ORR活性密切相关；其中，较短的耦合后金属间距可作为几何“门控”条件，而电子结构描述符反映耦合强度及其对吸附能的调控[1]。这提示机器学习模型的有效性不仅依赖算法，也取决于描述符能否承载真实的物理信号。")
    add_paragraph(document, "小样本材料数据的模型评价容易受到划分偶然性、超参数选择偏差以及测试样本覆盖不均的影响。若使用同一批测试结果反复选择特征、随机种子或算法，所得性能会产生乐观偏差。嵌套交叉验证将模型选择与外层泛化评价分离，是缓解该问题的重要方法[10–11]；重复且平衡的外层划分还能降低个别体系被过度或不足评价的风险。")
    add_paragraph(document, "本研究以28个双层Fe–N–C体系为对象，建立平衡重复嵌套交叉验证流程，系统比较XGB、GBR、ABR、KNR和RFR。研究目标包括：（1）确保超参数选择严格限定于训练数据；（2）使每个体系获得等量严格样本外预测；（3）在统一口径下识别最佳数值模型；（4）结合描述性不确定性和文献机理讨论模型结论的适用边界。")

    document.add_heading("2 数据与方法", level=1)
    document.add_heading("2.1 数据来源与质量控制", level=2)
    add_paragraph(document, "数据来自建模工作簿Features.xlsx，并与原始工作簿data/Pristine-cor.xlsx的Features工作表逐项核对。目标列名称归一化后，28行、15列数据完全一致。28个体系标识均唯一，无整行重复、缺失值或数值转换失败；未删除任何体系，FeDBL作为一个独立体系保留。目标变量为ORR过电位η_ORR，单位为V，数值越低表示理论活性越高。样本均值为0.543 V，标准差为0.199 V，范围为0.291–1.057 V。")
    add_paragraph(document, "依据物理相关性和现有数据完整性，从15列中选择8个描述符作为模型输入（表1）。电子亲合能列包含5个精确零值；在缺乏证据证明其为缺失值的情况下，本研究保留原值，未实施填补。单变量Pearson相关系数的绝对值均不超过0.280，说明目标与单一描述符之间不存在强线性关系，使用非线性模型具有合理性。")
    add_caption(document, "表1  入模描述符及数据范围")
    descriptor_rows = [
        ["底层金属原子半径 R", "原子", "125–182", "长度†"],
        ["双层金属原子间距 d(M–M)", "几何", "213.100–351.804", "长度†"],
        ["底层金属原子电负性 χ", "原子", "1.22–2.54", "无量纲"],
        ["底层金属原子 d 电子数 N_d", "原子", "1–10", "个"],
        ["底层金属原子第一电离能 I(E)", "原子", "6.220–10.438", "eV"],
        ["底层金属原子电子亲合能 EA", "原子", "0–2.309", "eV"],
        ["表层 Fe 原子 d 带中心", "电子结构", "−2.239–−0.217", "eV"],
        ["表层 Fe–N 平均键长 d(Fe–N)", "几何", "188.318–191.447", "长度†"],
    ]
    add_table(document, ["描述符", "类别", "范围", "单位"], descriptor_rows, [7.0, 2.5, 3.4, 2.2])
    add_note(document, "†原始工作簿列名未显式标明长度单位；结合数值范围，推测采用pm。投稿前应由原始计算记录确认，不应仅凭数值推断。")

    document.add_heading("2.2 回归算法", level=2)
    add_paragraph(document, "比较五种具有不同归纳偏置的回归算法。GBR以逐步拟合损失函数负梯度的方式构建加法树模型[5]；ABR根据样本预测误差调整后续弱学习器权重[6]；XGB在梯度提升框架中引入二阶近似、正则化与高效树搜索[7]；KNR根据特征空间邻域进行局部预测，其距离计算对量纲敏感[8]；RFR通过自助抽样和随机特征子集构建去相关决策树集成[9]。KNR的StandardScaler被放置在Pipeline内部，使均值和标准差只由相应训练折估计；树模型不做标准化。")
    add_caption(document, "表2  五种回归算法及其建模作用")
    model_rows = [
        ["XGB", "XGBoostRegressor", "正则化梯度提升树", "小样本非线性与交互"],
        ["GBR", "GradientBoostingRegressor", "经典梯度提升树", "与XGB形成稳健对照"],
        ["ABR", "AdaBoostRegressor", "误差重加权提升", "检验自适应提升策略"],
        ["KNR", "KNeighborsRegressor", "局部邻域平均", "无参数局部结构对照"],
        ["RFR", "RandomForestRegressor", "自助抽样树集成", "方差抑制与非线性对照"],
    ]
    add_table(document, ["缩写", "实现", "核心机制", "比较意义"], model_rows, [2.0, 5.0, 4.2, 4.0])

    document.add_heading("2.3 平衡重复嵌套交叉验证", level=2)
    add_paragraph(document, "外层采用RepeatedKFold：5折交叉验证重复4次，共20个外层划分。每次重复中，每个体系恰好进入测试集一次，因此每个体系总计产生4次严格样本外预测。外层训练集包含22或23个体系，测试集包含5或6个体系。随机状态固定为20260725，以保证结果可重现。")
    add_paragraph(document, "每个外层划分内，对每种模型独立执行内层3折、2次重复交叉验证。随机搜索抽取30组超参数，以内层验证RMSE由低到高排序；排名前5的候选在完整外层训练集上重新拟合，并对外层测试集预测取平均。该超参数集成仅依赖内层训练与验证结果，不使用外层测试标签。随机搜索较网格搜索能够在相同预算下更有效探索高维超参数空间[12]。完整流程见图1。")
    document.add_picture(str(figures["workflow"]), width=Cm(16.0))
    add_caption(document, "图1  平衡重复嵌套交叉验证流程。OOF表示严格样本外预测。")

    document.add_heading("2.4 评价指标与统计口径", level=2)
    add_paragraph(document, "对每个体系，将4次严格样本外预测取平均，随后在28个等权体系上一次性计算RMSE、R²和MAE。该“按体系聚合”的口径避免测试次数不均造成的隐含加权。指标定义如下：")
    add_equation(document, "RMSE = √[(1/n) Σᵢ₌₁ⁿ (yᵢ − ŷᵢ)²]                                           （1）")
    add_equation(document, "R² = 1 − [Σᵢ₌₁ⁿ (yᵢ − ŷᵢ)² / Σᵢ₌₁ⁿ (yᵢ − ȳ)²]                              （2）")
    add_equation(document, "MAE = (1/n) Σᵢ₌₁ⁿ |yᵢ − ŷᵢ|                                                （3）")
    add_paragraph(document, "基线预测为每次外层训练集的目标均值，而非外层测试集均值。RMSE skill定义为1−RMSE_model/RMSE_baseline，正值表示优于基线。另报告20个外层折的指标均值和标准差，用于描述划分敏感性，但不把彼此相关的重复折视为独立重复实验。")
    add_paragraph(document, f"为描述固定交叉拟合预测对体系抽样的敏感性，采用以体系为单位的非参数bootstrap（{BOOTSTRAP_ITERATIONS:,}次，随机种子{BOOTSTRAP_SEED}）计算百分位区间。该区间以已得到的OOF预测为条件，未重复完整调参与训练过程，因此只作为描述性不确定性，不是模型泛化误差的完整置信区间。")

    document.add_heading("2.5 软件与可复现性", level=2)
    packages = metadata["packages"]
    add_paragraph(document, f"完整训练在macOS arm64、Python 3.13.9环境完成，主要软件版本为NumPy {packages['numpy']}、pandas {packages['pandas']}、SciPy {packages['scipy']}、scikit-learn {packages['scikit_learn']}、XGBoost {packages['xgboost']}和Matplotlib {packages['matplotlib']}。数据散列、划分索引、逐样本预测、超参数、汇总指标和图件均保存在项目目录；11项自动化测试覆盖源数据一致性、训练—测试索引分离、覆盖平衡、指标复算、确定性散列和图件导出。scikit-learn用于统一实现模型选择和评价流程[13]。")

    document.add_heading("3 结果", level=1)
    document.add_heading("3.1 五模型总体性能", level=2)
    ordered = metrics.set_index("model").loc[MODEL_ORDER]
    rows = []
    for model in MODEL_ORDER:
        row = ordered.loc[model]
        rows.append(
            [
                model,
                f"{row['crossfit_rmse']:.3f}",
                f"{row['crossfit_r2']:.3f}",
                f"{row['crossfit_mae']:.3f}",
                f"{row['crossfit_rmse_skill_vs_train_mean'] * 100:.1f}%",
                f"{row['r2_mean']:.3f} ± {row['r2_std']:.3f}",
            ]
        )
    add_caption(document, "表3  五种模型的重复交叉拟合性能")
    add_table(document, ["模型", "RMSE/V", "R²", "MAE/V", "RMSE skill", "逐折R²（均值±标准差）"], rows, [1.8, 2.2, 1.8, 2.2, 2.6, 4.6])
    add_note(document, "主RMSE、R²和MAE基于28个体系各自4次严格OOF预测的均值；逐折R²仅反映5–6个测试样本小折的划分敏感性。")
    add_paragraph(document, "XGB在主要排名指标RMSE上位列第一（0.176 V），并取得最高R²（0.189）；GBR和KNR紧随其后，RMSE分别为0.182和0.183 V。RFR与ABR的R²接近0，说明在当前特征和样本量下，其总体预测仅略优于常数均值基线。五种模型的RMSE skill均为正，表明其样本外预测误差均低于相应的外层训练均值基线。模型比较见图2。")
    document.add_picture(str(figures["comparison"]), width=Cm(15.8))
    add_caption(document, "图2  五模型主要交叉拟合指标比较。（a）RMSE；（b）R²。每个柱值由28个体系的重复OOF均值计算。")

    document.add_heading("3.2 最佳数值模型XGB", level=2)
    xgb_ci = intervals["XGB"]
    add_paragraph(document, f"XGB的RMSE、R²和MAE分别为0.176 V、0.189和0.129 V，相对训练均值基线的RMSE改善为24.5%。固定OOF预测的描述性bootstrap区间分别为RMSE {xgb_ci['rmse'][0]:.3f}–{xgb_ci['rmse'][1]:.3f} V、R² {xgb_ci['r2'][0]:.3f}–{xgb_ci['r2'][1]:.3f}、MAE {xgb_ci['mae'][0]:.3f}–{xgb_ci['mae'][1]:.3f} V。R²区间跨越0，反映n=28时指标仍具有较高抽样不确定性。")
    add_paragraph(document, f"XGB与GBR的点估计RMSE相差−0.006 V（XGB更低）。体系bootstrap中，RMSE差值（XGB−GBR）的2.5%、50%和97.5%分位数分别为{difference_ci[0]:.3f}、{difference_ci[1]:.3f}和{difference_ci[2]:.3f} V；XGB误差较低的重抽样比例为{probability_xgb_lower * 100:.1f}%。区间包含0，故只能称XGB为“最佳数值模型”，不能据此宣称其统计上显著优于GBR。")
    add_paragraph(document, "XGB的样本外预测总体呈现向总体均值收缩的趋势（图3）。对过电位较高的Re–Fe、W–Fe和Mo–Fe存在不同程度低估，对过电位较低的Ru–Fe、Nb–Fe和Ti–Fe则有高估。其中Re–Fe的实测/计算标签为1.057 V，而交叉拟合预测为0.498 V，是最大绝对残差。极端体系误差提示现有8个描述符尚不足以完整表征影响ORR活性的电子耦合机制。")
    document.add_picture(str(figures["xgb_prediction"]), width=Cm(13.5))
    add_caption(document, "图3  XGB对28个体系的严格样本外预测。误差棒为同一体系4次OOF预测的标准差，虚线表示理想预测。标注绝对残差最大的5个体系。")

    document.add_heading("3.3 小测试折R²的解释", level=2)
    add_paragraph(document, "尽管五种模型在按体系聚合后的主R²均为正，GBR、KNR、RFR和ABR的逐折平均R²仍为负，只有XGB为0.034。该现象并不矛盾：单个测试折仅有5–6个体系，折内目标方差易被单个极端值显著改变；R²的分母随测试折变化，因而不同小折R²的算术平均不等于把所有严格样本外预测汇总后计算的R²[15]。本研究将逐折R²保留为敏感性诊断，同时以每个体系等权的重复OOF均值指标作为主比较依据。")

    document.add_heading("4 讨论", level=1)
    document.add_heading("4.1 XGB数值领先的可能原因", level=2)
    add_paragraph(document, "XGB能够通过树的分裂结构表示非线性阈值和特征交互，并以正则化约束树复杂度，这与金属原子性质、层间距离和局域电子结构共同影响ORR过电位的情形相匹配。相较之下，KNR依赖局部邻域，在28个样本和8维特征下容易受到距离集中与邻域稀疏影响；RFR虽能拟合非线性，但其平均化机制可能对极端体系产生更明显的均值收缩；ABR对难预测样本持续重加权，在极小样本下可能放大个别体系对拟合过程的影响。上述解释是基于算法机制和误差模式的推断，尚不能替代独立数据验证。")

    document.add_heading("4.2 与金属—金属耦合机理的联系", level=2)
    add_paragraph(document, "参考研究在更广泛的单层与MMC体系中指出，耦合后D–MM、自然二聚体距离DD–MM、金属—金属ICOHP（I–MM）和界面电场（EF–MM）能够从几何与电子层面刻画耦合强度[1]。当前数据包含双层金属间距以及原子半径、电负性、d电子数、第一电离能、电子亲合能、Fe d带中心和Fe–N键长等代理变量，但缺少I–MM、EF–MM和DD–MM。因此，模型只能从间接代理学习耦合—活性映射。算法调优可降低估计方差，却不能重建数据中不存在的物理信号。")
    add_paragraph(document, "值得注意的是，参考文献在其数据和重采样协议下报告GBR表现最佳[1]，而本研究中XGB数值排名第一。两者并非直接冲突：描述符集合、样本构成、外层测试规模、调参预算和性能汇总口径均不同。该差异进一步说明“最佳算法”依赖具体数据生成过程，不应脱离验证协议作普遍化判断。")

    document.add_heading("4.3 研究局限", level=2)
    add_paragraph(document, "第一，样本量仅28，且化学空间主要由一组底层金属变化构成；来自相似构型的体系不等同于独立、同分布的广泛材料样本。第二，本研究在旧评估结果已经可见后重新开发验证协议，属于探索性方法重构，而非冻结方案后的全新盲测。第三，bootstrap区间只对固定OOF预测进行体系重抽样，未覆盖重新划分、调参和训练的全部不确定性。第四，当前未进行SHAP解释，也未在全体28个样本上拟合并宣称可部署的“最终模型”；这是为了避免以同一数据同时承担模型选择、性能证明和解释验证。第五，电子亲合能中的5个零值和长度单位需由原始计算记录进一步确认。")

    document.add_heading("4.4 后续工作建议", level=2)
    add_paragraph(document, "后续研究应首先冻结当前协议，并优先增加具有代表性的新体系，作为真正未见的确认性测试集。描述符方面，建议补充I–MM、EF–MM、DD–MM及与吸附中间体有关但不直接参与η_ORR标签计算的独立电子结构信息；若候选特征由ORR各步自由能直接构造，应先审查其与标签计算公式的关系，防止目标泄漏。在样本规模扩大后，可采用外层重复嵌套交叉验证比较特征增量，并报告配对误差差值和校准情况。只有在模型与协议冻结后，才适合在完整开发数据上重拟合用于前瞻筛选的最终模型。")

    document.add_heading("5 结论", level=1)
    add_paragraph(document, "本研究建立了面向28个双层Fe–N–C体系的平衡重复嵌套交叉验证流程，使每个体系获得4次严格样本外预测，并将所有预处理和超参数选择限制在训练数据内部。五种模型均优于外层训练均值基线，其中XGB取得最低RMSE（0.176 V）、最高R²（0.189）和24.5%的RMSE基线改善，是当前数据与协议下的最佳数值模型。")
    add_paragraph(document, "然而，XGB相对GBR仅领先0.006 V，描述性bootstrap差值区间跨越0，且极端体系仍存在明显均值收缩误差。因此，现有结果支持“XGB优先作为后续模型候选”，但不支持“XGB统计显著优越”或“模型已具备未知化学空间可靠筛选能力”的结论。扩大独立样本并加入ICOHP、电场和自然二聚体距离等机理描述符，是提高预测力和实现确认性验证的关键。")

    document.add_heading("数据与代码可获得性", level=1)
    add_paragraph(document, "建模工作簿、源数据核对文件、训练脚本、环境锁定文件、外层划分、逐样本OOF预测、超参数、汇总指标、图件及自动化测试均保存在Kunming-FeNC项目目录。投稿或共享数据前，应确认原始计算数据及参考文献附件的授权范围。")

    document.add_heading("作者贡献", level=1)
    add_paragraph(document, "【待补充：按CRediT规范填写概念设计、方法学、软件、验证、数据整理、可视化、初稿撰写、审阅与编辑、监督和经费获取。】")

    document.add_heading("利益冲突", level=1)
    add_paragraph(document, "【待作者确认】作者声明不存在可能影响本文工作的利益冲突。")

    document.add_heading("基金项目", level=1)
    add_paragraph(document, "【基金名称及项目编号待补充；无基金时删除本节。】")

    document.add_heading("参考文献", level=1)
    references = [
        "[1] XU L, WANG J, YAO H, et al. Strength of interlayer metal–metal coupling as key active site configuration and atomic descriptor for single-atom catalysts[J]. Journal of the American Chemical Society, 2026. DOI:10.1021/jacs.6c04989.",
        "[2] KULKARNI A, SIAHROSTAMI S, PATEL A, et al. Understanding catalytic activity trends in the oxygen reduction reaction[J]. Chemical Reviews, 2018, 118(5): 2302–2312.",
        "[3] SHAO M, CHANG Q, DODELET J P, et al. Recent advances in electrocatalysts for oxygen reduction reaction[J]. Chemical Reviews, 2016, 116(6): 3594–3657.",
        "[4] NØRSKOV J K, ROSSMEISL J, LOGADOTTIR A, et al. Origin of the overpotential for oxygen reduction at a fuel-cell cathode[J]. The Journal of Physical Chemistry B, 2004, 108(46): 17886–17892.",
        "[5] FRIEDMAN J H. Greedy function approximation: A gradient boosting machine[J]. The Annals of Statistics, 2001, 29(5): 1189–1232.",
        "[6] DRUCKER H. Improving regressors using boosting techniques[C]//Proceedings of the Fourteenth International Conference on Machine Learning. San Francisco: Morgan Kaufmann, 1997: 107–115.",
        "[7] CHEN T, GUESTRIN C. XGBoost: A scalable tree boosting system[C]//Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining. New York: ACM, 2016: 785–794.",
        "[8] COVER T, HART P. Nearest neighbor pattern classification[J]. IEEE Transactions on Information Theory, 1967, 13(1): 21–27.",
        "[9] BREIMAN L. Random forests[J]. Machine Learning, 2001, 45(1): 5–32.",
        "[10] VARMA S, SIMON R. Bias in error estimation when using cross-validation for model selection[J]. BMC Bioinformatics, 2006, 7: 91.",
        "[11] CAWLEY G C, TALBOT N L C. On over-fitting in model selection and subsequent selection bias in performance evaluation[J]. Journal of Machine Learning Research, 2010, 11: 2079–2107.",
        "[12] BERGSTRA J, BENGIO Y. Random search for hyper-parameter optimization[J]. Journal of Machine Learning Research, 2012, 13: 281–305.",
        "[13] PEDREGOSA F, VAROQUAUX G, GRAMFORT A, et al. Scikit-learn: Machine learning in Python[J]. Journal of Machine Learning Research, 2011, 12: 2825–2830.",
        "[14] STONE M. Cross-validatory choice and assessment of statistical predictions[J]. Journal of the Royal Statistical Society: Series B, 1974, 36(2): 111–147.",
        "[15] CHICCO D, WARRENS M J, JURMAN G. The coefficient of determination R-squared is more informative than SMAPE, MAE, MAPE, MSE and RMSE in regression analysis evaluation[J]. PeerJ Computer Science, 2021, 7: e623.",
        "[16] LUNDBERG S M, LEE S I. A unified approach to interpreting model predictions[C]//Advances in Neural Information Processing Systems 30. 2017: 4765–4774.",
        "[17] XU L, WANG X, HU X, et al. Artificial-intelligence-assisted design principle for developing high-performance single-atom catalysts[J]. The Innovation, 2025, 6: 100911.",
    ]
    for reference in references:
        paragraph = document.add_paragraph()
        paragraph.paragraph_format.first_line_indent = Cm(-0.74)
        paragraph.paragraph_format.left_indent = Cm(0.74)
        paragraph.paragraph_format.line_spacing = 1.0
        paragraph.paragraph_format.space_after = Pt(2)
        run = paragraph.add_run(reference)
        set_run_font(run, size=9)

    document.add_section(WD_SECTION.NEW_PAGE)
    document.add_heading("投稿前核对清单（完成后删除本页）", level=1)
    checklist = [
        "补充作者、单位、通讯作者及电子邮箱。",
        "从原始计算输入/日志确认原子半径、d(M–M)和Fe–N键长的单位；正文当前仅作pm推测。",
        "确认电子亲合能中的5个0是有效物理值而非缺失值占位符。",
        "按目标期刊要求调整版式、摘要字数、图件尺寸和参考文献格式。",
        "补充基金、作者贡献和利益冲突，并确认数据共享授权。",
        "若声称模型具有确认性泛化能力，必须冻结方案后增加真正未见的新数据；不要把当前探索性交叉验证改写为独立盲测。",
        "正文未执行SHAP或全数据最终模型；如后续新增，须单独验证解释稳定性和训练数据边界。",
    ]
    for item in checklist:
        paragraph = document.add_paragraph(style="List Bullet")
        paragraph.paragraph_format.first_line_indent = Cm(0)
        run = paragraph.add_run(item)
        set_run_font(run, size=10.5)


def build_document() -> Path:
    MANUSCRIPT_DIR.mkdir(parents=True, exist_ok=True)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    metrics = pd.read_csv(RESULT_DIR / "model_metrics_summary.csv", encoding="utf-8-sig")
    predictions = pd.read_csv(RESULT_DIR / "crossfit_system_predictions.csv", encoding="utf-8-sig")
    with (RESULT_DIR / "run_metadata.json").open(encoding="utf-8") as handle:
        metadata = json.load(handle)
    intervals, difference_ci, probability_xgb_lower = bootstrap_intervals(predictions)
    figures = build_figures(metrics, predictions)

    document = Document()
    document.core_properties.title = "基于平衡重复嵌套交叉验证的双层Fe–N–C氧还原过电位机器学习预测"
    document.core_properties.subject = "Fe–N–C ORR overpotential machine-learning manuscript"
    document.core_properties.author = "【作者待补充】"
    document.core_properties.keywords = "Fe-N-C, ORR, XGBoost, nested cross-validation"
    configure_styles(document)
    section = document.sections[0]
    section.page_width = Cm(21.0)
    section.page_height = Cm(29.7)
    section.top_margin = Cm(2.54)
    section.bottom_margin = Cm(2.54)
    section.left_margin = Cm(2.8)
    section.right_margin = Cm(2.6)
    section.header_distance = Cm(1.3)
    section.footer_distance = Cm(1.3)
    add_page_number(section.footer.paragraphs[0])

    add_title_block(document)
    add_abstracts(document)
    add_main_text(document, metrics, predictions, metadata, intervals, difference_ci, probability_xgb_lower, figures)
    document.save(OUTPUT_DOCX)
    return OUTPUT_DOCX


if __name__ == "__main__":
    output = build_document()
    print(output)

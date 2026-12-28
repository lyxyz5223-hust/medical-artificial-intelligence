"""Build ``02_汇报PPT.pptx`` (16:9, 10 slides) from the measured artefacts.

Every number here is transcribed from ``outputs/tables/`` — the same source
``scripts/docs_builder/build_report.py`` reads, so the deck cannot drift from the report.
"""

from __future__ import annotations

from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Emu, Inches, Pt

ROOT = Path(__file__).resolve().parents[2]
FIG = ROOT / "outputs" / "figures"
OUT = ROOT / "docs" / "02_汇报PPT.pptx"

CJK = "Microsoft YaHei"
LAT = "Times New Roman"

NAVY = RGBColor(0x1F, 0x3A, 0x5F)
BLUE = RGBColor(0x4A, 0x7B, 0xA7)
TEAL = RGBColor(0x17, 0x6B, 0x82)
INK = RGBColor(0x2B, 0x31, 0x38)
MUTED = RGBColor(0x6B, 0x74, 0x7D)
LIGHT = RGBColor(0xF2, 0xF4, 0xF7)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
RULE = RGBColor(0xD8, 0xDE, 0xE6)

W, H = Inches(13.333), Inches(7.5)
MARGIN = Inches(0.72)
BODY_TOP = Inches(1.42)


# --------------------------------------------------------------------- helpers
def set_font(run, *, size, bold=False, color=INK, name=CJK):
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.color.rgb = color
    run.font.name = name
    rpr = run._r.get_or_add_rPr()
    for tag in ("a:latin", "a:ea", "a:cs"):
        el = rpr.find(
            "{http://schemas.openxmlformats.org/drawingml/2006/main}" + tag.split(":")[1]
        )
        if el is None:
            from lxml import etree

            el = etree.SubElement(
                rpr, "{http://schemas.openxmlformats.org/drawingml/2006/main}" + tag.split(":")[1]
            )
        el.set("typeface", LAT if tag == "a:latin" else CJK)


def blank(prs):
    return prs.slides.add_slide(prs.slide_layouts[6])


def box(slide, x, y, w, h, *, fill=None, line=None, shape=MSO_SHAPE.RECTANGLE,
        line_w=1.0):
    s = slide.shapes.add_shape(shape, x, y, w, h)
    if fill is None:
        s.fill.background()
    else:
        s.fill.solid()
        s.fill.fore_color.rgb = fill
    if line is None:
        s.line.fill.background()
    else:
        s.line.color.rgb = line
        s.line.width = Pt(line_w)
    s.shadow.inherit = False
    return s


def text(slide, x, y, w, h, s, *, size=16, bold=False, color=INK, align=PP_ALIGN.LEFT,
         anchor=MSO_ANCHOR.TOP, spacing=1.15, name=CJK):
    tb = slide.shapes.add_textbox(x, y, w, h)
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    p = tf.paragraphs[0]
    p.alignment = align
    p.line_spacing = spacing
    set_font(p.add_run(), size=size, bold=bold, color=color, name=name)
    p.runs[0].text = s
    return tb


def bullets(slide, x, y, w, h, items, *, size=15, color=INK, gap=10, spacing=1.32,
            bullet_color=BLUE):
    """``items`` = list of ``str`` or ``(str, level)``; level 1 = sub-bullet."""
    tb = slide.shapes.add_textbox(x, y, w, h)
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    first = True
    for item in items:
        line, lvl = (item, 0) if isinstance(item, str) else item
        p = tf.paragraphs[0] if first else tf.add_paragraph()
        first = False
        p.line_spacing = spacing
        p.space_after = Pt(gap if lvl == 0 else max(2, gap - 6))
        mark = "▸ " if lvl == 0 else "– "
        indent = Inches(0) if lvl == 0 else Inches(0.30)
        p.paragraph_format_left = indent
        r = p.add_run()
        r.text = mark
        set_font(r, size=size * (0.86 if lvl else 1.0), bold=False, color=bullet_color)
        r2 = p.add_run()
        r2.text = line
        set_font(r2, size=size * (0.86 if lvl else 1.0), bold=(lvl == 0), color=color)
    return tb


def title_slide_head(slide, chapter, heading, sub=None):
    """Standard content-slide header: thin rule + chapter tag + title."""
    box(slide, Emu(0), Emu(0), W, Inches(0.13), fill=NAVY)
    text(slide, MARGIN, Inches(0.52), Inches(9.6), Inches(0.34),
         chapter, size=12, bold=True, color=BLUE)
    text(slide, MARGIN, Inches(0.84), Inches(11.6), Inches(0.62),
         heading, size=27, bold=True, color=NAVY)
    if sub:
        text(slide, MARGIN, Inches(1.42), Inches(11.6), Inches(0.36),
             sub, size=13, color=MUTED)
    box(slide, MARGIN, Inches(1.36) if not sub else Inches(1.86), Inches(11.9),
        Emu(9525), fill=RULE)


def footer(slide, n, note=""):
    box(slide, MARGIN, Inches(6.92), Inches(11.9), Emu(9525), fill=RULE)
    text(slide, MARGIN, Inches(7.02), Inches(9.0), Inches(0.3), note, size=10,
         color=MUTED)
    text(slide, Inches(11.6), Inches(7.02), Inches(1.0), Inches(0.3), f"{n} / 10",
         size=10, color=MUTED, align=PP_ALIGN.RIGHT)


def picture(slide, name, x, y, *, width=None, height=None):
    path = FIG / name
    if not path.exists():
        raise FileNotFoundError(f"missing figure: {path}")
    kw = {}
    if width is not None:
        kw["width"] = width
    if height is not None:
        kw["height"] = height
    return slide.shapes.add_picture(str(path), x, y, **kw)


def table(slide, x, y, w, rows, *, col_widths=None, header_fill=NAVY, size=13,
          row_h=Inches(0.42), header_size=13):
    n_rows, n_cols = len(rows), len(rows[0])
    gt = slide.shapes.add_table(n_rows, n_cols, x, y, w, row_h * n_rows)
    tbl = gt.table
    if col_widths:
        total = sum(col_widths)
        for i, cw in enumerate(col_widths):
            tbl.columns[i].width = Emu(int(w * cw / total))
    for r, row in enumerate(rows):
        tbl.rows[r].height = row_h
        for c, val in enumerate(row):
            cell = tbl.cell(r, c)
            cell.margin_left = cell.margin_right = Inches(0.07)
            cell.margin_top = cell.margin_bottom = Inches(0.02)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            cell.fill.solid()
            if r == 0:
                cell.fill.fore_color.rgb = header_fill
            else:
                cell.fill.fore_color.rgb = WHITE if r % 2 else LIGHT
            p = cell.text_frame.paragraphs[0]
            p.alignment = PP_ALIGN.CENTER if (r == 0 or c > 0) else PP_ALIGN.LEFT
            run = p.add_run()
            run.text = str(val)
            set_font(run, size=header_size if r == 0 else size,
                     bold=(r == 0 or c == 0 and r > 0),
                     color=WHITE if r == 0 else INK)
    tbl.first_row = True
    tbl.horz_banding = False
    return gt


# ------------------------------------------------------------------- 1 title
def slide_title(prs):
    s = blank(prs)
    box(s, Emu(0), Emu(0), W, H, fill=RGBColor(0xF7, 0xF9, 0xFB))
    box(s, Emu(0), Emu(0), Inches(0.42), H, fill=NAVY)
    box(s, Inches(0.42), Emu(0), Inches(0.09), H, fill=BLUE)

    text(s, Inches(1.5), Inches(1.62), Inches(10.5), Inches(0.4),
         "医学人工智能课程作业 · 当堂汇报", size=15, bold=True, color=BLUE)
    text(s, Inches(1.5), Inches(2.14), Inches(10.8), Inches(1.5),
         "基于 PTB-XL 的 ECG 五类诊断超类\n多标签分类", size=42, bold=True,
         color=NAVY, spacing=1.22)
    box(s, Inches(1.5), Inches(3.92), Inches(2.6), Inches(0.055), fill=TEAL)
    text(s, Inches(1.5), Inches(4.2), Inches(10.4), Inches(0.42),
         "12 导联 · 100 Hz · NORM / MI / STTC / CD / HYP", size=17, color=MUTED)

    info = [
        ("数据", "PTB-XL v1.0.3（PhysioNet），21,388 条记录 / 18,617 名患者"),
        ("实验", "5 组：3 组消融（增强、类别权重）+ 2 组结构对比"),
        ("结果", "测试集 macro-AUROC 0.9254，macro-F1 0.7474"),
    ]
    y = Inches(4.86)
    for k, v in info:
        text(s, Inches(1.5), y, Inches(0.8), Inches(0.32), k, size=13, bold=True,
             color=BLUE)
        text(s, Inches(2.32), y, Inches(9.8), Inches(0.32), v, size=13, color=INK)
        y += Inches(0.40)

    text(s, Inches(1.5), Inches(6.62), Inches(6.0), Inches(0.3), "2026 年 12 月",
         size=12, color=MUTED)
    text(s, Inches(9.4), Inches(6.62), Inches(3.1), Inches(0.3),
         "仅用于课程教学与研究", size=12, color=MUTED, align=PP_ALIGN.RIGHT)
    return s


# --------------------------------------------------------------- 2 background
def slide_background(prs):
    s = blank(prs)
    title_slide_head(s, "01  研究背景", "一条 ECG 常同时存在多种诊断表现",
                     "所以这是多标签问题，而不是把每条记录归入唯一一个类别")

    bullets(s, MARGIN, Inches(2.12), Inches(6.35), Inches(4.3), [
        "心肌梗死表现与 ST-T 改变可以共存；传导异常与肥厚也可以同时出现。",
        "若强行归为单一类别，要么丢弃信息，要么需要人为定义优先级。",
        "多标签建模：对 5 个超类分别输出独立概率，标签之间互不排斥，"
        "损失函数为逐标签二元交叉熵之和。",
        "判读依据在时间上高度局部化——一次梗死的依据往往是数个心搏中 ST 段的抬高与否，"
        "而非整段信号的全局统计量。",
    ], size=15)

    # right: 24.05% callout + key numbers
    box(s, Inches(7.5), Inches(2.12), Inches(5.12), Inches(1.62), fill=LIGHT,
        line=RULE)
    text(s, Inches(7.78), Inches(2.30), Inches(4.6), Inches(0.34),
         "训练语料中多标签记录占比", size=12, bold=True, color=MUTED)
    text(s, Inches(7.78), Inches(2.62), Inches(2.2), Inches(0.78), "24.05%",
         size=40, bold=True, color=TEAL)
    text(s, Inches(9.86), Inches(2.78), Inches(2.6), Inches(0.9),
         "5,144 / 21,388 条记录\n同时具有 ≥ 2 个超类标签", size=12, color=INK)

    text(s, Inches(7.5), Inches(3.98), Inches(5.12), Inches(0.32),
         "标签基数分布", size=13, bold=True, color=NAVY)
    rows = [["标签数", "1", "2", "3", "4"],
            ["记录数", "16,244", "4,068", "919", "157"],
            ["占比", "75.9%", "19.0%", "4.3%", "0.7%"]]
    table(s, Inches(7.5), Inches(4.34), Inches(5.12), rows,
          col_widths=[1.35, 1.0, 1.0, 1.0, 1.0], size=12, row_h=Inches(0.40),
          header_size=12)

    text(s, Inches(7.5), Inches(5.86), Inches(5.12), Inches(0.85),
         "上表说明单标签记录仍占 75.9%，因此评价必须同时报告 "
         "macro（各类等权）与 micro（按支持数加权）两套指标。",
         size=12, color=MUTED)
    footer(s, 2)
    return s


# ------------------------------------------------------------ 3 dataset/labels
def slide_dataset(prs):
    s = blank(prs)
    title_slide_head(s, "02  数据与标签", "数据集、诊断码映射与五维标签",
                     "标签顺序由 src/labels.py 的 LABEL_ORDER 唯一定义，报告/PPT/代码共用同一常量")

    text(s, MARGIN, Inches(2.06), Inches(5.7), Inches(0.32), "数据集概况",
         size=14, bold=True, color=NAVY)
    bullets(s, MARGIN, Inches(2.44), Inches(5.7), Inches(3.0), [
        "PTB-XL v1.0.3，ODC-BY 1.0 许可",
        "用 records100/：100 Hz、10 s、1000 采样点、12 导联，输入张量 (12, 1000)",
        "21,799 条原始记录 → 丢弃 411 条无诊断码记录 → 21,388 条 / 18,617 名患者",
        "选 100 Hz 的理由：QRS 宽度、ST 段形态、心率在 50 Hz Nyquist 下已充分保留",
    ], size=14)

    text(s, Inches(6.72), Inches(2.06), Inches(5.9), Inches(0.32),
         "SCP 码 → 超类映射（44 条 diagnostic=1 的码）", size=14, bold=True,
         color=NAVY)
    rows = [["标签", "含义", "码数", "代表性 SCP 码"],
            ["NORM", "正常心电图", "1", "NORM"],
            ["MI", "心肌梗死", "14", "AMI / IMI / LMI / ASMI"],
            ["STTC", "ST/T 改变", "13", "ISC_ / NDT / ANEUR"],
            ["CD", "传导异常", "11", "CRBBB / LAFB / 1AVB / IVCD"],
            ["HYP", "肥厚相关异常", "5", "LVH / LAO/LAE"]]
    table(s, Inches(6.72), Inches(2.44), Inches(5.9), rows,
          col_widths=[0.95, 1.6, 0.7, 2.5], size=12, row_h=Inches(0.42),
          header_size=12)

    box(s, Inches(6.72), Inches(5.34), Inches(5.9), Inches(1.34), fill=LIGHT,
        line=RULE)
    text(s, Inches(6.98), Inches(5.48), Inches(5.4), Inches(1.1),
         "一条记录含多个同类码时取 OR（不计数）；NORM 与异常类共存的记录不做人为修正，"
         "留待 §错误分析作为标签噪声讨论。", size=12, color=INK)
    footer(s, 3, "数据来源：Wagner et al., Scientific Data 7, 154 (2020)")
    return s


# ------------------------------------------------------------- 4 distribution
def slide_distribution(prs):
    s = blank(prs)
    title_slide_head(s, "02  数据与标签", "标签分布与共现结构：类别不平衡是第一约束",
                     "阳性率从 44.5% 到 12.4%，负正比最高达 7.07")

    picture(s, "label_distribution.png", MARGIN, Inches(2.02), width=Inches(6.0))
    picture(s, "label_cooccurrence.png", Inches(7.0), Inches(2.02), width=Inches(5.68))

    rows = [["标签", "NORM", "MI", "STTC", "CD", "HYP"],
            ["阳性率", "44.48%", "25.57%", "24.48%", "22.90%", "12.39%"],
            ["阴性/阳性", "1.25", "2.91", "3.09", "3.37", "7.07"]]
    table(s, Inches(7.0), Inches(4.62), Inches(5.68), rows,
          col_widths=[1.25, 1.0, 1.0, 1.0, 1.0, 1.0], size=12,
          row_h=Inches(0.40), header_size=12)

    text(s, Inches(7.0), Inches(5.94), Inches(5.68), Inches(0.8),
         "HYP 的负正比 7.07 是 NORM 的 5.7 倍——这一结构后来直接解释了 "
         "HYP 的漏报率为何最高。", size=12, color=MUTED)
    footer(s, 4, "图左：各超类阳性样本数与阳性率；图右：标签共现矩阵（行归一化）")
    return s


# -------------------------------------------------------------- 5 preprocessing
def slide_preprocess(prs):
    s = blank(prs)
    title_slide_head(s, "03  预处理与划分", "按患者划分，归一化只用训练集拟合",
                     "官方 strat_fold：1–8 训练 / 9 验证 / 10 测试")

    rows = [["集合", "记录数", "用途"],
            ["train", "17,084", "训练 + 拟合归一化参数"],
            ["val", "2,146", "选阈值、早停、模型选择"],
            ["test", "2,158", "仅最终评估一次"]]
    table(s, MARGIN, Inches(2.08), Inches(5.4), rows,
          col_widths=[0.9, 1.1, 3.0], size=13, row_h=Inches(0.42), header_size=13)

    text(s, MARGIN, Inches(3.92), Inches(5.4), Inches(0.32), "不泄漏的三道保障",
         size=14, bold=True, color=NAVY)
    bullets(s, MARGIN, Inches(4.30), Inches(5.4), Inches(2.2), [
        "build_splits 每次运行断言：三个集合的记录索引与 patient_id 两两无交集",
        "实测跨折患者数 = 0（PTB-XL 的 strat_fold 本身按患者分组）",
        "fit_normalizer 只接受显式传入的 train 索引，其余集合复用同一对象",
    ], size=13.5, gap=8)

    text(s, Inches(6.42), Inches(2.06), Inches(6.2), Inches(0.32),
         "归一化与预处理流程", size=14, bold=True, color=NAVY)
    steps = [
        ("①", "逐条中位数中心化", "消除各导联基线漂移"),
        ("②", "逐导联 mean/std 标准化", "统计量只来自 train 的 17,084 条"),
        ("③", "CLIP_MV = 10.0 mV 截断", "抑制离群伪迹，不影响形态"),
        ("④", "训练期四种增强", "平移 ±1 s、高斯噪声、幅度 ×0.9–1.1、导联丢弃 p=0.05"),
    ]
    y = Inches(2.46)
    for num, head, det in steps:
        box(s, Inches(6.42), y, Inches(6.2), Inches(0.92), fill=LIGHT, line=RULE)
        text(s, Inches(6.58), y + Inches(0.10), Inches(0.4), Inches(0.4), num,
             size=17, bold=True, color=TEAL)
        text(s, Inches(7.04), y + Inches(0.10), Inches(5.4), Inches(0.3), head,
             size=13, bold=True, color=INK)
        text(s, Inches(7.04), y + Inches(0.44), Inches(5.4), Inches(0.36), det,
             size=11.5, color=MUTED)
        y += Inches(1.02)
    footer(s, 5, "增强刻意排除随机裁剪+重采样（破坏 QRS 宽度与心率）与强带通滤波")
    return s


# ------------------------------------------------------------------ 6 models
def slide_models(prs):
    s = blank(prs)
    title_slide_head(s, "04  模型与训练设置", "三种结构，参数量差 7.9 倍",
                     "全部输出 5 维 logits，sigmoid 在损失与指标内部完成以保证数值稳定")

    rows = [["实验", "结构", "参数量", "关键设计"],
            ["E1", "resnet1d", "1.479 M", "stem k7/s2 + 4 stage × 2 BasicBlock(64/128/196/256)"],
            ["E2", "resnet1d + 增强", "1.479 M", "同上，训练期四种形态保持扰动"],
            ["E3", "resnet1d + pos_weight", "1.479 M", "正例项按 N_neg/N_pos 加权"],
            ["E4", "cnn_lstm", "0.797 M", "4 层 Conv k5 + 双向 LSTM(128) + 注意力池化"],
            ["E5", "mlp_flat", "6.279 M", "展平 12×1000 → 512 → 256 → 5，无卷积"]]
    table(s, MARGIN, Inches(2.08), Inches(11.9), rows,
          col_widths=[0.65, 2.5, 1.1, 7.6], size=12.5, row_h=Inches(0.44),
          header_size=12.5)

    text(s, MARGIN, Inches(4.88), Inches(5.5), Inches(0.32), "训练配置", size=14,
         bold=True, color=NAVY)
    bullets(s, MARGIN, Inches(5.24), Inches(5.5), Inches(1.5), [
        "损失：5 个标签 BCEWithLogits 求和后按 batch 平均",
        "优化器 AdamW + OneCycle，lr 1e-3，batch 128，seed 42",
    ], size=13)

    text(s, Inches(6.6), Inches(4.88), Inches(6.0), Inches(0.32), "硬件与环境",
         size=14, bold=True, color=NAVY)
    bullets(s, Inches(6.6), Inches(5.24), Inches(6.0), Inches(1.5), [
        "RTX 4060 Laptop / CUDA 12.1 / PyTorch 2.5.1 / Python 3.12.3",
        "单组训练 90–424 s，五组串行共 1,088 s",
    ], size=13)

    box(s, Inches(6.38), Inches(4.92), Inches(0.02), Inches(1.5), fill=RULE)
    footer(s, 6, "E3 是消融，E5 用来检验「无卷积的全局层能否替代局部感受野」")
    return s


# ----------------------------------------------------------------- 7 results
def slide_results(prs):
    s = blank(prs)
    title_slide_head(s, "05  主要结果", "测试集：CNN+LSTM 以 54% 的参数取得最高 AUROC",
                     "阈值逐标签在验证集选定，测试集只评估一次")

    rows = [["实验", "模型", "参数量", "mAUC", "mAP", "mF1", "miF1"],
            ["E4", "cnn_lstm", "0.797 M", "0.9254", "0.8213", "0.7474", "0.7785"],
            ["E2", "resnet1d_aug", "1.479 M", "0.9248", "0.8160", "0.7437", "0.7780"],
            ["E3", "resnet1d_posw", "1.479 M", "0.9210", "0.8073", "0.7365", "0.7727"],
            ["E1", "resnet1d", "1.479 M", "0.9206", "0.8116", "0.7452", "0.7756"],
            ["E5", "mlp_flat", "6.279 M", "0.7591", "0.5130", "0.5199", "0.5623"]]
    table(s, MARGIN, Inches(2.06), Inches(11.9), rows,
          col_widths=[0.6, 2.1, 1.2, 1.2, 1.2, 1.2, 1.2], size=13,
          row_h=Inches(0.42), header_size=13)

    text(s, MARGIN, Inches(4.74), Inches(5.75), Inches(0.32), "三条结论", size=14,
         bold=True, color=NAVY)
    bullets(s, MARGIN, Inches(5.08), Inches(5.75), Inches(1.7), [
        "局部感受野是决定因素：ResNet 0.9206 vs MLP 0.7591（差 0.1615），而 MLP 参数是 4.2 倍",
        "数据增强 +0.0042 mAUC，代价是训练时间 2.5×（166.6 s → 423.5 s）",
        "类别权重无正收益（0.9210 vs 0.9206），只把阈值整体推高 0.44–0.78",
    ], size=12, gap=5)

    text(s, Inches(7.0), Inches(4.74), Inches(5.6), Inches(0.32),
         "阈值方案消融（macro-F1）", size=14, bold=True, color=NAVY)
    rows2 = [["模型", "逐标签", "全局", "固定 0.5"],
             ["cnn_lstm", "0.7474", "0.7293", "0.7211"],
             ["resnet1d_aug", "0.7437", "0.7376", "0.7353"],
             ["resnet1d", "0.7452", "0.7446", "0.7328"],
             ["mlp_flat", "0.5199", "0.5171", "0.4467"]]
    table(s, Inches(7.0), Inches(5.08), Inches(5.6), rows2,
          col_widths=[1.9, 1.2, 1.2, 1.2], size=11.5, row_h=Inches(0.32),
          header_size=11.5)
    footer(s, 7, "逐标签阈值在五个模型上一致优于全局阈值与固定 0.5")
    return s


# ------------------------------------------------------------- 8 curves/confusion
def slide_curves(prs):
    s = blank(prs)
    title_slide_head(s, "05  主要结果", "排序质量与判别边界",
                     "左：最优模型逐类 ROC / PR 曲线；右：五类混淆矩阵")

    picture(s, "roc_pr_curves_cnn_lstm.png", MARGIN, Inches(2.04),
            width=Inches(7.45))
    picture(s, "confusion_matrices_cnn_lstm.png", Inches(8.42), Inches(2.04),
            width=Inches(4.2))

    text(s, Inches(8.42), Inches(4.78), Inches(4.2), Inches(0.3),
         "HYP 是最弱类", size=13, bold=True, color=NAVY)
    text(s, Inches(8.42), Inches(5.10), Inches(4.2), Inches(1.1),
         "AUROC 0.895 / AP 0.642 / F1 0.592，明显低于其余四类。"
         "AP 的随机基线等于阳性率 12.4%，故 0.642 相对基线仍是 5.2 倍提升。",
         size=12, color=INK)

    text(s, MARGIN, Inches(5.34), Inches(7.45), Inches(0.3),
         "逐类 AUROC 在五个模型上的一致性", size=13, bold=True, color=NAVY)
    text(s, MARGIN, Inches(5.66), Inches(7.45), Inches(1.0),
         "四个卷积模型（E1–E4）的 NORM 稳定在 0.943–0.949、HYP 在 0.895–0.902，"
         "排序完全一致；E5（MLP）则是全局塌陷——NORM 掉到 0.819、最低的是 CD 0.734。",
         size=12, color=INK)
    footer(s, 8, "曲线与混淆矩阵由图左最优模型 E4（cnn_lstm）在测试集 2,158 条上产生")
    return s


# ------------------------------------------------------------- 9 error analysis
def slide_errors(prs):
    s = blank(prs)
    title_slide_head(s, "06  错误分析", "1,289 个标签级错误中，相当比例源于标签本身",
                     "7 个案例逐条核对 scp_codes 与临床报告原文，4 个存在冲突")

    picture(s, "error_case_2_ecg1186_MI.png", MARGIN, Inches(1.98),
            width=Inches(4.55))
    text(s, MARGIN, Inches(5.88), Inches(4.55), Inches(0.75),
         "案例 2（ecg_id 1186）：标签 NORM，报告原文只有一句 "
         "「trace only requested. Edit: IMI 50」——人工编辑追加的下壁梗死，标签是编辑前残留。",
         size=11, color=MUTED)

    box(s, Inches(5.62), Inches(1.96), Inches(6.98), Inches(1.16), fill=LIGHT,
        line=RULE)
    text(s, Inches(5.86), Inches(2.08), Inches(6.5), Inches(0.95),
         "按阳性侧漏报率排序，越稀少的类越容易被漏掉：\n"
         "HYP 38.2% > CD 28.0% > STTC 23.2% > MI 21.1% > NORM 5.9%；"
         "而误报率恰好相反，NORM 19.5% 最高、HYP 仅 6.5%。", size=12.5,
         color=INK, spacing=1.3)

    text(s, Inches(5.62), Inches(3.36), Inches(6.98), Inches(0.3),
         "标签噪声的量化（测试集 2,158 条）", size=13, bold=True, color=NAVY)
    rows = [["口径", "条数", "占比"],
            ["标签无 MI 但报告原文提及梗死", "48", "2.22%"],
            ["NORM 与异常超类同时为正", "51", "2.36%"],
            ["携带 likelihood < 100 的诊断码", "242", "11.21%"]]
    table(s, Inches(5.62), Inches(3.70), Inches(6.98), rows,
          col_widths=[4.6, 0.95, 0.95], size=12, row_h=Inches(0.36),
          header_size=12)

    text(s, Inches(5.62), Inches(5.36), Inches(6.98), Inches(1.3),
         "在 E2 的 174 个 MI 假阳性中，「原文提及梗死但标签无 MI」的比例为 6.32%"
         "（基线的 2.8 倍）；把置信度提到 ≥ 0.90，这一比例升到 36.4%，是基线的 16.3 倍。"
         "也就是说，模型最自信的假阳性里，超过三分之一可能本来就是标签错了——"
         "但这只有 11 个样本，只能作为方向一致的初步证据。", size=11.5, color=INK,
         spacing=1.28)
    footer(s, 9, "案例 2、3、4、6 在被评估的标签上与报告原文冲突；案例 7 是真正的模型错误")
    return s


# ------------------------------------------------------------------ 10 summary
def slide_summary(prs):
    s = blank(prs)
    title_slide_head(s, "07  总结", "结论与局限", "方向性观察而非统计显著的定论")

    text(s, MARGIN, Inches(2.06), Inches(5.75), Inches(0.32), "三条结论", size=14,
         bold=True, color=NAVY)
    bullets(s, MARGIN, Inches(2.44), Inches(5.75), Inches(2.6), [
        "卷积的局部感受野是性能决定因素（+0.1615 mAUC 相对无卷积基线），"
        "且 MLP 参数量是 4.2 倍也无济于事。",
        "数据增强有稳定但有限的正收益（+0.0042），代价是 2.5 倍训练时间。",
        "类别权重不改变排序能力，只移动决策阈值；逐标签阈值在五个模型上一致最优。",
        "错误分析中相当比例的高置信错误指向参考标签冲突，属于当前数据上不可约的误差。",
    ], size=13, gap=8)

    text(s, Inches(6.85), Inches(2.06), Inches(5.75), Inches(0.32), "局限", size=14,
         bold=True, color=NAVY)
    bullets(s, Inches(6.85), Inches(2.44), Inches(5.75), Inches(2.6), [
        "单次运行、单折划分：全部消融差异在 0.004 量级，未做重复实验与置信区间估计。",
        "未做标签噪声建模与人工复核：噪声审计只覆盖 7 个案例，富集分析仅 11 个样本。",
        "未做跨中心验证：结论只对 PTB-XL 这一数据分布成立。",
        "未纳入 Focal Loss：这是对 HYP 漏报唯一有明确预期的改进方向，但本项目未验证。",
    ], size=13, gap=8)

    box(s, MARGIN, Inches(5.42), Inches(11.9), Inches(1.16), fill=NAVY)
    text(s, Inches(1.02), Inches(5.60), Inches(11.3), Inches(0.9),
         "最有价值的一条经验：把错误案例当「模型错」之前，先核对标签。"
         "本项目 7 个案例里有 4 个的标签与临床报告原文冲突——"
         "错误案例研究的第一步应是验证参考标签的可靠性。",
         size=14, bold=True, color=WHITE, spacing=1.3)
    footer(s, 10, "本项目仅用于课程教学与研究，不构成医疗诊断工具")
    return s


# --------------------------------------------------------------------- driver
def main() -> None:
    prs = Presentation()
    prs.slide_width = W
    prs.slide_height = H

    for build in (slide_title, slide_background, slide_dataset, slide_distribution,
                  slide_preprocess, slide_models, slide_results, slide_curves,
                  slide_errors, slide_summary):
        build(prs)

    prs.core_properties.title = "基于 PTB-XL 的 ECG 五类诊断超类多标签分类"
    prs.core_properties.author = "医学人工智能课程作业"
    prs.core_properties.subject = "PTB-XL multi-label ECG classification"

    prs.save(OUT)
    print(f"[ppt] saved {OUT}  ({OUT.stat().st_size / 1024:.1f} KB, "
          f"{len(prs.slides.__iter__.__self__._sldIdLst)} slides)")


if __name__ == "__main__":
    main()

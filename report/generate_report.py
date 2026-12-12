import json
import os
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import inch
from reportlab.lib.utils import ImageReader
from reportlab.platypus import (
    BaseDocTemplate,
    Frame,
    FrameBreak,
    Image,
    KeepTogether,
    NextPageTemplate,
    PageTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
)


def make_styles():
    return {
        "banner": ParagraphStyle(
            "banner",
            fontName="Times-Roman",
            fontSize=8.5,
            leading=10.5,
            alignment=TA_CENTER,
            textColor=colors.HexColor("#333333"),
        ),
        "title": ParagraphStyle(
            "title",
            fontName="Times-Bold",
            fontSize=17.5,
            leading=21.0,
            alignment=TA_CENTER,
            spaceBefore=4,
            spaceAfter=6,
        ),
        "author": ParagraphStyle(
            "author",
            fontName="Times-Roman",
            fontSize=10.5,
            leading=13.0,
            alignment=TA_CENTER,
            spaceAfter=2,
        ),
        "meta": ParagraphStyle(
            "meta",
            fontName="Times-Italic",
            fontSize=9.0,
            leading=11.5,
            alignment=TA_CENTER,
            spaceAfter=8,
        ),
        "abstract": ParagraphStyle(
            "abstract",
            fontName="Times-Roman",
            fontSize=9.0,
            leading=11.2,
            alignment=TA_JUSTIFY,
            spaceAfter=6,
        ),
        "h1": ParagraphStyle(
            "h1",
            fontName="Times-Bold",
            fontSize=9.8,
            leading=11.5,
            alignment=TA_CENTER,
            spaceBefore=6,
            spaceAfter=3,
        ),
        "h2": ParagraphStyle(
            "h2",
            fontName="Times-Italic",
            fontSize=9.3,
            leading=11.0,
            alignment=TA_LEFT,
            spaceBefore=5,
            spaceAfter=2,
        ),
        "h3": ParagraphStyle(
            "h3",
            fontName="Times-Italic",
            fontSize=8.9,
            leading=10.5,
            alignment=TA_LEFT,
            leftIndent=8,
            spaceBefore=3,
            spaceAfter=2,
        ),
        "body": ParagraphStyle(
            "body",
            fontName="Times-Roman",
            fontSize=9.1,
            leading=11.1,
            alignment=TA_JUSTIFY,
            firstLineIndent=10,
            spaceAfter=2.8,
        ),
        "body_noindent": ParagraphStyle(
            "body_noindent",
            fontName="Times-Roman",
            fontSize=9.2,
            leading=11.3,
            alignment=TA_JUSTIFY,
            spaceAfter=3,
        ),
        "bullet": ParagraphStyle(
            "bullet",
            fontName="Times-Roman",
            fontSize=8.9,
            leading=10.8,
            alignment=TA_JUSTIFY,
            leftIndent=12,
            firstLineIndent=-7,
            spaceAfter=2.5,
        ),
        "caption": ParagraphStyle(
            "caption",
            fontName="Times-Roman",
            fontSize=8.2,
            leading=10.0,
            alignment=TA_JUSTIFY,
            spaceBefore=2,
            spaceAfter=6,
        ),
        "table_title": ParagraphStyle(
            "table_title",
            fontName="Times-Roman",
            fontSize=8.2,
            leading=9.6,
            alignment=TA_CENTER,
            spaceBefore=4,
            spaceAfter=2,
        ),
        "tbl_hdr": ParagraphStyle(
            "tbl_hdr",
            fontName="Times-Bold",
            fontSize=7.4,
            leading=8.8,
            alignment=TA_CENTER,
        ),
        "tbl_hdr_left": ParagraphStyle(
            "tbl_hdr_left",
            fontName="Times-Bold",
            fontSize=7.4,
            leading=8.8,
            alignment=TA_LEFT,
        ),
        "tbl_cell": ParagraphStyle(
            "tbl_cell",
            fontName="Times-Roman",
            fontSize=7.4,
            leading=8.8,
            alignment=TA_LEFT,
        ),
        "tbl_cell_bold": ParagraphStyle(
            "tbl_cell_bold",
            fontName="Times-Bold",
            fontSize=7.4,
            leading=8.8,
            alignment=TA_LEFT,
        ),
        "ref": ParagraphStyle(
            "ref",
            fontName="Times-Roman",
            fontSize=7.8,
            leading=9.4,
            alignment=TA_JUSTIFY,
            leftIndent=14,
            firstLineIndent=-14,
            spaceAfter=2.0,
        ),
    }


def scaled_image(path, max_width):
    iw, ih = ImageReader(path).getSize()
    return Image(path, width=max_width, height=max_width * (ih / float(iw)))


def ieee_table(data, col_widths, highlight_rows=None):
    t = Table(data, colWidths=col_widths, repeatRows=1)
    cmds = [
        ("FONTNAME", (0, 0), (-1, 0), "Times-Bold"),
        ("FONTNAME", (0, 1), (-1, -1), "Times-Roman"),
        ("FONTSIZE", (0, 0), (-1, -1), 7.4),
        ("LEADING", (0, 0), (-1, -1), 8.8),
        ("ALIGN", (0, 0), (0, -1), "LEFT"),
        ("ALIGN", (1, 0), (-1, -1), "CENTER"),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 2.0),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 2.0),
        ("LEFTPADDING", (0, 0), (-1, -1), 2.5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 2.5),
        ("LINEABOVE", (0, 0), (-1, 0), 1.0, colors.black),
        ("LINEBELOW", (0, 0), (-1, 0), 0.7, colors.black),
        ("LINEBELOW", (0, -1), (-1, -1), 1.0, colors.black),
    ]
    if highlight_rows:
        for r in highlight_rows:
            cmds.append(("FONTNAME", (0, r), (-1, r), "Times-Bold"))
            cmds.append(("BACKGROUND", (0, r), (-1, r), colors.HexColor("#f2f4f8")))
    t.setStyle(TableStyle(cmds))
    return t


def build_report(results_dir="results", out_path="report/CMPE_401_Battery_RUL_Report.pdf"):
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(os.path.join(results_dir, "metrics.json"), "r") as f:
        metrics = json.load(f)
    with open(os.path.join(results_dir, "ablation_results.json"), "r") as f:
        ablation = json.load(f)
    with open(os.path.join(results_dir, "error_analysis.json"), "r") as f:
        err = json.load(f)

    page_w, page_h = letter
    margin_lr = 0.54 * inch
    margin_tb = 0.52 * inch
    gutter = 0.24 * inch
    col_w = (page_w - 2 * margin_lr - gutter) / 2.0
    header_h = 1.42 * inch
    body_first_h = page_h - 2 * margin_tb - header_h
    body_later_h = page_h - 2 * margin_tb

    first_frames = [
        Frame(margin_lr, page_h - margin_tb - header_h, page_w - 2 * margin_lr, header_h, id="header", topPadding=0, bottomPadding=0, leftPadding=0, rightPadding=0),
        Frame(margin_lr, margin_tb, col_w, body_first_h, id="f_left", topPadding=0, bottomPadding=0, leftPadding=0, rightPadding=0),
        Frame(margin_lr + col_w + gutter, margin_tb, col_w, body_first_h, id="f_right", topPadding=0, bottomPadding=0, leftPadding=0, rightPadding=0),
    ]
    later_frames = [
        Frame(margin_lr, margin_tb, col_w, body_later_h, id="l_left", topPadding=0, bottomPadding=0, leftPadding=0, rightPadding=0),
        Frame(margin_lr + col_w + gutter, margin_tb, col_w, body_later_h, id="l_right", topPadding=0, bottomPadding=0, leftPadding=0, rightPadding=0),
    ]

    doc = BaseDocTemplate(
        out_path,
        pagesize=letter,
        pageTemplates=[
            PageTemplate(id="FirstPage", frames=first_frames),
            PageTemplate(id="LaterPages", frames=later_frames),
        ],
        title="Lithium-Ion Battery Remaining Useful Life Prediction Using Leakage-Free Hybrid Deep Learning",
        author="Munkhtogtokh Bat-Ochir",
    )

    s = make_styles()
    story = []

    story.append(Paragraph("THE UNIVERSITY OF BRITISH COLUMBIA, OKANAGAN CAMPUS | SCHOOL OF ENGINEERING<br/>CMPE 401: Self-Defined Project | Technical Report", s["banner"]))
    story.append(Paragraph("Lithium-Ion Battery Remaining Useful Life Prediction Using<br/>Leakage-Free Hybrid CNN-BiLSTM-Attention", s["title"]))
    story.append(Paragraph("Munkhtogtokh Bat-Ochir (88877865)", s["author"]))
    story.append(Paragraph("Submitted: December 12, 2026", s["meta"]))
    story.append(NextPageTemplate("LaterPages"))
    story.append(FrameBreak())

    story.append(Paragraph(
        "<b><i>Abstract.</i></b> Forecasting the Remaining Useful Life (RUL) of lithium-ion batteries is difficult because capacity fades nonlinearly and temporary capacity regeneration spikes interrupt downward trends. Using the NASA Prognostics Center of Excellence (PCoE) cycling repository (34 MATLAB files), we audit every cell and isolate six consistent 24C, 2A run-to-failure batteries totaling 665 cycles (575 sliding 16-cycle windows) down to a sustained 1.42 Ah end-of-life threshold. We build a strictly leakage-free Nested Leave-One-Battery-Out (LOBO) pipeline where baseline normalization, Z-score scaling, and early stopping never touch the held-out test battery. Comparing a physics extrapolation baseline, Ridge regression, MLP, 1D-CNN, BiLSTM, and a hybrid 1D-CNN-BiLSTM-Attention network across three nested feature sets (4, 10, and 14 features), our hybrid model achieves the lowest mean per-cell RMSE (15.58 cycles), lowest MAE (14.08 cycles), and highest mean R2 (0.685). Feature ablation shows that adding electro-thermal and electrochemical impedance indicators lowers sequence model error, while error stratification demonstrates a 35% MAE reduction over Ridge during capacity regeneration events.",
        s["abstract"],
    ))

    story.append(Paragraph("I. INTRODUCTION", s["h1"]))
    story.append(Paragraph(
        "Accurate estimation of Remaining Useful Life (RUL) is a central problem in battery management systems for electric vehicles and stationary energy storage. RUL is defined as the number of remaining charge-discharge cycles before a cell reaches its end-of-life (EOL) capacity threshold, typically a 30% fade below its 2.0 Ah rated capacity [1]. Knowing how many cycles remain lets operators schedule replacements before safety margins erode.",
        s["body"],
    ))
    story.append(Paragraph(
        "Predicting RUL across unseen cells is much harder than tracking State of Health (SOH) within a single cell. Individual cells differ in initial capacity, internal resistance, and total cycle lifespan even when tested under identical nominal conditions. Furthermore, resting periods between cycling runs trigger capacity regeneration, causing short-term capacity jumps that mislead simple slope-based predictors [2]. Any honest evaluation must therefore isolate complete test batteries during cross-validation and avoid leaking future cycle statistics into normalization or checkpoint selection [6].",
        s["body"],
    ))
    story.append(Paragraph(
        "In this project, we resolve several flaws in an initial prototype pipeline, curate the 34-file NASA dataset into six comparable room-temperature run-to-failure trajectories, and evaluate a hybrid 1D-CNN, Bidirectional LSTM, and Temporal Self-Attention model under Nested Leave-One-Battery-Out (LOBO) validation. Across six held-out test batteries, our hybrid architecture reaches a mean cell RMSE of 15.58 cycles (mean R2 = 0.685), outperforming physics extrapolation (35.94), MLP (23.74), 1D-CNN (21.41), Ridge regression (19.19), and a standard BiLSTM (16.18).",
        s["body"],
    ))

    story.append(Paragraph("II. RELATED WORK", s["h1"]))
    story.append(Paragraph(
        "The NASA PCoE lithium-ion dataset introduced by Saha and Goebel [1] remains the standard benchmark for cycle-level prognostics because it combines charge, discharge, and electrochemical impedance spectroscopy (EIS) logs under controlled aging. Early data-driven studies showed that recurrent networks outperform purely linear extrapolation on nonlinear capacity fade. Zhang et al. [2] applied Long Short-Term Memory (LSTM) networks to learn long-range temporal dependencies across cycling histories and capture capacity regeneration effects.",
        s["body"],
    ))
    story.append(Paragraph(
        "Subsequent work combined convolutional front ends with recurrent layers to extract local degradation slopes before sequence modeling. Ren et al. [3] paired 1D convolutional layers with LSTM units to compress multi-dimensional cycle indicators, while attention-based BiLSTM architectures [4] demonstrated that weighting historical time steps dynamically improves prediction stability near EOL. Beyond raw capacity, Wu et al. [5] showed that constant-current (CC) and constant-voltage (CV) charge durations alongside EIS charge-transfer resistance correlate strongly with internal lithium plating and impedance growth.",
        s["body"],
    ))
    story.append(Paragraph(
        "At the same time, prognostics surveys warn that improper train-test splitting and future-cycle scaling inflate reported accuracy [6]. Selecting early-stopping checkpoints on the test cell or computing global Z-score statistics across all cells leaks target lifespan information. Our Nested LOBO design enforces complete battery-level separation alongside Huber loss [7] and decoupled weight decay [8] for stable generalization.",
        s["body"],
    ))

    story.append(Paragraph("III. DATA AND METHODOLOGY", s["h1"]))
    story.append(Paragraph("A. Data Audit and Exploratory Analysis", s["h2"]))
    story.append(Paragraph("1) Dataset Curation and Nested LOBO Split:", s["h3"]))
    story.append(Paragraph(
        "The raw repository contains 34 NASA MATLAB files (B0005 through B0056). Programmatic auditing (Table I) revealed that 28 files cannot support a unified room-temperature RUL target: 8 files stopped after 28 to 40 cycles while still above 1.56 Ah, B0036 stopped at 20% fade (1.559 Ah), 15 files ran at 4C or 44C with mid-test 4A load drops, and 4 files (B0049 to B0052) terminated after software crashes leaving empty Capacity arrays in B0050 and only 4 valid cycles in B0052.",
        s["body"],
    ))

    t1_data = [
        ["Battery Group", "Files", "Condition", "Status / Reason"],
        ["B0005-07, 18, 33, 34", "6", "24C, 2A CC-CV", "Included (665 cycles)"],
        ["B0025-28, B0029-32", "8", "24C/43C, 28-40 cyc", "Excluded (no EOL)"],
        ["B0036", "1", "24C, 2A (20% fade)", "Excluded (min 1.56Ah)"],
        ["B0038-48, B0053-56", "15", "4C/44C, mixed load", "Excluded (temp/load)"],
        ["B0049-52", "4", "4C, 4-24 cycles", "Excluded (crashed)"],
    ]
    story.append(KeepTogether([
        Paragraph("TABLE I<br/>AUDIT OF ALL 34 NASA BATTERY FILES IN THE REPOSITORY", s["table_title"]),
        ieee_table(t1_data, [1.22 * inch, 0.35 * inch, 0.92 * inch, col_w - 2.49 * inch], highlight_rows=[1]),
        Spacer(1, 4),
    ]))

    story.append(Paragraph(
        "Retaining the six consistent 24C, 2A run-to-failure cells yields 665 cycles (B0005: 122, B0006: 106, B0007: 160, B0018: 93, B0033: 109, B0034: 75) and 575 sliding 16-cycle windows. End-of-life is defined as the first cycle where capacity remains at or below 1.42 Ah for five consecutive cycles. To evaluate generalization without leakage, each of the six batteries serves once as the held-out test battery. Within each outer fold, the remaining five batteries form five inner splits (four training cells, one validation cell) for scaling, early stopping, and ensemble averaging.",
        s["body"],
    ))

    story.append(Paragraph("2) What the Data Show:", s["h3"]))
    story.append(Paragraph(
        "Fig. 1 shows capacity trajectories and normalized charge-transfer resistance (Rct) across the six curated cells. Initial healthy capacity varies from 1.645 Ah (B0034) to 2.025 Ah (B0006), and cycle life ranges from 75 to 160 cycles. Temporary regeneration spikes of +0.05 to +0.25 Ah appear across B0006, B0033, and B0034, while Rct climbs by 20% to 50% as SOH drops toward 70%.",
        s["body"],
    ))
    story.append(KeepTogether([
        scaled_image(os.path.join(results_dir, "fig1_eda_degradation.png"), col_w),
        Paragraph("Fig. 1. Left: capacity fade across the six curated 24C cells relative to the 1.42 Ah sustained EOL threshold. Right: normalized EIS charge-transfer resistance growth as SOH declines.", s["caption"]),
    ]))

    story.append(Paragraph("B. Feature Engineering and Bug Fixes", s["h2"]))
    story.append(Paragraph("1) Leakage Prevention and Initial Pipeline Fixes:", s["h3"]))
    story.append(Paragraph(
        "Four defects in the initial codebase were corrected prior to running experiments: (1) bounds and NaN guards were added to prevent IndexError crashes on empty Capacity arrays (B0050) and ZeroDivisionError on 4-cycle logs (B0052), (2) test-set leakage in train.py caused by passing val_names=[test_battery] into checkpoint selection was eliminated via Nested LOBO, (3) raw discharge voltage and capacity features (which caused negative R2 values when cutoff voltages varied from 2.0V to 2.7V) were replaced by indicators normalized against each cell's first three healthy cycles, and (4) single-axis 34-cell plots were replaced with compact diagnostic panels.",
        s["body"],
    ))
    story.append(Paragraph(
        "All impedance readings (Re, Rct) are forward-filled strictly after the first EIS sweep, and Z-score scaling parameters (mean, std) are computed exclusively from each inner fold's four training cells.",
        s["body"],
    ))

    story.append(Paragraph("2) Three Nested Feature Sets:", s["h3"]))
    t2_data = [
        [Paragraph("Set", s["tbl_hdr_left"]), Paragraph("#", s["tbl_hdr"]), Paragraph("Features Included (All Strictly Causal)", s["tbl_hdr_left"])],
        [Paragraph("Minimal", s["tbl_cell"]), "4", Paragraph("Capacity margin (Q - 1.42), SOH, cycle index, cumulative fade rate", s["tbl_cell"])],
        [Paragraph("Electro-Thermal", s["tbl_cell"]), "10", Paragraph("Minimal + discharge duration ratio, CC ratio, CC fraction, temp rise delta, mean V delta, 5-cycle slope", s["tbl_cell"])],
        [Paragraph("Full Multi-Modal", s["tbl_cell_bold"]), Paragraph("14", s["tbl_hdr"]), Paragraph("Electro-Thermal + 10-cycle slope, Re ratio, Rct ratio, charge temp rise delta", s["tbl_cell_bold"])],
    ]
    story.append(KeepTogether([
        Paragraph("TABLE II<br/>NESTED FEATURE SETS EVALUATED ACROSS ALL MODELS", s["table_title"]),
        ieee_table(t2_data, [0.85 * inch, 0.25 * inch, col_w - 1.10 * inch], highlight_rows=[3]),
        Spacer(1, 3),
    ]))

    story.append(Paragraph("C. Models, Regularization, and Evaluation Metrics", s["h2"]))
    story.append(Paragraph(
        "We compare six predictors spanning physical heuristics, regularized linear regression, and deep sequence architectures:",
        s["body"],
    ))
    story.append(Paragraph("1) <b>Physics Extrapolation Baseline</b>: Estimates remaining cycles as capacity margin divided by cumulative fade rate (zero learned parameters).", s["bullet"]))
    story.append(Paragraph("2) <b>Ridge Regression</b>: L2-penalized linear predictor (alpha = 10.0) fitted on the standardized end-of-window feature vector.", s["bullet"]))
    story.append(Paragraph("3) <b>MLP (16,513 params)</b>: Flattens the 16-cycle window into two hidden layers (64 and 32 GELU units, dropout 0.3).", s["bullet"]))
    story.append(Paragraph("4) <b>1D-CNN (5,697 params)</b>: Two stacked 1D convolutions (kernel size 3, 32 channels) with BatchNorm, GELU, and global average pooling.", s["bullet"]))
    story.append(Paragraph("5) <b>BiLSTM (39,617 params)</b>: Two-layer Bidirectional LSTM (hidden size 32 per direction) with LayerNorm and mean pooling.", s["bullet"]))
    story.append(Paragraph("6) <b>CNN-BiLSTM-Attention (50,946 params)</b>: Stacks the 1D-CNN extractor, 2-layer BiLSTM, LayerNorm, and a learned Temporal Self-Attention head (tanh projection + softmax weights) feeding a 32-unit GELU regressor.", s["bullet"]))
    story.append(Paragraph(
        "Every neural model trains for 100 epochs per inner split using AdamW (lr = 2e-3, weight decay = 1e-3, batch size = 64), CosineAnnealingLR, gradient clipping (max norm 1.0), and Huber loss (delta = 5.0). Accuracy is reported using RMSE, MAE, R2, and mean bias across both per-cell averages and pooled LOBO predictions.",
        s["body"],
    ))

    story.append(Paragraph("IV. EXPERIMENTAL RESULTS AND ANALYSIS", s["h1"]))
    story.append(Paragraph("A. Full-Feature Model Comparison and Generalization", s["h2"]))
    story.append(Paragraph(
        "Table III summarizes held-out Nested LOBO performance on the full 14-feature set, and Table IV details per-battery results for CNN-BiLSTM-Attention alongside Fig. 2.",
        s["body"],
    ))

    t3_data = [
        [
            Paragraph("Model", s["tbl_hdr_left"]),
            Paragraph("Mean<br/>RMSE", s["tbl_hdr"]),
            Paragraph("Mean<br/>MAE", s["tbl_hdr"]),
            Paragraph("Mean<br/>R2", s["tbl_hdr"]),
            Paragraph("Pooled<br/>RMSE", s["tbl_hdr"]),
            Paragraph("Pooled<br/>R2", s["tbl_hdr"]),
        ],
        ["Physics Baseline", f"{ablation['full']['physics']['mean_cell_RMSE']:.2f}", f"{ablation['full']['physics']['mean_cell_MAE']:.2f}", f"{ablation['full']['physics']['mean_cell_R2']:.3f}", f"{ablation['full']['physics']['RMSE']:.2f}", f"{ablation['full']['physics']['R2']:.3f}"],
        ["MLP (64-32)", f"{ablation['full']['mlp']['mean_cell_RMSE']:.2f}", f"{ablation['full']['mlp']['mean_cell_MAE']:.2f}", f"{ablation['full']['mlp']['mean_cell_R2']:.3f}", f"{ablation['full']['mlp']['RMSE']:.2f}", f"{ablation['full']['mlp']['R2']:.3f}"],
        ["1D-CNN", f"{ablation['full']['cnn1d']['mean_cell_RMSE']:.2f}", f"{ablation['full']['cnn1d']['mean_cell_MAE']:.2f}", f"{ablation['full']['cnn1d']['mean_cell_R2']:.3f}", f"{ablation['full']['cnn1d']['RMSE']:.2f}", f"{ablation['full']['cnn1d']['R2']:.3f}"],
        ["Ridge (alpha=10)", f"{ablation['full']['ridge']['mean_cell_RMSE']:.2f}", f"{ablation['full']['ridge']['mean_cell_MAE']:.2f}", f"{ablation['full']['ridge']['mean_cell_R2']:.3f}", f"{ablation['full']['ridge']['RMSE']:.2f}", f"{ablation['full']['ridge']['R2']:.3f}"],
        ["BiLSTM (2-layer)", f"{ablation['full']['bilstm']['mean_cell_RMSE']:.2f}", f"{ablation['full']['bilstm']['mean_cell_MAE']:.2f}", f"{ablation['full']['bilstm']['mean_cell_R2']:.3f}", f"{ablation['full']['bilstm']['RMSE']:.2f}", f"{ablation['full']['bilstm']['R2']:.3f}"],
        ["CNN-BiLSTM-Attn", f"{ablation['full']['cnn_bilstm_attn']['mean_cell_RMSE']:.2f}", f"{ablation['full']['cnn_bilstm_attn']['mean_cell_MAE']:.2f}", f"{ablation['full']['cnn_bilstm_attn']['mean_cell_R2']:.3f}", f"{ablation['full']['cnn_bilstm_attn']['RMSE']:.2f}", f"{ablation['full']['cnn_bilstm_attn']['R2']:.3f}"],
    ]
    story.append(KeepTogether([
        Paragraph("TABLE III<br/>FULL-FEATURE LOBO MODEL COMPARISON (14 FEATURES)", s["table_title"]),
        ieee_table(t3_data, [1.05 * inch, 0.50 * inch, 0.50 * inch, 0.50 * inch, 0.52 * inch, col_w - 3.07 * inch], highlight_rows=[6]),
        Spacer(1, 3),
    ]))

    t4_data = [["Test Cell", "Cycles", "RMSE", "MAE", "R2", "Bias"]]
    cycle_map = {"B0005": 122, "B0006": 106, "B0007": 160, "B0018": 93, "B0033": 109, "B0034": 75}
    for b in ["B0005", "B0006", "B0007", "B0018", "B0033", "B0034"]:
        m = metrics[b]
        t4_data.append([b, str(cycle_map[b]), f"{m['RMSE']:.2f}", f"{m['MAE']:.2f}", f"{m['R2']:.3f}", f"{m['Bias']:+.2f}"])
    story.append(KeepTogether([
        Paragraph("TABLE IV<br/>PER-BATTERY CNN-BILSTM-ATTENTION LOBO RESULTS", s["table_title"]),
        ieee_table(t4_data, [0.65 * inch, 0.48 * inch, 0.58 * inch, 0.58 * inch, 0.58 * inch, col_w - 2.87 * inch]),
        Spacer(1, 3),
    ]))

    story.append(KeepTogether([
        scaled_image(os.path.join(results_dir, "fig2_rul_trajectories.png"), col_w),
        Paragraph("Fig. 2. Predicted vs. actual RUL trajectories across all six held-out test batteries on the 14-feature set.", s["caption"]),
    ]))

    story.append(Paragraph(
        "Three results stand out in Tables III and IV. First, CNN-BiLSTM-Attention achieves the best mean cell RMSE (15.58 cycles), MAE (14.08 cycles), and mean R2 (0.685), improving mean RMSE by 18.8% over Ridge (19.19) and 56.6% over physics extrapolation (35.94). Second, all six test cells achieve positive R2, with five of six between 0.706 and 0.936. Third, Fig. 2 shows why sequence modeling outperforms Ridge on noisy cells: on B0034, Ridge predictions swing between 25 and 68 cycles around regeneration spikes, whereas CNN-BiLSTM-Attention produces a smooth trajectory (RMSE = 8.03, R2 = 0.785).",
        s["body"],
    ))

    story.append(Paragraph("B. Feature-Set and Architecture Ablation", s["h2"]))
    story.append(Paragraph(
        "Table V and Fig. 3 separate the impact of multi-modal features from network architecture across all three nested feature sets.",
        s["body"],
    ))

    t5_data = [
        ["Feature Set", "Ridge", "MLP", "1D-CNN", "BiLSTM", "Hybrid"],
        ["Minimal (4)", f"{ablation['minimal']['ridge']['mean_cell_RMSE']:.2f}", f"{ablation['minimal']['mlp']['mean_cell_RMSE']:.2f}", f"{ablation['minimal']['cnn1d']['mean_cell_RMSE']:.2f}", f"{ablation['minimal']['bilstm']['mean_cell_RMSE']:.2f}", f"{ablation['minimal']['cnn_bilstm_attn']['mean_cell_RMSE']:.2f}"],
        ["Electro-Therm (10)", f"{ablation['electro_thermal']['ridge']['mean_cell_RMSE']:.2f}", f"{ablation['electro_thermal']['mlp']['mean_cell_RMSE']:.2f}", f"{ablation['electro_thermal']['cnn1d']['mean_cell_RMSE']:.2f}", f"{ablation['electro_thermal']['bilstm']['mean_cell_RMSE']:.2f}", f"{ablation['electro_thermal']['cnn_bilstm_attn']['mean_cell_RMSE']:.2f}"],
        ["Full Multi-Modal (14)", f"{ablation['full']['ridge']['mean_cell_RMSE']:.2f}", f"{ablation['full']['mlp']['mean_cell_RMSE']:.2f}", f"{ablation['full']['cnn1d']['mean_cell_RMSE']:.2f}", f"{ablation['full']['bilstm']['mean_cell_RMSE']:.2f}", f"{ablation['full']['cnn_bilstm_attn']['mean_cell_RMSE']:.2f}"],
    ]
    story.append(KeepTogether([
        Paragraph("TABLE V<br/>MEAN CELL LOBO RMSE (CYCLES) ACROSS FEATURE SETS AND MODELS", s["table_title"]),
        ieee_table(t5_data, [1.05 * inch, 0.48 * inch, 0.48 * inch, 0.50 * inch, 0.52 * inch, col_w - 3.03 * inch], highlight_rows=[3]),
        Spacer(1, 3),
    ]))

    story.append(KeepTogether([
        scaled_image(os.path.join(results_dir, "fig3_ablation_comparison.png"), col_w),
        Paragraph("Fig. 3. Left: mean LOBO RMSE across nested feature sets and architectures. Right: pooled predicted vs. actual RUL scatter for CNN-BiLSTM-Attention.", s["caption"]),
    ]))

    story.append(Paragraph(
        "Adding electro-thermal charge and discharge indicators reduces RMSE cleanly for Ridge (21.57 to 19.19), BiLSTM (18.62 to 16.18), and CNN-BiLSTM-Attention (17.07 to 15.15 on 10 features and 15.58 on 14 features). In contrast, the flat MLP degrades monotonically as input dimensionality grows (17.86 to 23.74) because flattening 16 time steps into 224 dense inputs invites parameter memorization. Comparing the 14-feature architectures also confirms that every stage of the hybrid design contributes: 1D-CNN alone (21.41) lacks long-term memory, BiLSTM alone (16.18) misses local slope extraction and attention weighting, and combining all three yields the best accuracy (15.58).",
        s["body"],
    ))

    story.append(Paragraph("C. Over- and Underfitting Check", s["h2"]))
    story.append(Paragraph(
        "Fig. 4 compares training and validation RMSE across Ridge regularization strengths and neural training epochs. For Ridge, small penalties (alpha <= 1.0) overfit training cells heavily (train RMSE 6.1 vs. validation 28.2 to 30.7), while alpha = 10 to 50 balances bias and variance near 19.8 to 21.6 cycles before underfitting emerges at alpha = 1000. For BiLSTM and CNN-BiLSTM-Attention, validation RMSE reaches its minimum near epochs 20 to 25 (around 19.7 to 20.2 cycles) while training RMSE continues dropping toward 10 cycles. Monitoring the strictly separated inner validation battery for early stopping prevents late-epoch memorization.",
        s["body"],
    ))
    story.append(KeepTogether([
        scaled_image(os.path.join(results_dir, "fig4_overfitting_check.png"), col_w),
        Paragraph("Fig. 4. Training vs. validation RMSE curves for Ridge alpha sweep (left), BiLSTM (middle), and CNN-BiLSTM-Attention (right).", s["caption"]),
    ]))

    story.append(Paragraph("D. What Drives Predictions", s["h2"]))
    story.append(Paragraph(
        "Standardizing all 14 inputs before fitting Ridge (alpha = 10) reveals the strongest physical drivers across the 575 modeled windows (Table VI). Elapsed cycle index carries the largest negative coefficient (-24.05), acting as the baseline aging clock, while cumulative fade rate (-6.14) and discharge temperature rise delta (-7.20) penalize cells that heat up faster or lose capacity rapidly. Conversely, capacity margin (+5.99), SOH (+3.33), mean voltage delta (+9.75), and normalized charge-transfer resistance (+13.42) capture remaining electrochemical headroom and impedance shifts.",
        s["body"],
    ))
    t6_drv = [
        [Paragraph("Feature", s["tbl_hdr_left"]), Paragraph("Ridge Beta", s["tbl_hdr"]), Paragraph("Physical Interpretation", s["tbl_hdr_left"])],
        [Paragraph("cycle_idx", s["tbl_cell"]), "-24.05", Paragraph("Primary cumulative usage clock", s["tbl_cell"])],
        [Paragraph("rct_ratio", s["tbl_cell"]), "+13.42", Paragraph("Relative charge-transfer resistance shift", s["tbl_cell"])],
        [Paragraph("dis_v_mean_delta", s["tbl_cell"]), "+9.75", Paragraph("Higher terminal voltage signals healthier cell", s["tbl_cell"])],
        [Paragraph("dis_temp_delta", s["tbl_cell"]), "-7.20", Paragraph("Greater Joule heating tracks degradation", s["tbl_cell"])],
        [Paragraph("cc_ratio_init", s["tbl_cell"]), "-6.47", Paragraph("Collinear offset vs. CC fraction", s["tbl_cell"])],
        [Paragraph("cum_fade_rate", s["tbl_cell"]), "-6.14", Paragraph("Faster capacity fade shortens RUL", s["tbl_cell"])],
        [Paragraph("cap_margin / soh", s["tbl_cell"]), "+5.99 / +3.33", Paragraph("Direct remaining capacity headroom", s["tbl_cell"])],
    ]
    story.append(KeepTogether([
        Paragraph("TABLE VI<br/>TOP STANDARDIZED RIDGE WEIGHTS ON FULL 14-FEATURE SET", s["table_title"]),
        ieee_table(t6_drv, [0.95 * inch, 0.58 * inch, col_w - 1.53 * inch]),
        Spacer(1, 3),
    ]))

    story.append(Paragraph("E. Error Stratification and Attention Behavior", s["h2"]))
    story.append(Paragraph(
        "Stratifying the 575 pooled test predictions by RUL stage and capacity regeneration events (Table VII, Fig. 5) explains where the remaining error concentrates.",
        s["body"],
    ))

    t7_data = [
        [
            Paragraph("Subgroup", s["tbl_hdr_left"]),
            Paragraph("n", s["tbl_hdr"]),
            Paragraph("Ridge<br/>MAE", s["tbl_hdr"]),
            Paragraph("Hybrid<br/>MAE", s["tbl_hdr"]),
            Paragraph("Ridge<br/>Bias", s["tbl_hdr"]),
            Paragraph("Hybrid<br/>Bias", s["tbl_hdr"]),
        ],
        ["Early (>80 cyc)", str(err["stage"]["Early (>80)"]["count"]), f"{err['stage']['Early (>80)']['ridge']['MAE']:.2f}", f"{err['stage']['Early (>80)']['cnn_bilstm_attn']['MAE']:.2f}", f"{err['stage']['Early (>80)']['ridge']['Bias']:+.1f}", f"{err['stage']['Early (>80)']['cnn_bilstm_attn']['Bias']:+.1f}"],
        ["Mid (40-80 cyc)", str(err["stage"]["Mid (40-80)"]["count"]), f"{err['stage']['Mid (40-80)']['ridge']['MAE']:.2f}", f"{err['stage']['Mid (40-80)']['cnn_bilstm_attn']['MAE']:.2f}", f"{err['stage']['Mid (40-80)']['ridge']['Bias']:+.1f}", f"{err['stage']['Mid (40-80)']['cnn_bilstm_attn']['Bias']:+.1f}"],
        ["Late (<40 cyc)", str(err["stage"]["Late (<40)"]["count"]), f"{err['stage']['Late (<40)']['ridge']['MAE']:.2f}", f"{err['stage']['Late (<40)']['cnn_bilstm_attn']['MAE']:.2f}", f"{err['stage']['Late (<40)']['ridge']['Bias']:+.1f}", f"{err['stage']['Late (<40)']['cnn_bilstm_attn']['Bias']:+.1f}"],
        ["Normal Fade", str(err["regeneration"]["Normal Fade"]["count"]), f"{err['regeneration']['Normal Fade']['ridge']['MAE']:.2f}", f"{err['regeneration']['Normal Fade']['cnn_bilstm_attn']['MAE']:.2f}", f"{err['regeneration']['Normal Fade']['ridge']['Bias']:+.1f}", f"{err['regeneration']['Normal Fade']['cnn_bilstm_attn']['Bias']:+.1f}"],
        ["Regen (>0.015Ah)", str(err["regeneration"]["Regeneration Jump (>0.015Ah)"]["count"]), f"{err['regeneration']['Regeneration Jump (>0.015Ah)']['ridge']['MAE']:.2f}", f"{err['regeneration']['Regeneration Jump (>0.015Ah)']['cnn_bilstm_attn']['MAE']:.2f}", f"{err['regeneration']['Regeneration Jump (>0.015Ah)']['ridge']['Bias']:+.1f}", f"{err['regeneration']['Regeneration Jump (>0.015Ah)']['cnn_bilstm_attn']['Bias']:+.1f}"],
    ]
    story.append(KeepTogether([
        Paragraph("TABLE VII<br/>TEST ERROR STRATIFICATION BY RUL STAGE AND REGENERATION", s["table_title"]),
        ieee_table(t7_data, [0.98 * inch, 0.30 * inch, 0.56 * inch, 0.58 * inch, 0.56 * inch, col_w - 2.98 * inch], highlight_rows=[5]),
        Spacer(1, 3),
    ]))

    story.append(KeepTogether([
        scaled_image(os.path.join(results_dir, "fig5_error_analysis.png"), col_w),
        Paragraph("Fig. 5. Left: MAE across early, mid, and late RUL stages. Right: mean temporal attention weights learned across the 16-cycle lookback window.", s["caption"]),
    ]))

    story.append(Paragraph(
        "CNN-BiLSTM-Attention improves Mid-life MAE from 18.23 to 14.42 cycles and Late-life MAE from 14.80 to 11.10 cycles, which is the most safety-critical operating region near replacement. On the 59 cycles exhibiting positive capacity regeneration jumps (>0.015 Ah), the hybrid model reduces MAE by 35% compared to Ridge (11.64 vs. 17.92 cycles). Fig. 5 (right) shows how the attention module achieves this stability: instead of reacting exclusively to the newest noisy cycle at offset 0 (weight 0.038), it places higher weight on earlier anchor steps (0.091 at offset -15) and integrates the full 16-cycle context. Early-life error (>80 RUL) remains high across all models primarily because B0007 lasts 160 cycles, creating an out-of-range ceiling when training folds only span 75 to 122 cycles.",
        s["body"],
    ))

    story.append(Paragraph("V. CONCLUSION AND FUTURE WORK", s["h1"]))
    story.append(Paragraph(
        "Under strict Nested LOBO validation across six curated NASA cells, our hybrid CNN-BiLSTM-Attention architecture delivers the strongest overall accuracy (mean RMSE = 15.58 cycles, mean R2 = 0.685), outperforming physics extrapolation, Ridge regression, MLP, 1D-CNN, and BiLSTM baselines. Careful data auditing, causal baseline normalization, and inner-fold checkpoint selection proved decisive in turning negative R2 prototypes into reliable cross-cell generalization.",
        s["body"],
    ))
    story.append(Paragraph(
        "Because cross-cell RUL accuracy is bounded by the narrow diversity of room-temperature training lifespans (especially underpredicting outlier long-lived cells like B0007 in early life), future work should incorporate multi-temperature transfer learning across cold (4C) and elevated (43C) cycling protocols using temperature-conditioned normalization, as well as probabilistic prediction intervals for safety-critical battery scheduling.",
        s["body"],
    ))

    story.append(Paragraph("VI. REFERENCES", s["h1"]))
    refs = [
        "[1] B. Saha and K. Goebel, \"Battery Data Set,\" NASA Prognostics Data Repository, NASA Ames Research Center, Moffett Field, CA, USA, 2007.",
        "[2] Y. Zhang, R. Xiong, H. He, and M. G. Pecht, \"Long short-term memory recurrent neural network for remaining useful life prediction of lithium-ion batteries,\" IEEE Trans. Veh. Technol., vol. 67, no. 7, pp. 5695-5705, 2018.",
        "[3] L. Ren, J. Dong, X. Wang, Z. Meng, L. Zhao, and M. J. Deen, \"A data-driven auto-CNN-LSTM prediction model for lithium-ion battery remaining useful life,\" IEEE Trans. Ind. Informat., vol. 17, no. 5, pp. 3478-3487, 2021.",
        "[4] K. Liu, Y. Shang, Q. Ouyang, and W. D. Widanage, \"A data-driven approach with uncertainty quantification for predicting future capacities and remaining useful life of lithium-ion battery,\" IEEE Trans. Ind. Electron., vol. 68, no. 4, pp. 3170-3180, 2021.",
        "[5] J. Wu, C. Zhang, and Z. Chen, \"An online method for lithium-ion battery remaining useful life estimation using importance sampling and neural networks,\" Appl. Energy, vol. 173, pp. 134-140, 2016.",
        "[6] S. Kaufman, S. Rosset, C. Perlich, and O. Stitelman, \"Leakage in data mining: Formulation, detection, and avoidance,\" ACM Trans. Knowl. Discov. Data, vol. 6, no. 4, pp. 1-21, 2012.",
        "[7] P. J. Huber, \"Robust estimation of a location parameter,\" Ann. Math. Statist., vol. 35, no. 1, pp. 73-101, 1964.",
        "[8] I. Loshchilov and F. Hutter, \"Decoupled weight decay regularization,\" in Proc. Int. Conf. Learn. Represent. (ICLR), 2019.",
    ]
    for r in refs:
        story.append(Paragraph(r, s["ref"]))

    doc.build(story)
    print(f"Report written to {out_path}")


if __name__ == "__main__":
    build_report()

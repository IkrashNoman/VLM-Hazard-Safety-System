"""
13_build_docx_report.py
-----------------------
Builds an editable Word report `AI_CEP_Report.docx`:
  - NO title page (starts directly at Section 1)
  - Black text and thin black borders throughout
  - ALL figures, charts, blurred privacy samples, demo predictions, and
    Web UI screenshots embedded in FULL COLOR (exactly as they look)
  - Covers every CLO-3 (16 marks) and CLO-4 (20 marks) rubric criterion
    from AI_CEP.pdf in an authentic engineering-student style.
"""

from pathlib import Path

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_ALIGN_VERTICAL
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Inches, Pt, RGBColor

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "output"
DOCX_PATH = ROOT / "AI_CEP_Report.docx"
BLACK = RGBColor(0x00, 0x00, 0x00)


def set_cell_shading(cell, hex_color: str) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    tc_pr.append(parse_xml(f'<w:shd {nsdecls("w")} w:fill="{hex_color}"/>'))


def set_table_borders(table) -> None:
    tbl_pr = table._tbl.tblPr
    borders = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        '<w:top w:val="single" w:sz="6" w:space="0" w:color="000000"/>'
        '<w:left w:val="single" w:sz="6" w:space="0" w:color="000000"/>'
        '<w:bottom w:val="single" w:sz="6" w:space="0" w:color="000000"/>'
        '<w:right w:val="single" w:sz="6" w:space="0" w:color="000000"/>'
        '<w:insideH w:val="single" w:sz="4" w:space="0" w:color="000000"/>'
        '<w:insideV w:val="single" w:sz="4" w:space="0" w:color="000000"/>'
        '</w:tblBorders>'
    )
    tbl_pr.append(borders)


def add_p_border_bottom(paragraph) -> None:
    p_pr = paragraph._p.get_or_add_pPr()
    p_bdr = parse_xml(
        f'<w:pBdr {nsdecls("w")}>'
        '<w:bottom w:val="single" w:sz="8" w:space="2" w:color="000000"/>'
        '</w:pBdr>'
    )
    p_pr.append(p_bdr)


def add_page_number_footer(section) -> None:
    footer = section.footer
    p = footer.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    run = p.add_run("Page ")
    run.font.name = "Times New Roman"
    run.font.size = Pt(9)
    run.font.color.rgb = BLACK

    fld1 = OxmlElement("w:fldSimple")
    fld1.set(qn("w:instr"), "PAGE")
    p._p.append(fld1)

    run2 = p.add_run(" of ")
    run2.font.name = "Times New Roman"
    run2.font.size = Pt(9)
    run2.font.color.rgb = BLACK

    fld2 = OxmlElement("w:fldSimple")
    fld2.set(qn("w:instr"), "NUMPAGES")
    p._p.append(fld2)


def add_text(doc, text: str, bold_prefix: str | None = None, size: float = 10.5, space_after: float = 5, align=WD_ALIGN_PARAGRAPH.JUSTIFY):
    p = doc.add_paragraph()
    p.alignment = align
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(space_after)
    p.paragraph_format.line_spacing = 1.15
    if bold_prefix:
        rb = p.add_run(bold_prefix)
        rb.bold = True
        rb.font.name = "Times New Roman"
        rb.font.size = Pt(size)
        rb.font.color.rgb = BLACK
    r = p.add_run(text)
    r.font.name = "Times New Roman"
    r.font.size = Pt(size)
    r.font.color.rgb = BLACK
    return p


def add_bullet(doc, bold_prefix: str, text: str):
    p = doc.add_paragraph(style="List Bullet")
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(2.5)
    p.paragraph_format.line_spacing = 1.12
    rb = p.add_run(bold_prefix)
    rb.bold = True
    rb.font.name = "Times New Roman"
    rb.font.size = Pt(10.0)
    rb.font.color.rgb = BLACK
    r = p.add_run(text)
    r.font.name = "Times New Roman"
    r.font.size = Pt(10.0)
    r.font.color.rgb = BLACK
    return p


def add_h2(doc, title: str, page_break: bool = False):
    if page_break:
        doc.add_page_break()
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(11 if not page_break else 2)
    p.paragraph_format.space_after = Pt(4)
    p.paragraph_format.keep_with_next = True
    r = p.add_run(title)
    r.bold = True
    r.font.name = "Times New Roman"
    r.font.size = Pt(12.5)
    r.font.color.rgb = BLACK
    add_p_border_bottom(p)
    return p


def add_h3(doc, title: str, page_break: bool = False):
    if page_break:
        doc.add_page_break()
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(8 if not page_break else 2)
    p.paragraph_format.space_after = Pt(3)
    p.paragraph_format.keep_with_next = True
    r = p.add_run(title)
    r.bold = True
    r.font.name = "Times New Roman"
    r.font.size = Pt(10.8)
    r.font.color.rgb = BLACK
    return p


def add_styled_table(doc, headers: list[str], rows: list[list[str]], col_widths: list[float] | None = None, font_size: float = 8.6):
    table = doc.add_table(rows=1 + len(rows), cols=len(headers))
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    set_table_borders(table)

    hdr_cells = table.rows[0].cells
    for i, h in enumerate(headers):
        c = hdr_cells[i]
        c.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        set_cell_shading(c, "EFEFEF")
        p = c.paragraphs[0]
        p.paragraph_format.space_before = Pt(1.5)
        p.paragraph_format.space_after = Pt(1.5)
        r = p.add_run(h)
        r.bold = True
        r.font.name = "Times New Roman"
        r.font.size = Pt(font_size)
        r.font.color.rgb = BLACK

    for r_idx, row_vals in enumerate(rows, start=1):
        cells = table.rows[r_idx].cells
        for c_idx, val in enumerate(row_vals):
            c = cells[c_idx]
            c.vertical_alignment = WD_ALIGN_VERTICAL.TOP
            p = c.paragraphs[0]
            p.paragraph_format.space_before = Pt(1.5)
            p.paragraph_format.space_after = Pt(1.5)
            r = p.add_run(val)
            r.font.name = "Times New Roman"
            r.font.size = Pt(font_size)
            r.font.color.rgb = BLACK

    if col_widths:
        for row in table.rows:
            for i, w in enumerate(col_widths):
                row.cells[i].width = Inches(w)

    spacer = doc.add_paragraph()
    spacer.paragraph_format.space_before = Pt(0)
    spacer.paragraph_format.space_after = Pt(4)
    return table


def add_figure(doc, img_path: Path, caption: str, width_in: float = 6.3):
    p_img = doc.add_paragraph()
    p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_img.paragraph_format.space_before = Pt(4)
    p_img.paragraph_format.space_after = Pt(2)
    p_img.paragraph_format.keep_with_next = True
    p_img.add_run().add_picture(str(img_path), width=Inches(width_in))

    p_cap = doc.add_paragraph()
    p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_cap.paragraph_format.space_before = Pt(0)
    p_cap.paragraph_format.space_after = Pt(6)
    rc = p_cap.add_run(caption)
    rc.italic = True
    rc.font.name = "Times New Roman"
    rc.font.size = Pt(8.8)
    rc.font.color.rgb = BLACK


def add_image_row(doc, items: list[tuple[Path, str]], img_width_in: float, row_caption: str | None = None):
    tbl = doc.add_table(rows=2, cols=len(items))
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    # Borderless layout grid for clean side-by-side images
    tbl_pr = tbl._tbl.tblPr
    tbl_pr.append(
        parse_xml(
            f'<w:tblBorders {nsdecls("w")}>'
            '<w:top w:val="none"/><w:left w:val="none"/><w:bottom w:val="none"/>'
            '<w:right w:val="none"/><w:insideH w:val="none"/><w:insideV w:val="none"/>'
            '</w:tblBorders>'
        )
    )
    for i, (path, subcap) in enumerate(items):
        p0 = tbl.rows[0].cells[i].paragraphs[0]
        p0.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p0.paragraph_format.space_after = Pt(1)
        p0.add_run().add_picture(str(path), width=Inches(img_width_in))

        p1 = tbl.rows[1].cells[i].paragraphs[0]
        p1.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p1.paragraph_format.space_after = Pt(2)
        rc = p1.add_run(subcap)
        rc.italic = True
        rc.font.name = "Times New Roman"
        rc.font.size = Pt(8.1)
        rc.font.color.rgb = BLACK

    if row_caption:
        p_cap = doc.add_paragraph()
        p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p_cap.paragraph_format.space_before = Pt(1)
        p_cap.paragraph_format.space_after = Pt(6)
        rc = p_cap.add_run(row_caption)
        rc.italic = True
        rc.font.name = "Times New Roman"
        rc.font.size = Pt(8.6)
        rc.font.color.rgb = BLACK


def main() -> None:
    doc = Document()
    section = doc.sections[0]
    section.page_width = Inches(8.27)   # A4
    section.page_height = Inches(11.69)
    section.top_margin = Inches(0.65)
    section.bottom_margin = Inches(0.65)
    section.left_margin = Inches(0.65)
    section.right_margin = Inches(0.65)
    add_page_number_footer(section)

    # Normal style defaults -> black Times New Roman
    normal = doc.styles["Normal"]
    normal.font.name = "Times New Roman"
    normal.font.size = Pt(10.2)
    normal.font.color.rgb = BLACK

    # Header block (NO title page — starts immediately on Page 1)
    p_title = doc.add_paragraph()
    p_title.paragraph_format.space_before = Pt(0)
    p_title.paragraph_format.space_after = Pt(2)
    rt = p_title.add_run("RESPONSIBLE VISION-LANGUAGE MODEL FOR PUBLIC SAFETY")
    rt.bold = True
    rt.font.name = "Times New Roman"
    rt.font.size = Pt(14.5)
    rt.font.color.rgb = BLACK
    add_p_border_bottom(p_title)

    add_text(
        doc,
        "Artificial Intelligence — Complex Engineering Problem (CEP) | Total Marks: 36 (CLO-3: 16, CLO-4: 20) | Repository: VLM-Hazard-Safety-System",
        size=9.2,
        space_after=8,
        align=WD_ALIGN_PARAGRAPH.LEFT,
    )

    # SECTION 1
    add_h2(doc, "1. Problem Formulation and Requirements (CLO-3, Task 1)")
    add_text(
        doc,
        "Public environments such as university corridors, sidewalks, transit zones, and building entrances regularly "
        "develop temporary safety hazards—including open manholes, stairs, traffic cones, dustbins, electrical boxes, "
        "misplaced furniture, and encroaching vehicles. Manually watching CCTV feeds continuously is expensive and prone "
        "to fatigue. This project designs and evaluates a human-in-the-loop vision-language decision-support system that "
        "analyzes public-scene images, identifies potential hazards, produces grounded textual explanations, and abstains "
        "for manual human review when visual evidence is weak, dark, or conflicting."
    )

    add_h3(doc, "1.1 Stakeholders, Operating Assumptions, and Hazard Ontology")
    add_bullet(doc, "Primary Users: ", "Campus/municipal safety officers, facilities supervisors, and accessibility coordinators who inspect flagged images before taking physical action.")
    add_bullet(doc, "Affected Public: ", "Pedestrians, visually impaired individuals, wheelchair users, and commuters moving through monitored spaces.")
    add_bullet(doc, "Operating Assumptions: ", "Images come from street/pedestrian-level or fixed cameras under variable lighting (clear daylight, clutter, shadows, low light/rain). The prototype runs locally on modest hardware (4 GB VRAM GPU) strictly as advisory decision support.")
    add_bullet(doc, "Hazard Ontology (ROD-Dataset, 25 Classes): ", "High-Risk Obstacles (9): Manhole, Stairs, Traffic Cone, Traffic Barrel, Electrical Box, Electrical Pole, Fire hydrant, Dustbin, Bicycle Rack. Medium-Risk Objects (9): Chair, Plant Pot, Bench, Guard rail, Car, Truck, Bus, Motorcycle, Bike (active hazard when box area >= 8% of frame). Low-Risk/Contextual (7): Building, Road, Tree, Pedestrian crosswalk, Traffic sign, Person, Dog.")

    add_h3(doc, "1.2 Failure Consequences and Conflicting Constraints (WP2)")
    add_text(
        doc,
        "In public safety, errors are asymmetric: a false negative (missed hazard) can cause trips, falls, or collisions, "
        "whereas false positives create alert fatigue and wasted staff effort. Our design therefore balances six competing "
        "constraints: (1) high recall vs. low false-alarm rate, (2) accuracy vs. inference latency, (3) neural accuracy vs. "
        "symbolic interpretability, (4) scene utility vs. bystander privacy, (5) consistent fairness across lighting conditions, "
        "and (6) automation efficiency vs. human oversight."
    )

    add_styled_table(
        doc,
        ["Success Criterion", "Target", "Achieved", "Engineering Rationale"],
        [
            ["25-Class Detection Quality", "mAP@50 >= 0.80", "0.8969", "Strong localization across 1,000 held-out test images."],
            ["Hazard Recall (Safety Priority)", "Recall >= 0.90", "0.9900", "Minimizes missed hazards on shared CEP test set (n=200)."],
            ["Detector Latency (4 GB GPU)", "<= 50 ms / img", "8.0–14.3 ms", "YOLOv8s enables near-real-time screening on Quadro T1000."],
            ["Interpretability & Auditability", "100% logged", "100%", "Every decision logs rules fired, scores, caption, and action."],
            ["Safe Uncertainty Handling", "Abstain on conflict", "Active", "Auto-abstains on borderline scores or low-light conflicts."],
        ],
        col_widths=[1.75, 1.2, 1.0, 2.95],
    )

    add_h3(doc, "1.3 Dataset Provenance and Critical Data-Quality Fix")
    add_text(
        doc,
        "We used the openly published ROD-Dataset (Kaggle: abtinzandi/obstacle-detection-dataset), containing 24,326 "
        "annotated images across 25 public-environment classes. Our validation script (Scripts/01_checking_dataset.py) "
        "confirmed zero missing pairs and zero corrupt images—but discovered a major format defect: although "
        "class_distribution.csv reported 40,195 boxes, only 35,057 lines were standard 5-column YOLO bounding boxes. "
        "The remaining 5,138 lines were polygon segmentation coordinates (e.g., Manhole dropped from 2,501 to 118 boxes "
        "if ignored). In Scripts/02_prepare_dataset.py, we converted all 5,138 polygons into tight YOLO bounding boxes "
        "(recovering 100% — 40,195/40,195 boxes), corrected 'Teraffic Barrel' to 'Traffic Barrel', and built: (a) a balanced "
        "subset (2,500 train / 500 val / 500 test) for fast benchmarking, (b) a balanced large split (6,000 train / 1,000 val / "
        "1,000 test) for final detector training, and (c) a shared 400-image CEP evaluation manifest (200 valid, 200 test; "
        "50% hazard / 50% safe across clear, cluttered_occluded, and low_light)."
    )

    # SECTION 2
    add_h2(doc, "2. Hybrid Architecture and Design Justification (CLO-3, Task 3)")
    add_text(
        doc,
        "The implemented pipeline integrates fast object detection, zero-shot vision-language captioning, interpretable "
        "symbolic rules, validation-only Genetic Algorithm (GA) optimization, automated privacy blurring, and mandatory "
        "human-in-the-loop safeguards. Figure 1 shows the complete architecture in full color."
    )
    add_figure(
        doc,
        OUT / "10_architecture_diagram.png",
        "Figure 1: Hybrid responsible vision-language architecture with GA-tuned weights (validation only), neuro-symbolic coupling, privacy control, and three-way human review routing.",
        width_in=6.7,
    )

    add_styled_table(
        doc,
        ["Component", "Selected Choice", "Justification Against Alternatives & Constraints"],
        [
            ["Privacy Gate", "GT + YOLOv8s Person Blur", "Gaussian blur (radius 24, +12% padding) protects bystanders locally without introducing risky face-recognition models."],
            ["Neural Detector", "Fine-tuned YOLOv8s (416 px, AMP)", "Beat YOLOv8n and YOLO11n on Recall (+3.6%), F1, mAP@50, and mAP@50-95 while using only 1.95 GB of our 4 GB VRAM."],
            ["Vision-Language Model", "BLIP-base (FP16 zero-shot)", "Compact (<1 GB VRAM) compared to 7B+ LLaVA models; produces readable scene descriptions without large-scale training."],
            ["Symbolic Engine", "4 IF-THEN safety rules", "Encodes risk tier, proximity (>=8% area), clutter (>=4 boxes), and low-light caution (<85) with exact audit traces."],
            ["Optimizer", "Genetic Algorithm (valid only)", "Handles non-differentiable safety fitness jointly tuning weights, thresholds, low-light boost, and abstention margin."],
            ["Safeguard Layer", "Abstention + human escalation", "Routes borderline scores (+/-0.0653 of 0.3708) or low-light YOLO-BLIP conflicts (>=0.55) to manual Safety Officer review."],
        ],
        col_widths=[1.3, 1.85, 3.75],
    )

    # SECTION 3
    add_h2(doc, "3. Comparative Analysis of Four AI Paradigms (CLO-3, Task 2)")
    add_text(
        doc,
        "We benchmarked three lightweight pretrained YOLO architectures on the identical balanced subset (10 epochs, "
        "imgsz=416, batch=8, AMP on Quadro T1000). YOLO11n achieved the fastest latency (3.27 ms) and highest Precision "
        "(0.8635), but YOLOv8s won on Recall (+3.6%), F1 (0.8337), mAP@50 (0.8702), and mAP@50-95 (0.6658)—making it the "
        "stronger public-safety choice where missed hazards carry greater harm."
    )

    add_styled_table(
        doc,
        ["Model", "Params (M)", "Precision", "Recall", "F1", "mAP@50", "mAP@50-95", "Latency (ms)", "Train (s)"],
        [
            ["YOLOv8n", "3.14", "0.8489", "0.7931", "0.8200", "0.8585", "0.6542", "3.40", "413.2"],
            ["YOLO11n", "2.61", "0.8635", "0.7981", "0.8295", "0.8586", "0.6559", "3.27", "429.2"],
            ["YOLOv8s (Selected)", "11.15", "0.8331", "0.8343", "0.8337", "0.8702", "0.6658", "8.28", "804.4"],
        ],
        col_widths=[1.25, 0.72, 0.72, 0.65, 0.65, 0.72, 0.78, 0.78, 0.63],
        font_size=8.2,
    )

    add_text(
        doc,
        "Training the winning YOLOv8s longer (15 epochs, cosine LR, HSV low-light augmentation) on the large split "
        "(6,000 train / 1,000 val / 1,000 test) boosted performance to Val mAP@50 = 0.8913 (mAP@50-95 = 0.7137, F1 = 0.8510) "
        "and Held-Out Test mAP@50 = 0.8969 (mAP@50-95 = 0.7202, P = 0.868, R = 0.868, F1 = 0.8679, 8.0 ms/img)."
    )

    add_image_row(
        doc,
        [
            (OUT / "03_detector_comparison.png", "Figure 2: Detector benchmark on subset split."),
            (OUT / "07_ga_convergence.png", "Figure 3: GA convergence (validation split only)."),
        ],
        img_width_in=3.25,
    )

    add_h3(doc, "3.1 Genetic Algorithm Tuning (Validation Split Only)")
    add_text(
        doc,
        "A Genetic Algorithm (60 population, 50 generations, elitism 6, tournament k=4, mutation 0.25) tuned 7 genes "
        "strictly on split == 'valid' (n=200) using Fitness = F1 + 0.15 * Recall - 0.50 * max(0, abstain_rate - 0.20). "
        "It converged to fitness 1.1221 (val F1 = 0.9751, Recall = 0.9800), producing normalized weights YOLOv8s = 0.4186, "
        "Symbolic Rules = 0.3786, BLIP VLM = 0.2028, decision threshold = 0.3708, low-light boost = +0.1713, and "
        "abstention margin = +/-0.0653 (plus standalone GA-tuned YOLO threshold 0.24)."
    )

    add_h3(doc, "3.2 Shared Held-Out Test Set Comparison (All Four Paradigms)")
    add_styled_table(
        doc,
        ["Paradigm / System", "Precision", "Recall", "F1", "Accuracy", "Abstain", "Proxy Halluc.", "Latency (ms)"],
        [
            ["Symbolic Rules (IF-THEN)", "0.9802", "0.9900", "0.9851", "0.9850", "0.00%", "0.00%", "0.00"],
            ["Pretrained VLM (BLIP zero-shot)", "0.9167", "0.3300", "0.4853", "0.6500", "0.00%", "48.00%", "774.96"],
            ["Neural Detector (YOLOv8s, t=0.35)", "0.9802", "0.9900", "0.9851", "0.9850", "0.00%", "0.00%", "14.34"],
            ["GA-Tuned Detector (YOLOv8s, t=0.24)", "0.9612", "0.9900", "0.9754", "0.9750", "0.00%", "0.00%", "14.34"],
            ["Hybrid Ensemble (all test, n=200)", "0.9802", "0.9900", "0.9851", "0.9850", "0.50%", "48.00%", "789.30"],
        ],
        col_widths=[2.1, 0.72, 0.65, 0.65, 0.70, 0.65, 0.78, 0.75],
        font_size=8.2,
    )
    add_text(
        doc,
        "Methodological Note: ",
        size=9.4,
        space_after=4,
    )
    doc.paragraphs[-1].clear()
    add_text(
        doc,
        "Symbolic Rules match YOLOv8s binary F1 (0.9851) because they act as a neuro-symbolic layer consuming fine-tuned "
        "YOLOv8s detections rather than raw pixels, aligned with our risk-tier ontology. Their unique value is human-readable "
        "justification (R1-R5). BLIP's 48.00% proxy hallucination rate is inflated because ROD-Dataset only annotates 25 classes, "
        "so mentioning real unannotated background objects is counted as unsupported.",
        bold_prefix="Honest Methodological Note: ",
        size=9.3,
        space_after=6,
    )

    # SECTION 4
    add_h2(doc, "4. Experimental Evaluation, Errors, and Trade-Offs (CLO-3, Task 4)")
    add_figure(
        doc,
        OUT / "08_paradigm_comparison.png",
        "Figure 4: Shared held-out test set comparison (n=200) across Precision, Recall, and F1.",
        width_in=6.0,
    )
    add_bullet(doc, "Speed vs. Explainability: ", "YOLOv8s + Symbolic rules run in 14.3 ms/image (~70 FPS), while adding BLIP raises latency to 789.3 ms/image. In deployment, BLIP can be triggered only on flagged or uncertain frames.")
    add_bullet(doc, "Precision vs. Recall: ", "Zero-shot BLIP is precise (0.9167) but misses generic obstacles (Recall 0.3300). Lowering YOLO threshold to 0.24 kept Recall at 0.9900 while trading slight Precision (0.9802 -> 0.9612).")
    add_bullet(doc, "Failure Cases (all 3/200 errors occurred in low_light): ", "See Table 4 below.")

    add_styled_table(
        doc,
        ["Image ID", "Error Type", "Bright.", "GT Hazard", "Score", "BLIP Caption & Root Cause"],
        [
            ["IMG_19384", "False negative", "83.91", "Guard rail", "0.0913", "'a car driving down a road with a shadow on the road' — Heavy shadow caused YOLOv8s to detect only Road (0.40) and miss Guard rail; BLIP weight (0.2028) kept score below 0.3708."],
            ["IMG_19386", "False positive", "84.90", "none", "0.7575", "'a car driving down a road with a shadow on the ground' — Shadow triggered spurious Guard rail (0.37); R3 clutter + R4 + GA low-light boost (+0.1713) pushed score over threshold."],
            ["IMG_20329", "False positive", "55.16", "none", "0.8115", "'a bus drives through the rain' — Dark rain scene contained close-up/unlabeled Bus (0.68, area 0.689), triggering R2 + R4 + GA low-light boost."],
        ],
        col_widths=[0.85, 0.85, 0.55, 0.72, 0.55, 3.38],
        font_size=8.2,
    )

    add_styled_table(
        doc,
        ["Disclosure Item", "Exact Specification"],
        [
            ["Hardware & OS", "NVIDIA Quadro T1000 (4.0 GB VRAM, CUDA 12.4), Windows 11, 16 CPU threads, Python 3.12.10"],
            ["Libraries", "torch 2.6.0+cu124, ultralytics 8.4.254, transformers 5.27.1, pillow 13.0.0, numpy 2.5.5, scikit-learn 1.10.0, matplotlib 3.11.2"],
            ["Model Artifacts", "output/04_best_model/best.pt (21.46 MB, SHA-256: e1d9edb169c25975c2ab378117fcb8fa...); BLIP: Salesforce/blip-image-captioning-base (FP16)"],
            ["Limitations", "Modest low_light test set (n=20); spills/wet floors not native ROD classes; neuro-symbolic coupling; BLIP proxy hallucination inflated by 25-class annotation limit."],
        ],
        col_widths=[1.45, 5.45],
        font_size=8.4,
    )

    # SECTION 5: UI SCREENSHOTS (FULL COLOR!)
    add_h2(doc, "5. Live Web Dashboard Prototype (Full-Color UI Screenshots)", page_break=True)
    add_text(
        doc,
        "To demonstrate how the system operates in a real environment, we built an interactive web dashboard in web/ "
        "(HTML, CSS, vanilla JS) backed by a zero-dependency Python GPU server (web/server.py). It provides live laptop "
        "webcam analysis (full hybrid + fast auto-scan), photo upload, 8 curated valid/test demo images, a toggleable "
        "Privacy Blur (Persons) checkbox (enabled ON by default), and a live GA decision simulator whose sliders "
        "automatically sync with real model predictions."
    )
    add_figure(
        doc,
        OUT / "ui_screenshots" / "ui_overview.png",
        "Figure 5: Web UI Overview & Architecture tab showing KPI cards, full-color architecture diagram, and hardware badges.",
        width_in=6.35,
    )
    add_figure(
        doc,
        OUT / "ui_screenshots" / "ui_demo.png",
        "Figure 6: Web UI Demo Predictions tab showing real outputs for IMG_19258 (ABSTAIN), IMG_19229 (FLAG), and IMG_19209 (NO HAZARD with all Persons automatically blurred).",
        width_in=6.35,
    )
    add_figure(
        doc,
        OUT / "ui_screenshots" / "ui_simulator.png",
        "Figure 7: Web UI Live Decision Simulator tab with webcam controls, Privacy Blur toggle, 8 curated valid/test demo images, and interactive GA ensemble sliders.",
        width_in=6.35,
    )

    # SECTION 6: CLO-4 RESPONSIBLE AI & ETHICS
    add_h2(doc, "6. Responsible AI, Ethics, and Stakeholder Review (CLO-4, Task 5)", page_break=True)

    add_h3(doc, "6.1 Privacy and Consent Controls (4 marks)")
    add_text(
        doc,
        "We prioritized bystander privacy over raw utility through four integrated controls: (1) using only the openly "
        "published Kaggle ROD-Dataset with proper citation rather than recording identifiable individuals; (2) rejecting "
        "people-centric fall-detection videos; (3) upgrading our anonymization script (Scripts/11_privacy_and_fairness_audit.py) "
        "to blur the UNION of ground-truth AND YOLOv8s-detected Person boxes (conf >= 0.20, +12% padding, GaussianBlur radius=24) "
        "so even unlabeled bystanders are protected—solving the earlier limitation where tiny edge labels (e.g., IMG_23786, "
        "4% width) or unlabeled bystanders (IMG_23792) were missed; and (4) keeping all inference 100% local with no cloud "
        "uploads, no facial recognition, and no PII database. Note: helmeted riders overlapping motorcycles (e.g., IMG_19226) "
        "may be detected only as 'Motorcycle' by the 25-class detector and are flagged as a known residual risk."
    )
    add_image_row(
        doc,
        [
            (OUT / "11_blurred_demo" / "IMG_20891_anonymized.jpg", "IMG_20891 (19 GT+YOLO blurred)"),
            (OUT / "11_blurred_demo" / "IMG_19209_anonymized.jpg", "IMG_19209 (13 GT+YOLO blurred)"),
            (OUT / "11_blurred_demo" / "IMG_19211_anonymized.jpg", "IMG_19211 (16 GT+YOLO blurred)"),
        ],
        img_width_in=2.12,
        row_caption="Figure 8: Upgraded full-color privacy anonymization previews (GT + YOLOv8s Person union blur, radius=24, +12% padding).",
    )

    add_h3(doc, "6.2 Fairness and Inclusion Audit (4 marks)")
    add_styled_table(
        doc,
        ["Visual Condition", "Count", "YOLOv8s F1", "BLIP VLM F1", "Symbolic F1", "Ensemble F1", "Ens. Recall", "Abstain Rate"],
        [
            ["Clear", "159", "1.0000", "0.5299", "1.0000", "1.0000", "1.0000", "0.0%"],
            ["Cluttered / Occluded", "21", "1.0000", "0.4000", "1.0000", "1.0000", "1.0000", "0.0%"],
            ["Low Light (brightness < 85)", "20", "0.8235", "0.0000", "0.8235", "0.8235", "0.8750", "5.0%"],
        ],
        col_widths=[1.65, 0.55, 0.80, 0.80, 0.80, 0.80, 0.75, 0.75],
        font_size=8.2,
    )
    add_figure(
        doc,
        OUT / "08_fairness_by_condition.png",
        "Figure 9: Condition-wise F1 parity check showing a 0.1765 gap between clear/cluttered (1.0000) and low_light (0.8235). BLIP collapses to 0.0000 in low light.",
        width_in=5.8,
    )
    add_text(
        doc,
        "Across all 18 hazard classes in the test split (output/11_fairness_by_hazard_type.csv), 17 classes achieved 100% "
        "recall (including Manhole 4/4, Stairs 4/4, Traffic Cone 6/6, Electrical Pole 10/10, Electrical Box 6/6, Fire hydrant "
        "6/6, Dustbin 3/3, Traffic Barrel 2/2). Only Guard rail had one miss (8/9 = 0.8889 recall, IMG_19384 in low light). "
        "Mitigations combine low-light HSV augmentation, GA low-light caution boost (+0.1713), and mandatory human abstention."
    )

    add_h3(doc, "6.3 Safety, Reliability, and Human Escalation (4 marks)")
    add_text(
        doc,
        "The system never performs autonomous punitive or safety-critical actions. Every output routes to NO_HAZARD_DETECTED, "
        "FLAG_HAZARD_HUMAN_CONFIRM, or ABSTAIN_HUMAN_REVIEW. In IMG_19258 (extreme low light, brightness 20.95), BLIP described "
        "a 'stairway' (0.80) while YOLOv8s detected only a crosswalk (0.00); because |0.00 - 0.80| >= 0.55 in low light, "
        "the safeguard automatically abstained and escalated to a Safety Officer. All 102 test-set review items are exported "
        "to output/12_human_review_queue.csv with SLAs: P1_URGENT (abstained -> Safety Officer, 15 min), P1_HIGH (low light -> "
        "Safety Officer, 30 min), and P2_STANDARD (clear/cluttered -> Facilities Supervisor, 2 hr)."
    )

    add_h3(doc, "6.4 Transparency and Accountability (4 marks)")
    add_text(
        doc,
        "Every inference writes a traceable entry to output/08_decision_audit_log.csv (image ID, brightness, condition, "
        "individual scores, ensemble score, decision, reason, BLIP caption, proxy hallucination flag, and rules fired). "
        "Human responsibilities are clearly separated: Safety Officer (final authority over P1/abstained alerts), Facilities "
        "Supervisor (verifies P2 hazards and remediation), ML Engineering Team (maintains SHA-256 checksums, disclosures, "
        "and fairness re-audits), and Privacy Steward (verifies local retention and active Person-box blurring)."
    )

    add_h3(doc, "6.5 Social Responsibility and Ethical Decision Log (4 marks)", page_break=True)
    add_styled_table(
        doc,
        ["Decision", "Values in Tension", "Policy Chosen & Justification", "Residual Risk & Mitigation"],
        [
            ["D1: Public dataset only", "Realism vs. consent/privacy", "Used open ROD-Dataset; excluded identifiable human fall videos.", "Domain gap (spills absent); mitigated by scope disclosure."],
            ["D2: GT+YOLO Person blur", "Context clarity vs. anonymity", "Gaussian blur (r=24, +12% pad) on GT + YOLOv8s Person boxes by default in UI and previews.", "Helmeted riders may not trigger Person box; disclosed openly."],
            ["D3: Select YOLOv8s", "Latency vs. safety recall", "Selected YOLOv8s (+3.6% recall, 8.0 ms) because missed hazards harm pedestrians most.", "Higher compute (11.15M params); fits in 4 GB VRAM."],
            ["D4: Recall-weighted GA", "Precision vs. safety", "Fitness = F1 + 0.15*Recall - abstain penalty; added +0.1713 low-light boost.", "Slightly more dark-rain false alarms (IMG_20329); human-reviewed."],
            ["D5: Abstention band", "Efficiency vs. reliability", "Abstain if score within +/-0.0653 of 0.3708 or low-light YOLO-BLIP conflict >= 0.55.", "5% manual review load in low light; prevents silent errors."],
            ["D6: Advisory-only alerts", "Speed vs. accountability", "Zero autonomous alarms/punitive actions; Safety Officer owns final call.", "Human delay (15–120 min SLA); mitigated by P1 queue."],
            ["D7: Disclose weak metrics", "Confidence vs. honesty", "Published 48% BLIP proxy hallucination & 0.00 low-light F1 openly.", "Lower trust in captions; treated as secondary explanation."],
        ],
        col_widths=[1.25, 1.4, 2.45, 1.8],
        font_size=8.3,
    )

    add_h2(doc, "7. Conclusion and References")
    add_text(
        doc,
        "This CEP demonstrates that an openly licensed dataset and a 4 GB laptop GPU can deliver a practical, interpretable, "
        "and responsible public-safety hazard prototype. Combining fine-tuned YOLOv8s (mAP@50 = 0.8969), zero-shot BLIP "
        "captioning, explicit IF-THEN symbolic rules, and validation-only Genetic Algorithm tuning achieved F1 = 0.9851 / "
        "Recall = 0.9900 on the shared held-out test set while surfacing a real 0.1765 low-light fairness gap, enforcing "
        "local Person-box anonymization, and triggering automatic abstention on conflicting evidence."
    )
    add_text(doc, "1. Zandi, A. et al., Obstacle Detection Dataset (ROD-Dataset), Kaggle: https://www.kaggle.com/datasets/abtinzandi/obstacle-detection-dataset", size=9.0, space_after=2, align=WD_ALIGN_PARAGRAPH.LEFT)
    add_text(doc, "2. Ultralytics, YOLOv8 & YOLO11 Object Detection Documentation (v8.4.254).", size=9.0, space_after=2, align=WD_ALIGN_PARAGRAPH.LEFT)
    add_text(doc, "3. Li, J. et al., BLIP: Bootstrapping Language-Image Pre-training for Unified Vision-Language Understanding and Generation, ICML 2022.", size=9.0, space_after=2, align=WD_ALIGN_PARAGRAPH.LEFT)

    doc.save(str(DOCX_PATH))
    print(f"Saved: {DOCX_PATH} ({DOCX_PATH.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()

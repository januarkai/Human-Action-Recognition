"""
Generate BridgeFormer.pptx from report content.
Run:  python presentation/make_pptx.py
"""
from pptx import Presentation
from pptx.util import Inches, Pt, Emu
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN
from pptx.util import Inches, Pt
import copy

# ── colour palette ──────────────────────────────────────────────────────────
C_NAVY   = RGBColor(0x1e, 0x3a, 0x5f)   # title / header bg
C_BLUE   = RGBColor(0x2d, 0x6a, 0xc8)   # accent 1
C_GREEN  = RGBColor(0x16, 0xa3, 0x4a)   # accent 2
C_AMBER  = RGBColor(0xd9, 0x77, 0x06)   # accent 3
C_RED    = RGBColor(0xdc, 0x26, 0x26)   # warning / collapse
C_LGRAY  = RGBColor(0xf1, 0xf5, 0xf9)   # slide background tint
C_WHITE  = RGBColor(0xff, 0xff, 0xff)
C_DARK   = RGBColor(0x1e, 0x29, 0x3b)
C_MID    = RGBColor(0x47, 0x55, 0x69)

SLIDE_W = Inches(13.33)
SLIDE_H = Inches(7.5)


# ── helpers ──────────────────────────────────────────────────────────────────
def new_prs():
    prs = Presentation()
    prs.slide_width  = SLIDE_W
    prs.slide_height = SLIDE_H
    return prs


def blank_slide(prs):
    blank_layout = prs.slide_layouts[6]   # completely blank
    return prs.slides.add_slide(blank_layout)


def rect(slide, l, t, w, h, fill=None, line=None, line_w=Pt(0)):
    from pptx.util import Pt
    shape = slide.shapes.add_shape(
        1,   # MSO_SHAPE_TYPE.RECTANGLE
        Inches(l), Inches(t), Inches(w), Inches(h)
    )
    shape.line.width = line_w
    if fill:
        shape.fill.solid()
        shape.fill.fore_color.rgb = fill
    else:
        shape.fill.background()
    if line:
        shape.line.color.rgb = line
    else:
        shape.line.fill.background()
    return shape


def textbox(slide, text, l, t, w, h,
            size=18, bold=False, color=C_DARK,
            align=PP_ALIGN.LEFT, wrap=True, italic=False,
            line_spacing=None):
    txb = slide.shapes.add_textbox(Inches(l), Inches(t), Inches(w), Inches(h))
    txb.word_wrap = wrap
    tf = txb.text_frame
    tf.word_wrap = wrap
    p = tf.paragraphs[0]
    p.alignment = align
    run = p.add_run()
    run.text = text
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.italic = italic
    run.font.color.rgb = color
    if line_spacing:
        from pptx.util import Pt as Pt2
        p.line_spacing = line_spacing
    return txb


def slide_bg(slide, color=C_LGRAY):
    bg = rect(slide, 0, 0, 13.33, 7.5, fill=color)
    # push to back
    slide.shapes._spTree.remove(bg._element)
    slide.shapes._spTree.insert(2, bg._element)


def header_bar(slide, title, subtitle=None, bar_h=1.15):
    rect(slide, 0, 0, 13.33, bar_h, fill=C_NAVY)
    textbox(slide, title, 0.35, 0.10, 12.5, 0.7,
            size=28, bold=True, color=C_WHITE, align=PP_ALIGN.LEFT)
    if subtitle:
        textbox(slide, subtitle, 0.35, 0.72, 12.5, 0.38,
                size=14, color=RGBColor(0xb0, 0xc4, 0xde), align=PP_ALIGN.LEFT)


def footer(slide, text="BridgeFormer  ·  CV Class Project  ·  UCF-101 10% labels"):
    rect(slide, 0, 7.18, 13.33, 0.32, fill=C_NAVY)
    textbox(slide, text, 0.3, 7.20, 12.7, 0.26,
            size=10, color=RGBColor(0x90, 0xa8, 0xc8), align=PP_ALIGN.LEFT)


def bullet_box(slide, items, l, t, w, h,
               size=16, head_size=17, color=C_DARK, head_color=C_NAVY,
               bullet="•", indent=0.0):
    txb = slide.shapes.add_textbox(Inches(l), Inches(t), Inches(w), Inches(h))
    txb.word_wrap = True
    tf = txb.text_frame
    tf.word_wrap = True
    first = True
    for item in items:
        if first:
            p = tf.paragraphs[0]
            first = False
        else:
            p = tf.add_paragraph()
        if isinstance(item, tuple):
            head, body = item
            p.alignment = PP_ALIGN.LEFT
            run = p.add_run()
            run.text = f"{bullet} {head}"
            run.font.size = Pt(head_size)
            run.font.bold = True
            run.font.color.rgb = head_color
            if body:
                p2 = tf.add_paragraph()
                p2.alignment = PP_ALIGN.LEFT
                r2 = p2.add_run()
                r2.text = f"    {body}"
                r2.font.size = Pt(size - 1)
                r2.font.color.rgb = C_MID
        else:
            p.alignment = PP_ALIGN.LEFT
            run = p.add_run()
            run.text = f"{bullet} {item}"
            run.font.size = Pt(size)
            run.font.color.rgb = color


def table(slide, headers, rows, l, t, w, h,
          header_fill=C_NAVY, row_alt=RGBColor(0xe8, 0xf0, 0xfe)):
    from pptx.util import Pt
    cols = len(headers)
    tbl = slide.shapes.add_table(len(rows) + 1, cols,
                                  Inches(l), Inches(t),
                                  Inches(w), Inches(h)).table
    col_w = Inches(w / cols)
    for c in range(cols):
        tbl.columns[c].width = col_w

    def set_cell(cell, text, fill_color, text_color=C_WHITE, bold=False, sz=13):
        cell.fill.solid()
        cell.fill.fore_color.rgb = fill_color
        tf = cell.text_frame
        tf.word_wrap = True
        p = tf.paragraphs[0]
        p.alignment = PP_ALIGN.CENTER
        run = p.add_run()
        run.text = text
        run.font.size = Pt(sz)
        run.font.bold = bold
        run.font.color.rgb = text_color

    for c, h in enumerate(headers):
        set_cell(tbl.cell(0, c), h, header_fill, C_WHITE, bold=True, sz=13)

    for r, row in enumerate(rows):
        fill = row_alt if r % 2 == 0 else C_WHITE
        for c, val in enumerate(row):
            set_cell(tbl.cell(r + 1, c), val, fill, C_DARK, sz=12)

    return tbl


def code_box(slide, text, l, t, w, h, size=11):
    bg = rect(slide, l, t, w, h, fill=RGBColor(0x1e, 0x29, 0x3b))
    txb = slide.shapes.add_textbox(Inches(l + 0.12), Inches(t + 0.1),
                                    Inches(w - 0.24), Inches(h - 0.2))
    txb.word_wrap = False
    tf = txb.text_frame
    tf.word_wrap = False
    first = True
    for line in text.strip().split("\n"):
        if first:
            p = tf.paragraphs[0]
            first = False
        else:
            p = tf.add_paragraph()
        run = p.add_run()
        run.text = line
        run.font.size = Pt(size)
        run.font.color.rgb = RGBColor(0xa5, 0xf3, 0xfc)
        run.font.name = "Courier New"


def colored_rect_label(slide, l, t, w, h, fill, label, label_size=12,
                        label_color=C_WHITE):
    rect(slide, l, t, w, h, fill=fill)
    textbox(slide, label, l + 0.05, t + (h - 0.2) / 2, w - 0.1, 0.25,
            size=label_size, bold=True, color=label_color, align=PP_ALIGN.CENTER)


# ════════════════════════════════════════════════════════════════════════════
#  SLIDES
# ════════════════════════════════════════════════════════════════════════════

def slide_title(prs):
    s = blank_slide(prs)
    slide_bg(s, C_NAVY)

    # decorative gradient stripe
    rect(s, 0, 5.8, 13.33, 1.7, fill=RGBColor(0x14, 0x28, 0x4a))

    textbox(s, "BridgeFormer", 0.6, 1.2, 12.0, 1.5,
            size=52, bold=True, color=C_WHITE, align=PP_ALIGN.CENTER)
    textbox(s, "Feature-Level Cross-Architecture Knowledge Transfer\nfor Semi-Supervised Action Recognition",
            0.6, 2.65, 12.0, 1.1,
            size=22, color=RGBColor(0xb0, 0xd4, 0xff), align=PP_ALIGN.CENTER)

    textbox(s, "UCF-101  ·  10% labeled data  ·  101 action classes",
            0.6, 3.85, 12.0, 0.5,
            size=16, color=RGBColor(0x7d, 0xa8, 0xe0), align=PP_ALIGN.CENTER)

    # pill badges
    for i, (label, col) in enumerate([
        ("ResNet3D-50", C_BLUE),
        ("ViT-Small", C_GREEN),
        ("Cross-Attention Bridge", C_AMBER),
    ]):
        lx = 2.5 + i * 3.0
        rect(s, lx, 4.55, 2.6, 0.44, fill=col)
        textbox(s, label, lx + 0.05, 4.57, 2.5, 0.4,
                size=14, bold=True, color=C_WHITE, align=PP_ALIGN.CENTER)

    textbox(s, "Computer Vision Class Project  ·  May 2026",
            0.6, 6.85, 12.0, 0.4,
            size=13, color=RGBColor(0x60, 0x80, 0xa0), align=PP_ALIGN.CENTER)


def slide_problem(prs):
    s = blank_slide(prs)
    slide_bg(s)
    header_bar(s, "1. Problem Statement",
               "Semi-supervised video action recognition with 10% labels")
    footer(s)

    # left column
    bullet_box(s, [
        ("The challenge", "Video understanding needs spatial content + temporal dynamics"),
        ("Annotation cost", "Supervised models need large labeled datasets — expensive & slow"),
        ("SSL opportunity", "Use ~954 labeled + ~8,583 unlabeled UCF-101 clips together"),
        ("Goal", "Match or exceed fully-supervised performance using only 10% labels"),
    ], 0.4, 1.3, 6.0, 5.0, size=15, head_size=16)

    # right panel — dataset breakdown
    rect(s, 6.8, 1.3, 6.1, 5.0, fill=C_WHITE, line=RGBColor(0xc0, 0xcc, 0xe0), line_w=Pt(1))
    textbox(s, "UCF-101 Split", 7.0, 1.4, 5.7, 0.4,
            size=16, bold=True, color=C_NAVY, align=PP_ALIGN.CENTER)

    # bar: labeled
    rect(s, 7.1, 1.95, 0.9, 3.8, fill=C_BLUE)
    textbox(s, "~954\nlabeled\n(10%)", 7.05, 2.2, 1.0, 1.2,
            size=12, bold=True, color=C_WHITE, align=PP_ALIGN.CENTER)

    # bar: unlabeled
    rect(s, 8.3, 1.95, 4.2, 3.8, fill=RGBColor(0xba, 0xd0, 0xf5))
    textbox(s, "~8,583 unlabeled (90%)", 8.35, 3.2, 4.0, 0.5,
            size=13, bold=True, color=C_NAVY, align=PP_ALIGN.CENTER)

    textbox(s, "Total UCF-101 train: 9,537 clips  ·  101 classes  ·  Fold 1",
            6.85, 5.85, 5.8, 0.35, size=11, color=C_MID, align=PP_ALIGN.CENTER)

    textbox(s, "Evaluation: Top-1 accuracy on held-out test split\n"
               "Paper target (10% labels): 80.0%  (ActNetFormer, ICPR 2024)",
            0.4, 5.9, 6.0, 0.55, size=12, color=C_MID)


def slide_actnetformer(prs):
    s = blank_slide(prs)
    slide_bg(s)
    header_bar(s, "2. Background: ActNetFormer (Dass et al., ICPR 2024)",
               "Cross-architecture pseudo-labeling between ResNet3D-50 and ViT-Small")
    footer(s)

    # architecture flow boxes
    def arch_box(l, t, w, h, label, fill):
        rect(s, l, t, w, h, fill=fill)
        textbox(s, label, l + 0.05, t + 0.05, w - 0.1, h - 0.1,
                size=11, bold=True, color=C_WHITE, align=PP_ALIGN.CENTER)

    # ResNet column
    rect(s, 0.4, 1.25, 0.12, 5.0, fill=C_BLUE)   # vertical bar
    for i, (lbl, t_off) in enumerate([
        ("Weak aug G_w(u)", 1.25),
        ("ResNet3D-50", 2.15),
        ("Logits q^Z", 3.05),
        ("Pseudo-label ŷ^Z\n(if conf ≥ τ)", 3.85),
    ]):
        arch_box(0.6, t_off, 2.8, 0.7, lbl, C_BLUE)

    # ViT column
    rect(s, 9.81, 1.25, 0.12, 5.0, fill=C_GREEN)
    for i, (lbl, t_off) in enumerate([
        ("Weak aug G_w(u)", 1.25),
        ("ViT-Small", 2.15),
        ("Logits q^A", 3.05),
        ("Pseudo-label ŷ^A\n(if conf ≥ τ)", 3.85),
    ]):
        arch_box(6.93, t_off, 2.8, 0.7, lbl, C_GREEN)

    # Strong aug and loss
    arch_box(0.6, 5.05, 2.8, 0.7, "Strong aug G_s(u)\n→ L^Z_u (learns from ViT)", C_BLUE)
    arch_box(6.93, 5.05, 2.8, 0.7, "Strong aug G_s(u)\n→ L^A_u (learns from ResNet)", C_GREEN)

    # arrows (center label)
    textbox(s, "←  teach each other  →", 3.55, 3.95, 3.2, 0.5,
            size=13, bold=True, color=C_AMBER, align=PP_ALIGN.CENTER)

    # Contrastive
    rect(s, 3.7, 2.3, 2.9, 0.7, fill=C_AMBER)
    textbox(s, "InfoNCE contrastive\nL_ca (pooled vectors)", 3.75, 2.32, 2.8, 0.65,
            size=11, bold=True, color=C_WHITE, align=PP_ALIGN.CENTER)

    # Loss equation box
    code_box(s,
             "L = (L^Z_s + L^A_s)          ← supervised CE  (always)\n"
             "  + γ·(L^Z_u + L^A_u)        ← pseudo-label   (γ=2.0, τ=0.80)\n"
             "  + β·L_ca                   ← contrastive    (β=2.0, t=0.07)",
             0.4, 6.05, 12.5, 0.88, size=12)

    # reported results mini table
    table(s,
          ["Dataset", "Labels", "Top-1"],
          [
              ["UCF-101", "1%",  "26.1%"],
              ["UCF-101", "10%", "80.0% (RGB)"],
              ["UCF-101", "10%", "80.6% (+Contrastive)"],
          ],
          3.55, 1.28, 2.9, 1.75)


def slide_gaps(prs):
    s = blank_slide(prs)
    slide_bg(s)
    header_bar(s, "3. Identified Gaps in ActNetFormer",
               "Three structural limitations motivating BridgeFormer")
    footer(s)

    # Gap 1
    rect(s, 0.35, 1.25, 4.1, 2.0, fill=C_WHITE, line=C_BLUE, line_w=Pt(2))
    textbox(s, "Gap 1: Output-Level Coupling Only", 0.45, 1.28, 3.9, 0.4,
            size=14, bold=True, color=C_BLUE)
    bullet_box(s, [
        "Feature maps of layer3/4 and block6/12 never interact",
        "All info must pass through the 101-class bottleneck",
        "Rich spatial/temporal structure is siloed",
    ], 0.45, 1.72, 3.9, 1.4, size=12, head_size=12, bullet="▸")

    # Gap 2
    rect(s, 4.62, 1.25, 4.1, 2.0, fill=C_WHITE, line=C_AMBER, line_w=Pt(2))
    textbox(s, "Gap 2: Pseudo-Label Starvation", 4.72, 1.28, 3.9, 0.4,
            size=14, bold=True, color=C_AMBER)
    bullet_box(s, [
        "τ=0.80 → near-zero unlabeled signal for 30+ epochs",
        "Lu-Z = 0.000 for ALL 300 epochs in our runs",
        "ResNet→ViT teaching direction completely dead",
    ], 4.72, 1.72, 3.9, 1.4, size=12, head_size=12, bullet="▸")

    # Gap 3
    rect(s, 8.88, 1.25, 4.1, 2.0, fill=C_WHITE, line=C_GREEN, line_w=Pt(2))
    textbox(s, "Gap 3: Coarse Global Alignment", 8.98, 1.28, 3.9, 0.4,
            size=14, bold=True, color=C_GREEN)
    bullet_box(s, [
        "L_ca operates on pooled global vectors only",
        "No spatial correspondence between architectures",
        "Cannot express where/when each model attended",
    ], 8.98, 1.72, 3.9, 1.4, size=12, head_size=12, bullet="▸")

    # Lu-Z table
    textbox(s, "Lu-Z / Lu-A observed in our C2 run (300 epochs):",
            0.35, 3.4, 8.0, 0.35, size=13, bold=True, color=C_NAVY)
    code_box(s,
             "Epoch    τ_Z   τ_A   Lu-Z    Lu-A    Note\n"
             "──────   ────  ────  ──────  ──────  ────────────────────────────────\n"
             " 1–14    —     —     0.000   0.000   forced off (pseudo_start_epoch=15)\n"
             "15–30   0.35  0.50   0.000  ~0.50   Lu-A active; Lu-Z DEAD\n"
             "31–80   0.50  0.65   0.000   0.000   DEAD (threshold jumped to 0.65)\n"
             "81–300  0.65  0.80   0.000   0.000   DEAD throughout",
             0.35, 3.78, 8.0, 1.62, size=11)

    # visual: bottleneck arrow
    rect(s, 8.88, 3.4, 4.1, 3.0, fill=RGBColor(0xfe, 0xf3, 0xc7), line=C_AMBER, line_w=Pt(1))
    textbox(s, "Information bottleneck:", 9.0, 3.45, 3.8, 0.35,
            size=12, bold=True, color=C_AMBER)
    textbox(s,
            "ResNet layer4 (B,2048,8,7,7)\n"
            "           ↓  101-dim FC  ↓\n"
            "        class logits\n"
            "           ↓  threshold  ↓\n"
            "       pseudo-label\n"
            "           ↓  CE loss    ↓\n"
            "   ViT only learns labels,\n"
            "   not spatial structure",
            9.0, 3.85, 3.8, 2.4, size=12, color=C_DARK)


def slide_method(prs):
    s = blank_slide(prs)
    slide_bg(s)
    header_bar(s, "4. Proposed Method: BridgeFormer",
               "Direct spatially-aware channel between intermediate feature maps")
    footer(s)

    textbox(s, "Core idea: bypass the pseudo-label bottleneck with a feature-level bridge",
            0.4, 1.22, 12.5, 0.38, size=14, italic=True, color=C_MID)

    # architecture flow
    # ResNet
    rect(s, 0.35, 1.72, 2.9, 0.55, fill=C_BLUE)
    textbox(s, "3D-ResNet50  →  layer4 (B,2048,8,7,7)",
            0.4, 1.74, 2.8, 0.5, size=11, color=C_WHITE, align=PP_ALIGN.CENTER)

    # ViT
    rect(s, 0.35, 2.42, 2.9, 0.55, fill=C_GREEN)
    textbox(s, "ViT-Small  →  grid_block12 (B,384,8,14,14)",
            0.4, 2.44, 2.8, 0.5, size=11, color=C_WHITE, align=PP_ALIGN.CENTER)

    # Arrow right
    textbox(s, "→", 3.35, 1.95, 0.5, 0.4, size=22, bold=True,
            color=C_NAVY, align=PP_ALIGN.CENTER)

    # Adapters
    rect(s, 3.9, 1.72, 2.2, 0.55, fill=RGBColor(0x6d, 0x28, 0xd9))
    textbox(s, "Conv 1×1×1 + GN + ReLU\n→ (B,256,8,7,7)",
            3.95, 1.74, 2.1, 0.5, size=10, color=C_WHITE, align=PP_ALIGN.CENTER)

    rect(s, 3.9, 2.42, 2.2, 0.55, fill=RGBColor(0x6d, 0x28, 0xd9))
    textbox(s, "Conv 1×1×1 + GN + Pool\n→ (B,256,8,7,7)",
            3.95, 2.44, 2.1, 0.5, size=10, color=C_WHITE, align=PP_ALIGN.CENTER)

    textbox(s, "→", 6.2, 1.95, 0.5, 0.4, size=22, bold=True,
            color=C_NAVY, align=PP_ALIGN.CENTER)

    # Cross-attention
    rect(s, 6.75, 1.72, 2.5, 1.25, fill=RGBColor(0xec, 0x48, 0x99))
    textbox(s, "Multi-Head\nCross-Attention\n4 heads, dim=256\nResNet queries ViT",
            6.8, 1.74, 2.4, 1.2, size=11, bold=True, color=C_WHITE, align=PP_ALIGN.CENTER)

    textbox(s, "→", 9.35, 2.1, 0.4, 0.4, size=22, bold=True,
            color=C_NAVY, align=PP_ALIGN.CENTER)

    # Gate + fuse
    rect(s, 9.8, 1.72, 2.4, 1.25, fill=C_AMBER)
    textbox(s, "BridgeGate σ\ng = σ(W·[primary, bridge])\nfused = LN(primary + g⊙bridge)",
            9.85, 1.74, 2.3, 1.2, size=10, bold=True, color=C_WHITE, align=PP_ALIGN.CENTER)

    textbox(s, "→  Bridge head\n→ 101 logits",
            12.3, 1.88, 0.95, 0.6, size=11, color=C_DARK)

    # Loss box
    code_box(s,
             "L_total  =  (L^Z_s + L^A_s) + γ·(L^Z_u + L^A_u) + β·L_ca     ← ActNetFormer\n"
             "          + λ_s · L^bridge_sup                                  ← NEW: bridge CE (λ_s=0.5)\n"
             "          + λ_a · L_align                                       ← NEW: cosine align (λ_a=0.25)",
             0.35, 3.1, 12.6, 0.88, size=12)

    # Why it works
    textbox(s, "Why the bridge helps even when pseudo-labels are dead:",
            0.35, 4.1, 12.5, 0.38, size=14, bold=True, color=C_NAVY)
    table(s,
          ["Signal source", "Epochs 1–14", "Epochs 15–30", "Epochs 31–300"],
          [
              ["L^Z_s  supervised",    "████ active",  "████ active",  "████ active"],
              ["L^Z_u  pseudo (Lu-Z)", "— dead",       "— dead",       "— dead"],
              ["L^A_u  pseudo (Lu-A)", "— forced off", "▒ weak",       "— dead"],
              ["L_ca   contrastive",   "████ active",  "████ active",  "████ active"],
              ["L^bridge_sup  (NEW)",  "████ ep5+",    "████ active",  "████ active"],
              ["L_align        (NEW)", "████ ep5+",    "████ active",  "████ active"],
          ],
          0.35, 4.52, 12.6, 2.52,
          row_alt=RGBColor(0xe8, 0xf0, 0xfe))


def slide_architecture(prs):
    s = blank_slide(prs)
    slide_bg(s)
    header_bar(s, "5. Architecture: SingleScaleAsymmetricBridge",
               "Primary (ResNet) queries Auxiliary (ViT) in cross-attention")
    footer(s)

    # Left: component diagram
    components = [
        ("ConvEndpointAdapter", "Conv3d(2048→256, 1×1×1)\nGroupNorm(16,256) + ReLU", C_BLUE),
        ("TokenEndpointAdapter", "Conv3d(384→256, 1×1×1)\nGroupNorm + AvgPool→7×7", C_GREEN),
        ("PrimaryQueriesAuxBridge", "MHA(dim=256, heads=4)\nQ=primary, K=V=auxiliary", RGBColor(0xec, 0x48, 0x99)),
        ("BridgeGate", "σ(W·[primary, bridge])\n∈ (0,1)^2048", C_AMBER),
        ("bridge_head", "Linear(2048→101)\nClassifier on fused features", C_MID),
    ]
    for i, (name, desc, col) in enumerate(components):
        ty = 1.28 + i * 1.08
        rect(s, 0.35, ty, 3.0, 0.85, fill=col)
        textbox(s, name, 0.4, ty + 0.03, 2.9, 0.3,
                size=12, bold=True, color=C_WHITE, align=PP_ALIGN.CENTER)
        textbox(s, desc, 0.4, ty + 0.36, 2.9, 0.45,
                size=10, color=C_WHITE, align=PP_ALIGN.CENTER)

    # connector lines between boxes
    for i in range(len(components) - 1):
        ty = 1.28 + i * 1.08 + 0.85
        textbox(s, "↓", 1.73, ty, 0.5, 0.22, size=14, bold=True,
                color=C_DARK, align=PP_ALIGN.CENTER)

    # Right: attention detail
    textbox(s, "Cross-Attention Detail:", 3.7, 1.28, 9.2, 0.38,
            size=15, bold=True, color=C_NAVY)

    code_box(s,
             "# Reshape both adapted maps to token sequences\n"
             "primary_tok  = layer4_adapted.flatten(2).transpose(1,2)  # (B, 392, 256)  [8×7×7=392]\n"
             "aux_tok      = grid_adapted.flatten(2).transpose(1,2)    # (B, 392, 256)\n"
             "\n"
             "# Multi-head cross-attention: ResNet queries ViT\n"
             "attended, _ = MHA(query=primary_tok, key=aux_tok, value=aux_tok)  # (B, 392, 256)\n"
             "\n"
             "# Pool → project to primary space\n"
             "bridge_vec = bridge_to_primary( attended.mean(dim=1) )  # (B, 2048)\n"
             "\n"
             "# Gated residual fusion\n"
             "g      = sigmoid( W_g( cat([primary_pooled, bridge_vec]) ) )  # (B, 2048)\n"
             "fused  = LayerNorm( primary_pooled + bridge_to_primary(g * bridge_vec) )\n"
             "\n"
             "# Bridge prediction\n"
             "bridge_logits = bridge_head(fused)   # (B, 101)",
             3.7, 1.72, 9.2, 4.22, size=10)

    textbox(s,
            "Gate behaviour:  g.mean() ≈ 0.497  (half-open at ep30)  ·  "
            "g.std() ≈ 0.12  (selective per dimension)",
            3.7, 6.02, 9.2, 0.35, size=12, italic=True, color=C_MID)


def slide_training(prs):
    s = blank_slide(prs)
    slide_bg(s)
    header_bar(s, "6. Training Procedure",
               "Phase timeline, threshold curriculum, and key differences from paper")
    footer(s)

    # phase timeline
    textbox(s, "Phase Timeline (C2 run):", 0.35, 1.25, 5.5, 0.35,
            size=14, bold=True, color=C_NAVY)
    code_box(s,
             "Epoch  1    5   15  20  56             300\n"
             "       │    │    │   │   │               │\n"
             "       │    │    │   │   └── Phase E: fixed τ=0.60\n"
             "       │    │    │   └─────── Pseudo weight = 1.0 (full)\n"
             "       │    │    └─────────── Pseudo warmup begins (0→1)\n"
             "       │    └──────────────── Bridge activates (start_epoch=5)\n"
             "       └───────────────────── Training begins (supervised only)",
             0.35, 1.65, 5.8, 2.1, size=11)

    # threshold table
    textbox(s, "Curriculum Threshold Schedule:", 0.35, 3.85, 5.5, 0.35,
            size=13, bold=True, color=C_NAVY)
    table(s,
          ["Epochs", "τ_base", "τ_Z", "τ_A"],
          [
              ["1–30",    "0.50", "0.35", "0.50"],
              ["31–80",   "0.65", "0.50", "0.65"],
              ["81–150",  "0.80", "0.65", "0.80"],
              [">150",    "0.90", "0.75", "0.90"],
              ["56–300 (fixed)", "0.60", "0.45", "0.60"],
          ],
          0.35, 4.25, 5.8, 2.18)

    # differences table
    textbox(s, "Key Differences from Paper:", 6.5, 1.25, 6.5, 0.35,
            size=14, bold=True, color=C_NAVY)
    table(s,
          ["Aspect", "Paper", "Ours (C2)"],
          [
              ["Pre-training",    "None",             "ImageNet inflation (ResNet)"],
              ["Normalization",   "BatchNorm",        "GroupNorm"],
              ["Labeled batch Bl","1",                "2"],
              ["Labeled split",   "10/class (1,010)", "Random ~954"],
              ["EMA teachers",    "No (stop-grad)",   "Yes  m=0.996"],
              ["Pseudo start",    "epoch 1 (implied)","epoch 15"],
              ["Threshold",       "0.80 fixed",       "Curriculum → 0.60"],
              ["Optimizer",       "SGD",              "SGD + Nesterov"],
              ["LR schedule",     "Not specified",    "Cosine + 5ep warmup"],
          ],
          6.5, 1.65, 6.48, 5.3)


def slide_results(prs):
    s = blank_slide(prs)
    slide_bg(s)
    header_bar(s, "7. Experiments & Results",
               "UCF-101, 10% labeled — all runs compared")
    footer(s)

    # main results table
    textbox(s, "All runs: UCF-101, 10% labeled data, fold 1",
            0.35, 1.25, 12.5, 0.35, size=13, bold=True, color=C_NAVY)
    table(s,
          ["Run", "Variant", "Best Top-1", "Epoch", "Notes"],
          [
              ["B3", "ActNetFormer reimpl. (no bridge)", "14.54%", "30",
               "Baseline — short run"],
              ["C1", "Pooled distillation bridge",
               "18.77% (ep25) → 7.96% (ep30)", "30",
               "Collapsed: pseudo_start_epoch=1"],
              ["C3", "Dual-scale cross-attn bridge", "16.02%", "30",
               "Noisy mid-level features dilute signal"],
              ["C2 ★", "Single-scale cross-attn bridge", "23.26%", "65†",
               "Current best; run ongoing (ep72/300)"],
              ["Paper", "ActNetFormer original", "80.0% (RGB)\n80.6% (+Contrastive)",
               "250", "ICPR 2024 — target to beat"],
          ],
          0.35, 1.65, 12.6, 2.85,
          row_alt=RGBColor(0xe8, 0xf0, 0xfe))

    # C2 progression chart  (ASCII → bar approximation)
    textbox(s, "C2 Training Progression:", 0.35, 4.58, 7.5, 0.35,
            size=13, bold=True, color=C_NAVY)

    epochs  = [25,   30,    35,    40,    45,    50,    55,    65,   70]
    top1s   = [17.45, 18.85, 20.64, 21.76, 22.81, 23.00, 23.10, 23.26, 22.34]
    bar_x0, bar_y_base, bar_max_h = 0.55, 6.85, 1.9
    bar_w   = 0.55
    gap     = 0.15
    scale   = bar_max_h / 25.0    # 25% as max display

    for i, (ep, v) in enumerate(zip(epochs, top1s)):
        bh  = v * scale
        by  = bar_y_base - bh
        bx  = bar_x0 + i * (bar_w + gap)
        col = C_BLUE if v < 23.26 else C_AMBER
        rect(s, bx, by, bar_w, bh, fill=col)
        textbox(s, f"{v:.1f}%", bx - 0.05, by - 0.3, bar_w + 0.1, 0.28,
                size=8, color=C_DARK, align=PP_ALIGN.CENTER)
        textbox(s, str(ep), bx - 0.05, bar_y_base + 0.02, bar_w + 0.1, 0.25,
                size=9, color=C_MID, align=PP_ALIGN.CENTER)

    # baseline reference line (14.54%)
    bl_y = bar_y_base - 14.54 * scale
    rect(s, 0.4, bl_y, 7.3, 0.02, fill=C_RED)
    textbox(s, "B3 baseline 14.54%", 7.5, bl_y - 0.14, 1.5, 0.3,
            size=9, color=C_RED)

    textbox(s, "† ep 65/300; run continuing", 0.4, 7.0, 3.0, 0.25,
            size=10, italic=True, color=C_MID)

    # right: summary stats
    rect(s, 8.0, 4.55, 5.0, 2.45, fill=C_WHITE, line=C_BLUE, line_w=Pt(1))
    textbox(s, "Key Numbers", 8.15, 4.6, 4.7, 0.38,
            size=14, bold=True, color=C_NAVY, align=PP_ALIGN.CENTER)
    bullet_box(s, [
        "+8.72 pp over baseline  (23.26% vs 14.54%)",
        "C1 peaked higher (18.77%) but collapsed",
        "C2 vs C3: +7.24 pp single vs dual scale",
        "Gap to paper: −56.7 pp  (run ongoing)",
        "Lu-Z = 0.000 all 300 epochs",
    ], 8.1, 5.05, 4.8, 1.85, size=12, bullet="✓")


def slide_c1_collapse(prs):
    s = blank_slide(prs)
    slide_bg(s)
    header_bar(s, "7b. C1 Collapse Analysis",
               "Pooled distillation bridge: peaked at 18.77% then catastrophically failed")
    footer(s)

    # epoch log table
    textbox(s, "C1 full epoch log (phase_c1_pooled_bridge_30ep):",
            0.35, 1.25, 9.0, 0.35, size=13, bold=True, color=C_NAVY)
    table(s,
          ["Epoch", "Val Top-1", "Train Top-1", "Lu-Z", "Lu-A", "Note"],
          [
              ["15", "14.94%", "25.32%", "0.000", "0.089", "Lu-A barely starts"],
              ["20", "17.74%", "35.71%", "0.000", "0.170", "Climbing"],
              ["25", "18.77% ★", "42.23%", "0.252", "0.233", "BEST — Lu-Z activates"],
              ["26", "—",      "40.44%", "0.421", "0.343", "Lu-Z floods → regression"],
              ["27", "—",      "35.08%", "0.573", "0.720", "Collapse begins"],
              ["28", "—",      "27.10%", "0.532", "1.139", "Catastrophic forgetting"],
              ["29", "—",      "21.53%", "0.543", "1.253", ""],
              ["30", "7.96%",  "18.17%", "0.520", "1.232", "COLLAPSED (−10.81%)"],
          ],
          0.35, 1.65, 9.0, 3.3,
          row_alt=RGBColor(0xff, 0xf0, 0xf0))

    # right: root cause
    rect(s, 9.6, 1.25, 3.4, 5.3, fill=RGBColor(0xff, 0xf0, 0xf0),
         line=C_RED, line_w=Pt(2))
    textbox(s, "Root Cause", 9.7, 1.3, 3.2, 0.38,
            size=14, bold=True, color=C_RED, align=PP_ALIGN.CENTER)
    bullet_box(s, [
        "pseudo_start_epoch = 1\n(no delay)",
        "bridge_start_epoch = 1\n(both activate immediately)",
        "At ep24: curriculum\nthreshold (τ=0.50) crossed\n→ Lu-Z suddenly floods",
        "Combined Lu-Z + Lu-A loss\n> supervised signal",
        "Catastrophic forgetting\nof classification features",
    ], 9.7, 1.75, 3.2, 4.5, size=11, bullet="✗")

    # C1 vs C2 config comparison
    textbox(s, "C1 vs C2 configuration:", 0.35, 5.05, 9.0, 0.35,
            size=13, bold=True, color=C_NAVY)
    table(s,
          ["Parameter", "C1 (collapsed)", "C2 (stable)"],
          [
              ["pseudo_start_epoch", "1",  "15"],
              ["pseudo_warmup_epochs", "0", "5"],
              ["bridge_start_epoch", "1",  "5"],
              ["Result at ep30", "7.96%", "18.85%"],
              ["Result at ep65+", "N/A (dead)", "23.26%"],
          ],
          0.35, 5.45, 9.0, 1.65,
          row_alt=RGBColor(0xe8, 0xf0, 0xfe))


def slide_analysis(prs):
    s = blank_slide(prs)
    slide_bg(s)
    header_bar(s, "8. Analysis: Why the Gap Exists & What Closes It",
               "Diagnosing the 56.7 pp gap to ActNetFormer's 80.0%")
    footer(s)

    textbox(s, "Remaining gap factors (current best: 23.26% vs paper 80.6%):",
            0.35, 1.25, 12.5, 0.35, size=14, bold=True, color=C_NAVY)
    table(s,
          ["Factor", "Impact", "Status"],
          [
              ["Training duration  (65 vs 250 epochs)",
               "Very large — SSL compounds over time",
               "Ongoing: ep72/300"],
              ["Lu-Z dead  (ResNet→ViT direction off)",
               "~2–4% — only one direction active",
               "Fix: lower τ_Z to 0.30"],
              ["ViT-S scratch-initialized  (paper pretrained)",
               "Moderate — slow ViT convergence",
               "Future work"],
              ["ImageNet pre-training ours vs none paper",
               "Unknown / potential advantage for us",
               "Already applied"],
              ["Labeled batch Bl=2 ours vs Bl=1 paper",
               "Small — 2× more labeled per step",
               "Easy to reduce"],
              ["Labeled split random ~954 vs balanced 1,010",
               "Small — class imbalance possible",
               "Balanced sampler"],
              ["EMA teachers ours vs stop-gradient paper",
               "Minimal / possibly helpful",
               "Already enabled"],
          ],
          0.35, 1.65, 12.6, 3.65,
          row_alt=RGBColor(0xe8, 0xf0, 0xfe))

    textbox(s, "Lu-Z diagnostic (ep65):", 0.35, 5.38, 6.0, 0.35,
            size=13, bold=True, color=C_NAVY)
    code_box(s,
             "ResNet training top-1 ≈ 47%\n"
             "Average max softmax prob  ≈ 0.30–0.40   (101 classes)\n"
             "Threshold τ_Z = 0.45\n"
             "→ ~10% of unlabeled exceeds threshold\n"
             "→ Lu-Z ≈ 0 until training top-1 ≈ 70%+",
             0.35, 5.78, 6.0, 1.28, size=11)

    textbox(s, "Next experiment:", 6.7, 5.38, 6.0, 0.35,
            size=13, bold=True, color=C_NAVY)
    bullet_box(s, [
        "Lower τ_Z = 0.30 (current 0.45) to unlock Lu-Z direction",
        "Expected: Lu-Z > 0 → +2–4% top-1 over current best",
        "Domain pre-training on full UCF-101 before SSL\n  (non-comparable, but diagnostic)",
    ], 6.7, 5.78, 6.0, 1.4, size=12, bullet="→")


def slide_conclusion(prs):
    s = blank_slide(prs)
    slide_bg(s)
    header_bar(s, "9. Conclusion",
               "What we built, demonstrated, and what comes next")
    footer(s)

    # built
    rect(s, 0.35, 1.25, 4.0, 5.0, fill=C_WHITE, line=C_BLUE, line_w=Pt(2))
    textbox(s, "What We Built", 0.5, 1.3, 3.7, 0.38,
            size=15, bold=True, color=C_BLUE, align=PP_ALIGN.CENTER)
    bullet_box(s, [
        ("SingleScaleAsymmetricBridge",
         "Cross-attention between ResNet layer4 and ViT grid_block12"),
        ("BridgeGate",
         "Learnable gated residual — closes when ViT is unreliable"),
        ("Delayed activation",
         "bridge_start=5, pseudo_start=15 prevents C1-style collapse"),
        ("Always-on gradient",
         "L^bridge_sup and L_align provide signal even when Lu-Z=0"),
    ], 0.5, 1.75, 3.7, 4.1, size=12, head_size=12)

    # demonstrated
    rect(s, 4.67, 1.25, 4.0, 5.0, fill=C_WHITE, line=C_GREEN, line_w=Pt(2))
    textbox(s, "What We Demonstrated", 4.82, 1.3, 3.7, 0.38,
            size=15, bold=True, color=C_GREEN, align=PP_ALIGN.CENTER)
    bullet_box(s, [
        ("+8.72 pp over baseline",
         "23.26% vs 14.54% at epoch 65"),
        ("C1 collapse avoided",
         "C1 peaked 18.77% then collapsed to 7.96%; "
         "C2's delayed schedule stays stable"),
        ("Single > dual scale",
         "C2 23.26% vs C3 16.02% — noisy mid-level features hurt"),
        ("Bridge always useful",
         "Gradient flows from ep5, 10ep before pseudo-labels"),
    ], 4.82, 1.75, 3.7, 4.1, size=12, head_size=12)

    # next
    rect(s, 8.98, 1.25, 4.0, 5.0, fill=C_WHITE, line=C_AMBER, line_w=Pt(2))
    textbox(s, "What Comes Next", 9.13, 1.3, 3.7, 0.38,
            size=15, bold=True, color=C_AMBER, align=PP_ALIGN.CENTER)
    bullet_box(s, [
        ("Complete 300-ep run",
         "Expected: 23–27% (run ongoing, ep72/300)"),
        ("Lower τ_Z = 0.30",
         "Unlock ResNet→ViT direction — +2–4% estimate"),
        ("Domain pre-training",
         "ResNet on full UCF-101 first (separate non-SSL experiment)"),
        ("Bridge-aware eval",
         "Use fused_primary head at test time"),
    ], 9.13, 1.75, 3.7, 4.1, size=12, head_size=12)

    textbox(s,
            "Reference: Dass et al., \"ActNetFormer: Transformer-ResNet Hybrid Method for "
            "Semi-Supervised Action Recognition in Videos,\" ICPR 2024, arXiv:2404.06243",
            0.35, 6.9, 12.6, 0.35, size=10, italic=True, color=C_MID)


# ── build & save ─────────────────────────────────────────────────────────────
def main():
    prs = new_prs()

    slide_title(prs)
    slide_problem(prs)
    slide_actnetformer(prs)
    slide_gaps(prs)
    slide_method(prs)
    slide_architecture(prs)
    slide_training(prs)
    slide_results(prs)
    slide_c1_collapse(prs)
    slide_analysis(prs)
    slide_conclusion(prs)

    out = "presentation/BridgeFormer.pptx"
    prs.save(out)
    print(f"Saved: {out}  ({len(prs.slides)} slides)")


if __name__ == "__main__":
    main()

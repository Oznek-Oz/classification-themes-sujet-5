"""Build the 10-slide French project presentation from local run artifacts."""

from __future__ import annotations

import json
from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.util import Inches, Pt


ROOT = Path(__file__).resolve().parents[1]
OUTPUTS = ROOT / "outputs"
DECK_PATH = ROOT / "presentation" / "rapport_sujet5.pptx"
NAVY = RGBColor(20, 38, 67)
BLUE = RGBColor(31, 78, 121)
TEAL = RGBColor(0, 145, 145)
GOLD = RGBColor(245, 184, 65)
PALE = RGBColor(241, 246, 250)
WHITE = RGBColor(255, 255, 255)
INK = RGBColor(35, 45, 56)
GREY = RGBColor(95, 108, 120)


def load_run() -> tuple[dict, dict, dict]:
    result_path = OUTPUTS / "evaluation_results.json"
    source_path = ROOT / "data" / "processed" / "dataset_source.json"
    if not result_path.is_file() or not source_path.is_file():
        raise FileNotFoundError(
            "Exécutez d'abord src/prepare_dataset.py et src/train_models.py."
        )
    return (
        json.loads(result_path.read_text(encoding="utf-8")),
        json.loads(source_path.read_text(encoding="utf-8")),
        json.loads((ROOT / "data" / "metadata" / "cleaning_report.json").read_text(
            encoding="utf-8"
        )),
    )


def add_background(slide, color=PALE) -> None:
    fill = slide.background.fill
    fill.solid()
    fill.fore_color.rgb = color


def add_text(
    slide,
    text: str,
    x: float,
    y: float,
    w: float,
    h: float,
    size: int = 18,
    color=INK,
    bold: bool = False,
    font: str = "Aptos",
    align=PP_ALIGN.LEFT,
):
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    frame = box.text_frame
    frame.clear()
    frame.word_wrap = True
    frame.margin_left = Inches(0.06)
    frame.margin_right = Inches(0.06)
    frame.margin_top = Inches(0.03)
    frame.margin_bottom = Inches(0.03)
    paragraph = frame.paragraphs[0]
    paragraph.alignment = align
    run = paragraph.add_run()
    run.text = text
    run.font.name = font
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.color.rgb = color
    return box


def add_title(slide, title: str, section: str, page: int) -> None:
    add_text(slide, section.upper(), 0.6, 0.28, 4.5, 0.32, 10, TEAL, True)
    add_text(slide, title, 0.6, 0.66, 12.1, 0.62, 27, NAVY, True)
    line = slide.shapes.add_shape(
        MSO_SHAPE.RECTANGLE, Inches(0.62), Inches(1.38), Inches(12.05), Inches(0.035)
    )
    line.fill.solid()
    line.fill.fore_color.rgb = GOLD
    line.line.fill.background()
    add_text(slide, f"SUJET 5  ·  ENSPM  ·  {page:02d}/10", 9.5, 7.12, 3.2, 0.22, 9, GREY, align=PP_ALIGN.RIGHT)


def add_bullets(slide, items: list[str], x=0.9, y=1.75, w=11.4, h=4.8, size=20):
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    frame = box.text_frame
    frame.clear()
    frame.word_wrap = True
    frame.margin_left = Inches(0.05)
    frame.margin_right = Inches(0.05)
    for index, item in enumerate(items):
        paragraph = frame.paragraphs[0] if index == 0 else frame.add_paragraph()
        paragraph.text = item
        paragraph.level = 0
        paragraph.space_after = Pt(16)
        paragraph.font.name = "Aptos"
        paragraph.font.size = Pt(size)
        paragraph.font.color.rgb = INK
    return box


def add_callout(slide, text: str, y: float, color=NAVY) -> None:
    shape = slide.shapes.add_shape(
        MSO_SHAPE.ROUNDED_RECTANGLE,
        Inches(0.85),
        Inches(y),
        Inches(11.65),
        Inches(0.62),
    )
    shape.fill.solid()
    shape.fill.fore_color.rgb = color
    shape.line.fill.background()
    frame = shape.text_frame
    frame.clear()
    frame.vertical_anchor = MSO_ANCHOR.MIDDLE
    paragraph = frame.paragraphs[0]
    paragraph.alignment = PP_ALIGN.CENTER
    run = paragraph.add_run()
    run.text = text
    run.font.name = "Aptos"
    run.font.size = Pt(15)
    run.font.bold = True
    run.font.color.rgb = WHITE


def add_table(slide, rows: list[list[str]], x: float, y: float, w: float, h: float):
    table = slide.shapes.add_table(
        len(rows), len(rows[0]), Inches(x), Inches(y), Inches(w), Inches(h)
    ).table
    for row_index, row in enumerate(rows):
        for col_index, value in enumerate(row):
            cell = table.cell(row_index, col_index)
            cell.text = value
            cell.margin_left = Inches(0.08)
            cell.margin_right = Inches(0.08)
            cell.margin_top = Inches(0.04)
            cell.margin_bottom = Inches(0.04)
            cell.fill.solid()
            cell.fill.fore_color.rgb = NAVY if row_index == 0 else (
                WHITE if row_index % 2 else PALE
            )
            for paragraph in cell.text_frame.paragraphs:
                paragraph.font.name = "Aptos"
                paragraph.font.size = Pt(14 if row_index else 15)
                paragraph.font.bold = row_index == 0
                paragraph.font.color.rgb = WHITE if row_index == 0 else INK
    return table


def build_deck() -> Path:
    results, source, cleaning = load_run()
    is_synthetic = bool(source.get("synthetic"))
    models = results["models"]
    selected = results["selected_model"]
    test_metrics = models[selected]["test"]
    split_sizes = results["split_sizes"]
    split_rows = [["Split", "Total titres", "Effectif par thème"]]
    for label, split in (
        ("Train", "train"),
        ("Validation", "validation"),
        ("Test", "test"),
    ):
        counts = results["class_counts"][split]
        count_values = set(counts.values())
        per_class = (
            f"{next(iter(count_values)):,} chacun".replace(",", " ")
            if len(count_values) == 1
            else f"{min(count_values):,}–{max(count_values):,}".replace(",", " ")
        )
        split_rows.append([label, f"{split_sizes[split]:,}".replace(",", " "), per_class])
    comparison_rows = [
        ["Approche", "F1 macro val.", "Accuracy val.", "Temps (s)"],
    ]
    for name, metrics in models.items():
        comparison_rows.append([
            "Logistique TF-IDF" if "logistic" in name else "MLP TF-IDF",
            f"{metrics['validation_f1_macro']:.3f}",
            f"{metrics['validation_accuracy']:.3f}",
            f"{metrics['training_seconds']:.2f}",
        ])

    deck = Presentation()
    deck.slide_width = Inches(13.333)
    deck.slide_height = Inches(7.5)
    blank = deck.slide_layouts[6]

    # 1. Cover
    slide = deck.slides.add_slide(blank)
    add_background(slide, NAVY)
    accent = slide.shapes.add_shape(
        MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(0.22), Inches(7.5)
    )
    accent.fill.solid()
    accent.fill.fore_color.rgb = GOLD
    accent.line.fill.background()
    add_text(slide, "PROJET DEEP LEARNING · SUJET 5", 0.85, 0.8, 8.5, 0.4, 13, GOLD, True)
    add_text(slide, "Classer les thèmes\ndes titres de presse", 0.85, 1.65, 11.4, 1.75, 35, WHITE, True)
    add_text(slide, "Corpus · préparation · modèles · démonstrateur", 0.9, 3.7, 10.5, 0.5, 20, WHITE)
    add_text(slide, "Tchikaya · Nouhou · Onambele  |  ENSPM  |  2026–2027", 0.9, 5.85, 11.5, 0.45, 15, WHITE)
    add_callout(
        slide,
        "VALIDATION TECHNIQUE SUR DONNÉES SYNTHÉTIQUES — PAS DE SCORE MLSUM RÉEL",
        6.62,
        TEAL,
    )

    # 2. Problem
    slide = deck.slides.add_slide(blank)
    add_background(slide)
    add_title(slide, "Problème et objectif", "Contexte", 2)
    add_bullets(slide, [
        "Problème : attribuer un thème pertinent à un titre court en français.",
        "Objectif : préparer un pipeline reproductible et comparer une référence à un modèle neuronal léger.",
        "Classes expérimentales : culture, économie, politique et sport.",
        "Portée : prototype pédagogique avec contrôle humain, pas de publication ni modération automatique.",
    ])
    add_callout(slide, "Question : les indices lexicaux d'un titre suffisent-ils à prédire sa rubrique ?", 6.3, BLUE)

    # 3. Corpus and provenance
    slide = deck.slides.add_slide(blank)
    add_background(slide)
    add_title(slide, "Données et provenance", "Corpus", 3)
    add_text(slide, "Cible académique : MLSUM français (reciTAL/mlsum, config fr), champs title et topic.", 0.9, 1.7, 11.5, 0.62, 18)
    add_table(slide, split_rows, 1.05, 2.55, 6.6, 2.0)
    class_count = len(results["classes"])
    add_text(slide, f"{class_count} thèmes synthétiques équilibrés", 8.15, 2.75, 4.0, 0.45, 20, TEAL, True)
    total_rows = sum(split_sizes.values())
    add_text(slide, f"{total_rows:,} titres artificiels générés localement. Accès MLSUM réel indisponible ici; licence MLSUM non commerciale et droits éditoriaux à respecter.".replace(",", " "), 8.15, 3.35, 4.1, 1.6, 16)
    add_callout(slide, "Les métriques du jeu synthétique ne sont pas des résultats sur des articles.", 6.25, NAVY)

    # 4. Data preparation
    slide = deck.slides.add_slide(blank)
    add_background(slide)
    add_title(slide, "Nettoyage et protocole", "Données", 4)
    add_bullets(slide, [
        "Sélection des quatre classes à partir des fréquences train; train / validation / test conservés séparés.",
        "Normalisation Unicode et espaces; retrait des titres vides, labels manquants et doublons normalisés.",
        "Titres associés à des labels contradictoires isolés; aucun doublon entre les splits synthétiques.",
        "Sous-échantillonnage reproductible du seul train; validation et test gardent leurs effectifs.",
        f"Audit observé : {cleaning['cleaning']['duplicate_titles_removed_globally']} doublon(s) supprimé(s), {cleaning['cleaning']['ambiguous_rows_isolated']} ligne(s) ambiguë(s).",
    ], size=18)
    add_callout(slide, "Graine aléatoire : 42  ·  sélection du modèle sur F1 macro validation", 6.35, BLUE)

    # 5. Methods
    slide = deck.slides.add_slide(blank)
    add_background(slide)
    add_title(slide, "Approches comparées", "Méthode", 5)
    add_table(slide, [
        ["Modèle", "Représentation", "Classifieur"],
        ["Référence", "TF-IDF, uni-/bigrammes", "Régression logistique pondérée"],
        ["Neuronal léger", "TF-IDF, uni-/bigrammes", "MLP : 128 puis 64 neurones"],
    ], 0.9, 1.85, 11.55, 1.8)
    add_bullets(slide, [
        "Le MLP est un réseau de neurones sur TF-IDF, sans embeddings contextuels ni modèle pré-entraîné.",
        "Sélection sur validation; le test reste réservé à l'évaluation finale du modèle retenu.",
        "Comparaison : F1 macro, accuracy, temps d'entraînement et métriques par classe.",
    ], y=4.15, h=1.9, size=17)

    # 6. Results
    slide = deck.slides.add_slide(blank)
    add_background(slide)
    add_title(slide, "Résultats de l'exécution", "Évaluation", 6)
    add_table(slide, comparison_rows, 0.85, 1.8, 6.1, 1.85)
    add_text(slide, f"Modèle retenu : {selected.replace('_', ' ')}", 7.35, 1.95, 4.7, 0.52, 19, TEAL, True)
    add_text(slide, f"Test synthétique : accuracy {test_metrics['accuracy']:.3f} · F1 macro {test_metrics['f1_macro']:.3f} · {test_metrics['error_count']} erreur(s) / {split_sizes['test']}", 7.35, 2.7, 4.8, 1.3, 18, INK)
    comparison_plot = OUTPUTS / "model_comparison_validation.png"
    if comparison_plot.is_file():
        slide.shapes.add_picture(str(comparison_plot), Inches(1.25), Inches(4.0), width=Inches(5.5))
    learning_curve = OUTPUTS / "mlp_learning_curves.png"
    if learning_curve.is_file():
        slide.shapes.add_picture(str(learning_curve), Inches(7.0), Inches(4.0), width=Inches(5.0))
    add_callout(slide, "Scores artificiellement élevés : formulations répétitives et classes très distinctes.", 6.55, NAVY)

    # 7. Confusion and error interpretation
    slide = deck.slides.add_slide(blank)
    add_background(slide)
    add_title(slide, "Matrice de confusion et erreurs", "Évaluation", 7)
    matrix_image = OUTPUTS / "test_confusion_matrix.png"
    if matrix_image.is_file():
        slide.shapes.add_picture(str(matrix_image), Inches(0.75), Inches(1.65), height=Inches(4.7))
    add_bullets(slide, [
        f"{test_metrics['error_count']} erreur(s) observée(s) sur {split_sizes['test']} titres synthétiques.",
        "Aucune confusion observée ici ne signifie pas que les ambiguïtés éditoriales sont résolues.",
        "Sur MLSUM réel, examiner les confusions par thème et relire des exemples d'erreurs.",
    ], x=6.7, y=2.0, w=5.5, h=3.5, size=17)
    add_callout(slide, "Bilan nul en erreurs sur un corpus artificiel : puissance d'analyse insuffisante.", 6.45, TEAL)

    # 8. Demonstrator
    slide = deck.slides.add_slide(blank)
    add_background(slide)
    add_title(slide, "Démonstration pratique", "Prototype", 8)
    add_text(slide, "Lancer après préparation et entraînement :", 0.95, 1.85, 10.8, 0.42, 19, GREY)
    terminal = slide.shapes.add_shape(
        MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.95), Inches(2.45), Inches(11.3), Inches(1.5)
    )
    terminal.fill.solid()
    terminal.fill.fore_color.rgb = NAVY
    terminal.line.fill.background()
    frame = terminal.text_frame
    frame.clear()
    frame.vertical_anchor = MSO_ANCHOR.MIDDLE
    for idx, line in enumerate([
        '$ python demo/classifier.py "Le club remporte le championnat"',
        "Thème prédit : sport",
        "Score du modèle : indicatif, non calibré",
    ]):
        para = frame.paragraphs[0] if idx == 0 else frame.add_paragraph()
        para.text = line
        para.font.name = "Consolas"
        para.font.size = Pt(17 if idx == 0 else 15)
        para.font.color.rgb = WHITE
        para.space_after = Pt(5)
    add_bullets(slide, [
        "Entrée : un titre saisi en ligne de commande.",
        "Sortie : thème prédit et score de confiance indicatif.",
        "Contrôle humain requis avant toute utilisation éditoriale.",
    ], y=4.5, h=1.7, size=18)

    # 9. Bias and limits
    slide = deck.slides.add_slide(blank)
    add_background(slide)
    add_title(slide, "Erreurs, biais et limites", "Discussion", 9)
    add_bullets(slide, [
        "Titres courts, métaphores, ironie et sujets transversaux peuvent brouiller la classe.",
        "Les heuristiques de longueur, ponctuation, chiffres ou capitalisation ne sont que des proxys.",
        "MLSUM peut refléter les choix éditoriaux, la période, le territoire et les catégories de sa source.",
        "Un échantillon synthétique ne mesure ni généralisation, ni robustesse, ni équité.",
        "Les probabilités du prototype ne sont pas calibrées; les erreurs peuvent changer avec le temps.",
    ], size=18)
    add_callout(slide, "L'absence de biais mesuré n'est pas la preuve de l'absence de biais.", 6.35, BLUE)

    # 10. Responsible use and next steps
    slide = deck.slides.add_slide(blank)
    add_background(slide, NAVY)
    add_text(slide, "CONCLUSION & CONDITIONS D'USAGE", 0.7, 0.38, 9.0, 0.35, 11, GOLD, True)
    add_text(slide, "Prototype reproductible, résultats à confirmer sur des données réelles.", 0.7, 0.95, 11.7, 0.82, 27, WHITE, True)
    add_bullets(slide, [
        "Acquérir MLSUM dans un cadre autorisé; respecter l'usage non commercial et ne pas redistribuer les textes.",
        "Rejouer les splits, rapporter les effectifs et métriques réels, analyser les erreurs et les strates sous-représentées.",
        "Garder une validation humaine; ne pas automatiser seul publication, modération ou décisions concernant les personnes.",
        "Références : Scialom et al. (2020), MLSUM, EMNLP; reciTAL/mlsum, config fr.",
    ], x=0.85, y=2.2, w=11.4, h=3.35, size=18)
    add_callout(slide, "Merci — questions ?", 6.35, TEAL)
    add_text(slide, "Limite majeure de cette livraison : aucun résultat n'a été validé sur MLSUM réel.", 0.9, 5.85, 11.4, 0.4, 14, GOLD, True)

    DECK_PATH.parent.mkdir(parents=True, exist_ok=True)
    deck.save(DECK_PATH)
    return DECK_PATH


if __name__ == "__main__":
    print(build_deck())

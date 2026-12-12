"""Classify a French press title with the saved Onambele pipeline."""

from __future__ import annotations

import argparse
from pathlib import Path

import joblib


DEFAULT_MODEL = Path(__file__).resolve().parents[1] / "models" / "classifier_pipeline.joblib"


def main() -> None:
    parser = argparse.ArgumentParser(description="Classer un titre de presse français.")
    parser.add_argument("title", nargs="?", help="Titre à classer")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    args = parser.parse_args()
    if not args.model.is_file():
        parser.error(
            f"Modèle absent ({args.model}). Lancez d'abord python src/train_models.py."
        )

    title = args.title if args.title is not None else input("Titre à classer : ").strip()
    if not title:
        parser.error("Le titre ne peut pas être vide.")

    model = joblib.load(args.model)
    label = model.predict([title])[0]
    confidence = None
    if hasattr(model, "predict_proba"):
        confidence = float(model.predict_proba([title]).max())

    print(f"Thème prédit : {label}")
    if confidence is not None:
        print(f"Score de probabilité du modèle : {confidence:.1%}")


if __name__ == "__main__":
    main()

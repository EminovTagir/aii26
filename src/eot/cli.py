from __future__ import annotations

import argparse
from pathlib import Path

from .blend import blend_predictions
from .config import DEFAULT_COMPETITION, DEFAULT_SEED
from .data import download_competition_files, load_prepared, prepare_data
from .model_embeddings import EmbeddingConfig, train_embedding_model
from .model_features import train_feature_models
from .model_transformer import TransformerConfig, train_transformer_cv
from .utils import ensure_dir


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="End-of-turn competition pipeline")
    subparsers = parser.add_subparsers(dest="command", required=True)

    download = subparsers.add_parser("download-data", help="Download competition files via Kaggle MCP")
    download.add_argument("--competition", default=DEFAULT_COMPETITION)
    download.add_argument("--out-dir", type=Path, default=Path("data/raw"))

    prepare = subparsers.add_parser("prepare-data", help="Parse raw files and create prepared frames")
    prepare.add_argument("--data-dir", type=Path, default=Path("data/raw"))
    prepare.add_argument("--out-dir", type=Path, default=Path("artifacts/prepared"))
    prepare.add_argument("--seed", type=int, default=DEFAULT_SEED)

    feature = subparsers.add_parser("train-features", help="Train CatBoost and TF-IDF models")
    feature.add_argument("--prepared-dir", type=Path, default=Path("artifacts/prepared"))
    feature.add_argument("--oof-dir", type=Path, default=Path("artifacts/oof"))
    feature.add_argument("--test-dir", type=Path, default=Path("artifacts/test_preds"))
    feature.add_argument("--run-name", required=True)
    feature.add_argument("--seed", type=int, default=DEFAULT_SEED)
    feature.add_argument("--skip-catboost", action="store_true")
    feature.add_argument("--skip-tfidf", action="store_true")
    feature.add_argument("--catboost-mode", choices=["single", "segmented"], default="single")

    transformer = subparsers.add_parser("train-transformer", help="Train one transformer backbone")
    transformer.add_argument("--prepared-dir", type=Path, default=Path("artifacts/prepared"))
    transformer.add_argument("--oof-dir", type=Path, default=Path("artifacts/oof"))
    transformer.add_argument("--test-dir", type=Path, default=Path("artifacts/test_preds"))
    transformer.add_argument("--model-dir", type=Path, default=Path("models"))
    transformer.add_argument("--run-name", required=True)
    transformer.add_argument("--model-name", required=True)
    transformer.add_argument("--seed", type=int, default=DEFAULT_SEED)
    transformer.add_argument("--max-length", type=int, default=384)
    transformer.add_argument("--learning-rate", type=float, default=2e-5)
    transformer.add_argument("--train-batch-size", type=int, default=8)
    transformer.add_argument("--eval-batch-size", type=int, default=16)
    transformer.add_argument("--num-train-epochs", type=int, default=3)
    transformer.add_argument("--weight-decay", type=float, default=0.01)

    embed = subparsers.add_parser("train-embeddings", help="Extract dense embeddings on GPU and train a fast classifier")
    embed.add_argument("--prepared-dir", type=Path, default=Path("artifacts/prepared"))
    embed.add_argument("--oof-dir", type=Path, default=Path("artifacts/oof"))
    embed.add_argument("--test-dir", type=Path, default=Path("artifacts/test_preds"))
    embed.add_argument("--embedding-dir", type=Path, default=Path("artifacts/embeddings"))
    embed.add_argument("--run-name", required=True)
    embed.add_argument("--model-name", required=True)
    embed.add_argument("--text-column", choices=["serialized_text", "text_joined", "last_text"], default="serialized_text")
    embed.add_argument("--seed", type=int, default=DEFAULT_SEED)
    embed.add_argument("--max-length", type=int, default=256)
    embed.add_argument("--batch-size", type=int, default=64)

    blend = subparsers.add_parser("blend", help="Blend saved OOF/test predictions and write a submission")
    blend.add_argument("--prepared-dir", type=Path, default=Path("artifacts/prepared"))
    blend.add_argument("--oof-dir", type=Path, default=Path("artifacts/oof"))
    blend.add_argument("--test-dir", type=Path, default=Path("artifacts/test_preds"))
    blend.add_argument("--submission-dir", type=Path, default=Path("artifacts/submissions"))
    blend.add_argument("--submission-name", default="submission_blend")

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    if args.command == "download-data":
        written = download_competition_files(out_dir=args.out_dir, competition=args.competition)
        for path in written:
            print(path)
        return

    if args.command == "prepare-data":
        prepared = prepare_data(data_dir=args.data_dir, out_dir=args.out_dir, seed=args.seed)
        print(f"Prepared train={len(prepared.train)} test={len(prepared.test)}")
        return

    if args.command == "train-features":
        prepared = load_prepared(args.prepared_dir)
        artifacts = train_feature_models(
            train_df=prepared.train,
            test_df=prepared.test,
            out_oof_dir=args.oof_dir,
            out_test_dir=args.test_dir,
            run_name=args.run_name,
            seed=args.seed,
            train_catboost=not args.skip_catboost,
            train_tfidf=not args.skip_tfidf,
            catboost_mode=args.catboost_mode,
        )
        for artifact in artifacts:
            print(artifact.name)
        return

    if args.command == "train-transformer":
        prepared = load_prepared(args.prepared_dir)
        config = TransformerConfig(
            model_name=args.model_name,
            run_name=args.run_name,
            max_length=args.max_length,
            learning_rate=args.learning_rate,
            train_batch_size=args.train_batch_size,
            eval_batch_size=args.eval_batch_size,
            num_train_epochs=args.num_train_epochs,
            weight_decay=args.weight_decay,
        )
        metrics = train_transformer_cv(
            train_df=prepared.train,
            test_df=prepared.test,
            out_oof_dir=args.oof_dir,
            out_test_dir=args.test_dir,
            model_dir=args.model_dir,
            config=config,
            seed=args.seed,
        )
        print(metrics["model_name"])
        return

    if args.command == "train-embeddings":
        prepared = load_prepared(args.prepared_dir)
        config = EmbeddingConfig(
            model_name=args.model_name,
            run_name=args.run_name,
            text_column=args.text_column,
            max_length=args.max_length,
            batch_size=args.batch_size,
        )
        metrics = train_embedding_model(
            train_df=prepared.train,
            test_df=prepared.test,
            out_oof_dir=args.oof_dir,
            out_test_dir=args.test_dir,
            embedding_dir=args.embedding_dir,
            config=config,
            seed=args.seed,
        )
        print(metrics["model_name"])
        return

    if args.command == "blend":
        metrics = blend_predictions(
            prepared_dir=args.prepared_dir,
            oof_dir=args.oof_dir,
            test_dir=args.test_dir,
            submission_dir=args.submission_dir,
            submission_name=args.submission_name,
        )
        print(metrics["submission_path"])
        return

    parser.error(f"Unknown command {args.command}")


if __name__ == "__main__":
    main()

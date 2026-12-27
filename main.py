"""Command-line entry point for the local paper and image assistant."""

import argparse
from pathlib import Path
import sqlite3
import sys

from assistant.config import Config
from assistant.models import ImageEncoder, TextEncoder, model_signature
from assistant.store import open_index


def positive_int(value):
    try:
        number = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("请输入正整数。") from exc
    if number < 1:
        raise argparse.ArgumentTypeError("请输入正整数。")
    return number


def nonempty(value):
    text = value.strip()
    if not text:
        raise argparse.ArgumentTypeError("输入不能为空。")
    return text


def parser():
    defaults = Config()
    cli = argparse.ArgumentParser(description="本地双语论文与图像助手")
    cli.add_argument("--index-dir", type=Path, default=defaults.index_dir, help="本地索引目录")
    cli.add_argument("--text-model", type=Path, default=defaults.text_model, help="E5 模型目录")
    cli.add_argument("--image-model", type=Path, default=defaults.image_model, help="SigLIP 2 模型目录")
    cli.add_argument("--device", choices=["auto", "cpu", "cuda", "mps"], default=defaults.device)
    cli.add_argument("--batch-size", type=positive_int, default=defaults.batch_size)
    cli.add_argument("--threads", type=positive_int, default=defaults.threads, help="PyTorch CPU 线程数")
    commands = cli.add_subparsers(dest="command", required=True)
    for name, help_text in [
        ("index_papers", "导入论文库"),
        ("index_images", "导入图片库"),
        ("add_paper", "分类并归档一篇论文"),
        ("organize_papers", "批量整理论文"),
    ]:
        command = commands.add_parser(name, help=help_text, description=help_text)
        command.add_argument("path", type=Path)
        if name in {"add_paper", "organize_papers"}:
            command.add_argument("--topics", required=True, help="逗号分隔的主题名，例如 CV,NLP,RL")
    for name, help_text in [("search_paper", "搜索论文"), ("search_image", "以文搜图")]:
        command = commands.add_parser(name, help=help_text, description=help_text)
        command.add_argument("query", type=nonempty)
        command.add_argument("--top-k", type=positive_int, default=5)
        command.add_argument("--details", action="store_true", help="显示匹配分数，论文也显示页码和片段")
    return cli


def run(args):
    path = getattr(args, "path", None)
    topics = None
    if path is not None:
        path = path.expanduser().resolve(strict=True)
        if args.command == "add_paper":
            if not path.is_file() or path.suffix.lower() != ".pdf":
                raise ValueError("请输入一个 PDF 文件。")
        elif not path.is_dir():
            raise ValueError("请输入一个目录。")
        if hasattr(args, "topics"):
            from assistant.organize import parse_topics

            topics = parse_topics(args.topics)

    config = Config(
        index_dir=args.index_dir.expanduser().resolve(),
        text_model=args.text_model.expanduser().resolve(),
        image_model=args.image_model.expanduser().resolve(),
        device=args.device, batch_size=args.batch_size, threads=args.threads,
    )
    is_image = args.command in {"index_images", "search_image"}
    if is_image:
        kind = "images"
        signature = model_signature(config.image_model, "siglip2-rgb-exif-v1")
    else:
        kind = "papers"
        signature = model_signature(config.text_model, "e5-pages-300-40-summary-v1")
    with open_index(config.index_dir, kind, signature) as index:
        if args.command.startswith("search_"):
            assets = index.live_assets()
            if not assets:
                print(f"索引为空，请先运行 index_{kind}。", file=sys.stderr)
                return 0
            if is_image:
                vector = ImageEncoder(config).texts([args.query])[0]
                hits = index.search_images(vector, assets, args.top_k)
                score_label = "余弦相似度"
            else:
                from assistant.papers import expand_query

                vector = TextEncoder(config).encode([expand_query(args.query)], query=True)[0]
                hits = index.search_papers(vector, assets, args.top_k)
                score_label = "综合相似度"
            for hit in hits:
                print(hit.path)
                if args.details:
                    page = f" · 第 {hit.page} 页" if hit.page else ""
                    print(f"  {score_label} {1 - hit.distance:.4f}{page}")
                    if hit.text:
                        print(f"  {hit.text[:250]}{'…' if len(hit.text) > 250 else ''}")
            return 0
        if is_image:
            from assistant.images import index_images

            return index_images(path, index, ImageEncoder(config), config.batch_size)

        encoder = TextEncoder(config)
        if args.command == "index_papers":
            from assistant.papers import index_papers

            return index_papers(path, index, encoder)

        from assistant.organize import Classifier, add_paper, organize_papers

        classifier = Classifier(encoder, topics)
        if args.command == "add_paper":
            return add_paper(path, index, classifier)
        return organize_papers(path, index, classifier)


def main():
    args = parser().parse_args()
    try:
        return run(args)
    except (OSError, RuntimeError, ValueError, sqlite3.Error) as exc:
        print(f"错误 · {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

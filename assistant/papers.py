"""Read PDF pages, index E5 passages, and find relevant papers."""

from dataclasses import dataclass
from pathlib import Path
import re
import sys

from .store import fingerprint

PDF_EXTENSIONS = {".pdf"}
ABSTRACT_HEADING = re.compile(r"(?im)^\s*abstract\s*(?:[.:—-]\s*|\n)")
NEXT_SECTION = re.compile(
    r"(?im)^\s*(?:(?:1\.?|I\.)\s+(?:[A-Z]\S*\s*)|"
    r"Introduction\b|Keywords\b|Index Terms\b)"
)
ENGLISH_TERMS = {
    "残差学习": "residual learning",
    "残差连接": "residual connections",
    "近端策略优化": "proximal policy optimization",
    "自注意力": "self-attention",
    "目标检测": "object detection",
    "视觉语言模型": "vision-language model",
    "检索增强生成": "retrieval-augmented generation",
    "扩散模型": "diffusion models",
    "生成对抗网络": "generative adversarial networks",
    "变分自编码器": "variational autoencoder",
    "掩码自编码器": "masked autoencoder",
    "对比学习": "contrastive learning",
}


@dataclass(frozen=True)
class Paper:
    title: str
    summary: str
    pages: list[tuple[int, str]]


def scan_files(directory, extensions):
    return sorted(
        path for path in directory.rglob("*")
        if path.suffix.lower() in extensions and not path.is_symlink() and path.is_file()
    )


def expand_query(query):
    terms = [
        english for chinese, english in ENGLISH_TERMS.items()
        if chinese in query and english not in query.casefold()
    ]
    return " ".join([query, *terms])


def read_paper(path):
    import pymupdf

    try:
        with pymupdf.open(path) as pdf:
            if pdf.needs_pass:
                raise ValueError("PDF 需要密码。")
            pages = [
                (index, text.strip())
                for index, page in enumerate(pdf, 1)
                if (text := page.get_text()).strip()
            ]
            metadata = pdf.metadata or {}
    except (pymupdf.FileDataError, pymupdf.EmptyFileError, RuntimeError) as exc:
        raise ValueError(f"无法读取 PDF：{exc}") from exc
    if not pages:
        raise ValueError("PDF 没有可提取的文字。")
    title = re.sub(r"^\d+ - ", "", path.stem)
    metadata_title = (metadata.get("title") or "").strip()
    if metadata_title and metadata_title.lower() not in {"untitled", "microsoft word"}:
        title = metadata_title
    front = "\n".join(text for _, text in pages[:2])
    heading = ABSTRACT_HEADING.search(front)
    if heading:
        abstract = front[heading.end():]
        abstract = NEXT_SECTION.split(abstract, maxsplit=1)[0].strip()
    else:
        abstract = ""
    body = abstract or pages[0][1]
    body = " ".join(body.split()[:320])
    return Paper(title, f"{title}\n{body}", pages)


def passages(paper, tokenizer, max_length):
    prefix_length = len(tokenizer.encode("passage: ", add_special_tokens=False))
    budget = min(300, max_length - tokenizer.num_special_tokens_to_add() - prefix_length - 8)
    overlap = min(40, budget // 5)
    if budget < 10:
        raise ValueError("模型允许的输入长度不足以索引论文。")
    for page_number, content in [(paper.pages[0][0], paper.summary), *paper.pages]:
        text = " ".join(content.split())
        offsets = tokenizer(
            text, add_special_tokens=False, return_offsets_mapping=True, verbose=False,
        )["offset_mapping"]
        for start in range(0, len(offsets), budget - overlap):
            end = min(start + budget, len(offsets))
            excerpt = text[offsets[start][0]:offsets[end - 1][1]].strip()
            if excerpt:
                yield page_number, excerpt
            if end == len(offsets):
                break


def index_paper(path, index, encoder, *, paper=None, stamp=None):
    stamp = stamp if stamp is not None else fingerprint(path)
    previous = index.unchanged(path, stamp)
    if previous is not None:
        return False, previous["vector_count"]
    paper = paper if paper is not None else read_paper(path)
    entries = list(passages(paper, encoder.model.tokenizer, encoder.model.max_seq_length))
    if not entries:
        raise ValueError("无法创建有效的论文片段。")
    pages, excerpts = map(list, zip(*entries))
    vectors = encoder.encode(excerpts)
    index.save(path, stamp, vectors, passages=excerpts, pages=pages)
    return True, len(entries)


def index_papers(directory, index, encoder):
    indexed = skipped = failed = chunks = 0
    for path in scan_files(directory, PDF_EXTENSIONS):
        try:
            updated, count = index_paper(path, index, encoder)
        except (OSError, ValueError) as exc:
            print(f"失败 {path} · {exc}", file=sys.stderr, flush=True)
            failed += 1
            continue
        if updated:
            indexed += 1
            print(f"已索引 {path.name} · {count} 个片段", file=sys.stderr, flush=True)
        else:
            skipped += 1
        chunks += count
    print(f"论文索引完成 · 已索引 {indexed} · 跳过 {skipped} · 失败 {failed} · 片段 {chunks}")
    return int(failed > 0)

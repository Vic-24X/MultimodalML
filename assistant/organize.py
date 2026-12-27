"""Classify a paper against the supplied topics and safely archive it."""

from collections import Counter
from pathlib import PureWindowsPath
import sys

from .papers import PDF_EXTENSIONS, index_paper, read_paper, scan_files
from .store import fingerprint

TOPICS = (
    (("cv", "computer vision", "计算机视觉"),
     "Computer vision and visual recognition, image classification, object detection, segmentation, vision transformers."),
    (("nlp", "natural language processing", "自然语言处理"),
     "Natural language processing, language modeling, text understanding, machine translation, text retrieval and question answering."),
    (("rl", "reinforcement learning", "强化学习"),
     "Reinforcement learning, training agents with rewards, policies, value functions, Markov decision processes, and learning from environment interaction."),
    (("multimodal", "vlm", "multimodal learning", "多模态", "多模态学习"),
     "Multimodal learning, vision–language models, aligning image and text, visual question answering, multimodal embeddings."),
    (("genai", "generation", "generative models", "生成模型", "生成式 AI"),
     "Generative models for images, video or other data, diffusion, variational autoencoders, generative adversarial networks, and flow matching."),
    (("robotics", "embodied ai", "具身智能", "机器人"),
     "Embodied intelligence and robotics, robot manipulation, vision language action policies, control and real-world interaction."),
)
DESCRIPTIONS = {
    alias.casefold(): description
    for aliases, description in TOPICS for alias in aliases
}


def parse_topics(value):
    topics = [part.strip() for part in value.split(",")]
    for topic in topics:
        if (
            not topic or topic in {".", ".."} or topic.endswith(".")
            or any(char in '<>:"/\\|?*' or ord(char) < 32 for char in topic)
            or PureWindowsPath(topic).is_reserved()
        ):
            raise ValueError(f"无效主题目录名：{topic!r}。请传入逗号分隔的有效名称。")
    if len({topic.casefold() for topic in topics}) != len(topics):
        raise ValueError("候选主题存在重复名称。")
    return topics


class Classifier:
    def __init__(self, encoder, topics):
        self.encoder = encoder
        self.topics = topics
        self.vectors = None

    def classify(self, paper):
        if self.vectors is None:
            descriptions = [
                f"{topic}: {DESCRIPTIONS[topic.casefold()]}" if topic.casefold() in DESCRIPTIONS
                else topic for topic in self.topics
            ]
            self.vectors = self.encoder.encode(descriptions, query=True)
        content = self.encoder.encode([paper.summary])[0]
        return self.topics[int((self.vectors @ content).argmax())]


def available_destination(path, directory):
    destination = directory / path.name
    number = 2
    while destination.exists() or destination.is_symlink():
        destination = directory / f"{path.stem} ({number}){path.suffix}"
        number += 1
    return destination


def archive_paper(path, root, index, classifier, existing_topic=None):
    stamp = fingerprint(path)
    if existing_topic is not None:
        index_paper(path, index, classifier.encoder, stamp=stamp)
        return existing_topic, path, False
    paper = read_paper(path)
    topic = classifier.classify(paper)
    directory = root / topic
    if directory.is_symlink():
        raise ValueError(f"目标主题目录是符号链接：{directory}")
    directory.mkdir(exist_ok=True)
    destination = available_destination(path, directory)
    index_paper(path, index, classifier.encoder, paper=paper, stamp=stamp)
    index.move_paper(path, destination, stamp)
    return topic, destination, True


def add_paper(path, index, classifier):
    existing = next(
        (topic for topic in classifier.topics if path.parent.name.casefold() == topic.casefold()),
        None,
    )
    topic, destination, moved = archive_paper(path, path.parent, index, classifier, existing)
    print(f"{'已归档' if moved else '已在主题目录'} · {topic} · {destination}")
    return 0


def organize_papers(directory, index, classifier):
    moved = skipped = failed = 0
    counts = Counter()
    topics_by_name = {topic.casefold(): topic for topic in classifier.topics}
    for path in scan_files(directory, PDF_EXTENSIONS):
        parts = path.relative_to(directory).parts
        existing = topics_by_name.get(parts[0].casefold()) if len(parts) > 1 else None
        try:
            topic, destination, changed = archive_paper(path, directory, index, classifier, existing)
        except (OSError, ValueError) as exc:
            print(f"失败 {path} · {exc}", file=sys.stderr, flush=True)
            failed += 1
        else:
            counts[topic] += 1
            moved += int(changed)
            skipped += int(not changed)
            if changed:
                print(f"已归档 · {topic} · {destination}", flush=True)
    print(f"整理完成 · 已归档 {moved} · 已在主题目录 {skipped} · 失败 {failed}")
    for topic in classifier.topics:
        print(f"{topic} · {counts[topic]}")
    return int(failed > 0)

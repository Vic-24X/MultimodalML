"""使用 CLIP 检测实验一的错标图片，并导出候选结果和复核表。"""

import argparse
import csv
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image
from transformers import CLIPModel, CLIPProcessor


ROOT = Path(__file__).resolve().parent
NOISY_COUNT = 50


def read_dataset(metadata, image_dir):
    rows = json.loads(metadata.read_text(encoding="utf-8"))
    names = set()
    for row in rows:
        name = row["filename"]
        if name in names:
            raise ValueError(f"重复的图片文件名：{name}")
        if not (image_dir / name).is_file():
            raise FileNotFoundError(image_dir / name)
        names.add(name)
    labels = sorted({row["annotation_cls"] for row in rows})
    if len(rows) < NOISY_COUNT or len(labels) < 3:
        raise ValueError("实验数据至少需要 50 张图片和 3 个候选类别。")
    return rows, labels


def unit_features(output):
    # Transformers 4.x 直接返回投影张量，5.x 将投影放在 pooler_output 中。
    features = getattr(output, "pooler_output", output)
    return F.normalize(features.float(), dim=-1)


@torch.inference_mode()
def score_images(model, processor, device, rows, labels, image_dir, batch_size):
    prompts = []
    alias_counts = []
    for label in labels:
        aliases = label.split(", ")
        prompts.extend(f"a photo of a {alias}." for alias in aliases)
        alias_counts.append(len(aliases))

    text_batches = []
    for start in range(0, len(prompts), batch_size):
        inputs = processor(text=prompts[start:start + batch_size], padding=True,
                           truncation=True, return_tensors="pt").to(device)
        text_batches.append(unit_features(model.get_text_features(**inputs)))
    alias_features = torch.cat(text_batches).split(alias_counts)
    class_features = F.normalize(torch.stack([group.mean(0) for group in alias_features]), dim=-1)

    scores = []
    for start in range(0, len(rows), batch_size):
        images = []
        for row in rows[start:start + batch_size]:
            with Image.open(image_dir / row["filename"]) as image:
                images.append(image.convert("RGB"))
        inputs = processor(images=images, return_tensors="pt").to(device)
        features = unit_features(model.get_image_features(**inputs))
        scores.append((features @ class_features.T).cpu())
        print(f"已处理 {start + len(images)}/{len(rows)} 张图片", flush=True)
    return torch.cat(scores)


def rank_candidates(rows, labels, scores):
    if not torch.isfinite(scores).all():
        raise ValueError("模型产生了非有限相似度，无法排序。")
    label_indices = {label: i for i, label in enumerate(labels)}
    ranked = []
    for row, similarities in zip(rows, scores.tolist(), strict=True):
        original = label_indices[row["annotation_cls"]]
        order = sorted(range(len(labels)), key=similarities.__getitem__, reverse=True)
        alternative = next(i for i in order if i != original)
        record = {
            "filename": row["filename"],
            "annotation_cls": row["annotation_cls"],
            "suggested_label": labels[alternative],
            "annotation_score": similarities[original],
            "margin": similarities[alternative] - similarities[original],
        }
        for rank, i in enumerate(order[:3], start=1):
            record[f"top{rank}_label"] = labels[i]
            record[f"top{rank}_score"] = similarities[i]
        ranked.append(record)
    return sorted(ranked, key=lambda row: (-row["margin"], row["filename"]))


def write_results(ranked, output_dir):
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "review.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=["rank", "selected", *ranked[0]])
        writer.writeheader()
        for rank, row in enumerate(ranked, start=1):
            writer.writerow({"rank": rank, "selected": int(rank <= NOISY_COUNT), **row})
    with (output_dir / "noisy_labels.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["filename", "true_label"])
        writer.writerows((r["filename"], r["suggested_label"]) for r in ranked[:NOISY_COUNT])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    local_model = ROOT / "models" / "clip-vit-base-patch32"
    default_model = str(local_model) if local_model.is_dir() else "openai/clip-vit-base-patch32"
    parser.add_argument("--model", default=default_model,
                        help="Hugging Face 模型名或本地 CLIP 模型目录")
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size 必须为正整数")
    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        parser.error("当前环境无法使用 CUDA，可以指定 --device cpu")

    image_dir = ROOT / "Experiment1_Image"
    rows, labels = read_dataset(ROOT / "experiment_1_infos.json", image_dir)
    print(f"{len(rows)} 张图片，{len(labels)} 个类别，模型 {args.model}，设备 {device}", flush=True)
    local_only = Path(args.model).is_dir()
    processor = CLIPProcessor.from_pretrained(args.model, local_files_only=local_only)
    model = CLIPModel.from_pretrained(args.model, local_files_only=local_only).to(device).eval()
    scores = score_images(model, processor, device, rows, labels, image_dir, args.batch_size)
    ranked = rank_candidates(rows, labels, scores)
    write_results(ranked, args.output_dir)
    print(f"已将 {NOISY_COUNT} 条候选结果和 {len(rows)} 条复核记录写入 {args.output_dir}")
    print(f"第 {NOISY_COUNT} 名的相似度差值为 {ranked[NOISY_COUNT - 1]['margin']:.4f}")


if __name__ == "__main__":
    main()

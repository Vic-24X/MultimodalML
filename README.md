# 本地 AI 智能文献与图像管理助手

这是一个基于 Python 的本地多模态资料管理工具。它可以用中文或英文问题检索 PDF 论文，用文字描述寻找本地图片，也可以按用户指定的主题将论文归档到子目录。模型和索引均在本地运行，安装依赖并准备好模型后即可离线使用。（Experiment1文件夹为大作业一的内容）

## 核心功能

| 功能 | 输入与结果 |
| --- | --- |
| 导入论文库 | 递归扫描目录中的 PDF，提取文本、切分片段并建立语义索引。输出新索引、跳过、失败和片段数量。 |
| 导入图片库 | 扫描并编码本地图片，保存图像向量与文件位置。支持 JPG、PNG、WebP 等常见格式。 |
| 论文语义检索 | 支持中英文问题，返回按相关性排序的 PDF 路径。可查看综合相似度、命中页码和文字片段。 |
| 以文搜图 | 支持中英文描述，返回最相关的本地图片路径，可显示图文余弦相似度。 |
| 单篇论文分类 | 根据标题和摘要，从候选主题中选择最匹配的一项，将 PDF 移到主题子目录并更新索引路径。 |
| 批量整理论文 | 递归处理所选目录中的 PDF，按候选主题归档。输出逐文件结果、分类计数和失败项。 |

## 环境配置

项目使用 **Python 3.12**。以下命令在项目根目录执行。同名环境已配置好时，直接激活即可。

```bash
conda create -n mme2 python=3.12 pip -y
conda activate mme2
python -m pip install --upgrade pip
```

在 Linux 或 Windows 上使用 CPU 时，先安装配套的 PyTorch。

```bash
python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cpu
```

Apple Silicon 使用 `python -m pip install torch==2.7.1 torchvision==0.22.1`。使用 NVIDIA GPU 时，根据显卡和驱动选择对应的 PyTorch 构建。

安装对应平台的 PyTorch 后，继续安装应用依赖并验证入口。

```bash
python -m pip install -r requirements.txt
python -m pip check
python main.py --help
```

### 模型与数据

将两个完整模型目录放在项目根目录的 `models/` 下。有本地副本时，可直接复制权重、配置和分词器文件。首次下载可在能访问 Hugging Face 的机器上运行以下命令。

```bash
python -c "from huggingface_hub import snapshot_download; snapshot_download('intfloat/multilingual-e5-small', local_dir='models/multilingual-e5-small', ignore_patterns=['onnx/*','openvino/*','*.bin','.eval_results/*'])"
python -c "from huggingface_hub import snapshot_download; snapshot_download('google/siglip2-base-patch16-224', local_dir='models/siglip2-base-patch16-224')"
```

参考数据包括 50 篇论文和 128 张 COCO128 图片。将论文 PDF 放入 `data/Papers/`，将图片放入 `data/Images/`。也可以在导入命令中指定自己的资料目录。`data/Papers_new/`和`data/Images_new/`中为新增论文和图片。

## 命令行使用

所有核心功能通过根目录的 `main.py` 调用。输入的相对路径以**终端当前目录**为起点，也可以传入绝对路径。以下示例均在项目根目录执行。

### 1. 导入论文和图片

```bash
python main.py index_papers data/Papers
python main.py index_images data/Images
```

这两条命令分别写入论文索引和图片索引。重复导入时，路径、大小和修改时间均未变的文件会计入「跳过」，新增或变更的文件会建立或更新索引。若有其他论文目录，例如 `data/Papers_new/`，可用相同的导入命令加入同一份索引。

使用默认参数导入完整参考数据时，首次运行的汇总如下：

```text
论文索引完成 · 已索引 50 · 跳过 0 · 失败 0 · 片段 6748
图片索引完成 · 已索引 128 · 跳过 0 · 失败 0
```

### 2. 搜索论文和图片

```bash
python main.py search_paper "哪篇论文使用残差连接训练深层网络？" --top-k 3 --details
python main.py search_image "A zebra grazing on green grass" --top-k 5 --details
```

两条命令都接受中文或英文，默认最多输出五个结果，每行一个绝对路径。`--top-k` 可以调整数量。`--details` 为论文显示综合相似度与可用的命中页码、片段，为图片显示余弦相似度。

以上示例中，首条匹配分别为 `01 - Deep Residual Learning for Image Recognition.pdf` 和 `000000000034.jpg`。在本地打开对应文件即可核对内容。

### 3. 单篇分类与批量整理

以下示例归档会实际移动 PDF，源文件和归档目录应位于同一个支持硬链接的文件系统。

```bash
python main.py add_paper "data/Papers/xxx.pdf" --topics "CV,NLP,RL"
python main.py organize_papers data/Papers --topics "CV,NLP,RL"
```

- `add_paper` 以单篇论文所在目录为归档根目录，输出选中的主题和目标路径。
- `organize_papers` 以传入的目录为归档根目录，将扫描到的论文集中归入其下的主题子目录。已位于候选主题目录的论文留在原处。同名文件以 `(2)` 等编号区分。
- `--topics` 支持自定义名称，例如 `"计算机视觉,自然语言处理,强化学习"`。分类选择相似度最高的候选主题，即使候选主题整体匹配度较低也会归类。
- 整理过程中会为尚未导入的论文建立索引，并在移动后更新路径。

### 常用参数

| 参数 | 用法 |
| --- | --- |
| `--index-dir` | 指定索引目录，默认使用项目根目录下的 `.index/`。导入、搜索和归档应使用同一索引目录。 |
| `--device` | 可选 `auto`、`cpu`、`cuda` 或 `mps`。默认 `auto`，优先使用可用的 CUDA，否则用 CPU。 |
| `--batch-size`、`--threads` | 调整模型批大小和 CPU 线程数，默认分别为 8 和 4。 |
| `--text-model`、`--image-model` | 指定兼容的本地模型目录，默认使用项目 `models/` 下的 E5 和 SigLIP 2。 |

全局参数放在子命令之前，例如 `python main.py --device cpu index_images data/Images`。命令成功时退出码为 `0`。批量处理出现文件级失败时，会列出原因、继续处理其他文件，并最终返回 `1`。

## 技术选型

| 组件 | 实现方式 |
| --- | --- |
| PDF 解析 | PyMuPDF 按页提取文本。片段最长约 300 个 token，长页中相邻片段通常重叠 40 个 token，并记录来源页码。 |
| 论文检索与分类 | Sentence Transformers 加载 `intfloat/multilingual-e5-small`，编码论文片段、用户问题与主题描述。论文排序结合标题、摘要和正文片段，每篇论文返回一次。分类比较论文标题、摘要与各候选主题。 |
| 图片检索 | Pillow 读取图片，Transformers 加载 `google/siglip2-base-patch16-224`。文字与图片由同一模型编码，以余弦相似度比较。 |
| 索引与文件管理 | ChromaDB 在 `.index/vectors/` 中持久化论文和图片向量，SQLite 在 `.index/catalog.sqlite3` 中记录文件路径与索引状态。论文归档后同步更新目录记录。 |
| 运行入口 | `argparse` 负责命令行解析，`assistant/` 内分别实现模型加载、索引、论文处理、图片处理与归档。 |


# Smart Photo Culler（智能场景感知选片引擎）

[English](README.md) | 简体中文

面向 **RAW + JPEG** 摄影工作流的智能连拍聚类与场景分轨选片工具。基于 **OpenCLIP (`ViT-L-14`)**、**LAION Aesthetic V2**、**OpenCV YuNet**、**Ultralytics `YOLO11n`** 与 **Crete 无参考感知模糊度**，自动完成连拍分组、分题材质检与动态分位线定星，无损写入 **Adobe `.xmp` 侧车文件**与 **macOS 访达颜色标签**。

## 流水线概览

```mermaid
flowchart LR
    A["RAW + JPEG"] --> B["EXIF + 特征缓存"]
    B --> C["时间窗 + 自适应 pHash 聚类"]
    C --> D["组级 CLIP 投票 + 超长焦 YOLO11n"]
    D --> E["分题材锐度 / 眼部 / 曝光算分"]
    E --> F[".xmp + 访达标签 + CSV"]
```

## 核心特性

- **连拍优先与半画幅焦距换算**：同名 RAW+JPEG 自动配对并优先零解码读 JPEG；自动换算等效 35mm 焦距（默认 `1.5x`），按 `<=10s` 时间窗与长焦高速自适应 `pHash` 切分连拍组。
- **超长焦 `YOLO11n` 野生小动物兜底**：拆分 `landscape`（风光）与 `architecture`（建筑/静物），仅对 `wildlife` 组或等效 `>=400mm` 组运行 `1024px` 动物检测，捞取 `0.05%~4%` 远景野生动物（排除猫狗、不做人物检测）。
- **防墨镜误杀与紧凑人脸测锐**：15% 外扩人脸送入二级 CLIP 做 `open` / `blink` / `sunglasses` 三分类防墨镜误淘汰；清晰度仅在无外扩紧凑人脸框内计算以隔离背景虚化，并对 `no_face` 背影施加 `0.65` 锐度折扣。
- **正交暗光/溶洞与慢门保护**：`is_low_light`（`ISO >= 3200` 或低亮无死白）与 `is_long_exposure`（`>=0.5s`）正交解耦，暗光自动关闭过曝淘汰并放宽模糊阈值（`0.42` vs 日间 `0.28`）。
- **持久化特征缓存与多池定星**：首次运行多线程预读 + `MPS` 批量编码并缓存至 `.cache/`（不污染照片目录），后续改 YAML 调参千张照片 `<1s` 重算；按**日间 `p75`**、**暗光 `p60`**、**生态 `p50 >= 4.5`** 独立评定 1~5 星，并叠加 CLIP 分类不确定性惩罚。

## 快速开始

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

```bash
# 正式选片（生成 .xmp 侧车、macOS 访达颜色圆点与 ./classification_report.csv）
python -m photo_culler --input "/path/to/photos"

# 试运行调参（仅分析并导出 CSV，不改动照片目录；命中缓存后秒出结果）
python -m photo_culler -i "/path/to/photos" -c configs/default.yaml -o report.csv --dry-run

# 其他常用参数
python -m photo_culler -i "/path/to/photos" --no-overwrite --no-finder-tags
python -m photo_culler -i "/path/to/photos" --rebuild-cache --batch-size 16
```

## 内部英文标识与定星对照

- **场景 (`scene`)**：`portrait`（人像） / `wildlife`（生态/飞鸟） / `landscape`（风光） / `architecture`（建筑/静物）
- **眼部 (`eye_state`)**：`open`（睁眼） / `blink`（闭眼） / `sunglasses`（墨镜） / `no_face`（无正脸） / `n/a`
- **星级与标签**：**5★** `Green`（各池达标组冠）｜**4★** `Yellow`（未达 5★ 组冠）｜**3★**（生态清晰连拍备选）｜**2★**（常规连拍重复帧）｜**1★** `Red`（闭眼 / 失焦 / 严重过曝废片）

## 单元测试

```bash
pytest -q
```

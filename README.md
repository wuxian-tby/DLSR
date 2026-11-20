# SMR

SMR 用于多模态意图识别和情感分类。模型用 BERT 编码文本，将音频和视觉特征通过 CTC 软对齐映射到与文本相同的序列长度，再由 Perceiver 提取三个单模态表示和一个全局表示。GDAF 以全局表示引导模态加权，四视图 Transformer 融合后输出分类结果。

## 环境与数据

从本项目根目录运行下列命令。已用 Python 3.10、PyTorch 2.9.1 和 Transformers 4.30.2 验证小样本训练。正式训练建议安装与本机显卡匹配的 PyTorch 环境。

```powershell
python -m pip install -r requirements.txt
python train.py --help
```

将本地 BERT-large 的配置、权重和词表放在 `BERT_LARGE_EN/`。使用 BERT-base 时，默认目录为 `BERT_EN/`。也可以通过 `--bert_path` 指定目录。

### 官方数据集下载

| 数据集 | 下载入口 | SMR 所需文件或划分 |
| --- | --- | --- |
| MIntRec | [官方说明](https://github.com/thuiar/MIntRec#a-download-data) · [Google Drive](https://drive.google.com/drive/folders/18iLqmUYDDOwIiiRbgwLpzw76BD62PK0p?usp=sharing) · [百度网盘](https://pan.baidu.com/s/1xWcrNL-lUiUSLklnozyQvQ)（提取码 `95lo`） | 将 `train.tsv`、`dev.tsv`、`test.tsv`、`audio_feats.pkl` 和 `video_feats.pkl` 放到同一输入目录，再运行 MIntRec 转换脚本。 |
| MIntRec2.0（31 类） | [官方说明](https://github.com/thuiar/MIntRec2.0#download) · [Google Drive](https://drive.google.com/drive/folders/1W-z8kMOA1TaB3pE4rk4ZpkBQLvODMQ_Y?usp=sharing) | 30 类意图加 1 类范围外标签。转换脚本要求每个划分的 TSV 已包含对应的范围内和范围外样本，音视频特征保存为与 TSV 样本 ID 匹配的 `audio_feats.pkl` 和 `video_feats.pkl`。 |
| MIntRec2.0（30 类） | [官方说明](https://github.com/thuiar/MIntRec2.0#download) · [Google Drive](https://drive.google.com/drive/folders/1W-z8kMOA1TaB3pE4rk4ZpkBQLvODMQ_Y?usp=sharing) | 使用范围内（in-scope）划分。当前转换脚本读取三个 TSV、`wavlm_feats.pkl` 和 `swin_roi.pkl`。这两份特征需要按实验配置另行准备。 |
| CMU-MOSI | [CMU 官方下载配置](https://github.com/CMU-MultiComp-Lab/CMU-MultimodalSDK/blob/main/mmsdk/mmdatasdk/dataset/standard_datasets/CMU_MOSI/cmu_mosi.py) · [官方处理示例](https://github.com/CMU-MultiComp-Lab/CMU-MultimodalSDK/blob/main/examples/mmdatasdk_examples/full_examples/process_mosi.py) | 通过 SDK 获取数据，整理成下述样本格式后保存为 `datasets/mosi/mosi.pkl`。 |
| CMU-MOSEI | [CMU 官方下载配置](https://github.com/CMU-MultiComp-Lab/CMU-MultimodalSDK/blob/main/mmsdk/mmdatasdk/dataset/standard_datasets/CMU_MOSEI/cmu_mosei.py) · [官方处理示例](https://github.com/CMU-MultiComp-Lab/CMU-MultimodalSDK/blob/main/examples/mmdatasdk_examples/full_examples/process_mosei.py) | 通过 SDK 获取数据，整理成下述样本格式后保存为 `datasets/mosei/mosei.pkl`。 |

MIntRec 系列当前配置要求音频特征为 768 维、视觉特征为 256 维。下载后请核对特征维度和样本 ID。跨数据集划分、MIntRec2.0 九分类子集和 `mintrec_va`（含 ASR 文本）基于上述原始数据另行准备。

### 转换为训练格式

将数据保存为 `datasets/<数据集>/<数据集>.pkl`，或用 `--dataset_path` 指定文件。PKL 包含 `train`、`dev`、`test` 三个划分，每条样本为 `((words, visual, acoustic), label, segment_id)`。MIntRec 系列转换脚本会生成训练代码所需的原始标签编号，训练时再映射成统一的类别顺序。

```powershell
python tools/convert_mintrec_to_smr_pkl.py --mintrec_dir "原始数据目录"
python tools/convert_mintrec2_to_smr_pkl.py --mintrec2_dir "原始数据目录"
python tools/convert_mintrec2_30_to_smr_pkl.py --mintrec2_in_dir "原始数据目录"
```

| 数据集参数 | 分类数 | 文本 / 音频 / 视觉序列长度 |
| --- | --- | --- |
| `mintrec` | 20 | 37 / 479 / 225 |
| `mintrec2` | 31 | 76 / 992 / 475 |
| `mintrec2_30` | 30 | 65 / 992 / 475 |
| `mintrec2_30_9` | 9 | 65 / 992 / 475 |
| `mintrec_to_mintrec2`、`mintrec2_to_mintrec` | 20 | 76 / 992 / 475 |
| `mosi` | 2 或 7 | 128 / 114 / 114 |
| `mosei` | 2 或 7 | 64 / 50 / 50 |

MOSI、MOSEI 的直接训练入口要求指定 `--sentiment_classes 2` 或 `--sentiment_classes 7`。跨数据集、九分类和使用 ASR 文本的模态缺失实验需要各自预先准备的数据文件。

## 训练与复现

以下为 MIntRec 完整模型的交叉熵训练示例。需要保存最佳权重时使用 `--save_strategy best`。

```powershell
python train.py --dataset mintrec --model bert-large-uncased --d_l 1024 --num_heads 8 --num_latents 32 --depth 5 --n_epochs 100 --train_batch_size 16 --dev_batch_size 8 --test_batch_size 8 --learning_rate 1e-5 --dropout_prob 0.1 --wd 0.05 --prototype_loss_weight 0 --seed 0 --save_strategy best
```
```powershell
python experiments/mintrec/module_ablation/run_A_full_ce.py
python experiments/mintrec/modality_missing/run_all.py --seeds 0 --dry_run
python experiments/mintrec2_30_9/train.py --seeds 0 --dry_run
python experiments/mosi/train_2class.py
```

| 路径 | 内容 |
| --- | --- |
| `smr/model.py` | SMR 模型及模块消融开关 |
| `smr/training.py` | 数据读取、训练、早停、评估与结果输出 |
| `experiments/` | SMR 的数据集训练入口、调参、模块消融和模态缺失实验 |
| `tools/` | 数据转换与特征长度检查 |
| `outputs/` | 运行后生成的评估指标、日志与权重 |


SMR 的部分实现改编自 [CMAD](https://github.com/YetZzzzzz/CMAD)，保留原项目的 [MIT 许可和版权声明](LICENSE)。GDAF 和 CTC 对齐模块延续了原工作目录中对 MVCL-DAF 的改编。

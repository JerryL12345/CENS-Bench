# 音频回归 Baseline 测试框架

本项目提供一个可直接运行的单脚本 Baseline，用于音频主观评分回归任务（标签范围 0-100 连续值）。

当前实现文件：
- `audio_regression_baseline.py`

脚本已包含完整闭环：
1. Dummy 数据生成（音频 + 标签）
2. 第一梯队：传统声学特征 + Scikit-Learn 回归
3. 第二梯队：Mel 频谱 + ResNet18 回归
4. 第三梯队：冻结 HuggingFace 预训练语音骨干 + 线性回归头
5. 最小训练循环（默认每个梯队 5 个 epoch）与 loss 曲线绘制

---

## 1. 任务定义

- 输入：单声道音频，采样率 16000Hz，时长 5 秒
- 输入张量 shape：`(1, 16000 * 5)`，即 `(1, 80000)`
- 输出：音频主观评分，连续值，范围 `[0, 100]`

---

## 2. 框架结构

### 2.1 Dummy Data

- 使用 `DummyAudioRegressionDataset` 生成随机音频与随机标签
- 使用 `DataLoader` 按 batch 读取数据

### 2.2 Tier-1（传统声学 Baseline）

- 特征：MFCC（`torchaudio.transforms.MFCC`）
- 处理：对时间维均值池化，得到 1D 特征向量
- 模型：`StandardScaler + RandomForestRegressor` Pipeline
- 指标：MSE、Pearson 相关系数
- 训练曲线：通过 warm-start 逐步增加树数量，记录每个 epoch 的训练 MSE

### 2.3 Tier-2（基础深度学习 Baseline）

- 在模型内部将波形转为 Mel 频谱图（`MelSpectrogram`）
- 主干：`torchvision.models.resnet18`
- 改造：
  - 第一层卷积输入通道改为 1
  - 最后一层全连接输出改为 1（回归标量）
- 训练：MSELoss + Adam，默认 5 epoch（每个 epoch 跑少量 step）

### 2.4 Tier-3（预训练大模型 Baseline）

- 主干：`facebook/wav2vec2-base`（通过 `transformers.AutoModel` 加载）
- 冻结：主干参数全部 `requires_grad=False`
- 回归头：对 hidden states 时间维做 Mean Pooling，然后接 `nn.Linear` 输出 1 维
- 训练：仅训练线性回归头（MSELoss + Adam）

---

## 3. 环境依赖

建议 Python 3.10+（当前在 Python 3.13 环境下已验证可运行）。

安装依赖：

```bash
pip install torch torchaudio torchvision scikit-learn transformers matplotlib numpy
```

说明：
- 若出现 torch 与 torchaudio 动态库不匹配，请确保二者版本一一对应。
- 首次运行 Tier-3 会下载 HuggingFace 模型权重，需要网络。

---

## 4. 运行方式

在本目录下执行：

```bash
python audio_regression_baseline.py
```

运行完成后会输出：
1. Dummy 数据 shape 与标签范围检查
2. Tier-1 指标（MSE、Pearson）
3. Tier-2 每个 epoch 的训练 loss
4. Tier-3 每个 epoch 的训练 loss 与可训练参数统计
5. loss 曲线图片保存路径

---

## 5. 输出文件

脚本会在同目录生成：

- `baseline_loss_curves.png`

该图包含三条训练曲线：
- Tier-1 RF(MFCC)
- Tier-2 Mel+ResNet18
- Tier-3 Frozen Wav2Vec2

---

## 6. 快速自检清单

若要确认流程跑通，可检查以下条件：
1. 终端最后打印：`All three baseline tiers ran through successfully on dummy data.`
2. 看到三个梯队的 epoch 日志
3. 目录中成功生成 `baseline_loss_curves.png`

---

## 7. 可扩展方向

1. 将 Dummy 数据替换为真实音频路径与真实标签
2. 加入 Train/Val/Test 明确划分与统一评估脚本
3. 为 Tier-2/Tier-3 加入验证集监控与早停
4. 增加 MAE、Spearman、CCC 等回归指标
5. 增加配置文件（如 YAML）管理超参数

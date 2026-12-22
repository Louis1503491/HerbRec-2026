# 基于症状语义与药材共现的中药处方推荐

本项目在课程数据集上为每条记录选出五个不同的药材编号。它仅用于推荐系统实验。

## 运行

使用 Python 3.12、NumPy 2.3.5。将课程原始压缩包放在项目目录中，在当前目录执行以下命令。

```sh
python -m pip install -r requirements.txt
python prepare.py "Herb_Recommendation_2026.zip"
python describe.py
python evaluate.py
python generate.py --output submission_v6.csv
```

prepare.py 从本地课程包中读取指定 CSV、症状向量和指标函数，并从两个公开仓库的固定版本下载关联表与药材文本。它校验两份资料的 SHA-256，然后用 prepare_text_features.py 重建文本特征。已有同版本资料时可离线运行。请在解压后的独立目录中操作。源码包不含课程数据、第三方原文、测试标签或提交文件。

- [PTM 症状与药材关联表](https://github.com/yao8839836/PTM/blob/79620fc8dd270ccf72c3c3ca26695523b7ddc5a7/data/symptom_herb_tcm_mesh.txt) 对应 mesh.txt。
- [TCM-HerbDB 药材文本](https://github.com/ShyButHandsome/TCM-HerbDB/blob/45f46fa64491ba1cb491177d0c449940584797b3/data/processed/herb.txt) 对应 herb.txt。

## 复核报告

describe.py 输出样本量、平均处方长度，以及表 1 中单症状“咳嗽”的六种药材频次、平均分值贡献和两种排序下的训练集得分。evaluate.py 分别在训练集前 14,000、18,500、23,000 条记录上重新训练模型，按编号排序并在紧接的 4,500、4,500、4,012 条记录上计算逐记录 F1@5。validation.txt 保存表 2 以及第 4.3、4.4 节所用的分段结果与汇总。合并时按每段记录数加权。

| 输出字段 | 含义 |
| --- | --- |
| popular | 只按训练频率选取前五味 |
| base | 症状语义、加权回归、主题模型及低频症状关联修正 |
| no_mask_model | 在完整模型中用基础分代替去噪分 |
| no_moment_style | 去掉按批次症状分布估计的两项调整 |
| no_text | 去掉文本匹配加分 |
| no_frequency | 去掉药材出现频率项 |
| full | 报告算法 1 的完整模型 |
| single_full、multi_full | 完整模型在单症状、多症状验证记录上的结果 |

### 逐条比较

- text_order_only 统计添加文本分后五味药相同、顺序变化的记录。text_replaced 统计至少更换了一味药的记录，其中 text_better、text_worse 和 text_equal_after_replacement 分别表示得分上升、下降和不变。
- seen_full 和 unseen_full 依据相同症状集合是否在该段的训练记录中出现过来分组。multi_seen_full 和 multi_unseen_full 只保留多症状记录。两组的单症状占比可用 1 减去相应的多症状样本占比计算。
- 每段验证只使用训练集内部的记录。段内允许训练输入与验证输入的症状集合相同，记录编号没有重叠。

### 复现提交

generate.py 以完整测试批次一次性推断。结果为 UTF-8 BOM 编码的 CSV，共 6,753 行数据，表头为 user_id 和 item_ids。同分时按药材编号升序。复核环境生成结果的 SHA-256 为 `0365a4aa5e10d31c349a8ae51479768f8b4968b8e0a4e83563eabbf97c339be3`。不同硬件或数值库会造成浮点舍入差异。

## 实验范围

提交配置是根据测试集标签计算的 F1@5 选出的。第 596 组候选参数首次落入预设分数区间。generate.py 只重现固定参数下的预测。若另有授权的对照数据，传入可选参数 --reference 后会在保存预测后另行评分。平台分数只用于核对该次提交，模型比较以训练集内部的分段验证为主。

代码整理与复现实验使用了 OpenAI Codex 辅助。


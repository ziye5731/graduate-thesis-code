# 在 shiyanshi 上运行

在服务器的 `/home/home_node7/zzy/workspace/graduate-thesis-code` 目录提交。脚本使用 `compute1` 的分区、账户和 QoS，默认使用已有的 Anaconda `p310`。日志写入 `logs/`，数据写入 `data/`，实验输出写入 `runs/`。可用 `THESIS_PYTHON`、`THESIS_DATA_ROOT` 和 `THESIS_RUNS_ROOT` 覆盖路径。

## 数据准备

先在本机下载并校验原始数据，再上传到服务器。MRI 归档放入 `data/raw/t2-move/`，XCAT 真值归档 `ground_truth.zip` 放入 `data/raw/xcat/`。服务器作业读取已上传的文件。`THESIS_T2_MOVE_RAW` 和 `THESIS_XCAT_RAW` 可指定其他原始数据路径。

```sh
mkdir -p logs
sbatch --job-name=thesis-check --time=00:15:00 slurm/prepare.sbatch check
sbatch --job-name=thesis-mri-sample --time=02:00:00 slurm/prepare.sbatch mri-sample
sbatch --job-name=thesis-ct-synthetic slurm/prepare.sbatch ct-synthetic
sbatch --job-name=thesis-ct-xcat slurm/prepare.sbatch ct-xcat
```

MRI 样本作业从约 5.36 GB 的 `mr_data-val_recon.zip` 中验证一个切片，并核对官方重建。样本通过后，上传另外两份归档 `mr_data-train_recon.zip` 和 `mr_data-test_moco.zip`，再准备正式 MRI 数据。三份原始归档共约 74.6 GB。XCAT 作业读取约 2.62 GB 的真值归档，为两种投影设置分别生成外部测试数据。合成 CT 作业为两种设置各生成一份训练、验证和测试数据。

实测多线圈体模可单独准备。把 [MERLOT 发布页](https://zenodo.org/records/4359744) 中四份 `phantom_NIST_Cartesian` 原始文件上传到 `data/raw/merlot-nist/`，再提交 `sbatch slurm/prepare.sbatch mri-merlot`。输出位于 `data/mri-merlot-*`，使用 `external` 划分。

```sh
sbatch --job-name=thesis-mri-data --time=12:00:00 slurm/prepare.sbatch mri
```

XCAT 作业如需安装 nibabel，会离线读取 `data/wheels/nibabel-5.3.2-py3-none-any.whl`。`THESIS_XCAT_SLICE` 可覆盖默认轴向层 40。若输入是在本机从原始体积提取的单层 NIfTI，把它设为 `0`，同时保留原始轴向层和帧编号。

## GPU 实验

确认对应数据准备作业成功后，按需提交。Dynamic CT 每个协议用一个作业，在同一张 GPU 上依次运行各方法。先用 `check` 在三个小样本上验通，再提交完整实验。每个作业的进度和报错都写入 `logs/dynamic-ct-<作业号>.out`。

```sh
mkdir -p logs
sbatch --time=00:10:00 dynamic-ct/benchmark.sh missing-times check
sbatch dynamic-ct/benchmark.sh missing-times
sbatch dynamic-ct/benchmark.sh all-projections
sbatch --job-name=thesis-mri-missing slurm/experiment.sbatch multi-echo-mri missing-te
sbatch --job-name=thesis-mri-r4 slurm/experiment.sbatch multi-echo-mri all-r4
sbatch --job-name=thesis-mri-r8 slurm/experiment.sbatch multi-echo-mri all-r8
```

`THESIS_SEED`、`THESIS_EPOCHS` 和 `THESIS_WIDTH` 可按实验配置修改。若先跑合成 CT，可设置 `THESIS_CT_EXTERNAL=0`。每次提交以作业号创建独立输出目录。汇总命令见 [Dynamic CT 说明](../dynamic-ct/README.md#matched-benchmark)。用 `squeue -u "$USER"` 查看作业状态。

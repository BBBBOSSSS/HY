# EmoScene · 单图到可编辑的情感世界

这条路线把 5090 上分开运行的模块接到同一份场景目录。单图先生成指定情感的全景，再用 HY-World 2.0 训练可漫游的 3DGS。最后一步接受自然语言，修改指定物体的表面，导出新的高斯点云。

| 阶段 | 对应实现 | 输入和结果 |
| --- | --- | --- |
| 单图情感编辑 | [v9.19.88](panorama.py) | Qwen-Image-Edit-2509 按八类提示词之一编辑原图。baseline 保留照片 |
| 全景 | [HY-Pano](panorama.py) 与 [格式转换](prepare.py) | 底座加载 HY-Pano 2.0 LoRA，保留 1952×960 原图，给 HY 另存 1920×960 的 2:1 全景 |
| 三维 | [混元三卡流程](world/full.sh) 与 [上游补丁](../patches/emoscene-worldgen.patch) | WorldNav → 轨迹渲染 → WorldStereo → 独立 WorldMirror → 深度对齐 → GS 数据 → 12000 步训练 |
| 可选三维优化 | [refine.py](refinement/refine.py) | 使用配对视图、深度和相机引导 Difix，联合优化位置、朝向、尺度、透明度和球谐系数 |
| 指令编辑 | [v9.19.82 服务](editor/服务91982.py)、[Run8](editor/run8接口91982.py)、[CogAff](scorer/score.py) | 识别目标和情感，SAM3 定位，生成并比较局部候选，做配准与表面细分，拟合子高斯外观，支持叠加和 PLY 下载 |

单图阶段采用 v9.19.88 的编辑与扩图模块。其 ASTRA 三维分支未接入。Run8 用在最后的局部编辑。服务也提供预设方案，使用研究模型时显式选择 `run8`。默认编辑保持物体布局，作用范围受锚点可见性限制。跨遮挡的完整覆盖仍需单独验证。

## 环境

沿用仓库的 [HY 环境](../conda环境配置/) 和 [权重准备](../模型下载/)。以下命令在本仓库根目录执行。需要 Linux、Bash、ffprobe、CUDA、用户级 systemd 和 cgroup v2。三卡配置面向三张 32 GiB 显卡，编号 0、1、2。视频阶段由一个进程分配三张卡，几何对齐与训练在视频进程退出后依次运行。

```bash
export EMOSCENE_ROOT=/path/to/project
export EMOSCENE_OUTPUT="$EMOSCENE_ROOT/outputs/emoscene"
export MODEL_ROOT="$EMOSCENE_ROOT/models"
export HY2_BUNDLE_ROOT="$EMOSCENE_ROOT/_bundle_deps"
export HY2_CODE_ROOT="$HY2_BUNDLE_ROOT/upstream/HY-World-2.0-gh"
export RUN8_CKPT="$MODEL_ROOT/run8/step5000"
export COGAFF_ROOT="$MODEL_ROOT/CogAff_V13.20"
```

在独立的干净上游副本上应用一次完整补丁。若上游已经有本补丁的修改，直接运行反向检查 `git -C "$HY2_CODE_ROOT" apply --reverse --check "$PWD/patches/emoscene-worldgen.patch"`。不要与仓库单独的 SH 调度补丁重复应用。

```bash
git clone https://github.com/Tencent-Hunyuan/HY-World-2.0.git "$HY2_CODE_ROOT"
git -C "$HY2_CODE_ROOT" checkout --detach 7f668e67c74338d50684e57be46a438459b6bbe1
git -C "$HY2_CODE_ROOT" submodule update --init --recursive
git -C "$HY2_CODE_ROOT" apply --check "$PWD/patches/emoscene-worldgen.patch"
git -C "$HY2_CODE_ROOT" apply "$PWD/patches/emoscene-worldgen.patch"
```

- 依赖目录使用 `conda-envs/hyworld2` 和 `conda-envs/vllm_qwen`。在 HY 环境中安装项目对应的 gsplat、fused_ssim、OpenCV、plyfile 和 LPIPS。参考环境为 Python 3.11、PyTorch 2.7.1+cu128、diffusers 0.36.0、transformers 5.2.0、peft 0.18.1、FastAPI 0.139.2、uvicorn 0.51.0、httpx 0.28.1。
- [环境变量](../scripts/env.sh) 指向 HY-Pano、WorldStereo、Wan、MoGe、WorldMirror 等模型。额外需要 Qwen3-VL-8B-Instruct、Qwen-Image-Edit-2509、sam3 和 `Qwen-Image-Lightning/Qwen-Image-Edit-2509-Lightning-8steps-V1.0-bf16.safetensors`。可选优化需要 `Difix3D-ref` 和 LPIPS 的 AlexNet 缓存。
- Run8 目录需要 `adapter_config.json`、`adapter_model.safetensors` 和 `emo.pt`。CogAff 目录需要 `权重/model.pt` 与 `骨干/dinov2-base/`，加载时检查摘要。项目训练的权重、数据和运行产物均未随源码发布。只加载可信的本地训练检查点。
- 上游 HY-World、模型和依赖各自适用其许可。Difix 适配的 UNet 和 VAE 保留原版权标识，见 [Apache 2.0](refinement/LICENSE-Apache-2.0.txt)。

## 运行

先单独检查 CPU 数据交接和服务接口。该测试使用合成图片，不加载权重。

```bash
bash emoscene/tests/smoke.sh
```

按顺序执行以下命令。每条命令创建一个后台服务，等该服务日志对应的 `.exit` 文件写入 0 后再启动下一个。编辑服务常驻，使用完成后用 `systemctl --user stop <unit>` 停止。

```bash
bash emoscene/launch.sh build hall sadness /absolute/path/photo.jpg indoor
# 训练结束后可直接编辑原生三维
bash emoscene/launch.sh edit hall sadness base
# 如需优化，先停止编辑服务，再执行以下两条，等待优化结束后启动编辑
bash emoscene/launch.sh refine hall sadness
bash emoscene/launch.sh edit hall sadness refined
```

场景名使用英文字母、数字、下划线或连字符。场景类型可选 `indoor` 或 `outdoor`。情感可选 `amusement`、`awe`、`contentment`、`excitement`、`anger`、`disgust`、`fear`、`sadness`，中性对照用 `baseline`。更换源图或场景类型时使用新名称。相同任务可以重跑并跳过完成的阶段。

服务默认只监听 127.0.0.1:8792。浏览器通过 SSH 转发访问，或在服务器调用接口。先查 `/api/status` 确认为 ready 且 Run8 可用。

```bash
curl -s http://127.0.0.1:8792/api/status
curl -s http://127.0.0.1:8792/api/edit -H 'Content-Type: application/json' \
  -d '{"scene":"scene","text":"让墙壁更温馨","planner":"run8"}'
# 将 JOB_ID 替换成响应中的 id。等 status 为 done 后下载
curl -s http://127.0.0.1:8792/api/job/JOB_ID
curl -f http://127.0.0.1:8792/api/job/JOB_ID/ply -o edited.ply
```

## 输出与边界

每份结果在 `$EMOSCENE_OUTPUT/<scene>/<emotion>/`。保留 `runs/room/scene/gs_data`、`gs_result/ckpts` 和 `gs_result/ply/point_cloud_11999.ply`，指令编辑需要三者共同确定投影。用于网页展示的 y-up 副本不参与训练或编辑。优化从第 5、10、16 轮中选出一份写入 `refined/scene.ply`，基线独立保存。留出的轨迹只对优化阶段留出，不能当作从未参与过 HY 重建的独立实拍测试。

指令编辑记录分别存入 `editor/base` 和 `editor/refined`。结束编辑服务后可针对已完成的单目标任务运行 `bash emoscene/launch.sh complete hall sadness JOB_ID base`，生成表面延伸实验的子点数据和统计。该步骤不会覆盖 API 导出的 PLY。另附 [多视角覆盖检查](editor/多视角91982.py) 和 [侧向编辑实验](editor/延伸编辑91982.py)。

[research](research/) 单独保留 v7.27.16 的视角计划池化、v9.54 深度注意力和 v9.55 的反事实归因、空间置信度与分裂计算核。这些函数需要调用方提供视角计划、特征或候选增量，默认三维训练未启用它们。

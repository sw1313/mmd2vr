# mmd2vr

把普通 2D MMD 视频转成立体 VR180 或影院 Full SBS。网页负责选片、批量排队和查看进度，转制服务在本机运行。输出为左眼在左的 HEVC MP4。

![四人舞台同一帧，左为原片，中右为官方 Union 和 SyFe 的左眼成片](docs/figures/syfe-view.png)

[人物比例与自然出框实测](docs/experiment-short-zoom.md) · [多人跨镜头参考实测](docs/experiment-multi-views.md) · [跨设备画面对照与显存实测](docs/experiment-reproducibility.md) · [多人参考、接缝和单卡调度实测](docs/experiment-multi-seam.md) · [成片对照](docs/benchmarks.md) · [历史实验图与取舍](docs/experiment-history.md)

## 功能

- 用 iw3 和视频深度估计合成双眼画面。VR180 支持 75°、100°、110° 基准视角，横向曲率与原片视角倍率可调。
- 可选 LTX‑2.3、LTX‑2.5 Distilled Q4_K_M／W4A8 或 MiniMax H3 扩画。外围生成后贴回双眼原片，并在外围做接缝融合。
- LTX 快速档用官方 Union（0.5× 参考分辨率），质量档用 SyFe Union（1.0×）。两档均为 24 fps、8 步、110°、横向曲率 100%、前半球、倍率 1.00×。H3 两档分别用普通 NVFP4 和 NVFP4 HQ，质量档启用单遍 H3 Union。
- LTX 快速档和质量档的「首窗口引导顺序」默认为自动。开启镜头切分后，每个镜头的首窗口最多使用 153 帧（24 fps 下约 6.4 秒）。开头人物上身出框、首窗口末段有可靠头肩参考时，首窗口用倒序引导，采样后恢复正序。后续窗口按正序生成，上限为 121 帧。可在「LTX-2 · 扩画与采样」手动切换首窗口引导顺序。缺少姿态权重时，自动档使用正序。
- 安装 [RIFE 4.9 权重](docs/models.md#可选的-rife-49-画外插帧)后，内置 LTX‑2.5 质量档为画外运动区域使用 RIFE 补帧。
- 内置 LTX 默认混合 step9000（80%）和 step7000（20%）。D4 在生成时约束原片坐标，逐眼视差延伸在合成时把接缝内侧的视差带到画外。两项可分别开关。
- 「多人独立跟踪与姿态参考」默认开启，按人匹配服饰、关节和身体比例。质量档还会从其他镜头挑选同一人物的多视图参考，判断背向，在同一镜头的相邻窗口延续人物对应关系。匹配不清时跳过。[权重与开关](docs/models.md#人物和接缝参考)
- 「按人物比例引导画外头肩与躯干」默认关闭。开启后，通过 Union 深度图引导出框上身的位置。单人取全身参考，多人按各自的轨迹处理。
- LTX 默认开启「保持人物比例，允许自然出框」。普通近景、变焦和多人镜头都按原片尺度延伸。画面只拍到上身时，扩画可以只接出肩颈。头顶、手和脚都可以留在视野外。[设置和成片对照](docs/experiment-short-zoom.md)
- 「局部脸参考」默认开启，只引导位置与朝向可信的画外脸部。需要自动切分、原片参考掩码和 DWPose。多人镜头还需开启独立跟踪，逐人核对眼睛位置和脸部姿态。
- 批量提交会检查已有成片，符合源文件、格式、时长和视场的结果会跳过。单片可主动重新提交。候选成片经解码校验后发布。
- 「运行监控」和「任务队列」都可暂停或继续领取任务。停止后可将同一素材重新加入队列。
- 「投影与续跑」提供流式投影、单卡按镜头并行和扩画窗口续跑开关。符合并行条件时重叠扩画与封装，长窗口按流水线能力交接或改用串行流式投影。
- 公开版默认使用 `VDA_Metric_L`。支持导入外部深度图，也可自行配备可选的 Depth Pro 2 Base。

## Windows

需要 NVIDIA GPU、可用的 NVENC、FFmpeg/FFprobe、uv 和 PowerShell。先准备一个有权使用的普通 SDR 视频。

```powershell
./setup.ps1
./start.ps1
```

打开 [本机 WebUI](http://127.0.0.1:7860/)。默认从项目下的 `input` 读取，成片写到 `output`。可在启动前通过 `MMD_INPUT` 和 `MMD_OUTPUT` 指定绝对路径，包括已挂载的共享目录。要先验证立体转制，可以在界面关闭「启用外围扩画」，用几秒短片试跑。

启用外围扩画前，按[模型配置](docs/models.md)安装 ComfyUI，并准备所选模型的文件。播放器按左右眼顺序和球面标记识别 VR180。原片帧率最高保留到 60 fps，扩画采样帧率可独立调整。

## Docker Compose

在已配置 NVIDIA 容器运行时的主机上，复制 `.env.example` 为 `.env`。建立输入、输出、状态和模型目录，再按实际路径与文件权限设置宿主机挂载及 UID/GID。输入目录以只读方式挂载。网页使用的容器路径为 `/input` 与 `/output`。

```sh
cp .env.example .env
mkdir -p input output state models
docker compose build
docker compose run --rm app nvidia-smi
docker compose up -d
docker compose ps
```

示例端口只绑定回环地址。需要从其他设备访问时，在 `.env` 中设置自己的 `MMD_BIND_IP`，并控制访问范围。WebUI 和转制进程在同一个容器中运行，共用挂载的 `state` 和 `models`。从旧双容器版升级时，先暂停派发并等待当前任务结束，再用 `docker compose up -d --remove-orphans` 切换。较长视频的临时文件可能显著大于原片。

## 实测与依赖

- [当前版本测试与耗时](docs/benchmarks.md)
- [跨模型流式投影、并行与续跑实测](docs/experiment-projection-resume.md)
- [群晖 W4A8、显存预留与整片提速实测](docs/experiment-nas-w4a8.md)
- [LTX‑2.5 七项画质试验与 RIFE 上线计时](docs/experiment-ltx25-quality.md)
- [历史实验档案 · 采用、放弃与未完成的方案](docs/experiment-history.md)
- [模型目录和获取来源](docs/models.md) · [导入自己的扩画模型](docs/models.md#导入自己的外围扩画模型)

## 许可证

mmd2vr 自有的程序源码、构建脚本、工作流配置及测试代码采用 GNU General Public License v3.0（`GPL-3.0-only`）。[许可证全文](LICENSE)

第三方节点、模型权重和示例图中的素材分别适用各自的授权条款。[第三方来源及许可证](THIRD_PARTY_NOTICES.md)

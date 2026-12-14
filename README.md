# InferLab

InferLab 在本机测量 GGUF 模型的推理速度。可以从网页或命令行运行实验 E001，比较不同 CPU 线程数下的输入处理和文本生成速度。

第一轮实测中，8 线程比 4 线程的生成速度高 23.8%。详细数据和测试条件见 [E001 实验报告](experiments/E001.md)。

## 双击启动本地应用

在 Windows 里双击 [Start-InferLab.cmd](Start-InferLab.cmd)，浏览器会打开 [本机仪表盘](http://127.0.0.1:8765/)。使用期间保留终端窗口。关闭网页不会取消测试，在终端按 Ctrl+C 可停止服务。

1. 在「硬件信息」查看 CPU、GPU、内存和显存。点击右上角刷新按钮可重新检测。当前实验使用 CPU，显卡仅用于展示设备信息。
2. 在「模型库」浏览本地 GGUF，或粘贴文件路径。也可以把模型放在仓库的 `models/` 下。选择外部文件时只保存路径，不复制权重。
3. 在「基准测试」选择线程数和每组次数。队列一次只运行一个测试，可中途取消。每组只跑一次适合检查流程，正式比较建议至少跑 5 次。
4. 从「实验历史」查看报告、切换吞吐量和加速比、下载 CSV 或按原配置复跑。复跑会先回填参数，点击「开始测试」后才会创建新记录。尽量保持同一模型、后端版本和电源方案。

历史索引保存在 `results/history.sqlite`，启动后会读取 `results/` 下已有的命令行实验。任务队列只保留本次会话，已开始的实验会保留记录。离线 HTML 报告可直接在浏览器里查看或打印，保留模型文件名，省略绝对路径和原始日志。分享前请检查文件名。

### 在另一台 Windows 电脑上准备环境

需要 Python 3.10+、Node.js 22.12+（含 npm）、llama-bench 和本地模型。新检出仓库后首次启动会联网安装 Python 和前端依赖并构建网页。后续在依赖和构建文件齐全时可以离线使用。启动脚本不下载模型或推理程序。

把 Windows CPU 发布包解压到 `.tools/b12977/`，保留相邻的 DLL，也可以用环境变量 `INFERLAB_BENCH` 指定可执行文件的完整路径。服务只监听本机回环地址。以下命令适合开发时重建网页或修改端口。

```powershell
npm --prefix frontend ci
npm --prefix frontend run build
.\.venv\Scripts\python.exe -m backend.server --port 8766 --open
```

## 只用命令行跑 E001

准备 Python 3.10 或更高版本、[llama.cpp 的 Windows CPU 版](https://github.com/ggml-org/llama.cpp/releases/tag/b12977)和一个含权重的 GGUF 文件。解压时保留可执行文件旁边的 DLL。可选安装 `psutil`（`python -m pip install psutil`）以记录物理核、内存和供电信息。

在仓库根目录打开 PowerShell。下面的示例使用 [Qwen2.5-0.5B-Instruct Q4_K_M](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/blob/9217f5db79a29953eb74d5343926648285ec7e67/qwen2.5-0.5b-instruct-q4_k_m.gguf)。如果文件放在其他地方，替换对应路径即可。

```powershell
$bench = ".\.tools\b12977\llama-bench.exe"
$model = ".\models\qwen2.5-0.5b-instruct-q4_k_m.gguf"
python -m backend.e001 --bench $bench --model $model
```

默认依次跑 1、2、4、8 线程，跳过超过逻辑线程数的默认值，每组测 5 次。只想快速检查能否跑通，可以缩小范围。

```powershell
python -m backend.e001 --bench $bench --model $model --threads 4 8 --repeats 1
```

程序先读本机 `llama-bench --help`。每次启动一个进程，固定 `-ngl 0 -b 2048 -p 512 -n 128 -r 1 -o json`，支持 `-dev` 时再指定 `none`。支持 `--no-warmup` 的版本沿用后端默认预热，其他版本每组先额外运行一次，预热结果不计入样本。

## 查看结果

每次实验新建一个 `results/E001-日期-时间-微秒/` 目录。用 `--output` 可以指定其他根目录。程序不上传数据。

| 文件 | 内容 |
|---|---|
| `summary.csv` | 每组每阶段的样本数、中位数、最小值、最大值和相对单线程的加速比 |
| `samples.csv` | 每次测量的两个阶段、吞吐量和对应的进程峰值常驻内存 |
| `experiment.json` | 运行环境、模型路径与大小、后端构建信息、实际参数、起止时间、退出码和状态 |
| `raw/` | 帮助输出和每个进程的原始 stdout、stderr。用明细中的 `run` 找同名文件 |

- `prefill` 测量处理 512 个输入 token 的速度。`decode` 单独生成 128 个 token。两者均以 tokens/s 表示，使用后端返回的吞吐量，不计进程启动和加载模型的时间。
- `speedup_vs_1` 用同一阶段的中位数相除。缺少完整的单线程基准或当前组未跑完时留空。比较结果时也要看波动范围。
- `process_peak_mib` 每 100 毫秒采样一次，可能遗漏短峰值。两阶段共用同一进程，因此该值相同。无法采集时留空，原因见实验记录。
- 按 Ctrl+C 取消。发生错误或取消后停止后续测试，保留此前已完成的样本。未完成的组在汇总中标为 `complete=False`。分享记录前检查用户名和本机路径。

若要恢复两份 CSV，把下面的路径换成本次运行打印的实验目录。这一步只需要 `experiment.json` 和 `raw/`，无需加载模型。

```powershell
python -m backend.e001 --rebuild ".\results\E001-日期-时间-微秒"
```

## 运行自动化测试

网页接口测试需要在启动脚本创建的虚拟环境中额外安装测试客户端。单独运行命令行测试无需网页依赖。

```powershell
.\.venv\Scripts\python.exe -m pip install httpx
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

只测试 E001 命令行流程可运行

```powershell
python -m unittest discover -s tests -p test_e001.py -v
```

测试使用临时目录和模拟后端，不依赖模型或 llama-bench。

详见[项目方案](InferLab.md)。

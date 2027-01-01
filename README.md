<p align="center">
  <img src="https://raw.githubusercontent.com/big-orange947/citrus-code/main/assets/citrus-logo.svg" width="116" alt="Citrus Code 像素橘子">
</p>

<h1 align="center">Citrus Code</h1>

<p align="center"><strong>在终端里和 AI 一起写代码。随时插话，随时收工，回来接着做。</strong></p>

<p align="center">
  <a href="https://pypi.org/project/citrus-code/"><img alt="PyPI 版本" src="https://img.shields.io/pypi/v/citrus-code?label=PyPI&amp;color=d79570"></a>
  <img alt="Python 3.9+" src="https://img.shields.io/badge/Python-3.9%2B-8ea76c">
  <a href="https://github.com/big-orange947/citrus-code/blob/main/LICENSE"><img alt="MIT License" src="https://img.shields.io/badge/License-MIT-8caac0"></a>
</p>

<p align="center">
  <a href="#快速开始">快速开始</a> ·
  <a href="https://github.com/big-orange947/citrus-code/blob/main/docs/models.md">接入模型</a> ·
  <a href="https://github.com/big-orange947/citrus-code/blob/main/docs/cli.md">使用手册</a> ·
  <a href="https://github.com/big-orange947/citrus-code/issues">反馈问题</a>
</p>

**Citrus Code 是一款用 Python 开发的开源终端编程助手。** 在项目目录里输入 `citrus`，用自然语言描述任务。它可以读懂仓库、跨文件改代码、运行测试，再根据结果继续修。你可以自选模型，随时查看它执行了什么、改了哪些文件。

## 一次修复，分两次做完

下班前发现导出功能有个 bug，全量测试还要跑二十分钟。你可以直接交代给 Citrus Code。

> 修一下 CSV 导出丢失订单号前导零的问题。先补一个能复现的测试，再修代码。把全量测试放到后台跑，等结果的时候检查一下导入功能有没有同样的问题。

如果 CSV 和 Excel 共用同一段格式化代码，改动可能同时影响两种导出。Citrus Code 可以先把选择交给你。

```text
等待回答  1/1  ·  150s 后由 Agent 决定

  哪些导出格式需要保留订单号前导零？
  › 1. 仅 CSV，保持现有 Excel 导出行为  推荐
    2. CSV 和 Excel 一起修改

────────────────────────────────────────────────
 ›  ↑↓ 选择后按 Enter，或直接输入回答
────────────────────────────────────────────────
```

你也可以直接输入「两种都改，但不要动导入逻辑」。一次最多问 3 题，每题独立计时 150 秒。超时后 Agent 会自行判断，不会把推荐项记为你的选择。

看到测试已在后台启动后，输入 `/exit` 就可以离开。主 Agent 会暂停，已托管的命令仍可在本机运行最多 24 小时。第二天回到原目录，启动 `citrus`，输入 **`/continue`**，它就能接回测试结果，继续处理失败用例。

## 快速开始

本文介绍 GitHub 主分支的功能。想体验上面的完整流程，推荐用 [uv](https://docs.astral.sh/uv/) 从 GitHub 安装，需要 Git。

```bash
uv tool install --python 3.12 git+https://github.com/big-orange947/citrus-code.git
```

也可以安装 [PyPI 发行版](https://pypi.org/project/citrus-code/)，功能以发布版本为准。

```bash
python -m pip install -U citrus-code
```

支持 Python 3.9+，使用 MCP 需要 3.10+。代码搜索和文件查找分别需要 [ripgrep](https://github.com/BurntSushi/ripgrep)（`rg`）和 [fd](https://github.com/sharkdp/fd)（`fd`）。

**首次使用**，运行以下命令生成个人配置。

```bash
citrus --init-config
```

打开命令输出的配置文件。使用 DeepSeek 时，填入 `providers.deepseek.api_key`，或把 `api_key_env` 设为已有密钥的环境变量名。其他供应商可参考[配置示例](https://github.com/big-orange947/citrus-code/blob/main/settings.example.json)。

**进入你的项目目录**，启动交互界面。

```bash
citrus
```

输入 `/model` 选择供应商和模型。支持 DeepSeek、OpenAI 兼容的 Chat Completions 和 Anthropic Messages。使用 New API 中转站时，可通过 `/model import` 在隐藏输入框中导入连接信息，获取可用模型列表。

第一次试用，可以先让它带你读一遍项目。

> 找到这个项目的启动入口，挑一个真实请求，从路由一路追到数据存储。列出关键文件和函数，先不要修改代码。

只想浏览代码时，可以用 `citrus --tools read-only` 启动。默认模式能在本机改文件和执行命令，请在可信仓库中使用。模型请求会把相关上下文发送给你选择的供应商，并消耗对应账户的额度。

## 日常开发里能做什么

| 你想做的事 | Citrus Code 怎么配合 |
| --- | --- |
| **同时排查几个问题** | 让最多 5 个[子智能体](https://github.com/big-orange947/citrus-code/blob/main/docs/subagents.md)并行调查、分文件修改或执行命令。需要比较两种方案时，可让它们在独立 Git 工作树中开发，再审阅补丁。 |
| **看清每一次改动** | 展开工具调用查看命令和输出，修改文件时看增删行数。Windows 下可点击展开或收起详情，也可以用 `Alt+V` 粘贴截图给支持图片的模型。 |
| **中途调整方向** | 运行时直接追加要求。想等这一轮结束后再做，就输入 `/follow` 加上下一项任务。 |
| **记住项目习惯** | 把团队约定写进 `AGENTS.md`，或告诉它「记住，这个项目由我手动启动 Docker」。用 `/memory pending` 审核自动提取的[记忆候选](https://github.com/big-orange947/citrus-code/blob/main/docs/memory.md)。 |
| **接入自己的工具** | 输入 `@` 选择 Skill，用 `/mcp` 管理外部工具。配置语言服务器后可以查定义和引用，配置 Tavily 后可以联网搜索。 |

## 继续、回看与撤销

会话默认保存在项目的 `.citrus-code/sessions/`。不需要单独部署数据库。长任务会自动[压缩较早的上下文](https://github.com/big-orange947/citrus-code/blob/main/docs/compaction.md)，保留当前任务要求和已提交的问答。

| 操作 | 命令 |
| --- | --- |
| 只恢复最近一次的对话界面 | `/sessions` |
| 接着执行最近中断的任务 | `/continue` |
| 选择更早的会话 | `/resume` |
| 预览可回退的文件和冲突 | `/rewind` |
| 只回退受跟踪的文件，保留对话 | `/rewind files` |
| 查看模型、上下文用量和会话位置 | `/status` |

文件回退只覆盖检查点跟踪的改动。Shell 命令、MCP 和远程操作产生的副作用无法通过 `/rewind` 撤销。详见[回退范围](https://github.com/big-orange947/citrus-code/blob/main/docs/cli.md#任务检查点与回退)。

## 深入了解

- **使用指南**　[后台命令](https://github.com/big-orange947/citrus-code/blob/main/docs/background-shell.md) · [代码导航与联网搜索](https://github.com/big-orange947/citrus-code/blob/main/docs/tools.md) · [Skill 与 MCP](https://github.com/big-orange947/citrus-code/blob/main/docs/extensions.md)
- **设计与实现**　[持久化与中断恢复](https://github.com/big-orange947/citrus-code/blob/main/docs/durable-runtime-design.md) · [子智能体架构](https://github.com/big-orange947/citrus-code/blob/main/docs/subagent-architecture.md) · [开发教程](https://github.com/big-orange947/citrus-code/tree/main/docs/tutorial) · [示例代码](https://github.com/big-orange947/citrus-code/tree/main/examples)

如果 Citrus Code 帮你修好了一个 bug，欢迎在 [GitHub 上点个 Star](https://github.com/big-orange947/citrus-code)。遇到它没处理好的任务，也欢迎[提交 Issue](https://github.com/big-orange947/citrus-code/issues/new)，附上复现步骤和脱敏后的终端输出。

Citrus Code 采用 [MIT 许可证](https://github.com/big-orange947/citrus-code/blob/main/LICENSE)。核心设计与部分实现参考了 [pi](https://github.com/earendil-works/pi)，感谢原作者和贡献者。

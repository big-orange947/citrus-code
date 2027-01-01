<p align="center">
  <img src="https://raw.githubusercontent.com/big-orange947/citrus-code/main/assets/citrus-logo.png" width="160" height="160" alt="Citrus Code 像素柑橘">
</p>

<h1 align="center">Citrus Code</h1>

<p align="center">
  <a href="https://pypi.org/project/citrus-code/"><img alt="PyPI 版本" src="https://img.shields.io/pypi/v/citrus-code?label=PyPI&amp;color=e87917"></a>
  <img alt="Python 3.9+" src="https://img.shields.io/badge/Python-3.9%2B-659535">
  <a href="https://github.com/big-orange947/citrus-code/blob/main/LICENSE"><img alt="MIT License" src="https://img.shields.io/badge/License-MIT-8caac0"></a>
</p>

<p align="center">
  <a href="#快速开始">快速开始</a> ·
  <a href="https://github.com/big-orange947/citrus-code/blob/main/docs/models.md">接入模型</a> ·
  <a href="https://github.com/big-orange947/citrus-code/blob/main/docs/cli.md">使用手册</a> ·
  <a href="https://github.com/big-orange947/citrus-code/issues">反馈问题</a>
</p>

**Citrus Code** 是一款用 Python 开发的开源终端编程助手。它能在你的项目中搜索代码、修改多个文件、运行测试，并根据执行结果继续修复问题。

## 核心能力

| 功能 | 支持的操作 |
| --- | --- |
| **代码修改与验证** | 查找定义与引用，跨文件应用补丁，运行构建和测试。展开工具调用可查看命令、输出和文件增删行数。 |
| **并行开发** | 最多 5 个[子智能体](https://github.com/big-orange947/citrus-code/blob/main/docs/subagents.md)并行调研、分工修改文件或执行命令。支持在独立 Git 工作树中开发，审阅补丁后再应用。 |
| **后台任务与恢复** | 构建、测试等长命令可在后台运行。退出终端后，已托管的命令可在本机继续运行最多 24 小时，重新进入项目后用 `/continue` 接管。 |
| **交互式决策** | 遇到关键选择时，助手可以主动提问并标注推荐项。支持点选或自由输入，也能在任务运行中追加要求。 |
| **项目记忆** | 自动加载项目的 `AGENTS.md`，按需检索历史对话和本地记忆。用 `/memory pending` 审核自动提取的[记忆候选](https://github.com/big-orange947/citrus-code/blob/main/docs/memory.md)。 |
| **模型与扩展** | 支持 DeepSeek、OpenAI 兼容接口、Anthropic Messages 和 New API 中转站。用 `@` 引用 Skill，通过 `/mcp` 管理外部工具。 |
| **终端交互** | 支持 Markdown、代码高亮和可折叠的工作过程。Windows 下可用 `Alt+V` 粘贴截图，交给支持图片的模型分析。 |

## 快速开始

以上功能以 GitHub 主分支为准。安装 [uv](https://docs.astral.sh/uv/) 和 Git 后，运行以下命令获取最新代码。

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

输入 `/model` 选择供应商和模型。使用 New API 中转站时，可通过 `/model import` 在隐藏输入框中导入连接信息，获取可用模型列表。

只想浏览代码时，可以用 `citrus --tools read-only` 启动。默认模式能在本机改文件和执行命令，请在可信仓库中使用。模型请求会把相关上下文发送给你选择的供应商，并消耗对应账户的额度。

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

# 内置工具：实现与 pi 的对应关系

工具名、模型可见的主要参数和默认组合参考本机 pi 的
`packages/coding-agent/src/core/tools/`。内置工具使用 Pydantic 生成 JSON Schema。
CLI 通过[按需检索](extensions.md#按需检索工具)提供 MCP 工具。

## 入口

```python
from pathlib import Path

from citrus_code.coding.tools import (
    create_all_tools,
    create_coding_tools,
    create_read_only_tools,
    create_tools,
)

cwd = Path.cwd()
coding = create_coding_tools(cwd)       # read, bash, edit, write, grep, find, ls
read_only = create_read_only_tools(cwd) # read, grep, find, ls
all_tools = create_all_tools(cwd)       # 按名称索引的八个工具对象
windows = create_tools(cwd, ("read", "powershell", "edit", "write"))
```

将列表传入 `Agent(tools=...)` 或 `ToolRunner(tools=...)` 即可。全部工具通过同一个
ToolRunner 执行，沿用现有工具 Hooks 和错误转换。工厂只创建对象，不启动进程。

## 可替换执行操作

八个工具均支持注入 operations。文件访问、命令执行和搜索分别由
FileOperations、ShellOperations、SearchOperations 提供；默认使用本机实现。
工厂接受包含三类实现的 ToolOperations，单个工具也可以单独注入对应接口。
参数校验、编辑算法、输出截断和主循环仍由原有代码负责。

接口、路径映射、取消、完整日志保存和权限 Hook 的边界见
[工具执行操作说明](tool-operations.md)。当前仅提供本机后端与替换接口，尚未接入实际沙箱。

## 参数与行为

| 工具 | 参数 | 行为 |
| --- | --- | --- |
| read | path, offset?, limit? | 起始行从 1 开始；文本保留开头；图片作为附件返回 |
| write | path, content | 创建或完整覆盖 UTF-8 文件，自动创建父目录 |
| edit | path, edits: [{oldText, newText}] | 全部替换针对原文件定位，要求唯一且互不重叠 |
| bash | command, timeout? | 使用 Bash 执行，timeout 单位秒，CLI 主会话前台默认 30 秒 |
| powershell | command, timeout? | 使用 PowerShell 执行，与 bash 共用超时策略 |
| grep | pattern, path?, glob?, ignoreCase?, literal?, context?, limit? | 使用 rg，默认 100 个匹配行 |
| find | pattern, path?, limit? | 使用 fd 匹配 glob，默认 1000 个结果 |
| ls | path?, limit? | 包含隐藏项，按名称排序，目录带 /，默认 500 项 |

Python 属性 `old_text/new_text/ignore_case` 通过 Pydantic alias 对应模型参数
`oldText/newText/ignoreCase`。可省略的路径默认使用工作目录。

路径支持工作目录相对路径、绝对路径、`~` 和开头的 `@`。工作目录是相对路径的
解析基准，不是文件系统沙箱。

## edit 的执行边界

1. 读取文件，记录 UTF-8 BOM 和原来的 LF/CRLF 换行形式。
2. 统一换行符；优先精确匹配，必要时使用 pi 风格的字符规范化兜底匹配。
3. 检查全部目标是否存在、唯一，以及区域是否重叠。
4. 从后往前应用替换。兜底匹配只重写实际触及的行，其他行保留原文字。
5. 生成差异，恢复 BOM 和换行，再写回文件。

`details` 包含 `diff`、`patch`、`firstChangedLine`。当前 diff 和 patch 都使用
Python 标准库生成的统一差异格式，没有复制 pi 带行号的专用渲染格式。

`write` 和 `edit` 共用每文件互斥锁。同一进程中同一路径的修改串行执行，
不同文件仍可并行。锁在实际文件操作的线程中持有，避免等待协程取消后锁提前释放。
这是进程内协调，不提供跨进程文件锁，也不保证磁盘写入失败时的事务回滚。

## 多文件补丁

假设要把函数 `load_config` 改名为 `load_settings`，还要同步修改调用方。如果逐个文件调用 `edit`，修改第二个文件时才发现调用位置已经变化，项目就可能只改了一半。

有写入权限的主智能体可以直接调用 `apply_patch`。单文件的局部修改优先用 `edit`。同一改动涉及多个文件时，优先用一次 `apply_patch` 提交整组修改。下面是这次调用的参数。

```json
{
  "changes": [
    {"path": "config.py", "edits": [{"oldText": "def load_config():", "newText": "def load_settings():"}]},
    {"path": "app.py", "edits": [{"oldText": "config.load_config()", "newText": "config.load_settings()"}]},
    {"path": "notes/rename.md", "content": "配置入口已改名为 load_settings。\n"}
  ]
}
```

- 一次最多 20 个文件。推荐使用相对工作目录的路径，也可以使用项目内的绝对路径。两种写法指向同一文件时视为重复，整组补丁会被拒绝。禁止使用 `..` 越级或通过符号链接写入。
- 已有文件使用 `edits`，限 4 MiB 以内的 UTF-8 文本。新文件使用 `content`，同名文件已存在时会拒绝覆盖。
- 写入前，程序先检查全部路径、子任务占用和已读文件的版本。统一换行后，所有 `oldText` 都要在对应原文中精确、唯一地匹配，各段不能重叠。任一条件不满足，整组文件保持原样。
- 校验通过后，程序记录每个文件修改前后的内容摘要，在目标目录准备临时文件，再逐个发布。写入出错时会尝试回滚已经改动的文件。如果文件又被其他进程改过，程序会报告路径，保留外部修改。
- 进程被强制关闭时，磁盘上可能只完成部分修改。恢复会话时，程序逐个核对文件，区分已符合预期、仍为原内容和内容已变化三种情况。恢复过程不会重放补丁。

只有同时开放 `write` 和 `edit` 的主会话提供这项工具。只读会话和子智能体沿用各自的权限。补丁不支持删除或重命名文件。

## PowerShell 命令传递

Windows CLI 启动时依次检查 PowerShell 7 的系统安装目录、用户安装目录和 PATH 中的 `pwsh.exe`。
优先使用 MSI 或 ZIP 版。测试中 MSIX 版会在执行进程崩溃后留下命令进程，自动检测会跳过它。
没有可用版本时回退到 Windows PowerShell 5.1。
程序用 `$PSVersionTable.PSVersion` 检测版本，在 `/status` 显示版本和路径。
同次启动的前台命令、新后台命令和 executor 使用相同的程序。已在运行的后台命令保持原环境。

要指定版本，在 `~/.citrus-code/settings.json` 或通过 `--config` 明确指定的配置文件中添加顶层字段，
保存后重新启动 CLI。例如，系统安装的 PowerShell 7 可使用以下路径。

```json
{
  "powershell_path": "C:/Program Files/PowerShell/7/pwsh.exe"
}
```

路径必须指向本机可运行的 PowerShell。显式指定的路径失效时会报错。
自动加载的项目配置不能指定此字段，以免项目控制启动时执行的程序。
每次调用启动独立进程，
变量与 cd 不会传给下一次调用，相对路径始终从工具配置的工作目录开始解析。

命令原文写入 UTF-8 临时脚本文件，由短启动命令读取为脚本块后执行，避免把整段
多行源码直接放进 Windows 命令行造成引号丢失或长度超限。输出编码在解析命令之前
设置为 UTF-8；临时命令文件在调用结束后删除，工具错误包含实际 shell 路径。
PowerShell 命令默认启用 `$ErrorActionPreference = 'Stop'`，使未显式处理的 cmdlet
错误停止当前脚本并返回失败。最后一条外部命令失败时保留其非零退出码；外部程序
往 stderr 写日志本身不等于失败。

工具说明会告诉模型当前版本是否支持 `&&` 和 `||`。PowerShell 7 支持这两种操作符，
Windows PowerShell 5.1 不支持。两者都应避免 Bash heredoc 和用反斜杠转义 PowerShell 引号。
复杂 Python 或 JavaScript 应先用 write 写成脚本，再调用 `python 文件.py` 或
`node 文件.js`，减少 PowerShell 和外部程序之间的多层引号解析。

## LSP 代码导航与诊断

当项目里有多处同名函数时，文本搜索会找到所有匹配项。语言服务器可以根据光标位置和项目里的导入关系，判断当前调用指向哪个定义。Citrus 通过语言服务器协议（LSP）向本机程序发起查询。

在项目目录启动 `citrus`，直接输入“用 LSP 找到这个函数的定义和引用，修改后再检查相关文件的诊断”。检测到语言服务器时，主智能体可直接调用 `lsp`。查符号定义、引用和类型时优先用它，搜索普通文本或查找不支持的语言时用 `grep`。

| 操作 | 查询内容 |
| --- | --- |
| `definition` | 符号定义所在的项目文件、行和列 |
| `references` | 项目内的引用位置，包含声明 |
| `hover` | 服务器返回的类型、签名或文档 |
| `diagnostics` | 指定文件的诊断位置、级别、编号和说明 |

例如，文件 `example.py` 第 5 行为 `value = triple(2)`。第 9 列是函数名开头。下面两次调用先查定义，再检查修改后的文件。

```text
lsp({"action":"definition","path":"example.py","line":5,"column":9})
lsp({"action":"diagnostics","path":"example.py"})
```

行、列从 1 开始，列按 UTF-16 编码单元计数。只接受项目内不超过 1 MiB 的 UTF-8 源文件。位置和诊断默认最多返回 20 条，可用 `limit` 提高至 50 条。

### 修改后自动诊断

主智能体用 `edit`、`write` 或 `apply_patch` 修改受支持的文件时，Citrus 默认先获取原有诊断，写入完成后再查一次。新文件的原有诊断为空。自动检查复用本机语言服务器，结果附在同一条工具返回消息里，无需额外请求模型。通过 Shell 等其他途径改动文件时，可手动请求 `lsp` 检查。

例如，原文件第 10 行已有一个未使用变量的警告。插入两行代码后，警告移到第 12 行，新增代码还引入了一个语法错误。模型只会收到新增的语法错误。程序在每个文件内按级别、编号和消息比较出现次数，忽略行列变化。因此同一条问题消失后在别处重新出现，可能无法区分。

自动检查在本地比较服务器返回的完整诊断，不受手动查询的 50 条上限影响。已有 248 条警告的文件新增 1 个错误时，模型只会收到这 1 个错误。一次最多对比 5 个文件，修改前后各有 6 秒查询预算，最多展示 8 条新增诊断，错误优先。没有新增问题且对比完成时保持静默。

超时、结果不完整或查询被拦截时，会提示对比未完成。诊断失败不会撤销已成功的写入。未安装对应语言服务器的文件会跳过。自动检查不能替代运行测试。

将 `lsp.auto_diagnostics` 设为 `false` 可保留手动查询并关闭自动检查。

### 配置语言服务器

CLI 优先使用 `lsp.servers` 中显式配置的命令。其余语言从 PATH 自动查找。

| 语言 | 可执行文件 |
| --- | --- |
| Python | `pyright-langserver` 或 `pylsp` |
| TypeScript、JavaScript、TSX、JSX（含 `.mts`、`.cts`、`.mjs`、`.cjs`） | `typescript-language-server` |
| Rust | `rust-analyzer` |
| Go | `gopls` |
| C、C++ | `clangd` |

自动发现时会通过版本命令检查候选程序，跳过启动失败或超时的程序。`pyright-langserver` 和自定义命令在首次查询时通过协议初始化。没有发现任何服务器时不注册 `lsp`。若 rustup 仅提供启动器，可用 `rustup component add rust-analyzer` 安装组件，运行 `rust-analyzer --version` 确认可用后重启 CLI。

可在用户目录的 `~/.citrus-code/settings.json` 或 `--config` 指定的文件中添加顶层 `lsp` 字段，重启后生效。以下示例假定 `pylsp` 位于 PATH 中。

```json
{
  "lsp": {
    "enabled": true,
    "auto_diagnostics": true,
    "servers": {
      "python": ["pylsp"]
    }
  }
}
```

每项是程序和参数组成的数组，服务必须支持标准输入输出通信。也可配置 `rust`、`go`、`c`、`cpp`。Windows 下使用可执行文件，若 npm 只提供 `.cmd`，可将数组写成 `["node", "D:/tools/实际的语言服务器入口.js", "--stdio"]`，使用本机真实的入口路径。

语言服务器以当前用户权限运行，可能读取项目配置和插件。只使用可信的程序和项目。自动加载的项目配置不接受 `lsp` 字段。设 `lsp.enabled` 为 `false` 可以关闭此能力。只读模式和子智能体不启动语言服务器。

### 进程和文件同步

首次查询时启动服务器，会话内相同启动命令和工作区复用进程。每次查询重新读取目标文件，发生变化时同步新版本。若其他已打开文件在磁盘上变动，或者需要打开第 17 个文件，Citrus 会重启该服务器以刷新状态。诊断支持主动请求和接收服务端推送。带有旧版本号的推送会被忽略，未收到诊断会明确报错。

从仓库上一级目录启动时，Citrus 沿目标文件路径查找项目内最外层的 `Cargo.toml` 或 `rust-project.json`，用所在目录启动 Rust 服务器。首次查询等待 `rust-analyzer` 完成索引，主动查询最多等 18 秒，自动诊断最多等 3 秒。若索引尚未完成，保留服务进程供稍后查询。语言服务器可能调用 Cargo 或加载项目插件，请在可信项目中使用。

单次查询最多等待 25 秒。取消、断开或请求失败后，Citrus 回收对应进程，下次调用时重建。退出 CLI 时关闭语言服务器。恢复会话后，查询以当前磁盘内容为准。

## 联网搜索与网页读取

直接向主智能体提问即可。例如，“联网找一下 Python 官方文档里 TaskGroup 的异常处理规则。打开原文核对，回答时附上来源链接。” 如果已经有链接，可以直接要求读取该页面。

CLI 在 `coding` 和 `all` 模式下默认提供 `web_fetch`，配置密钥后增加 `web_search`。`read-only` 模式和子智能体不提供它们。两个工具共用 `tool_search` 和 `tool_call`，启动时不会主动搜索或读取网页。

| 工具 | 参数 | 返回 |
| --- | --- | --- |
| `web_search` | `query`，可选 `limit` | 默认最多 5 条，最高 8 条。包含标题、网页地址和摘要 |
| `web_fetch` | `url`，可选 `offset`、`max_chars` | 最终地址、标题、正文及下一段的字符偏移量。默认 6,000 字符，单次最多 12,000 字符 |

联网搜索只使用 [Tavily Search](https://docs.tavily.com/documentation/api-reference/endpoint/search)。在用户目录的 `~/.citrus-code/settings.json` 或 `--config` 指定的文件中添加顶层 `web` 字段，保留原有模型配置，重启 CLI 后生效。

```json
{
  "web": {
    "enabled": true,
    "tavily_api_key": "在本机填写 Tavily 密钥",
    "proxy": "auto"
  }
}
```

配置密钥后，搜索词会发送到 Tavily。读取 `https://github.com/owner/repo` 形式的公开仓库首页时，Citrus 会移除查询参数和片段，将仓库地址发送到 [Tavily Extract](https://docs.tavily.com/documentation/api-reference/endpoint/extract) 获取 Markdown。搜索和提取均使用 basic 模式，翻页也会重新请求，可能消耗额度。不要提供私人仓库链接。服务报错时不会切换其他搜索源。

其他页面和未配置密钥时的所有网页都由本机读取，支持 HTML、文本、Markdown 和 JSON，不执行 JavaScript，也不携带浏览器登录信息。若 Tavily 提取仓库首页超时、连接失败、服务端报错或没有返回正文，且 GitHub 有可用的代理配置，Citrus 会尝试经代理读取原仓库页面。该请求不含 Tavily 密钥。认证失败、限流和证书错误会直接显示。

### VPN 和 GitHub 加速器

默认无需改配置。部分加速器会把 `github.com` 映射到 `127.0.0.1`。如果浏览器能打开 GitHub，但 CLI 报“解析到本地或保留地址”，请开启加速器的系统代理，或在用户配置的 `web` 中指定代理端口。

| `web.proxy` 的值 | 行为 |
| --- | --- |
| `"auto"`（默认） | 自动读取系统代理或 `HTTPS_PROXY`、`ALL_PROXY`，遵循代理例外和 `NO_PROXY`。未检测到代理时直连 |
| `"http://127.0.0.1:7897"` | 指定 HTTP(S) 代理，请替换为实际的 HTTP 或混合端口。地址不能含账号和密码，不支持纯 SOCKS 端口或 PAC 脚本 |
| `"direct"` | 忽略上述代理设置，使用本机网络直连 |

仅 Tavily 搜索、提取接口及指定的 GitHub HTTPS 域名（包括 `github.com`、`api.github.com`、`raw.githubusercontent.com`）可以交给代理解析。Windows 下通过代理访问这些 GitHub 域名时也认可系统信任的证书，仍校验证书链和域名。其他网址直连，拒绝本机、内网和保留地址。仅允许标准端口，每次重定向都会重新校验目标。

连接超时为 10 秒，读取超时为 30 秒，每次请求含重定向和重试最多 45 秒。连接超时或建连失败时最多重试一次。读取超时不会重发同一次 Tavily 请求，以免重复消耗额度。响应和解压后的体积分别限制在 2 MiB。

将 `web.enabled` 设为 `false` 可关闭两个内置联网工具。自动读取的项目配置不接受 `web` 字段。该设置不控制 Shell、模型或 MCP 的网络访问。

搜索词、页面地址和返回的正文片段会进入模型上下文及本地会话历史。避免发送包含凭据的链接、内部代码或私人信息。网页内容属于外部数据，核对事实时请附原始来源。

## 输出控制

- read 和命令输出默认最多 2000 行或 50 × 1024 字节，先达到的限制生效。
- read 保留开头的完整行，并提供继续读取的 offset。
- 命令工具保留尾部；截断时保留完整输出临时文件，路径同时写入文字和 details。
- grep/find/ls 使用各自的匹配数或条目数限制，加上 50KB 字节限制。
- grep 单行最多展示 500 个字符。

截断提示本身不计入上述正文预算。命令输出直接落到文件，返回结果时扫描统计，
仅将受限的尾部保存在内存。临时文件在未截断时自动删除；截断文件保留供后续读取。

## 依赖的系统程序

- bash：Linux/macOS 使用 PATH 中的 bash；Windows 优先查找 Git Bash。
- powershell：优先使用 pwsh，其次使用 powershell。
- grep：需要 rg（ripgrep）。
- find：需要 fd。

rg/fd 优先从 PATH 查找，也可复用 `~/.pi/agent/bin/` 中已安装的程序。
缺失时返回明确错误，不自动下载。grep/find 将模式作为独立参数传给程序，
不经 shell 拼接。搜索遵循后端的 .gitignore 规则。

本地 `grep` 在没有 `.git` 的工作区根目录也会读取 `.gitignore`。递归搜索跳过 Git 元数据和 `.citrus-code/sessions`，避免匹配对话记录或读取正在使用的会话锁。需要检索历史时可以显式指定会话目录，此时仍跳过 `*.jsonl.lock`。其他项目锁文件仍可搜索。

`grep` 并行搜索文件，返回顺序可能变化。搜索超过 30 秒会停止，保留已找到的匹配并标明结果不完整。超时前没有匹配时返回超时错误，提示模型缩小 `path` 或 `glob` 后重试。

## 图片与取消的当前边界

read 能识别 PNG、JPEG、GIF、WebP、BMP 的文件头并返回图片块。
模型元数据 `supports_images=True` 时，Chat Completions 转换会在连续工具结果
之后添加一条图片用户消息，保持工具调用与结果配对。默认值为 False。
CLI 为 `deepseek-flash` 及其旧别名 `deepseek-v4-flash`、
`deepseek-v4-flash-vision-exp` 显式启用图片输入；其他模型 ID 保持关闭。
独立示例若自行创建 ModelSpec，仍需设置 `supports_images=True`。
这属于已知模型能力配置，不是对服务的自动探测；第三方转发服务还需实际支持图片。

DeepSeek 接入允许 PNG、JPEG、GIF 和 WebP；BMP 等其他格式在请求中替换为明确的
“图片未发送，请先转换”提示，原附件仍保留在历史中。SVG、HTML 按源码读取，
不会自动渲染为截图。Windows 交互界面还可以按 `Alt+V` 粘贴剪贴板位图。
粘贴的图片以 PNG 附件随用户消息直接发送，无需调用 read。

read 不自动缩放或转码图片，服务是否接受对应格式和大小取决于实际模型接口。
命令超时或执行任务被取消时会请求清理进程树。Agent 已提供主动 abort API；
CLI 支持[后台命令](background-shell.md)。查询或取消任务只传 `action` 和 `task_id`，
等待任务时可额外传 `timeout`。启动参数 `command`、`description` 和 `background` 仅用于 `run`。

## 示例

以下示例在临时目录中演示 write/edit/read/ls/find/grep，退出后清理目录：

```powershell
uv run python examples/coding_tools.py
uv run python examples/coding_tools.py --shell bash
uv run python examples/coding_tools.py --shell powershell
```

下面的示例调用真实模型，需要已有环境变量配置。prompt 会原样交给 Agent，
它可以按任务使用工具：

```powershell
uv run python examples/coding_agent.py "读取 pyproject.toml，说明项目依赖"
uv run python examples/coding_agent.py --shell powershell "读取 pyproject.toml，说明项目依赖"
```

这些文件是阶段演示入口。日常使用 CLI，例如启动后输入：

```text
请调用 read 读取 D:\screenshots\page.png，描述图片内容，再指出布局问题。
```

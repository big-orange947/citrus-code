# 模型配置与供应商

## 在终端里添加供应商

进入 Citrus Code 后输入 `/model`。第一层列出供应商和模型数量，第二层只列出所选供应商的模型。用 ↑↓ 选择、Enter 确认，Esc 返回上一级。两层都能输入文字筛选。切换前可以查看当前选项、模型的上下文窗口和图片支持情况。

### 从 New API 导入中转站

选择「+ 导入 New API」，也可以直接输入 `/model import`。等隐藏输入框出现后，粘贴中转站导出的完整 JSON。无法隐藏输入的简易终端会拒绝导入。下面是格式示例，字段值均为占位符。

```json
{"_type":"newapi_channel_conn","key":"替换为中转站导出的值","url":"https://relay.example"}
```

核对完整请求地址，输入 `y` 后才会把密钥发到该地址。CLI 按 [New API 的模型列表协议](https://docs.newapi.pro/zh/docs/api/ai-model/models/list/listmodels) 查询 `GET /v1/models`，自动补齐 `/v1`，不跟随重定向。远程地址要求 HTTPS，本机回环地址允许 HTTP。取消、超时或未取到有效列表时不保存配置。

导出的域名过期或与实际 API 地址不同时，在确认提示处直接输入正确的 HTTPS 地址。连接失败后也可以输入新地址，或输入 `r` 重试。CLI 会再次显示目标地址，输入 `y` 后才发送密钥。密钥只在本次导入期间保留，取消后不保存。

导入成功后，CLI 用域名生成供应商 ID，保存去重后的模型列表并直接展开。输入型号片段筛选，按 Enter 切换。下次在 `/model` 中选择该供应商即可。重复导入同域名会使用不同 ID，保留原账户。

- Windows 使用当前用户的 [DPAPI](https://learn.microsoft.com/en-us/windows/win32/api/dpapi/nf-dpapi-cryptprotectdata) 保护密钥，配置里只保存密文 `api_key_dpapi`。换机器或用户时需要重新导入。其他平台需要先将密钥设置为环境变量，导入时按提示填写变量名。
- 导入时只查询列表，不发送聊天内容。列表可能包含嵌入、绘图或其他非对话模型，请选择支持 Chat Completions、流式响应和工具调用的型号。切换后的请求会带上当前对话。

### 手动添加供应商

1. 在供应商列表选择「+ 添加供应商」，填入本地 ID，例如 `relay`。
2. 按服务提供的接口选择 `1`（OpenAI 兼容 Chat Completions）或 `2`（Anthropic Messages）。同一种模型可以通过不同协议提供，按服务的接口文档选择。
3. 输入服务地址，例如 `https://your-relay.example/v1`。请替换为你信任的实际地址。
4. 填写密钥所在的**环境变量名**，例如 `RELAY_API_KEY`。不要在这个输入框里粘贴密钥。环境变量需要在启动 Citrus Code 的终端进程中可用。
5. 填写一个或多个模型 ID，例如 `vendor/model-a,vendor/model-b`。确认保存后会打开该供应商的模型列表，再选中需要的型号。

以后可以在该供应商下选择「+ 添加模型」，无需重复填写地址和密钥变量。手动添加过程不会向供应商发请求。两种方式的配置都保存在全局文件或启动时用 `--config` 指定的文件中。新增模型采用下文的默认窗口、输出上限和图片设置，按实际能力调整配置文件即可。

## 首次配置

已有可用模型时可以直接用上面的菜单。没有可用配置时，可以用 `citrus --fake` 进入交互界面，输入 `/model` 添加并选择真实模型。也可以先创建配置文件。

```powershell
citrus --init-config
notepad "$HOME\.citrus-code\settings.json"
```

填写 `api_key` 或改用 `"api_key_env": "DEEPSEEK_API_KEY"` 后运行 `citrus`。初始化仅创建示例，不覆盖已有文件。
Windows 默认全局路径为 `C:\Users\你的用户名\.citrus-code\settings.json`；
macOS/Linux 为 `~/.citrus-code/settings.json`。

## 配置层级

默认先读取用户目录的 `.citrus-code/settings.json`，再读取工作目录的
`.citrus-code/settings.json`。项目同名供应商按字段覆盖，未指定字段沿用全局值；
`models` 数组整体替换，`headers`、`extra_body` 对象也整体替换。
`default_model` 由项目配置覆盖。

全局配置和 `--config` 文件可以为各供应商分别指定 `api_key_env`。同一供应商同时填写 `api_key_env` 和 `api_key` 时以环境变量为准，缺失时不会改用文件里的密钥。未配置的供应商仍可浏览，切换时会检查密钥。项目配置不能指定 `api_key_env`。项目改写同名供应商的接口地址时，不继承全局密钥和请求头。

也可只使用指定文件，不读取全局或项目默认文件：

```powershell
citrus --config "D:\config\citrus-settings.json"
citrus --config "D:\config\citrus-settings.json" --init-config
```

仓库的 [settings.example.json](../settings.example.json) 包含 DeepSeek、中转站和 Anthropic 的完整示例。
其中 `your-model-id`、`your-claude-model-id` 和示例中转地址必须替换成服务实际提供的值。
手动配置时由用户声明模型列表，导入 New API 连接时从中转站获取列表。

## 最小 DeepSeek 配置

```json
{
  "default_model": "deepseek/deepseek-flash",
  "providers": {
    "deepseek": {
      "api": "chat-completions",
      "base_url": "https://api.deepseek.com",
      "api_key": "在本机填写你的密钥",
      "extra_body": {"thinking": {"type": "enabled"}, "reasoning_effort": "max"},
      "models": [
        {"id": "deepseek-flash", "name": "DeepSeek V4.1 Flash", "context_window": 1000000, "max_output_tokens": 131072, "supports_images": true}
      ]
    }
  }
}
```

`providers` 下的键是本地供应商 ID，例如 `deepseek`、`openai`、`relay`。
模型引用由 `供应商ID/模型ID` 组成。模型 ID 本身可以含 `/`，例如
`relay/vendor/model-name`，其中 `relay` 是本地供应商 ID。

## 协议与中转站

| `api` | 处理方式 | 默认认证 |
| --- | --- | --- |
| `chat-completions` | OpenAI Chat Completions 的文字、图片、工具调用和 SSE | Bearer Token |
| `anthropic-messages` | Anthropic Messages 的文字、图片、工具调用和 SSE | `x-api-key` |

供应商名称不决定协议。DeepSeek、Qwen、OpenRouter，以及提供兼容接口的其他服务或中转站，
均可选择 `chat-completions`；提供 Anthropic 原生格式的中转站选择 `anthropic-messages`。
兼容程度仍取决于服务是否支持工具调用、流式事件和所填模型的能力。

OpenAI 兼容接口的 `base_url` 应包含服务要求的前缀，例如
`https://api.openai.com/v1`、`https://your-relay.example/v1`。
程序在末尾追加 `/chat/completions`；已经填写完整端点时不重复追加。
DeepSeek 官方接口也可以使用 `https://api.deepseek.com`。

Anthropic 的 `base_url` 可以填 `https://api.anthropic.com`，程序追加 `/v1/messages`；
以 `/v1` 结尾时仅追加 `/messages`，已经填写完整端点时不重复追加。
地址不支持携带查询参数；认证信息通过密钥或请求头提供。

中转站的可选字段：

```json
{
  "api": "chat-completions",
  "base_url": "https://your-relay.example/v1",
  "api_key_env": "RELAY_API_KEY",
  "auth": "bearer",
  "headers": {"X-Custom-Header": "服务要求的值"},
  "include_usage": false,
  "max_tokens_field": "max_completion_tokens",
  "extra_body": {"reasoning_effort": "low"},
  "models": [{"id": "your-model-id", "context_window": 128000, "max_output_tokens": 8192}]
}
```

- `auth` 可选 `bearer`、`x-api-key` 或 `none`；省略时按协议选择。无需认证的本地服务可选 `none`。
- `headers` 可以覆盖默认请求头；自定义 `Authorization` 时可以省略 `api_key`。
- `include_usage` 默认为 `true`；不接受 `stream_options` 的 OpenAI 兼容服务可设为 `false`。
- `max_tokens_field` 仅用于 OpenAI 兼容接口，默认 `max_tokens`；部分模型要求 `max_completion_tokens`。
- `extra_body` 为请求额外参数。它不能覆盖模型路由、对话、系统提示、工具声明和流式开关。
  不同模型接受的参数不同，示例中的 `reasoning_effort` 不是所有服务都支持。

配置中每个模型可填写显示名称 `name`、`supports_images`、`context_window` 和
`max_output_tokens`。未声明图片能力时不会发送图片。未指定输出上限时，识别出的 DeepSeek Flash、V4 和 V4.1 型号默认使用 131,072 tokens，其他型号默认使用 32,768 tokens。
主会话的单次输出预算取命令行预算、模型声明上限和窗口的 40% 中的最小值，给输入保留空间。
状态栏显示模型的 `name`；未填写时显示接口 ID。供应商返回缓存命中数据时，
状态栏显示上次模型请求的缓存命中 token 占输入 token 的比例；没有数据时不显示。

## 上下文窗口

输入 `/model context` 查看当前模型的窗口、来源和压缩阈值。切换模型时，菜单、状态栏和压缩控制器都使用该型号的窗口。查找顺序如下。

1. 当前供应商下该模型的手动配置 `context_window`。
2. New API 导入时模型条目提供的窗口，例如 `context_length` 或 `context_window`。程序把这个值保存在 `reported_context_window`，不把单次输出上限当成窗口。
3. 本地型号表。已有配置只保存过 ID 时也能使用，无需重新导入。
4. 仍无法识别时暂用 64k，实际服务的上限可能更高或更低。

状态栏显示 `上下文 7.7k / 1M`。还没有用量估计时显示 `--`。窗口小于一百万时用 k 表示，达到一百万后按整数 M 显示。显示取整不影响压缩阈值和输出预算。用 `/status` 查看完整数值和来源。

例如中转站给某个型号限制了 128,000 tokens，空闲时输入 `/model context 128k` 即可保存并生效。仅影响当前供应商的这一款模型。输入 `/model context auto` 可移除手动值。项目文件单独覆盖了模型列表时，在该项目配置中修改。

自动压缩在用量估计达到窗口的 60% 时触发。128k 窗口对应 76,800 tokens，1M 窗口对应 600,000 tokens。近期交互软预算为窗口的约 10%，最多 100,000 tokens。

型号表是本地估算，参考了 [DeepSeek 模型参数](https://api-docs.deepseek.com/quick_start/pricing/)、[Claude 模型目录](https://platform.claude.com/docs/en/about-claude/models/overview)、[OpenAI 模型参数](https://developers.openai.com/api/docs/models/gpt-6.3-astra)、[Gemini 开发指南](https://docs.cloud.google.com/gemini/platform/models/guides/gemini-4-neon) 和 [MiniMax 模型列表](https://platform.minimax.io/docs/guides/text-generation)。中转站可能改名、限额或更换后端，按实际接入服务的限制调整。

## 在 CLI 中选择

通过 Chat Completions 使用 DeepSeek Flash、V4 或 V4.1 的 Flash、Pro 型号时，
思考模式默认开启，强度为 `max`。输入 `/effort` 在列表中选择 `low`、`high` 或 `max`，
也可以直接输入 `/effort low`。状态栏以不同颜色显示当前强度。设置仅在当前进程生效，
重启后恢复为 `max`。任务运行时不能切换。中转站上的 `DeepSeek-V4.1-Flash-1214` 等型号也能识别，发请求时保留原始 ID。
程序根据 [DeepSeek 思考模式协议](https://api-docs.deepseek.com/guides/thinking_mode/) 设置 `thinking.type` 和 `reasoning_effort`，覆盖供应商 `extra_body` 中的同名字段。状态栏反映客户端请求的档位，中转站仍需透传这些字段。

```text
/model
/model relay/your-model-id
/model reload
```

`/model reload` 重新读取配置并打开供应商列表。输入完整模型引用可直接切换，也会重新读取配置。

切换只能在任务结束且没有排队消息时进行。运行中的任务可先 `/abort`，尚未接纳的消息可用
`/clear-queue` 清空。切换会保留当前对话、工具和项目约定，更新模型身份提示与压缩状态，
并追加一条模型选择记录；下一次恢复会话沿用最后记录的模型。
密钥和认证请求头不写入会话文件，运行时重新从本机配置取得。
在同一工作目录重新打开交互式 `citrus` 时，CLI 从最近的会话记录读取供应商和模型 ID。只切换模型就退出也能记住选择。仅打开界面后退出的空会话会被跳过。新对话不加载旧消息，需要恢复历史时输入 `/sessions`。

启动参数 `--model` 和 `--provider` 优先。没有可用记录时使用配置默认值，上次的模型已删除或缺少密钥时会提示回退。`/model` 不改写 `default_model`。单次任务仍通过参数或配置选择模型。

启动时也可以直接选择：

```powershell
citrus --model relay/your-model-id
citrus --provider relay --model your-model-id
```

恢复会话时先加载原模型，进入 CLI 后再切换。不同模型的旧分支仍须先用 `/model` 选择
匹配模型，再执行 `/checkout`；本版不在分支切换时自动选择供应商。

## 当前边界

- 没有配置文件时，程序可直接使用 `DEEPSEEK_API_KEY`。有文件时按各供应商配置的 `api_key_env` 或 `api_key` 取密钥。
  原有 DeepSeek 学习示例通过 `config.py` 读取文件中的 `deepseek` 供应商。
- 提供 API Key 或中转站认证，不实现 Claude/OpenAI 订阅账号登录、OAuth、Gemini 原生或 Responses 协议。
- Anthropic 目前处理普通文字、图片和本地工具调用；不接收 thinking、服务器工具等特殊内容块。
  请不要在该供应商的 `extra_body` 中开启这些特性。
- 手动填写的 `api_key` 是明文，建议使用 `api_key_env` 或 Windows 导入功能。不要把实际配置提交到仓库。
  默认项目 `.citrus-code/` 已被 Git 忽略。配置错误提示不打印原始文件内容。

协议参考：[OpenAI 流式事件](https://developers.openai.com/api/reference/resources/chat/subresources/completions/streaming-events)、
[Anthropic 流式事件](https://platform.claude.com/docs/en/build-with-claude/streaming)。

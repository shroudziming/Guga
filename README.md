# Guga · 咕嘎

咕嘎是一个能记住过往对话的 AI 聊天助手。它会把聊过的事情整理成事件、摘要和偏好，结合时间和话题找回相关记忆。每个角色都有独立的记忆和说话风格。

比如，周一你告诉咕嘎「这周五下午三点有面试」，周四再问「明天有什么安排？」，它就能从之前的对话里找出面试时间。

支持 DeepSeek API 和本地 Qwen 模型，提供流式对话、工具调用和 GPT-SoVITS 语音输出。

## 快速开始

使用 Python 3.12，在 PowerShell 中运行

```powershell
git clone https://github.com/shroudziming/Guga.git
Set-Location Guga
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt -c constraints-py312.txt
```

在项目根目录创建 `.env`，填入你的 DeepSeek API Key。

```dotenv
Guga_MODEL_PROVIDER=api
Guga_MODEL_ID=deepseek-v4-pro
Guga_API_BASE_URL=https://api.deepseek.com
Guga_API_KEY=your_api_key
Guga_DEBUG=0
```

启动对话，首次运行会下载用于记忆检索的 BGE-M3 模型。

```powershell
.\.venv\Scripts\python.exe src\basic_cli_chat.py
```

输入 `/exit` 结束对话并整理记忆。

## 自定义

- **本地推理**　将 `Guga_MODEL_PROVIDER` 设为 `local`，将 `Guga_MODEL_ID` 设为 `Qwen/Qwen2.5-1.5B-Instruct` 或本地模型路径。
- **角色设定**　编辑[默认人格](config/personas/default/SKILL.md)，调整咕嘎的语气和表情。
- **开发与测试**　参见[贡献指南](CONTRIBUTING.md)。

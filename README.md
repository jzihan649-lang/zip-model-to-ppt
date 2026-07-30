# PPT Agent MVP

本地单机版 Streamlit 应用：上传资料包 zip 和 PPT 模板，解析资料、执行本地 OCR、识别页面类型，按页检索候选资料，调用 AI 生成结构化 `page_plan`，再输出 Word 审阅稿和填充后的 PPT。

## 运行

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
streamlit run app.py --server.port 8502
```

## ZIP 内嵌 RAR 支持

网页上传的资料包仍然必须是 `.zip` 文件。项目可以继续解压 ZIP 内部嵌套的 ZIP 或 RAR 文件。

Python 的标准库可以直接解压 ZIP，不需要安装额外软件。若上传的 ZIP 内包含 RAR 文件，除了安装 `requirements.txt` 中的 `rarfile` 依赖外，Windows 还需要安装 [7-Zip](https://www.7-zip.org/)：

1. 安装 64 位 7-Zip。
2. 将 7-Zip 安装目录加入系统 `PATH`，默认目录通常为：

   ```text
   C:\Program Files\7-Zip
   ```

3. 重新打开 VS Code 或 PowerShell，运行以下命令验证：

   ```powershell
   7z
   ```

如果终端显示 7-Zip 的帮助信息，说明配置成功。未安装或未正确配置 7-Zip 时，普通 ZIP 仍可正常处理，但 ZIP 内的 RAR 文件会被跳过并记录警告。

## 使用火山方舟

火山方舟可按 OpenAI-compatible API 调用。`.env` 建议这样配置：

```text
AI_PROVIDER=ark
AI_REQUEST_DELAY=2
AI_MAX_RETRIES=5
AI_MAX_CHUNKS=8
AI_MAX_CHARS_EACH=1000
AI_MAX_COMPLETION_TOKENS=1200

ARK_API_KEY=你的火山方舟API Key
ARK_BASE_URL=https://ark.cn-beijing.volces.com/api/v3
ARK_MODEL=你的方舟推理接入点ID或模型ID
```

注意：`ARK_MODEL` 通常不是通用模型展示名，而是你在火山方舟控制台创建/开通的推理接入点 ID 或控制台要求填写的模型 ID。

## 使用 DeepSeek

DeepSeek 可按 OpenAI-compatible API 调用。`.env` 可这样配置：

```text
AI_PROVIDER=deepseek
DEEPSEEK_API_KEY=你的DeepSeek API Key
DEEPSEEK_BASE_URL=https://api.deepseek.com
DEEPSEEK_MODEL=deepseek-v4-flash
```

也可以在 Streamlit 侧边栏选择 `deepseek`，直接输入 API Key 和模型名。

## 当前流程

```text
资料解析
  -> 文件/页面/Sheet 摘要
  -> 文件类型标签
  -> 页面类型识别
  -> 按页检索候选资料
  -> AI 生成结构化 page_plan
  -> Word 审阅稿
  -> PPT slot 填充
  -> 布局检查/缩字/截断
```

## 输入建议

- zip 上传上限默认配置为 1.5GB；建议解压后资料量尽量控制在 500MB 左右，避免 OCR 和 AI 处理时间过长。
- PPT 模板每页最好在备注区写清楚本页需要什么内容。
- 图片型 PDF 和 PNG/JPG 会使用本地 PaddleOCR。
- 目录页、章节页、附件核对表页默认保留模板内容，避免误填正文。

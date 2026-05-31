from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, EmailStr

from .config import get_settings
from .graph import AgentPipeline
from .knowledge_base import SUPPORTED_EXTENSIONS


app = FastAPI(title="Phase A AI Agent Pipeline", version="0.1.0")
pipeline = AgentPipeline()


class RagRequest(BaseModel):
    query: str


class ContentRequest(BaseModel):
    factual_summary: str
    content_type: str = "executive report"


class EmailRequest(BaseModel):
    content: str
    recipient: EmailStr


class PipelineRequest(BaseModel):
    query: str
    recipient: EmailStr
    content_type: str = "executive report"


@app.get("/", response_class=HTMLResponse)
def home() -> str:
    return """
    <!doctype html>
    <html lang="en">
      <head>
        <meta charset="utf-8" />
        <meta name="viewport" content="width=device-width, initial-scale=1" />
        <title>Phase A AI Agent Pipeline</title>
        <style>
          :root {
            color-scheme: light;
            --bg: #f6f7f9;
            --panel: #ffffff;
            --ink: #17202a;
            --muted: #627085;
            --line: #dfe4ea;
            --brand: #2457c5;
            --brand-strong: #173f91;
            --ok: #0f7a4f;
            --warn: #a16207;
            --soft-blue: #edf3ff;
            --soft-green: #edf9f3;
            --soft-yellow: #fff7df;
            --shadow: 0 14px 35px rgba(22, 34, 51, 0.08);
          }

          * { box-sizing: border-box; }
          body {
            margin: 0;
            background: var(--bg);
            color: var(--ink);
            font-family: Inter, ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
          }

          header {
            border-bottom: 1px solid var(--line);
            background: var(--panel);
          }

          .shell {
            width: min(1180px, calc(100% - 32px));
            margin: 0 auto;
          }

          .topbar {
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 16px;
            min-height: 78px;
          }

          h1, h2, h3, p { margin-top: 0; }
          h1 {
            margin-bottom: 4px;
            font-size: clamp(24px, 3vw, 34px);
            line-height: 1.08;
            letter-spacing: 0;
          }

          .subtitle {
            color: var(--muted);
            margin-bottom: 0;
            font-size: 15px;
          }

          .status-pill {
            display: inline-flex;
            align-items: center;
            gap: 8px;
            border: 1px solid var(--line);
            border-radius: 999px;
            padding: 9px 12px;
            background: #fafbfc;
            color: var(--muted);
            white-space: nowrap;
            font-size: 14px;
          }

          .dot {
            width: 9px;
            height: 9px;
            border-radius: 50%;
            background: var(--warn);
          }

          main { padding: 28px 0 44px; }

          .workspace {
            display: grid;
            grid-template-columns: 360px minmax(0, 1fr);
            gap: 20px;
            align-items: start;
          }

          .panel {
            background: var(--panel);
            border: 1px solid var(--line);
            border-radius: 8px;
            box-shadow: var(--shadow);
          }

          .panel-body { padding: 20px; }
          .panel-title {
            margin-bottom: 14px;
            font-size: 17px;
            line-height: 1.3;
          }

          label {
            display: block;
            color: #344154;
            font-size: 13px;
            font-weight: 700;
            margin-bottom: 7px;
          }

          textarea, input, select {
            width: 100%;
            border: 1px solid #cfd7e3;
            border-radius: 7px;
            background: #fff;
            color: var(--ink);
            font: inherit;
            padding: 11px 12px;
            margin-bottom: 15px;
            outline: none;
          }

          textarea {
            min-height: 142px;
            resize: vertical;
            line-height: 1.45;
          }

          textarea:focus, input:focus, select:focus {
            border-color: var(--brand);
            box-shadow: 0 0 0 3px rgba(36, 87, 197, 0.13);
          }

          button {
            width: 100%;
            border: 0;
            border-radius: 7px;
            background: var(--brand);
            color: #fff;
            font: inherit;
            font-weight: 750;
            padding: 12px 14px;
            cursor: pointer;
          }

          button:hover { background: var(--brand-strong); }
          button:disabled { cursor: wait; opacity: 0.72; }

          .secondary-button {
            margin-top: 8px;
            background: #e9eef8;
            color: #17335f;
          }

          .secondary-button:hover { background: #dbe5f6; }

          .hint {
            color: var(--muted);
            font-size: 13px;
            line-height: 1.45;
            margin: -5px 0 16px;
          }

          .results {
            display: grid;
            gap: 16px;
          }

          .empty-state {
            display: grid;
            place-items: center;
            min-height: 420px;
            text-align: center;
            color: var(--muted);
            padding: 36px;
          }

          .empty-state strong {
            display: block;
            color: var(--ink);
            font-size: 20px;
            margin-bottom: 8px;
          }

          .summary-grid {
            display: grid;
            grid-template-columns: repeat(3, minmax(0, 1fr));
            gap: 12px;
          }

          .metric {
            border: 1px solid var(--line);
            border-radius: 8px;
            padding: 13px;
            background: #fbfcfe;
          }

          .metric span {
            display: block;
            color: var(--muted);
            font-size: 12px;
            font-weight: 700;
            text-transform: uppercase;
            margin-bottom: 6px;
          }

          .metric strong {
            display: block;
            font-size: 15px;
            overflow-wrap: anywhere;
          }

          .agent-card {
            border: 1px solid var(--line);
            border-radius: 8px;
            background: var(--panel);
            overflow: hidden;
          }

          .agent-head {
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 12px;
            padding: 14px 16px;
            border-bottom: 1px solid var(--line);
          }

          .agent-head h3 {
            margin: 0;
            font-size: 16px;
          }

          .agent-tag {
            border-radius: 999px;
            padding: 5px 9px;
            color: #17335f;
            background: var(--soft-blue);
            font-size: 12px;
            font-weight: 800;
            white-space: nowrap;
          }

          .agent-content {
            padding: 16px;
            color: #243043;
            line-height: 1.55;
            overflow-wrap: anywhere;
          }

          .agent-content h1,
          .agent-content h2,
          .agent-content h3 {
            margin: 10px 0 8px;
            font-size: 18px;
          }

          .agent-content p { margin: 0 0 10px; }

          .email-preview {
            border: 1px solid #d8e0ea;
            border-radius: 8px;
            overflow: hidden;
            background: #fff;
          }

          .email-subject {
            border-bottom: 1px solid #d8e0ea;
            padding: 12px 14px;
            background: #f8fafc;
            font-weight: 800;
          }

          .email-body {
            padding: 14px;
            white-space: pre-wrap;
            line-height: 1.5;
          }

          .sources {
            display: grid;
            gap: 10px;
          }

          .source {
            border: 1px solid var(--line);
            border-radius: 8px;
            padding: 12px;
            background: #fbfcfe;
          }

          .source-top {
            display: flex;
            justify-content: space-between;
            gap: 12px;
            margin-bottom: 8px;
            color: #253247;
            font-size: 13px;
            font-weight: 800;
          }

          .source p {
            margin: 0;
            color: var(--muted);
            font-size: 13px;
            line-height: 1.45;
          }

          .notice {
            border: 1px solid #edd58d;
            background: var(--soft-yellow);
            color: #6b4a03;
            border-radius: 8px;
            padding: 12px;
            font-size: 14px;
            line-height: 1.45;
          }

          .success {
            border-color: #b9e1cc;
            background: var(--soft-green);
            color: var(--ok);
          }

          .raw-toggle {
            width: auto;
            margin-top: 8px;
            padding: 8px 10px;
            background: transparent;
            color: var(--brand);
            border: 1px solid var(--line);
          }

          pre {
            display: none;
            max-height: 360px;
            overflow: auto;
            border: 1px solid var(--line);
            border-radius: 8px;
            background: #101828;
            color: #e7edf7;
            padding: 14px;
            font-size: 12px;
          }

          pre.visible { display: block; }

          @media (max-width: 920px) {
            .workspace { grid-template-columns: 1fr; }
            .summary-grid { grid-template-columns: 1fr; }
            .topbar { align-items: flex-start; flex-direction: column; padding: 18px 0; }
          }
        </style>
      </head>
      <body>
        <header>
          <div class="shell topbar">
            <div>
              <h1>Phase A AI Agent Pipeline</h1>
              <p class="subtitle">LangChain + LangGraph research, content generation, and email formatting.</p>
            </div>
            <div class="status-pill" id="systemStatus"><span class="dot"></span> Checking system</div>
          </div>
        </header>

        <main class="shell">
          <div class="workspace">
            <aside class="panel">
              <div class="panel-body">
                <h2 class="panel-title">Run Pipeline</h2>
                <label for="query">Question</label>
                <textarea id="query">Summarize the company cash position and risks.</textarea>

                <label for="recipient">Recipient Email</label>
                <input id="recipient" value="student@example.com" />

                <label for="contentType">Content Type</label>
                <select id="contentType">
                  <option>executive report</option>
                  <option>blog post</option>
                  <option>technical summary</option>
                </select>

                <button id="runButton" onclick="runPipeline()">Run Full Pipeline</button>
              </div>
            </aside>

            <section class="results">
              <div class="panel">
                <div class="panel-body">
                  <h2 class="panel-title">Knowledge Base</h2>
                  <p class="hint">Upload a PDF, Markdown, or text file. The RAG index refreshes immediately after upload.</p>
                  <label for="file">Document</label>
                  <input id="file" type="file" accept=".txt,.md,.pdf" />
                  <button class="secondary-button" onclick="uploadFile()">Upload Document</button>
                  <div id="uploadResult" style="margin-top: 12px;"></div>
                </div>
              </div>

              <div id="resultView" class="panel empty-state">
                <div>
                  <strong>Ready when you are.</strong>
                  Run the pipeline to see each agent output formatted into separate sections.
                </div>
              </div>
            </section>
          </div>
        </main>

        <script>
          const resultView = document.getElementById("resultView");
          const runButton = document.getElementById("runButton");

          function escapeHtml(value) {
            return String(value ?? "")
              .replaceAll("&", "&amp;")
              .replaceAll("<", "&lt;")
              .replaceAll(">", "&gt;")
              .replaceAll('"', "&quot;")
              .replaceAll("'", "&#039;");
          }

          function formatMarkdown(value) {
            const escaped = escapeHtml(value);
            return escaped
              .replace(/^### (.*)$/gm, "<h3>$1</h3>")
              .replace(/^## (.*)$/gm, "<h3>$1</h3>")
              .replace(/^# (.*)$/gm, "<h3>$1</h3>")
              .replace(/\\*\\*(.*?)\\*\\*/g, "<strong>$1</strong>")
              .split(/\\n{2,}/)
              .map(block => {
                if (block.startsWith("<h3>")) return block;
                return `<p>${block.replaceAll("\\n", "<br>")}</p>`;
              })
              .join("");
          }

          function shortText(value, max = 360) {
            const text = String(value ?? "").trim();
            return text.length > max ? `${text.slice(0, max)}...` : text;
          }

          function deliveryMessage(delivery) {
            if (!delivery) return "No delivery details returned.";
            if (delivery.mode === "outbox") {
              return `Email saved to local outbox: ${delivery.location}`;
            }
            return `Email ${delivery.status} through SMTP.`;
          }

          function renderResult(data) {
            const sources = data.rag?.sources ?? [];
            const rawJson = escapeHtml(JSON.stringify(data, null, 2));
            resultView.className = "results";
            resultView.innerHTML = `
              <div class="panel">
                <div class="panel-body">
                  <div class="summary-grid">
                    <div class="metric">
                      <span>LLM</span>
                      <strong>${data.rag?.used_live_llm ? "Gemini live" : "Local fallback"}</strong>
                    </div>
                    <div class="metric">
                      <span>Email mode</span>
                      <strong>${escapeHtml(data.email?.delivery?.mode ?? "unknown")}</strong>
                    </div>
                    <div class="metric">
                      <span>Sources</span>
                      <strong>${sources.length} retrieved</strong>
                    </div>
                  </div>
                </div>
              </div>

              <div class="agent-card">
                <div class="agent-head">
                  <h3>RAG Agent</h3>
                  <span class="agent-tag">Researcher</span>
                </div>
                <div class="agent-content">${formatMarkdown(data.rag?.answer ?? "")}</div>
              </div>

              <div class="agent-card">
                <div class="agent-head">
                  <h3>Content Agent</h3>
                  <span class="agent-tag">${escapeHtml(data.content?.content_type ?? "content")}</span>
                </div>
                <div class="agent-content">${formatMarkdown(data.content?.content ?? "")}</div>
              </div>

              <div class="agent-card">
                <div class="agent-head">
                  <h3>Email Agent</h3>
                  <span class="agent-tag">${escapeHtml(data.email?.delivery?.status ?? "prepared")}</span>
                </div>
                <div class="agent-content">
                  <div class="email-preview">
                    <div class="email-subject">Subject: ${escapeHtml(data.email?.subject ?? "")}</div>
                    <div class="email-body">${escapeHtml(data.email?.body ?? "")}</div>
                  </div>
                  <p class="notice ${data.email?.delivery?.status ? "success" : ""}" style="margin-top: 12px;">
                    ${escapeHtml(deliveryMessage(data.email?.delivery))}
                  </p>
                </div>
              </div>

              <div class="agent-card">
                <div class="agent-head">
                  <h3>Retrieved Sources</h3>
                  <span class="agent-tag">${sources.length}</span>
                </div>
                <div class="agent-content sources">
                  ${sources.length ? sources.map(source => `
                    <div class="source">
                      <div class="source-top">
                        <span>${escapeHtml(source.source)}</span>
                        <span>Score ${Number(source.score ?? 0).toFixed(3)}</span>
                      </div>
                      <p>${escapeHtml(shortText(source.content))}</p>
                    </div>
                  `).join("") : "<p>No sources returned.</p>"}
                </div>
              </div>

              <div class="agent-card">
                <div class="agent-head">
                  <h3>Raw API Response</h3>
                  <button class="raw-toggle" onclick="toggleRaw()">Show JSON</button>
                </div>
                <div class="agent-content">
                  <pre id="rawJson">${rawJson}</pre>
                </div>
              </div>
            `;
          }

          function renderError(message) {
            resultView.className = "panel";
            resultView.innerHTML = `<div class="panel-body"><p class="notice">${escapeHtml(message)}</p></div>`;
          }

          function toggleRaw() {
            document.getElementById("rawJson")?.classList.toggle("visible");
          }

          async function loadHealth() {
            try {
              const res = await fetch("/health");
              const health = await res.json();
              const status = document.getElementById("systemStatus");
              const mode = health.email_delivery_mode === "smtp" ? "SMTP" : "Outbox";
              status.innerHTML = `<span class="dot" style="background:${health.gemini_configured ? "#0f7a4f" : "#a16207"}"></span>${health.gemini_configured ? "Gemini ready" : "Gemini key missing"} · ${mode} email`;
            } catch {
              document.getElementById("systemStatus").textContent = "System unavailable";
            }
          }

          async function runPipeline() {
            runButton.disabled = true;
            runButton.textContent = "Running...";
            const payload = {
              query: document.getElementById("query").value,
              recipient: document.getElementById("recipient").value,
              content_type: document.getElementById("contentType").value
            };
            try {
              const res = await fetch("/pipeline", {
                method: "POST",
                headers: {"Content-Type": "application/json"},
                body: JSON.stringify(payload)
              });
              const data = await res.json();
              if (!res.ok) {
                renderError(data.detail ?? "Pipeline request failed.");
                return;
              }
              renderResult(data);
            } catch (error) {
              renderError(error.message ?? "Pipeline request failed.");
            } finally {
              runButton.disabled = false;
              runButton.textContent = "Run Full Pipeline";
            }
          }

          async function uploadFile() {
            const input = document.getElementById("file");
            const uploadResult = document.getElementById("uploadResult");
            if (!input.files.length) {
              uploadResult.innerHTML = `<p class="notice">Choose a document first.</p>`;
              return;
            }
            const data = new FormData();
            data.append("file", input.files[0]);
            const res = await fetch("/documents/upload", { method: "POST", body: data });
            const response = await res.json();
            uploadResult.innerHTML = res.ok
              ? `<p class="notice success">Uploaded ${escapeHtml(response.filename)} and refreshed the knowledge base.</p>`
              : `<p class="notice">${escapeHtml(response.detail ?? "Upload failed.")}</p>`;
          }

          loadHealth();
        </script>
      </body>
    </html>
    """


@app.get("/health")
def health() -> dict:
    settings = get_settings()
    return {
        "status": "ok",
        "gemini_configured": settings.has_gemini_key,
        "email_delivery_mode": settings.email_delivery_mode,
    }


@app.post("/rag")
def rag(request: RagRequest) -> dict:
    return pipeline.run_rag(request.query)


@app.post("/content")
def content(request: ContentRequest) -> dict:
    return pipeline.run_content(request.factual_summary, request.content_type)


@app.post("/email")
def email(request: EmailRequest) -> dict:
    return pipeline.run_email(request.content, str(request.recipient))


@app.post("/pipeline")
def run_pipeline(request: PipelineRequest) -> dict:
    return dict(
        pipeline.run_pipeline(
            query=request.query,
            recipient=str(request.recipient),
            content_type=request.content_type,
        )
    )


@app.post("/documents/upload")
async def upload_document(file: UploadFile = File(...)) -> dict:
    settings = get_settings()
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type. Use one of: {sorted(SUPPORTED_EXTENSIONS)}",
        )

    destination = settings.knowledge_dir / Path(file.filename or f"upload{suffix}").name
    destination.write_bytes(await file.read())
    pipeline.refresh_knowledge_base()
    return {"status": "uploaded", "filename": destination.name}

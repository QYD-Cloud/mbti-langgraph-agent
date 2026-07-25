import os
import asyncio
import re
from typing import List, Dict

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel
import aiohttp

from langgraph_agents import langgraph_app, ConversationState, LOCAL_AVAILABLE

app = FastAPI()

# 内嵌完整前端 HTML（与之前相同，略作调整以展示KG信息）
HTML_PAGE = """
<!DOCTYPE html>
<html>
<head>
    <title>MBTI人格感知对话系统 (LangGraph)</title>
    <meta charset="utf-8">
    <link href="https://cdn.jsdelivr.net/npm/bootstrap@5.1.3/dist/css/bootstrap.min.css" rel="stylesheet">
    <script src="https://cdn.plot.ly/plotly-3.0.1.min.js"></script>
    <style>
        body { background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif; }
        .chat-container { max-width: 1300px; margin: 20px auto; }
        .card { border-radius: 20px; box-shadow: 0 10px 30px rgba(0,0,0,0.2); margin-bottom: 20px; border: none; }
        .card-header { background: #2c3e50; color: white; border-radius: 20px 20px 0 0 !important; padding: 15px 20px; }
        .btn-primary { background: #667eea; border: none; border-radius: 30px; padding: 8px 24px; }
        .btn-primary:hover { background: #5a67d8; transform: scale(1.02); transition: 0.2s; }
        .reply-box { background: #f8f9fa; border-left: 4px solid #667eea; margin-bottom: 12px; padding: 12px 15px; border-radius: 15px; cursor: pointer; transition: 0.2s; }
        .reply-box:hover { background: #e9ecef; transform: translateX(5px); }
        .history-item { margin-bottom: 12px; padding: 12px; border-radius: 15px; }
        .history-other { background: #e3f2fd; border-left: 4px solid #2196f3; }
        .history-me { background: #e8f5e9; border-left: 4px solid #4caf50; }
        .strategy-trace { background: #fff3e0; padding: 10px; border-radius: 12px; font-size: 0.85rem; border-left: 3px solid #ff9800; margin-top: 10px; }
        .cp-badge { background: #ff4081; color: white; font-size: 0.7rem; padding: 3px 10px; border-radius: 30px; margin-left: 10px; display: inline-block; }
        .radar-container { min-height: 260px; }
        .switch { position: relative; display: inline-block; width: 60px; height: 30px; margin-left: 15px; }
        .switch input { opacity: 0; width: 0; height: 0; }
        .slider { position: absolute; cursor: pointer; top: 0; left: 0; right: 0; bottom: 0; background-color: #ccc; transition: .4s; border-radius: 30px; }
        .slider:before { position: absolute; content: ""; height: 22px; width: 22px; left: 4px; bottom: 4px; background-color: white; transition: .4s; border-radius: 50%; }
        input:checked + .slider { background-color: #667eea; }
        input:checked + .slider:before { transform: translateX(30px); }
        .model-label { margin-left: 8px; font-size: 14px; vertical-align: middle; font-weight: 500; }
        .confidence-progress { height: 6px; border-radius: 3px; margin-top: 8px; }
        .interest-bar { background: #e2e8f0; border-radius: 10px; height: 8px; margin: 12px 0; }
        .interest-fill { background: #48bb78; border-radius: 10px; height: 8px; width: 0%; }
        .tag { display: inline-block; padding: 5px 14px; border-radius: 30px; font-size: 12px; margin-right: 8px; font-weight: 500; }
        .mbti-tag { background: #667eea; color: white; }
        .confidence-tag { background: #9b59b6; color: white; }
        .emotion-tag { background: #f6ad55; color: white; }
        .attitude-tag { background: #48bb78; color: white; }
        .topic-tag { background: #edf2f7; padding: 6px 15px; border-radius: 30px; display: inline-block; margin: 5px; cursor: pointer; transition: 0.2s; }
        .topic-tag:hover { background: #cbd5e0; transform: scale(1.02); }
        textarea { border-radius: 20px !important; }
        .vote-bar { background: #e2e8f0; border-radius: 5px; height: 6px; margin: 10px 0; }
        .vote-fill { background: #9b59b6; border-radius: 5px; height: 6px; width: 0%; }
    </style>
</head>
<body>
<div class="container chat-container">
    <div class="card">
        <div class="card-header d-flex justify-content-between align-items-center">
            <h3 class="mb-0">🧠 MBTI人格感知对话系统 (LangGraph Multi-Agent)</h3>
            <div><span class="text-white">混合RAG · 意图识别 · 投票机制</span></div>
        </div>
        <div class="card-body">
            <div class="row">
                <div class="col-md-7">
                    <div class="mb-3">
                        <label class="form-label fw-bold">👤 对方说的话</label>
                        <textarea id="inputText" class="form-control" rows="3" placeholder="输入对方说的话..."></textarea>
                        <div class="mt-3 d-flex justify-content-between align-items-center flex-wrap">
                            <div>
                                <button onclick="analyze()" class="btn btn-primary me-2">✨ 智能分析</button>
                                <button onclick="clearChat()" class="btn btn-secondary">🗑️ 清空历史</button>
                            </div>
                            <div class="d-flex align-items-center mt-2 mt-sm-0">
                                <span class="me-2">我的MBTI：</span>
                                <select id="userMbtiSelect" class="form-select" style="width:150px;">
                                    <option value="UNKNOWN">未选择</option>
                                    <option>INTJ</option><option>INTP</option><option>ENTJ</option><option>ENTP</option>
                                    <option>INFJ</option><option>INFP</option><option>ENFJ</option><option>ENFP</option>
                                    <option>ISTJ</option><option>ISFJ</option><option>ESTJ</option><option>ESFJ</option>
                                    <option>ISTP</option><option>ISFP</option><option>ESTP</option><option>ESFP</option>
                                </select>
                                """ + ("""
                                <div class="ms-3 d-flex align-items-center">
                                    <span class="model-label">AI引擎：</span>
                                    <label class="switch">
                                        <input type="checkbox" id="localModelSwitch">
                                        <span class="slider"></span>
                                    </label>
                                    <span class="model-label" id="modelLabel">大模型API</span>
                                </div>
                                """ if LOCAL_AVAILABLE else "") + """
                            </div>
                        </div>
                    </div>
                    <div id="resultArea" style="display:none;" class="mt-4">
                        <div class="card">
                            <div class="card-body">
                                <h5>📊 分析结果</h5>
                                <div>
                                    <span class="tag mbti-tag" id="mbtiTag">--</span>
                                    <span class="tag confidence-tag" id="confidenceTag">--</span>
                                    <span class="tag emotion-tag" id="emotionTag">--</span>
                                    <span class="tag attitude-tag" id="attitudeTag">--</span>
                                    <span id="cpBadge"></span>
                                </div>
                                <div class="progress confidence-progress"><div id="confidenceBar" class="progress-bar bg-info" style="width:0%"></div></div>
                                <div class="interest-bar"><div id="interestFill" class="interest-fill"></div></div>
                                <div class="vote-bar"><div id="voteFill" class="vote-fill"></div></div>
                                <div class="mt-2"><strong>📖 沟通策略</strong><br><span id="strategyText"></span></div>
                                <div id="strategyTrace" class="strategy-trace"><strong>🔍 策略溯源</strong><br><span id="traceContent"></span></div>
                                <div id="radarDiv" class="radar-container mt-3"></div>
                                <div id="profileDiv" class="mt-3 p-3 bg-light rounded"><strong>📖 类型介绍</strong><br><span id="profileText"></span></div>
                                <div id="kgDiv" class="mt-3 p-3 bg-light rounded" style="display:none;">
                                    <strong>📚 知识图谱</strong><br>
                                    <span id="kgSimilar"></span>
                                </div>
                                <hr>
                                <h6>💭 选择回复（点击自动填入）</h6>
                                <div id="repliesDiv"></div>
                            </div>
                        </div>
                    </div>
                </div>
                <div class="col-md-5">
                    <div class="card">
                        <div class="card-header">📜 对话历史</div>
                        <div class="card-body" style="max-height: 550px; overflow-y: auto;" id="historyContainer">
                            <div style="color: #a0aec0;">暂无对话</div>
                        </div>
                    </div>
                </div>
            </div>
        </div>
    </div>
</div>

<script>
    let conversationHistory = [];
    """ + ("""
    const localSwitch = document.getElementById('localModelSwitch');
    const modelLabel = document.getElementById('modelLabel');
    localSwitch.addEventListener('change', function() {
        modelLabel.innerText = this.checked ? '本地微调模型' : '大模型API';
    });
    """ if LOCAL_AVAILABLE else "") + """

    async function analyze() {
        const text = document.getElementById('inputText').value;
        if (!text) { alert('请输入对方说的话'); return; }
        const userMbti = document.getElementById('userMbtiSelect').value;
        const useLocal = """ + ("document.getElementById('localModelSwitch').checked" if LOCAL_AVAILABLE else "false") + """;
        document.getElementById('resultArea').style.display = 'block';
        document.getElementById('repliesDiv').innerHTML = '<div class="text-center"><div class="spinner-border text-primary" role="status"></div> 分析中...</div>';

        const response = await fetch('/analyze', {
            method: 'POST',
            headers: {'Content-Type': 'application/json'},
            body: JSON.stringify({ text: text, user_mbti: userMbti, use_local: useLocal, history: conversationHistory })
        });
        const data = await response.json();

        document.getElementById('mbtiTag').innerHTML = `🧠 ${data.mbti}`;
        document.getElementById('confidenceTag').innerHTML = `🎯 ${data.confidence}%`;
        document.getElementById('emotionTag').innerHTML = `😊 ${data.emotion}`;
        document.getElementById('attitudeTag').innerHTML = `💭 ${data.attitude}`;
        document.getElementById('interestFill').style.width = `${data.interest * 20}%`;
        document.getElementById('confidenceBar').style.width = data.confidence + '%';
        if (data.total_votes > 0) {
            document.getElementById('voteFill').style.width = `${(data.top_votes / data.total_votes) * 100}%`;
        } else {
            document.getElementById('voteFill').style.width = '0%';
        }
        if (data.is_perfect_pair) {
            document.getElementById('cpBadge').innerHTML = '<span class="cp-badge">💘 官配CP</span>';
        } else {
            document.getElementById('cpBadge').innerHTML = '';
        }
        document.getElementById('strategyText').innerHTML = data.strategy;
        document.getElementById('traceContent').innerHTML = `依据策略："${data.strategy}" 生成以下回复`;
        const dims = data.dimensions;
        const radarData = [{
            type: 'scatterpolar',
            r: [dims.E, dims.N, dims.F, dims.P],
            theta: ['E (外向)', 'N (直觉)', 'F (情感)', 'P (感知)'],
            fill: 'toself',
            name: data.mbti
        }];
        const layout = { polar: { radialaxis: { range: [0, 100] } }, margin: { l: 40, r: 40, t: 20, b: 20 } };
        Plotly.newPlot('radarDiv', radarData, layout, {responsive: true});
        const p = data.profile;
        let profileHtml = `<strong>${p.nickname}</strong><br>✨ ${p.traits}<br>👍 喜欢：${p.likes}<br>👎 不喜欢：${p.dislikes}<br>`;
        if (p.perfect_pairs && p.perfect_pairs.length) {
            profileHtml += `💘 最佳CP：${p.perfect_pairs.join(', ')}`;
        }
        document.getElementById('profileText').innerHTML = profileHtml;
        if (data.kg_info && data.kg_info.similar_types && data.kg_info.similar_types.length > 0) {
            document.getElementById('kgDiv').style.display = 'block';
            document.getElementById('kgSimilar').innerHTML = `相似人格：${data.kg_info.similar_types.join(', ')}（共享相同沟通策略）`;
        } else {
            document.getElementById('kgDiv').style.display = 'none';
        }
        let repliesHtml = '';
        const cpHtml = data.cp_style ? `<span class="cp-badge ms-2">💘 CP风格：${data.cp_style}</span>` : '';
        if (data.reply1) repliesHtml += `<div class="reply-box" onclick="useReply('${escapeHtml(data.reply1)}')"><span class="badge bg-warning me-2">🏆 最佳</span> ${escapeHtml(data.reply1)}${cpHtml}</div>`;
        if (data.reply2) repliesHtml += `<div class="reply-box" onclick="useReply('${escapeHtml(data.reply2)}')"><span class="badge bg-secondary me-2">⭐ 备选</span> ${escapeHtml(data.reply2)}${cpHtml}</div>`;
        if (data.reply3) repliesHtml += `<div class="reply-box" onclick="useReply('${escapeHtml(data.reply3)}')"><span class="badge bg-info me-2">🔍 探索</span> ${escapeHtml(data.reply3)}${cpHtml}</div>`;
        document.getElementById('repliesDiv').innerHTML = repliesHtml;
    }

    function useReply(reply) {
        document.getElementById('inputText').value = reply;
        analyze();
    }

    function clearChat() {
        if (confirm('清空历史将删除所有对话记录，确定吗？')) {
            conversationHistory = [];
            updateHistoryDisplay();
            document.getElementById('resultArea').style.display = 'none';
            document.getElementById('inputText').value = '';
            fetch('/reset', { method: 'POST' });
        }
    }

    function updateHistoryDisplay() {
        const container = document.getElementById('historyContainer');
        if (conversationHistory.length === 0) { container.innerHTML = '<div style="color: #a0aec0;">暂无对话</div>'; return; }
        let html = '';
        for (let h of conversationHistory) {
            const roleClass = h.role === '对方' ? 'history-other' : 'history-me';
            html += `<div class="history-item ${roleClass}">
                        <div><strong>${h.role === '对方' ? '👤 对方' : '🤖 我'}</strong>：${escapeHtml(h.user)}</div>
                        <div class="mt-1 text-muted small">💬 回复：${escapeHtml(h.assistant)}</div>
                        <div class="small text-secondary">${h.mbti} | ${h.emotion}</div>
                    </div>`;
        }
        container.innerHTML = html;
    }

    function escapeHtml(str) {
        if (!str) return '';
        return str.replace(/[&<>]/g, function(m) {
            if (m === '&') return '&amp;';
            if (m === '<') return '&lt;';
            if (m === '>') return '&gt;';
            return m;
        });
    }

    window.onload = function() {
        updateHistoryDisplay();
    }
</script>
</body>
</html>
"""

class AnalyzeRequest(BaseModel):
    text: str
    user_mbti: str = "UNKNOWN"
    use_local: bool = False
    history: List[Dict[str, str]] = []

# 异步 LLM 调用
async def call_llm_async(messages, temperature=0.7, max_tokens=500):
    async with aiohttp.ClientSession() as session:
        headers = {"Authorization": f"Bearer sk-omwbpjwrebjfgnsmwuudromldahzoedbrsblhkqufdpoxvje",
                   "Content-Type": "application/json"}
        data = {"model": "Qwen/Qwen2.5-7B-Instruct", "messages": messages,
                "temperature": temperature, "max_tokens": max_tokens}
        try:
            async with session.post("https://api.siliconflow.cn/v1/chat/completions",
                                    headers=headers, json=data, timeout=60) as resp:
                result = await resp.json()
                if 'choices' in result and len(result['choices']) > 0:
                    return result["choices"][0]["message"]["content"].strip()
                return "ERROR"
        except Exception as e:
            print(f"LLM异步调用失败: {e}")
            return "ERROR"

async def pre_analyze(text, history):
    # 并行获取情绪、态度、兴趣
    recent2 = "\n".join([f"{h['role']}：{h['user']}" for h in history[-2:]]) if history else ""
    recent3 = "\n".join([f"{h['role']}：{h['user']}" for h in history[-3:]]) if history else ""

    tasks = []
    tasks.append(call_llm_async([{"role": "user", "content": f"分析情绪：{recent2}\n对方说：{text}\n只输出一个词：积极/消极/中性/兴奋/疲惫/无奈"}], 0.3, 10))
    tasks.append(call_llm_async([{"role": "user", "content": f"分析态度：{recent2}\n对方说：{text}\n只输出一个词：热情/冷漠/开放/犹豫/调侃"}], 0.3, 10))
    tasks.append(call_llm_async([{"role": "user", "content": f"判断兴趣度1-5：{recent3}\n对方说：{text}\n只输出数字"}], 0.3, 5))

    results = await asyncio.gather(*tasks, return_exceptions=True)

    emotion = "中性"
    attitude = "开放"
    interest = 3

    if not isinstance(results[0], Exception):
        for e in ["积极", "消极", "中性", "兴奋", "疲惫", "无奈"]:
            if e in results[0]: emotion = e; break
    if not isinstance(results[1], Exception):
        for a in ["热情", "冷漠", "开放", "犹豫", "调侃"]:
            if a in results[1]: attitude = a; break
    if not isinstance(results[2], Exception):
        try:
            interest = int(re.search(r'\d', results[2]).group())
            interest = min(max(interest, 1), 5)
        except:
            pass
    return emotion, attitude, interest

@app.get("/", response_class=HTMLResponse)
async def index():
    return HTML_PAGE

@app.post("/analyze")
async def analyze(req: AnalyzeRequest):
    thread_id = "default_user"
    config = {"configurable": {"thread_id": thread_id}}

    # 并行预分析情绪、态度、兴趣（大幅缩短响应时间）
    emotion, attitude, interest = await pre_analyze(req.text, req.history)

    initial_state: ConversationState = {
        "user_text": req.text,
        "user_mbti": req.user_mbti,
        "use_local_model": req.use_local and LOCAL_AVAILABLE,
        "history": req.history,
        "intent": "analysis",
        "pre_analyzed": True,
        "current_mbti": "UNKNOWN",
        "final_mbti": "UNKNOWN",
        "confidence": 0,
        "votes": {},
        "total_votes": 0,
        "top_votes": 0,
        "emotion": emotion,
        "attitude": attitude,
        "interest": interest,
        "strategy_text": "",
        "transfer_topics": [],
        "deepen_hint": "",
        "replies": {},
        "profile": {},
        "dimensions": {},
        "is_perfect_pair": False,
        "cp_style": "",
        "kg_info": None,
        "agent_trace": [],
        "error": ""
    }

    try:
        result = langgraph_app.invoke(initial_state, config)
        return {
            "mbti": result.get("final_mbti", "UNKNOWN"),
            "confidence": result.get("confidence", 0),
            "emotion": result.get("emotion", "中性"),
            "attitude": result.get("attitude", "开放"),
            "interest": result.get("interest", 3),
            "strategy": result.get("strategy_text", ""),
            "transfer_topics": result.get("transfer_topics", []),
            "deepen_hint": result.get("deepen_hint", ""),
            "reply1": result.get("replies", {}).get("reply1", ""),
            "reply2": result.get("replies", {}).get("reply2", ""),
            "reply3": result.get("replies", {}).get("reply3", ""),
            "profile": result.get("profile", {}),
            "dimensions": result.get("dimensions", {}),
            "is_perfect_pair": result.get("is_perfect_pair", False),
            "total_votes": result.get("total_votes", 0),
            "top_votes": result.get("top_votes", 0),
            "cp_style": result.get("cp_style", ""),
            "kg_info": result.get("kg_info"),
            "agent_trace": result.get("agent_trace", [])
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/reset")
async def reset():
    return JSONResponse({"success": True})

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)
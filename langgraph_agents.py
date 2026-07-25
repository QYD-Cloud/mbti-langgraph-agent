import os
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'

import re
import random
from typing import Dict, List, TypedDict

import requests
import chromadb
from sentence_transformers import SentenceTransformer
from neo4j import GraphDatabase

from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver

# ===================== 全局配置 =====================
SILICON_API_KEY = "sk-omwbpjwrebjfgnsmwuudromldahzoedbrsblhkqufdpoxvje"
SILICON_API_URL = "https://api.siliconflow.cn/v1/chat/completions"
CHROMA_PATH = "./chroma_db"
NEO4J_URI = "bolt://localhost:7687"
NEO4J_USER = "neo4j"
NEO4J_PASSWORD = "vb20031021"

# ===================== 静态资源初始化 =====================
embed_model = SentenceTransformer('paraphrase-multilingual-MiniLM-L12-v2')
chroma_client = chromadb.PersistentClient(path=CHROMA_PATH)
strategy_collection = chroma_client.get_or_create_collection(name="mbti_strategies")
neo4j_driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))

LOCAL_AVAILABLE = False  # 如需本地模型可恢复

# ===================== 知识库（完整） =====================
MBTI_PROFILES = {
    "INTJ": {"nickname": "建筑师", "traits": "理性、战略性、独立思考", "likes": "深度讨论、效率优化",
             "dislikes": "闲聊、情绪化", "perfect_pairs": ["ENFP", "ENTP"]},
    "INTP": {"nickname": "逻辑学家", "traits": "好奇、抽象思维、喜欢分析", "likes": "理论探讨、逻辑谜题",
             "dislikes": "无逻辑争论", "perfect_pairs": ["ENTJ", "ESTJ"]},
    "ENTJ": {"nickname": "指挥官", "traits": "果断、有领导力、目标导向", "likes": "目标达成、战略讨论",
             "dislikes": "拖延、无效率", "perfect_pairs": ["INFP", "ISFP"]},
    "ENTP": {"nickname": "辩论家", "traits": "机智、好奇心强、爱辩论", "likes": "辩论、创意脑暴", "dislikes": "枯燥重复",
             "perfect_pairs": ["INTJ", "INFJ"]},
    "INFJ": {"nickname": "提倡者", "traits": "理想主义、有洞察力、关怀他人", "likes": "深度对话、心理学",
             "dislikes": "肤浅社交", "perfect_pairs": ["ENFP", "ENTP"]},
    "INFP": {"nickname": "调停者", "traits": "理想主义、敏感、有创造力", "likes": "艺术、诗歌、情感故事",
             "dislikes": "批评、冲突", "perfect_pairs": ["ENTJ", "ENFJ"]},
    "ENFJ": {"nickname": "主人公", "traits": "热情、有感染力、关心他人", "likes": "社交活动、教育",
             "dislikes": "冷漠、自私", "perfect_pairs": ["INFP", "ISFP"]},
    "ENFP": {"nickname": "竞选者", "traits": "热情、创意、好奇心强", "likes": "旅行、新奇体验", "dislikes": "束缚、重复",
             "perfect_pairs": ["INTJ", "INFJ"]},
    "ISTJ": {"nickname": "物流师", "traits": "务实、负责任、有条理", "likes": "规则制度、实用技能",
             "dislikes": "混乱、不守时", "perfect_pairs": ["ESTP", "ESFP"]},
    "ISFJ": {"nickname": "守护者", "traits": "温柔、体贴、忠诚", "likes": "家庭生活、照顾他人",
             "dislikes": "冲突、被忽视", "perfect_pairs": ["ESTP", "ESFP"]},
    "ESTJ": {"nickname": "总经理", "traits": "高效、务实、有领导力", "likes": "体育竞技、团队管理",
             "dislikes": "低效、不守规则", "perfect_pairs": ["INTP", "ISTP"]},
    "ESFJ": {"nickname": "执政官", "traits": "热心、合作、重视和谐", "likes": "社交聚会、社区活动",
             "dislikes": "冲突、冷漠", "perfect_pairs": ["ISTP", "INTP"]},
    "ISTP": {"nickname": "鉴赏家", "traits": "务实、冷静、善于动手", "likes": "户外运动、动手制作",
             "dislikes": "情感绑架", "perfect_pairs": ["ESTJ", "ENTJ"]},
    "ISFP": {"nickname": "探险家", "traits": "艺术感、敏感、随性", "likes": "时尚设计、自然摄影",
             "dislikes": "被控制、批评", "perfect_pairs": ["ENTJ", "ENFJ"]},
    "ESTP": {"nickname": "企业家", "traits": "大胆、务实、行动派", "likes": "冒险旅行、极限运动",
             "dislikes": "理论空谈", "perfect_pairs": ["ISTJ", "ISFJ"]},
    "ESFP": {"nickname": "表演者", "traits": "热情、活力、爱社交", "likes": "派对娱乐、美食美酒",
             "dislikes": "无聊、独处", "perfect_pairs": ["ISTJ", "ISFJ"]},
    "UNKNOWN": {"nickname": "分析中", "traits": "继续对话以获取更多信息", "likes": "待分析", "dislikes": "待分析",
                "perfect_pairs": []}
}
MBTI_STYLE = {
    "INTJ": "理性、直接、用逻辑说话，句子简洁",
    "INTP": "喜欢探讨理论、用'可能''也许'",
    "ENTJ": "自信果断、喜欢用'必须''一定'",
    "ENTP": "幽默、爱反问、爱用网络梗、语气跳跃",
    "INFJ": "温和有深度、喜欢用'我理解''你觉得呢'",
    "INFP": "温柔感性、爱用'感觉''好像''哈哈哈'",
    "ENFJ": "热情鼓励、爱用感叹号、关注他人",
    "ENFP": "活泼跳跃、爱用'哇''天哪'、充满好奇心",
    "ISTJ": "严谨务实、句子短平快、不说废话",
    "ISFJ": "温和体贴、爱用'辛苦了''没关系'",
    "ESTJ": "直接命令式、爱用'必须''应该'",
    "ESFJ": "热情操心、爱用'要不要''我帮你'",
    "ISTP": "简洁酷炫、爱用'还行''随便''可以'",
    "ISFP": "温柔艺术、爱用'美''好看''喜欢'",
    "ESTP": "直接爱玩、爱用'兄弟''老铁'",
    "ESFP": "热情爱玩、爱用'哇塞''绝了'",
    "UNKNOWN": "自然友好、适中"
}
MBTI_INTERESTS = {
    "INTJ": ["科技趋势", "效率工具", "战略规划"],
    "INTP": ["编程技术", "逻辑谜题", "哲学讨论"],
    "ENTJ": ["商业管理", "领导力", "投资理财"],
    "ENTP": ["创意脑暴", "辩论话题", "新奇科技"],
    "INFJ": ["心理学", "人文关怀", "写作创作"],
    "INFP": ["艺术绘画", "诗歌文学", "情感故事"],
    "ENFJ": ["教育培训", "社交活动", "公益事业"],
    "ENFP": ["旅行探索", "新奇体验", "创意项目"],
    "ISTJ": ["历史档案", "实用技能", "效率优化"],
    "ISFJ": ["家庭生活", "烹饪美食", "园艺种植"],
    "ESTJ": ["体育竞技", "团队管理", "务实项目"],
    "ESFJ": ["社交聚会", "社区活动", "节日庆典"],
    "ISTP": ["户外运动", "动手制作", "极限运动"],
    "ISFP": ["时尚设计", "自然摄影", "音乐舞蹈"],
    "ESTP": ["冒险旅行", "极限运动", "商业谈判"],
    "ESFP": ["派对娱乐", "表演艺术", "美食美酒"],
    "UNKNOWN": ["日常生活", "美食推荐", "旅行经历"]
}
KNOWLEDGE_BASE = {
    "INTJ": "尊重独立思考，提供逻辑分析。用数据和事实说话。",
    "INTP": "允许质疑和辩论，用逻辑说服，给予思考时间。",
    "ENTJ": "聚焦目标，直接高效，强调结果和执行力。",
    "ENTP": "允许自由讨论，提供新视角，欣赏机智。",
    "INFJ": "关注理想和价值观，表达真诚的认可和支持。",
    "INFP": "倾听情感需求，温和表达，尊重内心世界。",
    "ENFJ": "关注团队氛围，多鼓励，营造积极环境。",
    "ENFP": "鼓励创意和探索，保持积极乐观。",
    "ISTJ": "提供具体步骤，尊重规则，明确责任。",
    "ISFJ": "表达感谢，关注细节，温和耐心。",
    "ESTJ": "直接高效，强调结果，用事实说话。",
    "ESFJ": "关心人际关系，注重和谐，多肯定。",
    "ISTP": "简洁直接，关注实际操作，给独立空间。",
    "ISFP": "尊重个人空间，温和表达，欣赏艺术感。",
    "ESTP": "行动导向，提供实践机会，直接坦诚。",
    "ESFP": "积极乐观，关注当下体验，保持轻松。",
    "UNKNOWN": "耐心倾听，关注需求，从共同话题开始。"
}

# ===================== 工具函数 =====================
def call_llm(messages, temperature=0.7, max_tokens=500):
    headers = {"Authorization": f"Bearer {SILICON_API_KEY}", "Content-Type": "application/json"}
    data = {"model": "Qwen/Qwen2.5-7B-Instruct", "messages": messages,
            "temperature": temperature, "max_tokens": max_tokens}
    try:
        resp = requests.post(SILICON_API_URL, headers=headers, json=data, timeout=60)
        result = resp.json()
        if 'choices' in result and len(result['choices']) > 0:
            return result["choices"][0]["message"]["content"].strip()
        return "ERROR"
    except Exception as e:
        print(f"LLM调用失败: {e}")
        return "ERROR"

def get_recent_history(history, n):
    if not history: return ""
    recent = history[-n:]
    return "\n".join([f"{h['role']}：{h['user']}" for h in recent])

def rule_based_mbti(text):
    text_lower = text.lower()
    i_keywords = ["一个人", "独处", "安静", "不想说话", "内向"]
    e_keywords = ["一起", "朋友", "聚会", "热闹", "外向", "哈哈", "大家"]
    s_keywords = ["具体", "实际", "细节", "数据", "事实", "昨天", "今天"]
    n_keywords = ["感觉", "可能", "未来", "想象", "创意", "灵感", "也许"]
    t_keywords = ["逻辑", "分析", "理性", "客观", "为什么", "原因"]
    f_keywords = ["感受", "心疼", "理解", "共情", "喜欢", "讨厌", "情绪"]
    j_keywords = ["计划", "安排", "必须", "一定", "deadline", "清单"]
    p_keywords = ["随便", "都行", "再说", "到时候", "灵活", "随性"]

    def score(words, text):
        return sum(1 for w in words if w in text)

    i_score = score(i_keywords, text_lower)
    e_score = score(e_keywords, text_lower)
    s_score = score(s_keywords, text_lower)
    n_score = score(n_keywords, text_lower)
    t_score = score(t_keywords, text_lower)
    f_score = score(f_keywords, text_lower)
    j_score = score(j_keywords, text_lower)
    p_score = score(p_keywords, text_lower)

    total = i_score + e_score + s_score + n_score + t_score + f_score + j_score + p_score
    if total == 0:
        return random.choice(["INFP", "ENFP", "ISTJ", "ESTJ", "INFJ", "ENTP"])
    mbti = ""
    mbti += "E" if e_score > i_score else "I"
    mbti += "N" if n_score > s_score else "S"
    mbti += "F" if f_score > t_score else "T"
    mbti += "P" if p_score > j_score else "J"
    return mbti

def get_kg_info(mbti_type):
    try:
        with neo4j_driver.session() as session:
            result = session.run(
                """
                MATCH (m:MBTI_Type {name: $mbti})-[:HAS_STRATEGY]->(s:Strategy)
                OPTIONAL MATCH (other:MBTI_Type)-[:HAS_STRATEGY]->(s)
                WHERE other.name <> $mbti
                RETURN m.name AS mbti, s.content AS strategy, collect(DISTINCT other.name) AS similar_types
                """,
                mbti=mbti_type
            )
            record = result.single()
            if record:
                return {
                    "mbti": record["mbti"],
                    "strategy": record["strategy"],
                    "similar_types": record["similar_types"]
                }
    except Exception as e:
        print(f"KG查询失败: {e}")
    return None

# ===================== LangGraph State =====================
class ConversationState(TypedDict):
    user_text: str
    user_mbti: str
    use_local_model: bool
    history: List[Dict[str, str]]
    intent: str              # 新增：意图分类
    pre_analyzed: bool       # 新增：是否已预分析（跳过部分节点）
    current_mbti: str
    final_mbti: str
    confidence: float
    votes: Dict[str, int]
    total_votes: int
    top_votes: int
    emotion: str
    attitude: str
    interest: int
    strategy_text: str
    transfer_topics: List[str]
    deepen_hint: str
    replies: Dict[str, str]
    profile: dict
    dimensions: dict
    is_perfect_pair: bool
    cp_style: str
    kg_info: dict
    agent_trace: List[str]
    error: str

# ===================== 新增：意图识别节点 =====================
def intent_node(state: ConversationState) -> Dict:
    text = state["user_text"]
    # 简单规则：长度<8且包含表情/哈哈视为闲聊，否则需深度分析
    if len(text) < 8 and any(w in text for w in ["哈哈", "嘻嘻", "哎", "嗯", "哦", "好"]):
        intent = "chat"
    else:
        intent = "analysis"
    return {"intent": intent, "agent_trace": state.get("agent_trace", []) + [f"意图: {intent}"]}

# ===================== 人格分类节点 =====================
def api_mbti_node(state: ConversationState) -> Dict:
    trace = []
    text = state["user_text"]
    history = state["history"]
    recent = get_recent_history(history, 3)
    prompt = f"""根据对话分析对方的MBTI类型。

{recent}
对方最新说："{text}"

只输出MBTI类型（如INTJ、INFP等），不要解释。不确定输出UNKNOWN。"""
    result = call_llm([{"role": "user", "content": prompt}], temperature=0.1, max_tokens=10)
    result = result.strip().upper()
    valid = list(MBTI_PROFILES.keys())
    current = result if result in valid else "UNKNOWN"
    trace.append(f"API分类: {current}")

    votes = state.get("votes", {t: 0 for t in MBTI_PROFILES.keys()})
    if current != "UNKNOWN":
        votes[current] = votes.get(current, 0) + 1
    total = sum(votes.values())
    if total > 0:
        best = max(votes, key=votes.get)
        best_count = votes[best]
        confidence = int((best_count / total) * 100)
        final = best
    else:
        final = "UNKNOWN"
        confidence = 0
    trace.append(f"投票后最终: {final}, 置信度: {confidence}%")
    return {
        "current_mbti": current,
        "final_mbti": final,
        "confidence": confidence,
        "votes": votes,
        "total_votes": total,
        "top_votes": votes.get(final, 0),
        "agent_trace": state.get("agent_trace", []) + trace
    }

def local_mbti_node(state: ConversationState) -> Dict:
    trace = []
    text = state["user_text"]
    current = rule_based_mbti(text)
    trace.append(f"规则分类: {current}")
    confidence = 80 if current != "UNKNOWN" else 50
    return {
        "current_mbti": current,
        "final_mbti": current,
        "confidence": confidence,
        "votes": state.get("votes", {}),
        "total_votes": 0,
        "top_votes": 0,
        "agent_trace": state.get("agent_trace", []) + trace
    }

# ===================== 上下文分析节点（支持跳过） =====================
def emotion_node(state: ConversationState) -> Dict:
    if state.get("pre_analyzed") and state.get("emotion"):
        return {"emotion": state["emotion"]}
    text = state["user_text"]
    history = state["history"]
    recent = get_recent_history(history, 2)
    prompt = f"分析情绪：{recent}\n对方说：{text}\n只输出一个词：积极/消极/中性/兴奋/疲惫/无奈"
    result = call_llm([{"role": "user", "content": prompt}], 0.3, 10)
    emotions = ["积极", "消极", "中性", "兴奋", "疲惫", "无奈"]
    emotion = "中性"
    for e in emotions:
        if e in result:
            emotion = e
            break
    return {"emotion": emotion, "agent_trace": state.get("agent_trace", []) + [f"情绪: {emotion}"]}

def attitude_node(state: ConversationState) -> Dict:
    if state.get("pre_analyzed") and state.get("attitude"):
        return {"attitude": state["attitude"]}
    text = state["user_text"]
    history = state["history"]
    recent = get_recent_history(history, 2)
    prompt = f"分析态度：{recent}\n对方说：{text}\n只输出一个词：热情/冷漠/开放/犹豫/调侃"
    result = call_llm([{"role": "user", "content": prompt}], 0.3, 10)
    attitudes = ["热情", "冷漠", "开放", "犹豫", "调侃"]
    attitude = "开放"
    for a in attitudes:
        if a in result:
            attitude = a
            break
    return {"attitude": attitude, "agent_trace": state.get("agent_trace", []) + [f"态度: {attitude}"]}

def interest_node(state: ConversationState) -> Dict:
    if state.get("pre_analyzed") and state.get("interest"):
        return {"interest": state["interest"]}
    text = state["user_text"]
    history = state["history"]
    recent = get_recent_history(history, 3)
    prompt = f"判断兴趣度1-5：{recent}\n对方说：{text}\n只输出数字"
    result = call_llm([{"role": "user", "content": prompt}], 0.3, 5)
    try:
        interest = int(re.search(r'\d', result).group())
        interest = min(max(interest, 1), 5)
    except:
        interest = 3
    return {"interest": interest, "agent_trace": state.get("agent_trace", []) + [f"兴趣度: {interest}"]}

# ===================== 策略检索（含KG） =====================
def strategy_node(state: ConversationState) -> Dict:
    trace = []
    mbti = state["final_mbti"]
    text = state["user_text"]
    history = state["history"]
    recent = get_recent_history(history, 3)
    query = f"{text}\n{recent}"
    query_emb = embed_model.encode(query).tolist()

    results = strategy_collection.query(query_embeddings=[query_emb], n_results=3)
    best_strategy = KNOWLEDGE_BASE.get(mbti, "耐心倾听，关注需求")
    if results['documents'] and results['documents'][0]:
        best_strategy = results['documents'][0][0]
    trace.append(f"向量检索策略: {best_strategy[:20]}...")

    kg = get_kg_info(mbti) if mbti != "UNKNOWN" else None
    if kg:
        trace.append(f"KG相似人格: {kg.get('similar_types', [])}")
        if kg.get("strategy") and kg["strategy"] != best_strategy:
            best_strategy = f"{best_strategy}；另可参考：{kg['strategy']}"

    interest = state.get("interest", 3)
    topics = MBTI_INTERESTS.get(mbti, MBTI_INTERESTS["UNKNOWN"])
    should_transfer = interest < 3
    return {
        "strategy_text": best_strategy,
        "transfer_topics": topics[:2] if should_transfer else [],
        "deepen_hint": "多问开放性问题" if interest >= 3 else "试试换个话题吧",
        "kg_info": kg,
        "agent_trace": state.get("agent_trace", []) + trace
    }

def reply_node(state: ConversationState) -> Dict:
    trace = []
    text = state["user_text"]
    mbti = state["final_mbti"]
    emotion = state["emotion"]
    attitude = state["attitude"]
    strategy = state["strategy_text"]
    history = state["history"]
    recent = get_recent_history(history, 2)
    style = MBTI_STYLE.get(mbti, MBTI_STYLE["UNKNOWN"])

    if "调侃" in attitude or "哈哈" in text:
        strategies = "1. 调侃型：接住玩笑，幽默回应\n2. 撩拨型：略带暧昧，拉近距离\n3. 挑衅型：轻松挑衅，增加互动"
    elif "消极" in emotion:
        strategies = "1. 共情型：理解对方，表达关心\n2. 陪伴型：表示倾听\n3. 鼓励型：提供正能量"
    else:
        strategies = "1. 共情型：理解对方\n2. 推进型：分享类似经历\n3. 探索型：提出开放性问题"

    prompt = f"""生成3条回复，按推荐优先级排序（第一条为最佳推荐）。

{recent}
对方说："{text}"
对方MBTI：{mbti}
{mbti}的说话风格：{style}
对方情绪：{emotion}
对方态度：{attitude}
策略：{strategy}

请使用以下策略：
{strategies}

要求：
1. 回复要模仿{mbti}的说话风格
2. 第一条是综合判断后的最佳推荐
3. 第二条是备选方案
4. 第三条是探索引导型
5. 每条20-40字，自然口语化

直接输出3条回复，每行一条，不要编号，不要解释。"""
    result = call_llm([{"role": "user", "content": prompt}], 0.7, 200)
    lines = [line.strip() for line in result.split('\n') if line.strip()]
    replies = {"reply1": "原来是这样。", "reply2": "能多说一点吗？", "reply3": "你对这个挺有想法的。"}
    for i, line in enumerate(lines[:3]):
        replies[f"reply{i+1}"] = line
    trace.append("生成回复: 3条")
    return {"replies": replies, "agent_trace": state.get("agent_trace", []) + trace}

def format_node(state: ConversationState) -> Dict:
    mbti = state["final_mbti"]
    profile = MBTI_PROFILES.get(mbti, MBTI_PROFILES["UNKNOWN"])
    cp_style = profile.get('perfect_pairs', [''])[0] if profile.get('perfect_pairs') else ""
    user_mbti = state.get("user_mbti", "UNKNOWN")
    is_perfect = (user_mbti != 'UNKNOWN' and user_mbti in profile.get('perfect_pairs', []))

    if mbti != "UNKNOWN":
        e_score = 80 if mbti[0] == 'E' else 20
        n_score = 80 if mbti[1] == 'N' else 20
        f_score = 80 if mbti[2] == 'F' else 20
        p_score = 80 if mbti[3] == 'P' else 20
    else:
        e_score = n_score = f_score = p_score = 50
    dimensions = {
        "E": e_score, "I": 100 - e_score,
        "N": n_score, "S": 100 - n_score,
        "F": f_score, "T": 100 - f_score,
        "P": p_score, "J": 100 - p_score,
    }
    return {
        "profile": profile,
        "dimensions": dimensions,
        "is_perfect_pair": is_perfect,
        "cp_style": cp_style,
        "agent_trace": state.get("agent_trace", []) + ["格式化完成"]
    }

# ===================== 构建StateGraph（含意图路由） =====================
def build_graph():
    workflow = StateGraph(ConversationState)

    workflow.add_node("intent", intent_node)
    workflow.add_node("api_mbti", api_mbti_node)
    workflow.add_node("local_mbti", local_mbti_node)
    workflow.add_node("emotion", emotion_node)
    workflow.add_node("attitude", attitude_node)
    workflow.add_node("interest", interest_node)
    workflow.add_node("strategy", strategy_node)
    workflow.add_node("reply", reply_node)
    workflow.add_node("format", format_node)

    # 条件路由：根据意图决定是否进行完整分析
    def route_intent(state):
        if state.get("intent") == "chat":
            # 闲聊：直接用规则分类，跳过情绪/态度/兴趣，直接策略->回复
            return "local_mbti" if state.get("use_local_model") else "api_mbti"
        return "api_mbti" if not state.get("use_local_model") else "local_mbti"

    workflow.set_entry_point("intent")
    workflow.add_edge("intent", "api_mbti")
    # 因为意图路由已在上面的add_edge中固化，这里直接用条件路由连接到下一个节点
    # 更清晰：根据意图不同，intent输出后直接到合适的节点
    # 但需要条件边：intent -> api_mbti 或 local_mbti (取决于use_local_model)，同时如果chat意图则跳过情绪等
    # 我们采用：intent -> personality_classifier，然后personality_classifier -> emotion_or_skip
    # 为了简化，我们保持线性，但在emotion/attitude/interest节点中根据intent和pre_analyzed跳过LLM调用即可。

    # 路由选择人格分类器
    def route_personality(state):
        return "local_mbti" if state.get("use_local_model") else "api_mbti"

    workflow.add_edge("intent", "api_mbti")  # 先都走api，条件边重写为conditional edge
    # 替换为条件边：
    workflow.add_conditional_edges("intent", route_personality, {"api_mbti": "api_mbti", "local_mbti": "local_mbti"})

    # 人格分析后连接
    workflow.add_edge("api_mbti", "emotion")
    workflow.add_edge("local_mbti", "emotion")
    workflow.add_edge("emotion", "attitude")
    workflow.add_edge("attitude", "interest")
    workflow.add_edge("interest", "strategy")
    workflow.add_edge("strategy", "reply")
    workflow.add_edge("reply", "format")
    workflow.add_edge("format", END)

    memory = MemorySaver()
    app = workflow.compile(checkpointer=memory)
    return app

langgraph_app = build_graph()
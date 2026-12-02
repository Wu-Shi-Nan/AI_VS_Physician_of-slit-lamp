"""Shared task vocabulary, model prompts and response validation."""

import json

# Chinese choices follow the source script. English values follow Figure 2E.
CHINESE_TO_ENGLISH = {
    "正常": "Normal",
    "白内障": "Cataract",
    "睑裂斑": "Pinguecula",
    "翼状胬肉": "Pterygium",
    "角膜及结膜肿物": "Corneal/conjunctival mass",
    "倒睫": "Trichiasis",
    "色素痣": "Pigmented nevus",
    "结膜炎": "Conjunctivitis",
    "角膜炎": "Keratitis",
    "结膜充血": "Conjunctival hyperemia",
    "角膜营养不良": "Corneal dystrophy",
    "角膜白斑/瘢痕": "Corneal opacity/scar",
    "结膜下出血": "Subconjunctival hemorrhage",
    "人工晶状体眼": "Pseudophakia",
    "结膜囊肿": "Conjunctival cyst",
    "晶状体脱位": "Lens dislocation",
    "眼睑肿物": "Eyelid mass",
}
LABELS = tuple(CHINESE_TO_ENGLISH.values())
FOLDER_TO_LABEL = {
    ("角膜白斑" if chinese == "角膜白斑/瘢痕" else chinese): english
    for chinese, english in CHINESE_TO_ENGLISH.items()
}
MAX_SELECTIONS = 4

# Imported annotations may use the original script's aliases or Figure 1's UI labels.
_ALIASES = {
    **CHINESE_TO_ENGLISH,
    **FOLDER_TO_LABEL,
    **{label.casefold(): label for label in LABELS},
    "无异常": "Normal", "未见明显异常": "Normal",
    "睫毛倒长": "Trichiasis",
    "睑缘肿物": "Eyelid mass", "eyelid tumor": "Eyelid mass",
    "单纯结膜充血": "Conjunctival hyperemia", "conjunctival injection": "Conjunctival hyperemia",
    "球结膜下出血": "Subconjunctival hemorrhage",
    "结膜色素痣": "Pigmented nevus",
    "角膜/结膜肿物": "Corneal/conjunctival mass",
    "corneal / conjunctival mass": "Corneal/conjunctival mass",
    "角膜瘢痕": "Corneal opacity/scar", "corneal scar": "Corneal opacity/scar",
    "corneal opacity / scar": "Corneal opacity/scar",
    "人工晶体眼": "Pseudophakia", "pseudophakia (iol)": "Pseudophakia",
    "晶体脱位": "Lens dislocation",
}


def canonical_label(value):
    """Resolve an imported label to its English manuscript name."""
    if isinstance(value, str):
        result = _ALIASES.get(value.strip().casefold())
        if result is not None:
            return result
    raise ValueError(f"Unknown finding: {value!r}")


def canonical_labels(values):
    """Validate the selection as submitted. An explicit empty list is valid."""
    if not isinstance(values, list):
        raise ValueError("selected_labels must be a JSON array")
    if len(values) > MAX_SELECTIONS:
        raise ValueError(f"Select at most {MAX_SELECTIONS} findings")
    labels = [canonical_label(value) for value in values]
    if len(set(labels)) != len(labels):
        raise ValueError("Each finding may appear only once")
    if "Normal" in labels and len(labels) != 1:
        raise ValueError("Normal must be selected alone")
    return labels


def _unique_object(pairs):
    obj = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError(f"Duplicate JSON key: {key!r}")
        obj[key] = value
    return obj


def parse_response(text):
    """Validate a raw model message and translate its label keys for export."""
    if not isinstance(text, str):
        raise ValueError("Expected a JSON object as model response text")
    obj = json.loads(text, object_pairs_hook=_unique_object)
    required = {"selected_labels", "confidence", "brief_evidence", "image_quality"}
    if not isinstance(obj, dict) or obj.keys() != required:
        raise ValueError(f"Expected response fields {sorted(required)}")
    choices = obj["selected_labels"]
    labels = canonical_labels(choices)
    if any(choice not in CHINESE_TO_ENGLISH for choice in choices):
        raise ValueError("Model selections must use the exact Chinese task labels")
    quality = obj["image_quality"]
    if quality not in ("可判读", "部分可判读", "不可判读"):
        raise ValueError("Invalid image_quality")
    for field in ("confidence", "brief_evidence"):
        if not isinstance(obj[field], dict) or obj[field].keys() != set(choices):
            raise ValueError(f"{field} must have exactly one key for each selected label")
    confidence = {}
    evidence = {}
    for chinese, english in zip(choices, labels):
        score = obj["confidence"][chinese]
        if type(score) not in (int, float) or not 0 <= score <= 1:
            raise ValueError(f"Invalid confidence for {chinese!r}")
        brief = obj["brief_evidence"][chinese]
        if not isinstance(brief, str) or not 1 <= len(brief.strip()) <= 30:
            raise ValueError(f"Evidence for {chinese!r} must be 1 to 30 characters")
        confidence[english] = score
        evidence[english] = brief.strip()
    return {"selected_labels": labels, "confidence": confidence,
            "image_quality": quality, "brief_evidence": evidence}


SYSTEM_PROMPT = f"""
你是一名眼科裂隙灯图像研究评估助手。
任务：仅根据输入的单张眼前节裂隙灯图像，识别图像中可见且证据充分的疾病、体征或晶状体状态。
这是图像研究任务，不得声称已经完成临床诊断，不得假设患者病史、症状、年龄、检查结果或治疗史。
你只能从下列 17 个标准标签中选择，不得创造其他标签：
{json.dumps(list(CHINESE_TO_ENGLISH), ensure_ascii=False)}

严格规则：
1. 选择所有有充分图像依据的表现。可多选，每张图最多选择 {MAX_SELECTIONS} 个不同标签。若超过上限，仅选择视觉证据最充分的 {MAX_SELECTIONS} 个。
2. “正常”只能单独选择。不可将“正常”与任一其他标签同时选择。
3. 如果图像质量不足、失焦、严重过曝、关键结构未显示或无法可靠判断，image_quality 必须为“不可判读”或“部分可判读”。
4. 不能仅因结膜充血而直接认定“结膜炎”。
   - 若仅能见到血管扩张/充血，优先选择“结膜充血”。
   - 只有存在更明确的炎症性结膜表现时，才选择“结膜炎”。
5. “角膜及结膜肿物”不包含“色素痣”和“结膜囊肿”。
6. “白内障”“人工晶状体眼”“晶状体脱位”通常视为晶状体主要状态。若图像不能清楚显示晶状体，不得仅凭推测选择。
7. “角膜白斑/瘢痕”可与“角膜炎”共存，但仅限图中同时有活动性炎症和陈旧性瘢痕的确切依据。
8. 不要因为标签在候选列表中就强行选择；无充分证据时不要选。
9. 所有 selected_labels 必须使用上述标准中文标签，不得使用英文、同义词或额外疾病名称。
10. 不要输出 Markdown、解释文字、代码块或任何 JSON 之外内容。

必须只输出如下单层 JSON 对象：
{{
  "selected_labels": ["标签1", "标签2"],
  "confidence": {{
    "标签1": 0.00,
    "标签2": 0.00
  }},
  "image_quality": "可判读",
  "brief_evidence": {{
    "标签1": "不超过30字的图像依据",
    "标签2": "不超过30字的图像依据"
  }}
}}
字段要求：
- selected_labels：数组，可为空，最多 {MAX_SELECTIONS} 项，不得重复。
- confidence：每个已选标签对应 0 到 1 的数值。
- image_quality：只能为“可判读”“部分可判读”“不可判读”之一。
- brief_evidence：每个已选标签给出简短图像依据。
"""

USER_PROMPT = f"""
请分析这张单眼或双眼前节裂隙灯图像。
仅根据可见图像内容，从给定 17 个标签中选择所有有充分依据的表现。每张图最多选择 {MAX_SELECTIONS} 个不同标签，“正常”只能单独选择。
请严格按规定输出 JSON。
"""

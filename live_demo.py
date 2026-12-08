"""URL examples and real-model scoring for the classroom demonstration."""

from hashlib import sha256
import json
from pathlib import Path
import re

import pandas as pd

from features import InvalidURL, extract_features


DEMO_CASES = (
    ("简短域名", "https://www.example.com", "先展示简短网址，再比较末尾有无斜杠。"),
    ("常见站点 · 百度", "https://www.baidu.com", "可替换为你熟悉的网址，观察模型的实际输出。"),
    ("常见站点 · 哔哩哔哩", "https://www.bilibili.com", "观察不同站点的输出，不为示例预设真实标签。"),
    ("IP、端口与编码", "http://192.0.2.25:8080/demo/a1b2?mode=verify%20test", "观察 IP 主机、显式端口和百分号编码。"),
    ("子域名与长参数", "https://account.security.example.com/signin/verify?session=90ab1234ef&redirect=https%3A%2F%2Fwww.example.org", "观察子域名层级、查询串长度与编码数量。"),
    ("用户信息段", "https://www.example.com@security-check.example.org/login?ref=account", "核对 @ 后面的实际主机，前面是用户信息段。"),
)


def load_real_library():
    path = Path(__file__).resolve().parent / "demo" / "real_cases.json"
    if not path.is_file():
        return {"cases": []}
    library = json.loads(path.read_text(encoding="utf-8"))
    for case in library["cases"]:
        if case["label"] not in {"phish", "benign"} or sha256(case["url"].encode()).hexdigest() != case["url_sha256"]:
            raise ValueError("真实案例文件标签或网址指纹不一致。")
    return library


def defang_url(url):
    return re.sub(r"^http", "hxxp", url, flags=re.IGNORECASE).replace(".", "[.]")


def label_comparison(label, score, threshold):
    predicted = score >= threshold
    if label == "phish":
        return "正确检出" if predicted else "漏检"
    if label == "benign":
        return "误报" if predicted else "正常放行"
    return "未提供标签"


def risk_label(score, threshold, high):
    if score >= high:
        return "高风险"
    if score >= threshold:
        return "中风险"
    return "低风险"


def score_url(url, bundle, high):
    detected = extract_features(url)
    frame = pd.DataFrame([detected.values], columns=bundle["features"], dtype="float32")
    score = float(bundle["model"].predict_proba(frame)[0, 1])
    return detected, {
        "评分": score,
        "分类阈值": float(bundle["threshold"]),
        "风险提示": risk_label(score, bundle["threshold"], high),
        "模型判定": "疑似钓鱼" if score >= bundle["threshold"] else "正常倾向",
    }


def protocol_variants(url):
    raw = url.strip()
    if raw.lower().startswith("https://"):
        authority_and_tail = raw[8:]
    elif raw.lower().startswith("http://"):
        authority_and_tail = raw[7:]
    elif raw.startswith("//"):
        authority_and_tail = raw[2:]
    else:
        authority_and_tail = raw
    return ("http://" + authority_and_tail, "https://" + authority_and_tail)


def batch_score(urls, bundle, high, known_cases=()):
    rows = []
    lookup = {case["url"]: case for case in known_cases}
    for url in urls:
        try:
            detected, result = score_url(url, bundle, high)
            case = lookup.get(url)
            truth = ({"历史标签": "钓鱼" if case["label"] == "phish" else "正常",
                      "与历史标签对照": label_comparison(case["label"], result["评分"], result["分类阈值"]),
                      "收录日期": case["collected_date"]} if case else {})
            rows.append({"网址": url, "实际主机": detected.canonical_key[1], **result, **truth, "输入提示": ""})
        except InvalidURL as error:
            rows.append({"网址": url, "实际主机": "", "评分": None,
                         "分类阈值": float(bundle["threshold"]), "风险提示": "输入无效",
                         "模型判定": "未评分", "输入提示": str(error)})
    return pd.DataFrame(rows)

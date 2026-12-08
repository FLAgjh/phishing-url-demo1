"""Local Streamlit demo for URL structure analysis."""

import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

from dataset import sha256
from features import FEATURE_LABELS, FEATURE_VERSION, InvalidURL, extract_features
from live_demo import (DEMO_CASES, batch_score, defang_url, label_comparison,
                       load_real_library, protocol_variants, score_url)


RESULTS = Path(__file__).resolve().parent / "results"
OPTIMIZATION = RESULTS / "optimization"
PROTOCOL_AUDIT = RESULTS / "protocol_audit"
REFINEMENT = RESULTS / "refinement"
DEMO_URLS = ("https://www.example.com", "http://192.0.2.25:8080/demo/a1b2?mode=verify%20test")
METRIC_LABELS = {"f1": "F1", "recall": "召回率", "precision": "精确率", "fpr": "误报率",
                 "accuracy": "准确率", "roc_auc": "ROC-AUC"}


@st.cache_resource
def load_artifacts():
    report = json.loads((RESULTS / "metrics.json").read_text(encoding="utf-8"))
    bundle = joblib.load(RESULTS / "models" / f"{report['winner']}.joblib")
    if report.get("feature_version") != FEATURE_VERSION or bundle.get("feature_version") != FEATURE_VERSION:
        raise ValueError("模型与特征提取程序版本不一致。请使用同一版项目包中的 results 目录。")
    external_path = RESULTS / "external_test.json"
    external = None
    if external_path.is_file():
        evidence = json.loads(external_path.read_text(encoding="utf-8"))
        if evidence["uci_protocol_sha256"] == sha256(RESULTS / "protocol.json"):
            external = evidence
    optimized = None
    if (OPTIMIZATION / "test.json").is_file():
        test = json.loads((OPTIMIZATION / "test.json").read_text(encoding="utf-8"))
        dev_path = OPTIMIZATION / "development.json"
        dev = json.loads(dev_path.read_text(encoding="utf-8"))
        model_path = OPTIMIZATION / "model.joblib"
        if (test["development_sha256"] != sha256(dev_path) or dev["model_sha256"] != sha256(model_path)
                or dev["baseline_hashes"]["protocol"] != sha256(RESULTS / "protocol.json")
                or dev.get("feature_version") != FEATURE_VERSION):
            raise ValueError("优化模型和实验报告版本不一致。请使用同一版项目包中的 results 目录。")
        optimized = (joblib.load(model_path), dev, test)
    audit = None
    if (PROTOCOL_AUDIT / "audit.json").is_file():
        evidence = json.loads((PROTOCOL_AUDIT / "audit.json").read_text(encoding="utf-8"))
        if (evidence["uci_results_sha256"] != sha256(RESULTS / "metrics.json")
                or evidence["transfer_results_sha256"] != sha256(OPTIMIZATION / "test.json")):
            raise ValueError("协议与分组证据与当前实验结果版本不一致。")
        audit = evidence
    refinement = None
    if (REFINEMENT / "test.json").is_file():
        dev_path = REFINEMENT / "development.json"
        model_path = REFINEMENT / "model.joblib"
        dev = json.loads(dev_path.read_text(encoding="utf-8"))
        fresh = json.loads((REFINEMENT / "test.json").read_text(encoding="utf-8"))
        if (dev.get("feature_version") != FEATURE_VERSION or dev["model_sha256"] != sha256(model_path)
                or fresh["development_sha256"] != sha256(dev_path)
                or dev["previous_model_sha256"] != sha256(OPTIMIZATION / "model.joblib")):
            raise ValueError("分组增强模型与实验记录版本不一致。")
        refinement = (joblib.load(model_path), dev, fresh)
    return report, bundle, external, optimized, audit, refinement


def display_features(detected):
    values = detected.values
    shown = ["url_length", "host_length", "path_length", "query_length", "digit_ratio", "subdomain_count",
             "is_https", "is_ip", "punycode", "encoded_count", "has_port", "has_userinfo"]
    display = []
    for key in shown:
        value = values[key]
        if key in {"is_https", "is_ip", "punycode", "has_port", "has_userinfo"}:
            value = "是" if value else "否"
        elif key == "digit_ratio":
            value = f"{value:.1%}"
        display.append({"URL 结构特征": FEATURE_LABELS[key], "观测值": str(value)})
    st.dataframe(pd.DataFrame(display), hide_index=True, width="stretch", height=455)


def available_models(bundle, high, optimized, refinement):
    choices = {}
    if refinement:
        choices["分组增强 XGBoost"] = (refinement[0], refinement[1]["high_threshold"])
    if optimized:
        choices["跨来源优化 XGBoost"] = (optimized[0], optimized[1]["high_threshold"])
    choices["UCI 基线随机森林"] = (bundle, high)
    return choices


def select_live_example():
    sample = DEMO_CASES[st.session_state.live_example][1]
    st.session_state.live_url = sample
    st.session_state.live_active_url = sample


def select_real_example():
    cases = load_real_library()["cases"]
    sample = cases[st.session_state.get("real_case", 0)]["url"]
    st.session_state.live_url = sample
    st.session_state.live_active_url = sample


def select_case_group():
    if st.session_state.live_case_group == "真实标注案例":
        select_real_example()
    else:
        sample = DEMO_CASES[st.session_state.get("live_example", 0)][1]
        st.session_state.live_url = sample
        st.session_state.live_active_url = sample


def next_real_example():
    st.session_state.real_case = (st.session_state.get("real_case", 0) + 1) % len(load_real_library()["cases"])
    select_real_example()


def live_demo(bundle, high, optimized, refinement):
    st.subheader("现场试一试")
    st.caption("选择示例后自动分析，也可以输入自己的网址。只在本机解析字符串，不访问目标网站。")
    choices = available_models(bundle, high, optimized, refinement)
    library = load_real_library()
    real_cases = library["cases"]
    if "live_case_group" not in st.session_state:
        st.session_state.live_case_group = "真实标注案例" if real_cases else "结构演示与常见站点"
        initial = real_cases[0]["url"] if real_cases else DEMO_CASES[0][1]
        st.session_state.live_url = initial
        st.session_state.live_active_url = initial
    groups = ("真实标注案例", "结构演示与常见站点") if real_cases else ("结构演示与常见站点",)
    st.radio("示例来源", groups, key="live_case_group", on_change=select_case_group, horizontal=True)
    pick, entry = st.columns([0.85, 2.15], gap="large")
    with pick:
        if st.session_state.live_case_group == "真实标注案例":
            st.selectbox("真实标注案例", range(len(real_cases)), format_func=lambda i: real_cases[i]["name"],
                         key="real_case", on_change=select_real_example)
            st.caption(real_cases[st.session_state.real_case]["purpose"])
            st.button("下一个真实案例 →", on_click=next_real_example)
        else:
            st.selectbox("一键示例", range(len(DEMO_CASES)), format_func=lambda i: DEMO_CASES[i][0],
                         key="live_example", on_change=select_live_example)
            st.caption(DEMO_CASES[st.session_state.live_example][2])
    with entry:
        with st.form("live_analysis"):
            st.text_input("试验网址", key="live_url", max_chars=16384, placeholder="https://www.example.com")
            if st.form_submit_button("实时分析", type="primary"):
                st.session_state.live_active_url = st.session_state.live_url
    active_name = st.radio("重点展示的模型", tuple(choices), horizontal=True, key="live_model")
    current_bundle, current_high = choices[active_name]
    active_url = st.session_state.live_active_url
    real_case = next((case for case in real_cases if case["url"] == active_url.strip()), None)
    try:
        detected, current = score_url(active_url, current_bundle, current_high)
        comparisons = []
        for name, (model_bundle, model_high) in choices.items():
            _, outcome = score_url(active_url, model_bundle, model_high)
            comparisons.append({"模型": name, **outcome})
    except InvalidURL as error:
        st.error(str(error))
        return
    st.caption("当前已分析的网址")
    st.code(defang_url(active_url) if real_case else active_url, language=None)
    if real_case:
        historic = "钓鱼" if real_case["label"] == "phish" else "正常"
        contrast = label_comparison(real_case["label"], current["评分"], current["分类阈值"])
        st.info(f"数据集历史标签 · {historic}　|　本次模型对照 · {contrast}　|　收录日期 · {real_case['collected_date']}")
        st.caption("PhreshPhish 历史收录案例，展示地址已失效化，模型仍使用原始 URL 评分。未访问或核验站点当前状态。")
    score, result, host = st.columns([0.8, 0.9, 1.7], gap="large")
    score.metric("实时模型评分", f"{current['评分']:.4f}")
    with result:
        st.write("模型结果")
        message = f"{current['风险提示']} · {current['模型判定']}"
        if current["风险提示"] == "高风险":
            st.error(message)
        elif current["风险提示"] == "中风险":
            st.warning(message)
        else:
            st.success(message)
        st.caption(f"分类阈值 {current['分类阈值']:.4f}")
    with host:
        st.write("实际主机")
        st.code(defang_url(detected.canonical_key[1]) if real_case else detected.canonical_key[1], language=None)
        st.caption(f"注册域名 / 分组键　{detected.group}")

    st.markdown("#### 同一网址，三个模型如何判断")
    tooltip = [{"field": "模型", "type": "nominal"}, {"field": "评分", "type": "quantitative", "format": ".4f"},
               {"field": "分类阈值", "type": "quantitative", "format": ".4f"}, {"field": "模型判定", "type": "nominal"}]
    st.vega_lite_chart({
        "height": 155,
        "encoding": {"y": {"field": "模型", "type": "nominal", "sort": list(choices), "title": None,
                           "axis": {"labelFontSize": 14, "labelLimit": 260}},
                     "tooltip": tooltip},
        "layer": [
            {"data": {"values": comparisons}, "mark": {"type": "bar", "height": 24, "cornerRadiusEnd": 3},
             "encoding": {"x": {"field": "评分", "type": "quantitative", "scale": {"domain": [0, 1]},
                                "title": "钓鱼类别模型评分", "axis": {"format": ".1f", "labelFontSize": 12,
                                                                     "values": [0, 0.2, 0.4, 0.6, 0.8, 1]}},
                          "color": {"field": "风险提示", "type": "nominal", "legend": None,
                                    "scale": {"domain": ["低风险", "中风险", "高风险"],
                                              "range": ["#148773", "#BB762D", "#B94B4B"]}}}},
            {"data": {"values": comparisons}, "mark": {"type": "tick", "color": "#15364A", "thickness": 3, "size": 36},
             "encoding": {"x": {"field": "分类阈值", "type": "quantitative"}}},
            {"data": {"values": comparisons}, "mark": {"type": "text", "align": {"expr": "datum['评分'] > 0.85 ? 'right' : 'left'"},
                      "dx": {"expr": "datum['评分'] > 0.85 ? -7 : 7"}, "fontSize": 13,
                      "color": {"expr": "datum['评分'] > 0.85 ? '#FFFFFF' : '#15364A'"}},
             "encoding": {"x": {"field": "评分", "type": "quantitative"},
                          "text": {"field": "评分", "type": "quantitative", "format": ".4f"}}}],
        "config": {"view": {"stroke": None}, "axis": {"titleFontSize": 12}}
    }, use_container_width=True)
    st.caption("黑色竖线是各模型分类阈值。评分未经概率校准，跨模型分数不代表同一概率。仅真实案例附数据集历史标签。")

    if real_cases:
        with st.expander("真实案例一览 · 含漏检与误报", expanded=False):
            gallery = []
            for case in real_cases:
                _, outcome = score_url(case["url"], current_bundle, current_high)
                gallery.append({"案例": case["name"], "网址（已失效化）": defang_url(case["url"]),
                                "历史标签": "钓鱼" if case["label"] == "phish" else "正常",
                                "收录日期": case["collected_date"], "当前模型评分": outcome["评分"],
                                "对照结果": label_comparison(case["label"], outcome["评分"], outcome["分类阈值"])})
            st.dataframe(pd.DataFrame(gallery), hide_index=True, width="stretch",
                         column_config={"当前模型评分": st.column_config.NumberColumn(format="%.4f")})
            st.caption("案例经人为挑选用于讲解，不能用这几条样本统计整体准确率。整体表现见“分组增强”等实验页。")
            st.markdown(f"[PhreshPhish 数据来源]({library['source_page']}) · [固定版本源分片]({library['source_file_page']})")
        if real_case:
            with st.expander("核对这条案例的来源", expanded=False):
                st.write(f"数据集　{library['dataset']}　·　历史标签　{real_case['label']}　·　收录日期　{real_case['collected_date']}")
                if real_case.get("target"):
                    st.write(f"数据集记录的仿冒目标　{real_case['target']}")
                st.caption(f"官方 test 分片，原文件行号（从 0 起）{real_case['source_row_0based']}。许可 {library['license']}。")
                st.code(f"数据提交 {library['revision']}\n样本 SHA-256 {real_case['sample_sha256']}", language=None)
                st.markdown(f"[查看数据集]({library['source_page']}) · [查看固定版本源文件]({library['source_file_page']})")

    with st.expander("HTTP / HTTPS 写法对照", expanded=False):
        variants = []
        for variant in protocol_variants(active_url):
            _, outcome = score_url(variant, current_bundle, current_high)
            variants.append({"网址写法": defang_url(variant) if real_case else variant, **outcome})
        st.dataframe(pd.DataFrame(variants), hide_index=True, width="stretch",
                     column_config={"评分": st.column_config.NumberColumn(format="%.4f"),
                                    "分类阈值": st.column_config.NumberColumn(format="%.4f")})
        st.caption("只改变协议写法，展示模型如何响应。变体不继承原始样本标签。严格重训消融见“协议与分组”页面。")

    with st.expander("查看网址结构", expanded=False):
        display_features(detected)
        st.caption("这里展示可观察的结构特征，不将单项特征解释为模型判定的因果原因。")

    with st.expander("批量试几个网址", expanded=False):
        with st.form("live_batch"):
            batch_default = [case["url"] for case in real_cases] if real_cases else [row[1] for row in DEMO_CASES[:4]]
            batch_text = st.text_area("每行一个网址，最多 20 个", value="\n".join(batch_default),
                                      height=145, max_chars=100000, key="live_batch_text")
            if st.form_submit_button("批量分析"):
                urls = [url.strip() for url in batch_text.splitlines() if url.strip()]
                if not urls:
                    st.error("请至少输入一个网址。")
                    st.session_state.pop("live_batch_urls", None)
                elif len(urls) > 20:
                    st.error("一次最多分析 20 个网址，请减少后重试。")
                    st.session_state.pop("live_batch_urls", None)
                else:
                    st.session_state.live_batch_urls = urls
        if st.session_state.get("live_batch_urls"):
            batch = batch_score(st.session_state.live_batch_urls, current_bundle, current_high, real_cases)
            st.caption(f"使用 {active_name}，共 {len(batch)} 条。无效输入单独标记，不影响其他网址评分。")
            shown_batch = batch.copy()
            known_urls = {case["url"] for case in real_cases}
            shown_batch["网址"] = shown_batch["网址"].map(lambda value: defang_url(value) if value in known_urls else value)
            shown_batch["实际主机"] = shown_batch.apply(lambda row: defang_url(row["实际主机"]) if row["网址"].startswith(("hxxp", "hxxps")) else row["实际主机"], axis=1)
            st.dataframe(shown_batch, hide_index=True, width="stretch",
                         column_config={"评分": st.column_config.ProgressColumn(min_value=0, max_value=1, format="%.4f"),
                                        "分类阈值": st.column_config.NumberColumn(format="%.4f")})
            st.download_button("下载本次试验结果", batch.to_csv(index=False).encode("utf-8-sig"),
                               file_name="网址试验结果.csv", mime="text/csv")
            st.caption("历史案例失效化展示，下载表保留原始 URL 供本地复现。自定义网址不会自动获得历史标签。")


def detect(bundle, high, optimized, refinement):
    st.caption("课程演示，仅在本机解析 URL 字符串。域名后的空根路径与 `/` 按同一种结构评分。")
    choices = available_models(bundle, high, optimized, refinement)
    if len(choices) > 1:
        bundle, high = choices[st.radio("分析模型", tuple(choices), horizontal=True)]
    buttons = st.columns(2)
    for column, label, sample in zip(buttons, ("填入域名示例", "填入 IP 地址示例"), DEMO_URLS, strict=True):
        column.button(label, on_click=lambda value=sample: st.session_state.update(url_text=value))

    with st.form("detect_url"):
        url = st.text_input("待检测网址", key="url_text", placeholder="https://www.example.com", max_chars=16384)
        submitted = st.form_submit_button("分析网址", type="primary")
    if not submitted:
        return
    try:
        detected = extract_features(url)
    except InvalidURL as error:
        st.error(str(error))
        return

    features = pd.DataFrame([detected.values], columns=bundle["features"], dtype="float32")
    score = float(bundle["model"].predict_proba(features)[0, 1])
    boundary = bundle["threshold"]
    summary, structure = st.columns([0.9, 1.1], gap="large")
    with summary:
        st.subheader("检测结果")
        if score >= high:
            st.error("高风险 · 疑似钓鱼网址")
        elif score >= boundary:
            st.warning("中风险 · 疑似钓鱼网址")
        else:
            st.success("低风险 · 正常网址倾向")
        st.metric("钓鱼类别模型评分", f"{score:.4f}", help="模型输出的评分，未经概率校准。")
        st.caption(f"分类阈值 {boundary:.4f}　高风险阈值 {high:.4f}")
        if score >= boundary:
            st.write("如涉及登录或付款，请从已知官方入口核对网址。")
        else:
            st.write("如果来自陌生消息，请通过官方入口核对。")
        if detected.values["has_userinfo"]:
            st.caption("该字符串含用户信息段，核对地址时请留意实际主机的位置。")
        if detected.values["is_ip"]:
            st.caption("该网址直接使用 IP 地址作为主机。")
    with structure:
        st.subheader("网址结构")
        display_features(detected)


def test_table(collection, names):
    return pd.DataFrame([{"方案": names[key], **{label: f"{row[metric]:.4f}" if metric == "roc_auc"
                         else f"{row[metric]:.2%}" for metric, label in METRIC_LABELS.items()}}
                         for key, row in collection.items()])


def experiments(report):
    best = report["test"][report["winner"]]
    st.caption(f"独立测试包含 {report['audit']['splits']['test']['rows']:,} 条记录，注册域名组与训练集和验证集零重叠。")
    metrics = st.columns(3)
    metrics[0].metric("最终模型测试 F1", f"{best['f1']:.2%}")
    metrics[1].metric("钓鱼召回率", f"{best['recall']:.2%}")
    metrics[2].metric("正常网址误报率", f"{best['fpr']:.2%}")
    st.subheader("三模型独立测试对比")
    st.dataframe(test_table(report["test"], report["model_names"]), hide_index=True, width="stretch")
    st.image(str(RESULTS / "model_comparison.png"), caption="三模型在独立测试集上的 F1、召回率及误报率", width="stretch")
    with st.expander("混淆矩阵与特征实验"):
        st.image(str(RESULTS / "confusion_matrix.png"), caption="最终模型，按实际类别归一化", width=370)
        names = {"A": "A 长度", "B": "B 长度与字符", "C": "C 全部", "selected": "筛选后 12 项",
                 "without_https": "移除 HTTPS 标识"}
        st.dataframe(test_table({key: report["variant_test"][key] for key in names}, names),
                     hide_index=True, width="stretch")
    with st.expander("验证集上的全局特征重要性"):
        rows = [{"结构特征": FEATURE_LABELS[item["feature"]], "置换后 AUC 平均降幅": f"{item['mean_auc_drop']:.4f}"}
                for item in report["validation_importance"][:8]]
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        st.caption("数值衡量整个验证子样本上的模型依赖程度。单条网址的结构特征在检测页展示。")


def external_test(external):
    st.subheader("跨来源测试")
    audit = external["audit"]
    st.caption(f"使用 {external['source_name']} 的 {audit['independent_rows']:,} 条网址，"
               f"其中钓鱼 {audit['independent_phishing']:,} 条。域名组与 UCI 全部样本零重叠，使用 UCI 已冻结的分类阈值。")
    row = external["models"][external["winner"]]
    scores = st.columns(3)
    scores[0].metric("钓鱼召回率", f"{row['recall']:.2%}")
    scores[1].metric("正常网址误报率", f"{row['fpr']:.2%}")
    scores[2].metric("平衡准确率", f"{row['balanced_accuracy']:.2%}")
    st.dataframe(test_table(external["models"], external["model_names"]), hide_index=True, width="stretch")
    st.write(f"演示模型在这组数据上误报 {row['fp']:,} 条正常网址、漏检 {row['fn']:,} 条钓鱼网址。")
    st.caption(f"由于钓鱼样本占比很高，统一预测为钓鱼的基线 F1 已达 {external['all_phishing_baseline_f1']:.4f}。")
    st.caption(f"正常样本来自 {audit['independent_benign_groups']:,} 个注册域名组，最大的组占正常样本的 "
               f"{audit['largest_benign_group_share']:.1%}。")
    st.markdown(f"[LegitPhish v2 数据来源]({audit['source_page']})")


def optimization_test(dev, test):
    st.subheader("跨来源优化对比")
    sample = test["heldout"]
    st.caption(f"PhreshPhish 的域名隔离测试包含 {sample['benign']:,} 条正常与 {sample['phishing']:,} 条钓鱼网址。"
               f"阈值由开发验证集上的 {dev['fpr_budget']:.0%} 误报预算确定。")
    baseline, model = (test["comparison"][key] for key in ("xgb", "optimized"))
    items = st.columns(3)
    items[0].metric("优化模型召回率", f"{model['recall']:.2%}")
    items[1].metric("优化模型误报率", f"{model['fpr']:.2%}",
                    delta=f"{(model['fpr'] - baseline['fpr']) * 100:+.2f} 个百分点", delta_color="inverse")
    items[2].metric("隔离测试样本", f"{sample['rows']:,}")
    st.image(str(OPTIMIZATION / "transfer_comparison.png"), width="stretch")
    st.dataframe(test_table(test["comparison"], test["names"]), hide_index=True, width="stretch")
    nonroot = test["benign_strata"]["optimized"]["benign_nonroot"]
    st.caption(f"新增开发训练样本含 {dev['supplemental_training']['benign_nonroot']:,} 条正常非根网址。"
               f"隔离测试的正常非根网址中，优化模型误报 {nonroot['flagged']:,}/{nonroot['rows']:,} 条。")
    st.markdown(f"[PhreshPhish 数据来源]({test['source']['source_page']})")


def protocol_audit(audit):
    st.subheader("协议特征与分组误差")
    cohort = st.selectbox("测试集", ("PhreshPhish 跨来源", "UCI 同源"))
    cohort_key = "uci" if cohort == "UCI 同源" else "transfer"
    data = audit[cohort_key]
    st.dataframe(test_table({method: row["test"] for method, row in data.items()}, audit["methods"]),
                 hide_index=True, width="stretch")
    st.caption("严格消融同时剥离协议前缀、重算字符特征并移除显式 HTTPS 标识。三种输入沿用同一组样本与阈值选择准则。")
    display = st.selectbox("分组方案", tuple(audit["methods"]), format_func=audit["methods"].get)
    if cohort_key == "transfer" and display == "full":
        st.image(str(PROTOCOL_AUDIT / "subgroup_comparison.png"), width="stretch")
    rows = []
    for key, observation in data[display]["subgroups"].items():
        metric = "误报率" if key.startswith("benign") else "召回率"
        rate = f"{observation['rate']:.2%}" if observation["rows"] else "无样本"
        rows.append({"网址分组": audit["subgroups"][key], "指标": metric, "样本数": observation["rows"],
                     "判为钓鱼": observation["flagged"], "比率": rate})
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")


def refinement_test(dev, test):
    st.subheader("根路径误报与 HTTPS 漏检")
    sample = test["heldout"]
    st.caption(f"新域名隔离测试包含 {sample['rows']:,} 条网址。两个重点分组为 {sample['benign_root']:,} 条正常根路径和 "
               f"{sample['https_phishing']:,} 条 HTTPS 钓鱼网址。")
    refined = test["comparison"]["refined"]
    values = st.columns(3)
    values[0].metric("正常根路径误报率", f"{refined['groups']['benign_root']['rate']:.2%}")
    values[1].metric("HTTPS 钓鱼召回率", f"{refined['groups']['phish_https']['rate']:.2%}")
    values[2].metric("总体误报率", f"{refined['overall']['fpr']:.2%}")
    st.image(str(REFINEMENT / "refinement_comparison.png"), width="stretch")
    rows = []
    for key, row in test["comparison"].items():
        rows.append({"方案": test["names"][key], "总体召回率": f"{row['overall']['recall']:.2%}",
                     "总体误报率": f"{row['overall']['fpr']:.2%}",
                     "根路径误报率": f"{row['groups']['benign_root']['rate']:.2%}",
                     "HTTPS 钓鱼召回率": f"{row['groups']['phish_https']['rate']:.2%}"})
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    extra = dev["new_training"]
    st.caption(f"新增训练含 {extra['benign_root']:,} 条正常根路径及 {extra['https_phishing']:,} 条 HTTPS 钓鱼。"
               "开发集同时约束整体和根路径误报率，以同一个阈值分类。")


def main():
    st.set_page_config(page_title="钓鱼网址识别", page_icon="🔎", layout="wide")
    st.html("<style>.block-container { padding-top:2.25rem; padding-bottom:2rem; }</style>")
    st.title("钓鱼网址识别")
    try:
        report, bundle, external, optimized, audit, refinement = load_artifacts()
    except FileNotFoundError:
        st.error("未找到模型和实验结果。请检查解压后的 results 目录，或按使用说明重新训练。")
        st.stop()
    except ValueError as error:
        st.error(str(error))
        st.stop()
    labels = ["现场演示", "网址检测"] + (["分组增强"] if refinement else [])
    labels += (["优化对比"] if optimized else []) + (["协议与分组"] if audit else [])
    labels += ["UCI 实验"] + (["首次外部测试"] if external else [])
    tabs = dict(zip(labels, st.tabs(labels), strict=True))
    with tabs["现场演示"]:
        live_demo(bundle, report["high_threshold"], optimized, refinement)
    with tabs["网址检测"]:
        detect(bundle, report["high_threshold"], optimized, refinement)
    if refinement:
        with tabs["分组增强"]:
            refinement_test(refinement[1], refinement[2])
    if optimized:
        with tabs["优化对比"]:
            optimization_test(optimized[1], optimized[2])
    if audit:
        with tabs["协议与分组"]:
            protocol_audit(audit)
    with tabs["UCI 实验"]:
        experiments(report)
    if external:
        with tabs["首次外部测试"]:
            external_test(external)


if __name__ == "__main__":
    main()

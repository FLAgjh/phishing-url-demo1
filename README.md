# 钓鱼网址识别 · 免费云部署版

运行已冻结的传统机器学习模型，包含真实历史案例、三模型比较、批量输入和实验结果。

## 上传与部署

1. 注册 GitHub 和 Streamlit Community Cloud 账号。
2. 在 GitHub 建立仓库，例如 `phishing-url-demo`。选择 Public 时，仓库里的代码、模型和案例会公开。
3. 解压本部署包，进入 `streamlit-deploy` 文件夹。把里面的全部文件和文件夹上传到仓库根目录，保留目录结构。根目录应能直接看到 `app.py` 和 `requirements.txt`。上传的是解压后的内容。
4. 打开 https://share.streamlit.io ，连接 GitHub，在 Create app 中选择自己的仓库、实际分支（通常 main），入口填 `app.py`。
5. Advanced settings 中选择 Python 3.12，Secrets 留空，本项目不需要 API Key。点击 Deploy。
6. 部署后打开生成的 `https://…streamlit.app` 网址，确认有七个页签，真实钓鱼 1 的增强模型评分为 0.9739，真实钓鱼 5 为 0.2226 并显示漏检。
7. 再用另一台电脑或手机打开新网址，检查输入、模型切换与下载功能。PPT 第 10 页原本的本机按钮地址应替换成这个公网网址。

页面入口、依赖、云端绑定地址、模型和图表已放入本包，无需重新训练。此包用于部署，完整训练代码和实验复现脚本见完整项目提交包。

## 文件说明

- `app.py`、`features.py`、`dataset.py`、`live_demo.py` 为运行源码。
- `requirements.txt` 为固定版本的 Python 依赖，`packages.txt` 为 Linux 依赖。
- `.streamlit/config.toml` 为云端配置。请一并上传该文件夹。
- `results/` 包含本应用读取的三个冻结模型、实验记录和展示图表。
- `demo/real_cases.json` 和 `demo/真实样本说明.txt` 包含案例来源、收录日期、原样本指纹和署名。

## 数据与工具

UCI PhiUSIIL、LegitPhish、Wangchuk、URL-Phish 和 PhreshPhish 的公开数据用于模型训练或实验。具体来源及版本记录在各 `results/` JSON 中。

真实案例来自 https://huggingface.co/datasets/phreshphish/phreshphish 的固定提交 `eca603e0ecd4f698f8d4d226c088659e72681239`，源分片为 `data/test-002.parquet`。许可 CC BY 4.0。署名为 Thomas Dalton、Hemanth Gowda、Girish Rao、Sachin Pargi、Alireza Hadj Khodabakhshi、Joseph Rombs、Stephan Jou 和 Manish Marwah，PhreshPhish，2025。

这 7 条是人为选择的历史教学案例，不能据此计算整体准确率。历史标签不代表网站当前状态，完整 URL 的标签也不能扩展到整个域名。系统只解析字符串，不访问输入站点。评分未经概率校准。

AI 工具参与了方案讨论、部分代码与文稿草拟、调试、演示制作及部署材料整理。展示指标来自保存的实际实验结果，现场评分来自冻结模型推理。

## 官方帮助

- https://docs.github.com/en/repositories/working-with-files/managing-files/adding-a-file-to-a-repository
- https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy
- https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/app-dependencies

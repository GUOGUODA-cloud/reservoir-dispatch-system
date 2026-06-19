# 水库防洪调度决策支持平台

本项目面向水利工程概论课程实践，构建水库防洪调度决策支持平台。系统以典型暴雨或真实水库入库流量为来水边界，通过候选预案生成、逐时水量平衡演算、硬约束筛选、综合风险评分排序、风险规律识别、三维态势展示和工程评审，形成可运行、可解释、可导出的调度分析流程。

## 运行方式

```bash
pip install -r requirements.txt
streamlit run app.py
```

## 在线部署

推荐使用 Streamlit Community Cloud：

1. 将本文件夹上传到 GitHub 仓库根目录。
2. 在 Streamlit Community Cloud 中创建应用。
3. Repository 选择该仓库，Branch 选择 `main`。
4. Main file path 填写 `app.py`。
5. 点击 Deploy。

## 核心逻辑

系统采用“候选方案枚举—逐时水量平衡演算—硬约束筛选—综合风险评分排序”的方案推荐逻辑。随机森林用于从大量调度演算样本中识别风险等级形成规律，大语言模型用于整理工程评审文字，与工程计算结果共同形成完整展示链条。

## 安全说明

如需使用在线大模型评审，请在 Streamlit Community Cloud 的 Secrets 设置中配置 API Key，并保持代码仓库中不包含密钥信息。

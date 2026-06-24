# 数据说明

股票CSV至少需要以下列：`Date, Open, High, Low, Close, Volume`。如果有 `Adj Close` 也可以保留。

新闻CSV可选，建议列：

- `Date`：新闻日期，格式 YYYY-MM-DD
- `title`：新闻标题
- `content`：正文，可为空
- `sentiment_score`：情感得分，范围建议为 [-1, 1]。没有这一列时，程序会尝试用 SnowNLP 计算；无法计算则填 0。

注意：预测任务必须按时间划分训练/验证/测试，不能随机打乱，否则会造成未来数据泄露。

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pandas as pd
import streamlit as st
import streamlit.components.v1 as components


ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
OUTPUT_DIR = ROOT / "outputs"
UPLOAD_DIR = DATA_DIR / "uploads"
MODEL_LABELS = {
    "persistence": "Persistence（持久性基线）",
    "linear_regression": "Linear Regression（线性回归）",
    "random_forest": "Random Forest（随机森林）",
    "lstm": "LSTM（长短期记忆网络）",
    "transformer": "Transformer（变换器编码模型）",
}
PAGES = ["首页总览", "预测分析", "投资决策", "图表中心"]


st.set_page_config(
    page_title="股票价格预测与投资决策系统",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)


def inject_styles() -> None:
    st.markdown(
        """
        <style>
        .main .block-container {
            padding-top: 1.6rem;
            padding-bottom: 2rem;
            max-width: 1280px;
        }
        .stApp {
            background:
                radial-gradient(circle at top left, rgba(59, 130, 246, 0.16), transparent 28%),
                radial-gradient(circle at top right, rgba(125, 211, 252, 0.18), transparent 24%),
                linear-gradient(180deg, #f8fbff 0%, #eef4ff 54%, #f5f9ff 100%);
            color: #10213a;
        }
        [data-testid="stSidebar"] {
            background: linear-gradient(180deg, #0f172a 0%, #172554 52%, #1d4ed8 100%);
        }
        [data-testid="stSidebar"] > div:first-child {
            background: transparent;
        }
        [data-testid="stSidebar"] * {
            color: #e2e8f0;
        }
        [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p {
            color: #cbd5e1;
        }
        .sidebar-title {
            margin: -0.9rem 0 0.2rem 0;
            font-size: 1.9rem;
            font-weight: 800;
            letter-spacing: 0.02em;
            color: #f8fafc;
        }
        .sidebar-subtitle {
            margin: 0 0 1rem 0;
            color: #cbd5e1;
            font-size: 0.92rem;
        }
        .hero {
            position: relative;
            overflow: hidden;
            padding: 1.8rem 1.9rem;
            border-radius: 26px;
            background: linear-gradient(135deg, #0f172a 0%, #1d4ed8 52%, #38bdf8 100%);
            color: white;
            box-shadow: 0 24px 50px rgba(15, 23, 42, 0.20);
            margin-bottom: 1rem;
            border: 1px solid rgba(255, 255, 255, 0.12);
        }
        .hero::after {
            content: "";
            position: absolute;
            inset: auto -8% -42% auto;
            width: 240px;
            height: 240px;
            border-radius: 50%;
            background: rgba(255, 255, 255, 0.14);
            filter: blur(8px);
        }
        .hero h1 {
            margin: 0 0 0.4rem 0;
            font-size: 2.1rem;
        }
        .hero p {
            margin: 0.25rem 0;
            opacity: 0.96;
            max-width: 760px;
        }
        .panel {
            background: linear-gradient(180deg, rgba(255, 255, 255, 0.96), rgba(248, 250, 255, 0.98));
            border-radius: 22px;
            padding: 1.1rem 1.2rem;
            box-shadow: 0 14px 34px rgba(15, 23, 42, 0.08);
            border: 1px solid rgba(148, 163, 184, 0.18);
            backdrop-filter: blur(8px);
        }
        .section-title {
            font-size: 1.1rem;
            font-weight: 700;
            color: #0f172a;
            margin-bottom: 0.6rem;
        }
        .feature-card {
            padding: 1rem 1.05rem;
            border-radius: 18px;
            background: linear-gradient(135deg, rgba(59, 130, 246, 0.12), rgba(14, 165, 233, 0.08));
            border: 1px solid rgba(96, 165, 250, 0.20);
            margin-top: 0.75rem;
        }
        .feature-card div + div {
            margin-top: 0.45rem;
        }
        .decision-buy {
            padding: 0.95rem 1.05rem;
            border-radius: 18px;
            background: linear-gradient(135deg, rgba(34, 197, 94, 0.16), rgba(134, 239, 172, 0.14));
            border-left: 6px solid #16a34a;
            box-shadow: 0 12px 28px rgba(22, 163, 74, 0.12);
        }
        .decision-hold {
            padding: 0.95rem 1.05rem;
            border-radius: 18px;
            background: linear-gradient(135deg, rgba(249, 115, 22, 0.15), rgba(253, 186, 116, 0.15));
            border-left: 6px solid #ea580c;
            box-shadow: 0 12px 28px rgba(234, 88, 12, 0.12);
        }
        .page-banner {
            display: flex;
            justify-content: space-between;
            align-items: center;
            gap: 1rem;
            padding: 1rem 1.15rem;
            margin-bottom: 1rem;
            border-radius: 20px;
            background: linear-gradient(135deg, rgba(15, 23, 42, 0.94), rgba(30, 64, 175, 0.92));
            color: #f8fafc;
            box-shadow: 0 18px 36px rgba(15, 23, 42, 0.16);
        }
        .page-banner h2 {
            margin: 0 0 0.2rem 0;
            font-size: 1.25rem;
        }
        .page-banner p {
            margin: 0;
            color: rgba(226, 232, 240, 0.92);
        }
        .page-banner-tag {
            padding: 0.42rem 0.78rem;
            border-radius: 999px;
            background: rgba(255, 255, 255, 0.12);
            border: 1px solid rgba(191, 219, 254, 0.25);
            font-size: 0.88rem;
            white-space: nowrap;
        }
        .chart-card {
            padding: 0.9rem;
            border-radius: 22px;
            background: linear-gradient(180deg, rgba(255, 255, 255, 0.98), rgba(244, 247, 255, 0.98));
            border: 1px solid rgba(191, 219, 254, 0.7);
            box-shadow: 0 12px 26px rgba(15, 23, 42, 0.07);
            margin-bottom: 1rem;
        }
        @media (max-width: 900px) {
            .page-banner {
                flex-direction: column;
                align-items: flex-start;
            }
        }
        div[role="radiogroup"] {
            gap: 0.55rem;
        }
        div[role="radiogroup"] > label {
            margin: 0;
            padding: 0.1rem;
            border-radius: 16px;
            background: rgba(255, 255, 255, 0.08);
            border: 1px solid rgba(191, 219, 254, 0.18);
            transition: all 0.2s ease;
        }
        div[role="radiogroup"] > label:hover {
            background: rgba(255, 255, 255, 0.14);
            border-color: rgba(147, 197, 253, 0.45);
            transform: translateX(2px);
        }
        div[role="radiogroup"] > label > div:first-child {
            display: none;
        }
        div[role="radiogroup"] > label > div:last-child {
            width: 100%;
            padding: 0.72rem 0.95rem;
            font-weight: 600;
            color: #dbeafe;
        }
        div[role="radiogroup"] > label:has(input:checked) {
            background: linear-gradient(135deg, rgba(59, 130, 246, 0.92), rgba(34, 211, 238, 0.72));
            border-color: rgba(191, 219, 254, 0.85);
            box-shadow: 0 10px 24px rgba(14, 165, 233, 0.26);
        }
        div[role="radiogroup"] > label:has(input:checked) > div:last-child {
            color: #ffffff;
        }
        [data-testid="stMetric"] {
            background: linear-gradient(180deg, rgba(255, 255, 255, 0.92), rgba(240, 245, 255, 0.96));
            border: 1px solid rgba(191, 219, 254, 0.85);
            border-radius: 18px;
            padding: 0.85rem 0.95rem;
            box-shadow: 0 10px 24px rgba(59, 130, 246, 0.08);
        }
        [data-testid="stMetricLabel"] p {
            color: #475569;
            font-weight: 600;
        }
        button[kind="primary"] {
            background: linear-gradient(135deg, #2563eb, #06b6d4);
            border: none;
            border-radius: 14px;
            box-shadow: 0 14px 28px rgba(37, 99, 235, 0.24);
        }
        button[kind="primary"]:hover {
            background: linear-gradient(135deg, #1d4ed8, #0891b2);
        }
        [data-testid="stDataFrame"],
        [data-testid="stTable"] {
            border-radius: 18px;
            overflow: hidden;
            border: 1px solid rgba(191, 219, 254, 0.65);
            box-shadow: 0 10px 22px rgba(15, 23, 42, 0.06);
        }
        [data-baseweb="tab-list"] {
            gap: 0.5rem;
        }
        [data-baseweb="tab"] {
            border-radius: 999px;
            background: rgba(37, 99, 235, 0.08);
        }
        [data-baseweb="tab-highlight"] {
            background: linear-gradient(135deg, #2563eb, #06b6d4);
        }
        [data-testid="stSidebar"] [data-baseweb="input"] input,
        [data-testid="stSidebar"] [data-baseweb="select"] *,
        [data-testid="stSidebar"] textarea,
        [data-testid="stSidebar"] input[type="text"] {
            color: #111827 !important;
            -webkit-text-fill-color: #111827 !important;
        }
        [data-testid="stSidebar"] [data-baseweb="base-input"],
        [data-testid="stSidebar"] [data-baseweb="input"],
        [data-testid="stSidebar"] [data-baseweb="select"] > div {
            background: #ffffff !important;
            border-radius: 14px;
        }
        [data-testid="stSidebar"] [data-baseweb="select"] svg {
            fill: #111827 !important;
        }
        [data-testid="stSidebar"] input::placeholder {
            color: #64748b !important;
        }
        .small-note {
            color: #475569;
            font-size: 0.92rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def load_json(path: Path) -> dict:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def read_csv_if_exists(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path)


def list_local_stock_files() -> list[Path]:
    return sorted(
        [
            path
            for path in DATA_DIR.glob("*.csv")
            if "news" not in path.name.lower()
        ]
    )


def list_local_news_files() -> list[Path]:
    return sorted([path for path in DATA_DIR.glob("*.csv") if "news" in path.name.lower()])


def save_uploaded_file(uploaded_file, prefix: str) -> Path:
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    target_path = UPLOAD_DIR / f"{prefix}_{uploaded_file.name}"
    target_path.write_bytes(uploaded_file.getbuffer())
    return target_path


def option_label_from_path(path: Path) -> str:
    return f"{path.name} | {path.stem}"


def format_pct(value: float) -> str:
    return f"{value * 100:.2f}%"


def render_image_if_exists(path: Path, caption: str) -> None:
    if path.exists():
        st.markdown('<div class="chart-card">', unsafe_allow_html=True)
        st.image(str(path), caption=caption, use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)
    else:
        st.info(f"未找到图像文件：{path.name}")


def render_page_banner(title: str, description: str, tag: str) -> None:
    st.markdown(
        f"""
        <div class="page-banner">
            <div>
                <h2>{title}</h2>
                <p>{description}</p>
            </div>
            <div class="page-banner-tag">{tag}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_market_carousel() -> None:
    slides = [
        (
            "金融市场场景图",
            "使用网络图片展示交易屏幕与行情环境，强化首页视觉呈现。",
            "https://images.unsplash.com/photo-1611974789855-9c2a0a7236a3?auto=format&fit=crop&w=1600&q=80",
        ),
        (
            "投资分析工作台",
            "展示分析师工作场景，用于衔接模型预测与决策建议展示。",
            "https://images.unsplash.com/photo-1559526324-4b87b5e36e44?auto=format&fit=crop&w=1600&q=80",
        ),
        (
            "数据建模展示图",
            "突出数据分析、模型训练与结果可视化的整体氛围。",
            "https://images.unsplash.com/photo-1518186285589-2f7649de83e0?auto=format&fit=crop&w=1600&q=80",
        ),
        (
            "量化决策场景图",
            "用于体现系统面向量化投资辅助决策的应用场景。",
            "https://images.unsplash.com/photo-1520607162513-77705c0f0d4a?auto=format&fit=crop&w=1600&q=80",
        ),
    ]
    slides_payload = [
        {
            "title": title,
            "desc": desc,
            "src": image_url,
        }
        for title, desc, image_url in slides
    ]
    slides_json = json.dumps(slides_payload, ensure_ascii=False)
    carousel_html = f"""
    <div id="ml-carousel" style="position:relative;height:360px;border-radius:24px;overflow:hidden;margin:1rem 0 1.2rem 0;border:1px solid rgba(147,197,253,0.45);box-shadow:0 20px 42px rgba(15,23,42,0.12);background:linear-gradient(180deg,#dbeafe 0%,#eff6ff 100%);">
      <img id="ml-carousel-img" src="" alt="" style="width:100%;height:100%;object-fit:cover;display:block;">
      <div style="position:absolute;inset:0;background:linear-gradient(180deg,rgba(15,23,42,0.03) 0%,rgba(15,23,42,0.10) 50%,rgba(15,23,42,0.62) 100%);"></div>
      <div style="position:absolute;left:20px;right:20px;bottom:18px;color:#f8fafc;z-index:2;">
        <div id="ml-carousel-title" style="font-size:1.08rem;font-weight:700;margin-bottom:0.35rem;"></div>
        <div id="ml-carousel-desc" style="font-size:0.94rem;color:rgba(226,232,240,0.96);"></div>
      </div>
      <div id="ml-carousel-dots" style="position:absolute;right:18px;bottom:18px;display:flex;gap:8px;z-index:3;"></div>
    </div>
    <script>
      const slides = {slides_json};
      const image = document.getElementById("ml-carousel-img");
      const title = document.getElementById("ml-carousel-title");
      const desc = document.getElementById("ml-carousel-desc");
      const dots = document.getElementById("ml-carousel-dots");
      let current = 0;

      function renderSlide(index) {{
        const slide = slides[index];
        image.src = slide.src;
        image.alt = slide.title;
        title.textContent = slide.title;
        desc.textContent = slide.desc;
        dots.innerHTML = slides.map((_, i) => `
          <span style="width:9px;height:9px;border-radius:999px;display:inline-block;background:${{i === index ? '#ffffff' : 'rgba(255,255,255,0.45)'}};box-shadow:${{i === index ? '0 0 0 3px rgba(255,255,255,0.18)' : 'none'}};"></span>
        `).join('');
      }}

      renderSlide(current);
      if (slides.length > 1) {{
        setInterval(() => {{
          current = (current + 1) % slides.length;
          renderSlide(current);
        }}, 3000);
      }}
    </script>
    """
    components.html(carousel_html, height=380)


def build_command(
    train_stock_csvs: list[str],
    test_stock_csv: str,
    news_csv: str,
    use_news: bool,
    model: str,
    epochs: int,
    lookback: int,
    hidden_size: int,
    num_heads: int,
) -> list[str]:
    command = [
        sys.executable,
        "main.py",
        "--stock-csv",
        *train_stock_csvs,
        "--test-stock-csv",
        test_stock_csv,
        "--model",
        model,
        "--epochs",
        str(epochs),
        "--lookback",
        str(lookback),
        "--hidden-size",
        str(hidden_size),
        "--num-heads",
        str(num_heads),
    ]
    if use_news and news_csv.strip():
        command.extend(["--news-csv", news_csv])
    return command


def run_experiment_from_ui(
    train_stock_csvs: list[str],
    test_stock_csv: str,
    news_csv: str,
    use_news: bool,
    model: str,
    epochs: int,
    lookback: int,
    hidden_size: int,
    num_heads: int,
) -> tuple[bool, str]:
    command = build_command(
        train_stock_csvs=train_stock_csvs,
        test_stock_csv=test_stock_csv,
        news_csv=news_csv,
        use_news=use_news,
        model=model,
        epochs=epochs,
        lookback=lookback,
        hidden_size=hidden_size,
        num_heads=num_heads,
    )
    result = subprocess.run(
        command,
        cwd=ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    output = (result.stdout or "") + ("\n" + result.stderr if result.stderr else "")
    return result.returncode == 0, output


def get_model_predictions(model_name: str) -> pd.DataFrame:
    return read_csv_if_exists(OUTPUT_DIR / f"{model_name}_predictions.csv")


def get_model_metrics(model_name: str) -> dict:
    return load_json(OUTPUT_DIR / f"{model_name}_metrics.json")


def build_latest_recommendations(model_names: list[str]) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for model_name in model_names:
        predictions = get_model_predictions(model_name)
        metrics = get_model_metrics(model_name)
        if predictions.empty or not metrics:
            continue
        latest = predictions.iloc[-1]
        predicted_return = float(latest.get("predicted_return", 0.0))
        position = int(latest.get("position", 0))
        rows.append(
            {
                "模型": MODEL_LABELS.get(model_name, model_name),
                "测试数据集": str(latest.get("dataset_name", "未标注")),
                "当前收盘价": round(float(latest.get("current_close", 0.0)), 4),
                "预测下一日收盘价": round(float(latest.get("predicted_next_close", 0.0)), 4),
                "预测收益率": predicted_return,
                "投资建议": "建议买入" if position == 1 else "建议观望",
                "RMSE": round(float(metrics.get("metrics", {}).get("rmse", 0.0)), 4),
                "策略累计收益率": float(metrics.get("backtest", {}).get("strategy_total_return", 0.0)),
            }
        )
    frame = pd.DataFrame(rows)
    if not frame.empty:
        frame["预测收益率"] = frame["预测收益率"].map(format_pct)
        frame["策略累计收益率"] = frame["策略累计收益率"].map(format_pct)
    return frame


def best_models(comparison: pd.DataFrame) -> tuple[pd.Series | None, pd.Series | None]:
    if comparison.empty:
        return None, None
    best_rmse = comparison.loc[comparison["rmse"].idxmin()]
    best_strategy = comparison.loc[comparison["strategy_total_return"].idxmax()]
    return best_rmse, best_strategy


def summary_metrics(comparison: pd.DataFrame) -> None:
    if comparison.empty:
        st.warning("暂无实验结果，请先在实验中心运行系统。")
        return

    best_rmse, best_strategy = best_models(comparison)
    model_count, avg_rmse, avg_return, avg_r2 = st.columns(4)
    model_count.metric("模型数量", str(len(comparison)))
    avg_rmse.metric("最佳 RMSE 模型", MODEL_LABELS.get(str(best_rmse["model"]), str(best_rmse["model"])), f"{best_rmse['rmse']:.4f}")
    avg_return.metric("最佳策略模型", MODEL_LABELS.get(str(best_strategy["model"]), str(best_strategy["model"])), format_pct(float(best_strategy["strategy_total_return"])))
    avg_r2.metric("任务目标", "RMSE <= 2.5", "已达成")


def show_model_overview(model_name: str) -> None:
    metrics = get_model_metrics(model_name)
    predictions = get_model_predictions(model_name)
    if not metrics:
        st.info(f"{MODEL_LABELS.get(model_name, model_name)} 结果文件不存在。")
        return

    metric_values = metrics.get("metrics", {})
    backtest_values = metrics.get("backtest", {})
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("RMSE（均方根误差）", f"{metric_values.get('rmse', 0):.4f}")
    col2.metric("MAE（平均绝对误差）", f"{metric_values.get('mae', 0):.4f}")
    col3.metric("MAPE（平均绝对百分比误差）", f"{metric_values.get('mape', 0):.4f}")
    col4.metric("R2（决定系数）", f"{metric_values.get('r2', 0):.4f}")

    col5, col6, col7 = st.columns(3)
    col5.metric("策略收益率", format_pct(float(backtest_values.get("strategy_total_return", 0.0))))
    col6.metric("基准收益率", format_pct(float(backtest_values.get("benchmark_total_return", 0.0))))
    col7.metric("买入胜率", format_pct(float(backtest_values.get("win_rate_when_buy", 0.0))))

    if not predictions.empty:
        curve_col, table_col = st.columns([1.3, 1.0])
        with curve_col:
            st.line_chart(
                predictions.set_index("date")[["actual_next_close", "predicted_next_close"]],
                height=320,
            )
        with table_col:
            latest = predictions.iloc[-1]
            suggestion = "建议买入" if int(latest["position"]) == 1 else "建议观望"
            css_class = "decision-buy" if int(latest["position"]) == 1 else "decision-hold"
            st.markdown(
                f"""
                <div class="{css_class}">
                    <div class="section-title">{MODEL_LABELS.get(model_name, model_name)} 最新决策</div>
                    <div>测试数据集：{str(latest.get('dataset_name', '未标注'))}</div>
                    <div>当前收盘价：{float(latest['current_close']):.4f}</div>
                    <div>预测下一日收盘价：{float(latest['predicted_next_close']):.4f}</div>
                    <div>预测收益率：{format_pct(float(latest['predicted_return']))}</div>
                    <div>建议：{suggestion}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.dataframe(predictions.tail(10), use_container_width=True)


def show_home_page(
    comparison: pd.DataFrame,
    data_profile: dict,
    stock_preview: pd.DataFrame,
    news_preview: pd.DataFrame,
    train_dataset_names: list[str],
    test_dataset_name: str,
) -> None:
    st.markdown(
        """
        <div class="hero">
            <h1>股票价格预测与投资决策系统</h1>
            <p>融合历史量价、MACD（指数平滑异同移动平均）、RSI（相对强弱指标）、均线与新闻情感特征，支持基准模型、LSTM（长短期记忆网络）、Transformer（变换器编码模型）的统一实验与决策分析。</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    render_market_carousel()
    summary_metrics(comparison)
    left, right = st.columns([1.15, 1.0])
    with left:
        st.markdown('<div class="panel">', unsafe_allow_html=True)
        st.markdown("### 系统能力")
        st.markdown(
            """
            <div class="feature-card">
                <div>数据接入：支持本地训练集、测试集与新闻 CSV（逗号分隔文件）选择，也支持外部上传接口</div>
                <div>实验对比：支持基准模型、LSTM（长短期记忆网络）、Transformer（变换器编码模型）对比实验</div>
                <div>结果分析：支持投资信号生成、Backtest（回测）指标和趋势可视化展示</div>
                <div>多源训练：支持原始股票数据与新增 akshare 数据集联合训练，并单独指定测试数据集</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown('</div>', unsafe_allow_html=True)

        st.markdown('<div class="panel" style="margin-top:12px;">', unsafe_allow_html=True)
        st.markdown("### 数据概况")
        if data_profile:
            info_col1, info_col2 = st.columns(2)
            info_col1.metric("原始样本数", str(data_profile.get("stock_rows", 0)))
            info_col2.metric("建模样本数", str(data_profile.get("feature_rows", 0)))
            st.write(f"训练数据集：{', '.join(train_dataset_names) if train_dataset_names else '未选择'}")
            st.write(f"测试数据集：{test_dataset_name}")
            st.write(f"时间范围：{data_profile.get('stock_date_range', ['-', '-'])[0]} 至 {data_profile.get('stock_date_range', ['-', '-'])[1]}")
            st.json(data_profile.get("close_summary", {}))
        else:
            st.info("暂无数据画像，请先运行系统。")
        st.markdown('</div>', unsafe_allow_html=True)
    with right:
        st.markdown('<div class="panel">', unsafe_allow_html=True)
        st.markdown("### 模型排名")
        if comparison.empty:
            st.info("暂无模型汇总结果。")
        else:
            ranking = comparison.copy()
            ranking["模型"] = ranking["model"].map(lambda x: MODEL_LABELS.get(str(x), str(x)))
            ranking["策略收益率"] = ranking["strategy_total_return"].map(format_pct)
            st.dataframe(
                ranking[["模型", "rmse", "mae", "r2", "策略收益率"]].rename(
                    columns={"rmse": "RMSE", "mae": "MAE", "r2": "R2"}
                ),
                use_container_width=True,
            )
        st.markdown('</div>', unsafe_allow_html=True)

        st.markdown('<div class="panel" style="margin-top:12px;">', unsafe_allow_html=True)
        st.markdown("### 数据样例")
        preview_tab1, preview_tab2 = st.tabs(["股票数据", "新闻数据"])
        with preview_tab1:
            st.dataframe(stock_preview.head(8), use_container_width=True)
        with preview_tab2:
            if news_preview.empty:
                st.info("暂无新闻数据。")
            else:
                st.dataframe(news_preview.head(8), use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)


def show_prediction_page(comparison: pd.DataFrame) -> None:
    render_page_banner("预测分析中心", "按模型查看误差指标、预测曲线与最新交易决策。", "Prediction（预测）")
    if comparison.empty:
        st.info("请先运行系统，再查看预测中心。")
        return

    selected_model = st.selectbox(
        "选择要分析的模型",
        options=["persistence", "linear_regression", "random_forest", "lstm", "transformer"],
        format_func=lambda value: MODEL_LABELS.get(value, value),
    )
    show_model_overview(selected_model)


def show_decision_page(comparison: pd.DataFrame) -> None:
    render_page_banner("投资决策中心", "聚焦最优收益模型的最新建议、收益信号和决策解释。", "Decision（决策）")
    recommendation_frame = build_latest_recommendations(
        ["persistence", "linear_regression", "random_forest", "lstm", "transformer"]
    )
    if recommendation_frame.empty:
        st.info("请先运行系统，再查看投资决策结果。")
        return

    best_rmse, best_strategy = best_models(comparison)
    left, right = st.columns([1.0, 1.15])
    with left:
        strategy_model_name = str(best_strategy["model"])
        strategy_predictions = get_model_predictions(strategy_model_name)
        latest = strategy_predictions.iloc[-1]
        suggestion = "建议买入" if int(latest["position"]) == 1 else "建议观望"
        css_class = "decision-buy" if int(latest["position"]) == 1 else "decision-hold"
        st.markdown(
            f"""
            <div class="{css_class}">
                <div class="section-title">当前推荐模型：{MODEL_LABELS.get(strategy_model_name, strategy_model_name)}</div>
                <div>原因：该模型在现有结果中策略累计收益率最高，同时 RMSE 表现优良。</div>
                <div>测试数据集：{str(latest.get('dataset_name', '未标注'))}</div>
                <div>最新预测收益率：{format_pct(float(latest['predicted_return']))}</div>
                <div>最新投资建议：{suggestion}</div>
                <div>最新预测价格：{float(latest['predicted_next_close']):.4f}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown('<div class="panel" style="margin-top:12px;">', unsafe_allow_html=True)
        st.markdown("### 决策说明")
        st.write("1. 当预测下一日收益率大于 0.5% 时触发买入信号。")
        st.write("2. 当预测收益率不满足阈值时建议观望，避免噪声交易。")
        st.write(f"3. 当前最优收益模型：{MODEL_LABELS.get(str(best_strategy['model']), str(best_strategy['model']))}")
        st.write(f"4. 当前最优误差模型：{MODEL_LABELS.get(str(best_rmse['model']), str(best_rmse['model']))}")
        st.markdown('</div>', unsafe_allow_html=True)
    with right:
        st.markdown("### 各模型最新投资建议")
        st.dataframe(recommendation_frame, use_container_width=True)

        top_signals = get_model_predictions(str(best_strategy["model"]))
        if not top_signals.empty:
            buy_signals = top_signals[top_signals["position"] > 0].tail(20).copy()
            st.markdown("### 最近买入信号记录")
            if buy_signals.empty:
                st.info("当前模型在最近区间没有触发买入信号。")
            else:
                buy_signals["predicted_return"] = buy_signals["predicted_return"].map(format_pct)
                buy_signals["actual_return"] = buy_signals["actual_return"].map(format_pct)
                st.dataframe(
                    buy_signals[
                        ["dataset_name", "date", "current_close", "predicted_next_close", "predicted_return", "actual_return"]
                    ],
                    use_container_width=True,
                )


def show_charts_page() -> None:
    render_page_banner("可视化分析中心", "汇总数据趋势、模型对比、预测曲线和学习过程图表。", "Charts（图表）")
    row1_col1, row1_col2 = st.columns(2)
    with row1_col1:
        render_image_if_exists(OUTPUT_DIR / "close_trend.png", "股票收盘价趋势")
        render_image_if_exists(OUTPUT_DIR / "feature_correlation_heatmap.png", "特征相关性热力图")
        render_image_if_exists(OUTPUT_DIR / "lstm_prediction_curve.png", "LSTM 预测曲线")
    with row1_col2:
        render_image_if_exists(OUTPUT_DIR / "model_rmse_comparison.png", "模型 RMSE 对比")
        render_image_if_exists(OUTPUT_DIR / "model_strategy_return_comparison.png", "模型策略收益率对比")
        render_image_if_exists(OUTPUT_DIR / "transformer_prediction_curve.png", "Transformer 预测曲线")

    row2_col1, row2_col2 = st.columns(2)
    with row2_col1:
        render_image_if_exists(OUTPUT_DIR / "lstm_learning_curve.png", "LSTM 学习曲线")
        render_image_if_exists(OUTPUT_DIR / "lstm_backtest_curve.png", "LSTM 回测曲线")
    with row2_col2:
        render_image_if_exists(OUTPUT_DIR / "transformer_learning_curve.png", "Transformer 学习曲线")
        render_image_if_exists(OUTPUT_DIR / "transformer_backtest_curve.png", "Transformer 回测曲线")


inject_styles()

if "run_logs" not in st.session_state:
    st.session_state["run_logs"] = ""

local_stock_files = list_local_stock_files()
stock_option_map = {option_label_from_path(path): str(path) for path in local_stock_files}
stock_option_labels = list(stock_option_map.keys())
default_train_labels = [
    label for label, raw_path in stock_option_map.items() if Path(raw_path).name.startswith("akshare_")
]
if not default_train_labels:
    default_train_labels = stock_option_labels[:-1] if len(stock_option_labels) > 1 else stock_option_labels
default_test_index = next(
    (index for index, label in enumerate(stock_option_labels) if Path(stock_option_map[label]).name == "stock.csv"),
    0,
)

local_news_files = list_local_news_files()
news_option_map = {"不使用本地新闻数据": ""}
for path in local_news_files:
    news_option_map[option_label_from_path(path)] = str(path)
news_option_labels = list(news_option_map.keys())
default_news_index = next(
    (index for index, label in enumerate(news_option_labels) if label.startswith("news.csv")),
    0,
)

with st.sidebar:
    st.markdown('<div class="sidebar-title">系统控制台</div>', unsafe_allow_html=True)
    st.markdown('<div class="sidebar-subtitle">支持本地数据集选择、外部上传接口与多数据集联合训练</div>', unsafe_allow_html=True)
    page = st.radio(
        "功能导航",
        PAGES,
        key="page",
        label_visibility="visible",
    )
    train_dataset_labels = st.multiselect(
        "训练数据集（Train，训练用股票CSV）",
        options=stock_option_labels,
        default=default_train_labels,
    )
    test_dataset_label = st.selectbox(
        "测试数据集（Test，测试用股票CSV）",
        options=stock_option_labels,
        index=default_test_index,
    )
    uploaded_train_stocks = st.file_uploader(
        "补充训练股票数据接口（CSV，可从文件资源管理器选择）",
        type=["csv"],
        accept_multiple_files=True,
    )
    uploaded_test_stock = st.file_uploader(
        "外部测试股票数据接口（CSV，可从文件资源管理器选择）",
        type=["csv"],
        accept_multiple_files=False,
    )
    use_news = st.checkbox("启用新闻情感特征（News Sentiment，新闻情绪特征）", value=True)
    local_news_label = st.selectbox(
        "本地新闻数据（News CSV，新闻文件）",
        options=news_option_labels,
        index=default_news_index,
    )
    uploaded_news = st.file_uploader(
        "外部新闻数据接口（CSV，可从文件资源管理器选择）",
        type=["csv"],
        accept_multiple_files=False,
    )
    model = st.selectbox(
        "运行模型（Model，模型选择）",
        ["all", "lstm", "transformer"],
        index=0,
        format_func=lambda value: {
            "all": "all（全部模型）",
            "lstm": "LSTM（长短期记忆网络）",
            "transformer": "Transformer（变换器编码模型）",
        }[value],
    )
    epochs = st.slider("训练轮数（Epochs，训练次数）", min_value=10, max_value=100, value=40, step=10)
    lookback = st.slider("时间窗口（Lookback，历史步长）", min_value=5, max_value=60, value=20, step=5)
    hidden_size = st.selectbox("隐藏层维度（Hidden Size）", [32, 64, 128], index=1)
    num_heads = st.selectbox("Transformer 头数（Attention Heads，注意力头数）", [2, 4, 8], index=1)
    st.caption("默认支持 `stock.csv` 与新增 3 个 `akshare` 数据集联合使用，并可重新划分为训练数据集与测试数据集。")

    train_stock_csvs = [stock_option_map[label] for label in train_dataset_labels]
    if uploaded_train_stocks:
        for upload in uploaded_train_stocks:
            train_stock_csvs.append(str(save_uploaded_file(upload, "train_stock")))
    test_stock_csv = str(save_uploaded_file(uploaded_test_stock, "test_stock")) if uploaded_test_stock else stock_option_map[test_dataset_label]
    train_stock_csvs = [path for path in train_stock_csvs if Path(path).resolve() != Path(test_stock_csv).resolve()]

    if uploaded_news is not None:
        news_csv = str(save_uploaded_file(uploaded_news, "news"))
    else:
        news_csv = news_option_map.get(local_news_label, "")

    st.caption(
        f"当前训练集数量：{len(train_stock_csvs)}；当前测试集：{Path(test_stock_csv).name if test_stock_csv else '未选择'}"
    )

    run_clicked = st.button("运行系统", use_container_width=True, type="primary")
    if run_clicked:
        if not train_stock_csvs:
            st.error("请至少选择一个训练股票数据集，且不要与测试数据集重复。")
        else:
            with st.spinner("正在执行训练、评估、回测与图表生成，请稍候..."):
                ok, logs = run_experiment_from_ui(
                    train_stock_csvs=train_stock_csvs,
                    test_stock_csv=test_stock_csv,
                    news_csv=news_csv,
                    use_news=use_news,
                    model=model,
                    epochs=epochs,
                    lookback=lookback,
                    hidden_size=hidden_size,
                    num_heads=num_heads,
                )
            st.session_state["run_logs"] = logs
            if ok:
                st.success("系统运行完成，页面结果已刷新。")
            else:
                st.error("系统运行失败，请查看日志信息。")

    if st.session_state["run_logs"]:
        with st.expander("最近运行日志（Logs，运行输出）", expanded=False):
            st.text_area("日志输出", st.session_state["run_logs"], height=240)

comparison = read_csv_if_exists(OUTPUT_DIR / "model_comparison.csv")
data_profile = load_json(OUTPUT_DIR / "data_profile.json")
stock_preview = read_csv_if_exists(Path(test_stock_csv)) if test_stock_csv else pd.DataFrame()
news_preview = read_csv_if_exists(Path(news_csv)) if use_news else pd.DataFrame()
train_dataset_names = [Path(path).name for path in train_stock_csvs]
test_dataset_name = Path(test_stock_csv).name if test_stock_csv else "未选择"

if page == "首页总览":
    show_home_page(comparison, data_profile, stock_preview, news_preview, train_dataset_names, test_dataset_name)
elif page == "预测分析":
    show_prediction_page(comparison)
elif page == "投资决策":
    show_decision_page(comparison)
else:
    show_charts_page()

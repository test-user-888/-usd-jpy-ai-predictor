
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import streamlit as st
import yfinance as yf

from sklearn.ensemble import (
    RandomForestClassifier,
    RandomForestRegressor
)
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score
)

# =====================================
# 画面設定
# =====================================

st.set_page_config(
    page_title="USD/JPY 1時間AI予測",
    page_icon="📈",
    layout="centered"
)

st.title("📈 USD/JPY AI予測")
st.caption("機械学習による1時間先の為替予測")

st.warning(
    "このアプリは学習・検証用の試作です。"
    "予測結果や検証正解率は将来の利益を保証しません。"
)

# =====================================
# データ取得
# =====================================

@st.cache_data(ttl=900)
def load_data():

    data = yf.download(
        "USDJPY=X",
        period="60d",
        interval="1h",
        auto_adjust=True,
        progress=False,
        threads=False
    )

    if data is None or data.empty:
        raise ValueError("為替データを取得できませんでした。")

    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.get_level_values(0)

    if "Close" not in data.columns:
        raise ValueError("終値データが見つかりません。")

    data = data[["Close"]].copy()
    data["Close"] = pd.to_numeric(
        data["Close"], errors="coerce"
    )

    data = data.dropna()
    data = data[~data.index.duplicated(keep="last")]

    return data


# =====================================
# AI分析用データ作成
# =====================================

def make_features(data):

    close = data["Close"]
    x = pd.DataFrame(index=data.index)

    # 価格変化率
    x["return_1"] = close.pct_change(1)
    x["return_2"] = close.pct_change(2)
    x["return_3"] = close.pct_change(3)
    x["return_6"] = close.pct_change(6)
    x["return_12"] = close.pct_change(12)

    # 移動平均
    x["sma_5"] = close / close.rolling(5).mean() - 1
    x["sma_10"] = close / close.rolling(10).mean() - 1
    x["sma_20"] = close / close.rolling(20).mean() - 1

    # RSI
    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)

    avg_gain = gain.ewm(
        alpha=1/14, min_periods=14
    ).mean()

    avg_loss = loss.ewm(
        alpha=1/14, min_periods=14
    ).mean()

    rs = avg_gain / avg_loss.replace(0, np.nan)
    x["rsi"] = 100 - (100 / (1 + rs))

    # MACD
    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()

    macd = ema12 - ema26
    signal = macd.ewm(span=9, adjust=False).mean()

    x["macd"] = macd / close
    x["macd_signal"] = signal / close

    # 価格変動率
    x["volatility"] = close.pct_change().rolling(12).std()

    # 時刻情報
    x["hour"] = data.index.hour
    x["dayofweek"] = data.index.dayofweek

    return x.replace([np.inf, -np.inf], np.nan)


# =====================================
# AIモデルの作成と検証
# =====================================

def run_prediction(data):

    features = make_features(data)

    # 次の1時間足の価格変化
    target_direction = (
        data["Close"].shift(-1) > data["Close"]
    ).astype(int)

    target_return = np.log(
        data["Close"].shift(-1) / data["Close"]
    )

    dataset = features.copy()
    dataset["direction"] = target_direction
    dataset["future_return"] = target_return

    dataset = dataset.dropna()

    if len(dataset) < 200:
        raise ValueError(
            "AI学習に必要なデータが不足しています。"
        )

    feature_columns = list(features.columns)

    X = dataset[feature_columns]
    y_direction = dataset["direction"]
    y_return = dataset["future_return"]

    # 時系列順に80%学習、20%検証
    split = int(len(dataset) * 0.8)

    X_train = X.iloc[:split]
    X_test = X.iloc[split:]

    y_train = y_direction.iloc[:split]
    y_test = y_direction.iloc[split:]

    return_train = y_return.iloc[:split]
    return_test = y_return.iloc[split:]

    if y_train.nunique() < 2:
        raise ValueError("学習データの上昇・下落区分が不足しています。")

    # 分類モデル
    classifier = RandomForestClassifier(
        n_estimators=300,
        max_depth=8,
        min_samples_leaf=5,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    )

    # 回帰モデル
    regressor = RandomForestRegressor(
        n_estimators=300,
        max_depth=8,
        min_samples_leaf=5,
        random_state=42,
        n_jobs=-1
    )

    classifier.fit(X_train, y_train)
    regressor.fit(X_train, return_train)

    # 過去データで検証
    test_prediction = classifier.predict(X_test)

    accuracy = accuracy_score(
        y_test, test_prediction
    )

    balanced_accuracy = balanced_accuracy_score(
        y_test, test_prediction
    )

    # 最新時点の特徴量
    latest_x = features.iloc[[-1]][feature_columns]

    if latest_x.isna().any().any():
        raise ValueError("最新データの分析に失敗しました。")

    # 最新データで再学習
    final_classifier = RandomForestClassifier(
        n_estimators=300,
        max_depth=8,
        min_samples_leaf=5,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    )

    final_regressor = RandomForestRegressor(
        n_estimators=300,
        max_depth=8,
        min_samples_leaf=5,
        random_state=42,
        n_jobs=-1
    )

    final_classifier.fit(X, y_direction)
    final_regressor.fit(X, y_return)

    # 上昇・下落確率
    probabilities = final_classifier.predict_proba(
        latest_x
    )[0]

    classes = list(final_classifier.classes_)

    up_probability = (
        probabilities[classes.index(1)]
        if 1 in classes else 0.0
    )

    down_probability = (
        probabilities[classes.index(0)]
        if 0 in classes else 0.0
    )

    # 予測変化率
    predicted_log_return = float(
        final_regressor.predict(latest_x)[0]
    )

    change_rate = (
        np.exp(predicted_log_return) - 1
    ) * 100

    current_price = float(data["Close"].iloc[-1])

    predicted_price = (
        current_price * np.exp(predicted_log_return)
    )

    # 方向判定
    if up_probability >= 0.52:
        direction = "上昇予測"
    elif down_probability >= 0.52:
        direction = "下落予測"
    else:
        direction = "判断保留"

    return {
        "current_price": current_price,
        "predicted_price": predicted_price,
        "change_rate": change_rate,
        "direction": direction,
        "up_probability": up_probability * 100,
        "down_probability": down_probability * 100,
        "accuracy": accuracy * 100,
        "balanced_accuracy": balanced_accuracy * 100,
        "data_count": len(data),
        "train_count": split,
        "test_count": len(dataset) - split,
        "timestamp": data.index[-1]
    }


# =====================================
# 最新データ表示
# =====================================

st.subheader("最新データ")

try:
    market_data = load_data()

    latest_price = float(
        market_data["Close"].iloc[-1]
    )

    col1, col2 = st.columns(2)

    with col1:
        st.metric(
            "現在のUSD/JPY価格",
            f"{latest_price:.3f}円"
        )

    with col2:
        st.metric(
            "取得した1時間足データ",
            f"{len(market_data):,}本"
        )

    st.caption(
        f"基準データ時刻：{market_data.index[-1]}"
    )

except Exception as e:
    st.error(f"データ取得エラー：{e}")
    st.stop()


# =====================================
# 予測実行ボタン
# =====================================

st.divider()
st.subheader("AIの1時間後予測")

if st.button(
    "🚀 AI予測を実行する",
    type="primary",
    use_container_width=True
):

    try:
        with st.spinner(
            "AIが過去データを分析しています..."
        ):
            result = run_prediction(market_data)

        st.session_state["prediction_result"] = result

    except Exception as e:
        st.error(f"予測エラー：{e}")

# =====================================
# 予測結果表示
# =====================================

if "prediction_result" in st.session_state:

    result = st.session_state["prediction_result"]

    st.success("AI予測が完了しました")

    st.markdown("### 予測方向")
    st.subheader(result["direction"])

    col1, col2 = st.columns(2)

    with col1:
        st.metric(
            "現在価格",
            f'{result["current_price"]:.3f}円'
        )

    with col2:
        st.metric(
            "1時間後の予測価格",
            f'{result["predicted_price"]:.3f}円',
            f'{result["predicted_price"] - result["current_price"]:+.3f}円'
        )

    st.metric(
        "予測変化率",
        f'{result["change_rate"]:+.4f}%'
    )

    st.markdown("### AIの上昇・下落スコア")

    col1, col2 = st.columns(2)

    with col1:
        st.metric(
            "上昇スコア",
            f'{result["up_probability"]:.1f}%'
        )

    with col2:
        st.metric(
            "下落スコア",
            f'{result["down_probability"]:.1f}%'
        )

    st.progress(
        min(1.0, max(0.0, result["up_probability"] / 100))
    )

    st.info(
        "スコアはRandom Forestのモデル出力です。"
        "校正済みの実際の的中確率ではありません。"
    )

    st.caption(
        f'予測の基準時刻：{result["timestamp"]}'
    )

else:
    st.info(
        "「AI予測を実行する」ボタンを押すと、"
        "1時間後の予測価格と予測変化率が表示されます。"
    )


# =====================================
# 過去データでの検証
# =====================================

st.divider()
st.subheader("過去データでの検証")

if "prediction_result" in st.session_state:

    result = st.session_state["prediction_result"]

    col1, col2 = st.columns(2)

    with col1:
        st.metric(
            "時系列テスト正解率",
            f'{result["accuracy"]:.1f}%'
        )

    with col2:
        st.metric(
            "バランス正解率",
            f'{result["balanced_accuracy"]:.1f}%'
        )

    st.caption(
        f'学習データ：{result["train_count"]:,}行 / '
        f'検証データ：{result["test_count"]:,}行'
    )

    st.caption(
        "過去データでの検証結果であり、将来の成績を保証しません。"
    )

else:
    st.caption(
        "予測を実行すると過去データでの検証結果も表示されます。"
    )


# =====================================
# 為替チャート
# =====================================

st.divider()
st.subheader("直近の為替チャート")

chart_data = market_data.tail(120).copy()

st.line_chart(
    chart_data["Close"],
    use_container_width=True
)

st.caption(
    "データ提供：Yahoo Finance（yfinance経由）。"
    "データの遅延・欠損・取得制限が発生する場合があります。"
)

st.warning(
    "本アプリは学習・検証用です。"
    "実際の売買に利用する前に、十分な検証を行ってください。"
)

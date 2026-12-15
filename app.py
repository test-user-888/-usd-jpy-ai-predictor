import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import streamlit as st
import yfinance as yf

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, balanced_accuracy_score

st.set_page_config(
    page_title="USD/JPY 1時間AI予測",
    page_icon="📈",
    layout="centered"
)

st.title("📈 USD/JPY AI予測")
st.caption("1時間後の方向を機械学習で推定する試作アプリ")
st.warning(
    "これは学習・検証用の試作です。表示される確率は将来の的中確率を保証しません。"
    "売買判断や利益を保証するものではありません。"
)

@st.cache_data(ttl=900)
def load_data():
    # Yahoo FinanceのUSD/JPYデータ。1時間足は取得可能期間に制限があります。
    df = yf.download(
        "USDJPY=X",
        period="60d",
        interval="1h",
        auto_adjust=False,
        progress=False,
        threads=False
    )
    if df is None or df.empty:
        raise ValueError("為替データを取得できませんでした。時間をおいて再読み込みしてください。")

    # yfinanceのバージョンによって列がMultiIndexになる場合に対応
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    needed = ["Open", "High", "Low", "Close"]
    missing = [c for c in needed if c not in df.columns]
    if missing:
        raise ValueError("取得データに必要な価格列がありません: " + ", ".join(missing))

    df = df[needed + (["Volume"] if "Volume" in df.columns else [])].copy()
    for col in needed:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    if "Volume" not in df:
        df["Volume"] = 0.0
    df["Volume"] = pd.to_numeric(df["Volume"], errors="coerce").fillna(0)
    df = df.dropna(subset=needed).sort_index()
    df = df[~df.index.duplicated(keep="last")]

    # 最終行は形成中の1時間足の可能性があるため予測・学習から除外
    if len(df) > 2:
        df = df.iloc[:-1].copy()

    if len(df) < 200:
        raise ValueError(f"データ件数が不足しています（現在 {len(df)} 本）。")
    return df


def make_features(raw):
    x = raw.copy()
    close = x["Close"]
    high = x["High"]
    low = x["Low"]
    open_ = x["Open"]

    x["return_1"] = close.pct_change(1)
    x["return_2"] = close.pct_change(2)
    x["return_3"] = close.pct_change(3)
    x["return_6"] = close.pct_change(6)
    x["return_12"] = close.pct_change(12)

    x["sma_5_ratio"] = close / close.rolling(5).mean() - 1
    x["sma_12_ratio"] = close / close.rolling(12).mean() - 1
    x["sma_24_ratio"] = close / close.rolling(24).mean() - 1

    delta = close.diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    rs = gain / loss.replace(0, np.nan)
    x["rsi_14"] = 100 - (100 / (1 + rs))

    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    macd = ema12 - ema26
    signal = macd.ewm(span=9, adjust=False).mean()
    x["macd_ratio"] = macd / close
    x["macd_signal_ratio"] = signal / close
    x["macd_hist_ratio"] = (macd - signal) / close

    x["volatility_6"] = x["return_1"].rolling(6).std()
    x["volatility_24"] = x["return_1"].rolling(24).std()
    x["candle_body"] = (close - open_) / open_
    x["candle_range"] = (high - low) / close
    x["close_position"] = (close - low) / (high - low).replace(0, np.nan)

    # 時刻情報（データのタイムゾーンは取得元のまま利用）
    idx = x.index
    x["hour"] = idx.hour
    x["dayofweek"] = idx.dayofweek

    return x.replace([np.inf, -np.inf], np.nan)


FEATURES = [
    "return_1", "return_2", "return_3", "return_6", "return_12",
    "sma_5_ratio", "sma_12_ratio", "sma_24_ratio",
    "rsi_14", "macd_ratio", "macd_signal_ratio", "macd_hist_ratio",
    "volatility_6", "volatility_24", "candle_body", "candle_range",
    "close_position", "hour", "dayofweek"
]


def prepare_training_data(raw):
    feat = make_features(raw)
    # 1本先（約1時間後）の終値が現在より高ければ1、そうでなければ0
    feat["target"] = (raw["Close"].shift(-1) > raw["Close"]).astype(int)
    # 最後の行は次の足の正解がまだ存在しない
    feat.loc[feat.index[-1], "target"] = np.nan
    data = feat[FEATURES + ["target"]].dropna().copy()
    data["target"] = data["target"].astype(int)
    return feat, data


def train_and_predict(raw):
    feat, data = prepare_training_data(raw)
    if len(data) < 150:
        raise ValueError(f"学習に使えるデータが不足しています（{len(data)}行）。")

    split = int(len(data) * 0.8)
    train = data.iloc[:split]
    test = data.iloc[split:]

    if train["target"].nunique() < 2 or test["target"].nunique() < 2:
        raise ValueError("上昇・下降の両方のデータが不足しています。")

    model = RandomForestClassifier(
        n_estimators=300,
        max_depth=5,
        min_samples_leaf=8,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    )
    model.fit(train[FEATURES], train["target"])

    test_pred = model.predict(test[FEATURES])
    accuracy = accuracy_score(test["target"], test_pred)
    balanced = balanced_accuracy_score(test["target"], test_pred)

    latest = feat[FEATURES].dropna().iloc[[-1]]
    probabilities = model.predict_proba(latest)[0]
    class_to_prob = dict(zip(model.classes_, probabilities))
    down_prob = float(class_to_prob.get(0, 0.0))
    up_prob = float(class_to_prob.get(1, 0.0))

    return {
        "model": model,
        "up": up_prob,
        "down": down_prob,
        "accuracy": accuracy,
        "balanced": balanced,
        "train_rows": len(train),
        "test_rows": len(test),
        "latest_time": latest.index[-1],
        "latest_close": float(raw.loc[latest.index[-1], "Close"]),
        "data": raw,
    }


with st.sidebar:
    st.header("設定")
    st.write("通貨ペア：USD/JPY")
    st.write("予測対象：次の1時間足")
    st.write("データ更新：15分ごと（キャッシュ）")
    if st.button("データを再取得"):
        st.cache_data.clear()
        st.rerun()

try:
    with st.spinner("為替データを取得し、AIモデルを学習しています..."):
        raw = load_data()
        result = train_and_predict(raw)

    st.subheader("最新データ")
    col1, col2 = st.columns(2)
    col1.metric("直近の終値", f"{result['latest_close']:.3f}")
    col2.metric("取得した1時間足", f"{len(raw):,}本")
    st.caption(f"基準となる足の時刻：{result['latest_time']}（取得元の時刻）")

    st.subheader("AIの1時間後予測")
    up = result["up"]
    down = result["down"]
    confidence = max(up, down)

    if confidence < 0.58:
        direction = "判断保留"
        color = "off"
        explanation = "モデルの出力が拮抗しています。方向を決め打ちしない設定です。"
    elif up > down:
        direction = "上昇 ↑"
        color = "normal"
        explanation = "モデルは次の1時間足が上昇する側をやや優勢と判定しました。"
    else:
        direction = "下降 ↓"
        color = "normal"
        explanation = "モデルは次の1時間足が下降する側をやや優勢と判定しました。"

    st.metric("予測方向", direction)
    st.write(explanation)

    c1, c2 = st.columns(2)
    c1.metric("上昇スコア", f"{up * 100:.1f}%")
    c2.metric("下降スコア", f"{down * 100:.1f}%")
    st.progress(float(np.clip(up, 0, 1)), text="上昇スコア（モデル出力）")

    st.info(
        "上昇・下降スコアはRandom Forestのクラス確率であり、"
        "校正済みの実際の的中確率ではありません。"
    )

    st.subheader("過去データでの検証")
    a, b = st.columns(2)
    a.metric("時系列テスト正解率", f"{result['accuracy'] * 100:.1f}%")
    b.metric("バランス正解率", f"{result['balanced'] * 100:.1f}%")
    st.caption(
        f"古いデータ約80%で学習し、新しいデータ約20%で検証。"
        f"学習 {result['train_rows']:,}行／検証 {result['test_rows']:,}行。"
        "過去の検証成績は将来の成績を保証しません。"
    )

    st.subheader("直近の為替チャート")
    chart_data = raw[["Close"]].tail(120).rename(columns={"Close": "USD/JPY"})
    st.line_chart(chart_data)

    st.caption(
        "データ提供：Yahoo Finance（yfinance経由）。"
        "データの遅延・欠損・取得制限が発生する場合があります。"
        "投資助言ではなく、実際の売買前にデモ環境で十分に検証してください。"
    )

except Exception as e:
    st.error("アプリのデータ取得または計算でエラーが発生しました。")
    st.code(str(e))
    st.write("少し時間をおいて「データを再取得」を試してください。")

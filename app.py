import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import streamlit as st
import yfinance as yf

from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import accuracy_score, balanced_accuracy_score, mean_absolute_error

# =========================================================
# USD/JPY AI予測アプリ Ver.3
# 予測期間：1日・3日・1週間・2週間
# =========================================================

st.set_page_config(
    page_title="USD/JPY AI中期予測",
    page_icon="📈",
    layout="wide"
)

st.title("📈 USD/JPY AI中期予測")
st.caption("1日・3日・1週間・2週間後の方向と価格を機械学習で推定する試作アプリ")

st.warning(
    "このアプリは学習・検証用の試作です。予測確率や予測価格は将来の結果を保証しません。"
    "実際の売買判断や利益を保証するものではありません。"
)

HORIZONS = {
    "1日後": 1,
    "3日後": 3,
    "1週間後（5営業日）": 5,
    "2週間後（10営業日）": 10,
}

FEATURE_COLUMNS = [
    "return_1", "return_2", "return_3", "return_5",
    "return_10", "return_20",
    "sma_ratio_5", "sma_ratio_10", "sma_ratio_20",
    "sma_ratio_50", "volatility_5", "volatility_10",
    "volatility_20", "rsi_14", "momentum_10",
    "high_low_range", "open_close_change"
]


@st.cache_data(ttl=900)
def load_data():
    data = yf.download(
        "USDJPY=X",
        period="10y",
        interval="1d",
        auto_adjust=False,
        progress=False,
        threads=False
    )

    if data is None or data.empty:
        raise ValueError("為替データを取得できませんでした。時間をおいて再試行してください。")

    # yfinanceの列がMultiIndexの場合に対応
    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.get_level_values(0)

    needed = ["Open", "High", "Low", "Close"]
    missing = [c for c in needed if c not in data.columns]
    if missing:
        raise ValueError("取得データに必要な価格列がありません: " + ", ".join(missing))

    data = data[needed].copy()
    for col in needed:
        data[col] = pd.to_numeric(data[col], errors="coerce")

    data = data.dropna()
    data = data[~data.index.duplicated(keep="last")]
    return data.sort_index()


def make_features(raw):
    df = raw.copy()
    close = df["Close"]

    # 過去の価格変化
    for n in [1, 2, 3, 5, 10, 20]:
        df[f"return_{n}"] = close.pct_change(n)

    # 移動平均との位置関係
    for n in [5, 10, 20, 50]:
        ma = close.rolling(n).mean()
        df[f"sma_ratio_{n}"] = close / ma - 1

    # 価格変動の大きさ
    daily_return = close.pct_change()
    for n in [5, 10, 20]:
        df[f"volatility_{n}"] = daily_return.rolling(n).std()

    # RSI（14日）
    delta = close.diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    rs = gain / loss.replace(0, np.nan)
    df["rsi_14"] = 100 - (100 / (1 + rs))

    # モメンタム、日中値幅、始値から終値の変化
    df["momentum_10"] = close / close.shift(10) - 1
    df["high_low_range"] = (df["High"] - df["Low"]) / close
    df["open_close_change"] = (df["Close"] - df["Open"]) / df["Open"]

    df = df.replace([np.inf, -np.inf], np.nan)
    return df


def train_and_predict(feature_data, horizon):
    # 予測対象は「現在の終値からh営業日後の終値」
    work = feature_data.copy()
    work["future_close"] = work["Close"].shift(-horizon)
    work["target_up"] = (
        work["future_close"] > work["Close"]
    ).astype(float)

    # 未来価格が存在しない最新行は学習・検証から除外
    known = work.dropna(subset=FEATURE_COLUMNS + ["future_close"]).copy()
    latest = feature_data.dropna(subset=FEATURE_COLUMNS).iloc[[-1]].copy()

    if len(known) < 300:
        raise ValueError("学習データが不足しています。データ取得期間を確認してください。")

    X = known[FEATURE_COLUMNS]
    y_class = known["target_up"].astype(int)
    y_price = known["future_close"].astype(float)

    # 時系列順に分割（未来のデータを過去の学習に混ぜない）
    split = int(len(known) * 0.80)
    if split < 150 or len(known) - split < 30:
        raise ValueError("検証用データが不足しています。")

    X_train, X_test = X.iloc[:split], X.iloc[split:]
    yc_train, yc_test = y_class.iloc[:split], y_class.iloc[split:]
    yp_train, yp_test = y_price.iloc[:split], y_price.iloc[split:]

    clf_test = RandomForestClassifier(
        n_estimators=250,
        max_depth=6,
        min_samples_leaf=5,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    )
    reg_test = RandomForestRegressor(
        n_estimators=250,
        max_depth=6,
        min_samples_leaf=5,
        random_state=42,
        n_jobs=-1
    )

    clf_test.fit(X_train, yc_train)
    reg_test.fit(X_train, yp_train)

    test_pred = clf_test.predict(X_test)
    test_prob = clf_test.predict_proba(X_test)
    test_price_pred = reg_test.predict(X_test)

    # クラス0/1の列位置を安全に取得
    class_list = list(clf_test.classes_)
    if 1 in class_list:
        up_col = class_list.index(1)
        test_up_probability = test_prob[:, up_col]
    else:
        test_up_probability = np.zeros(len(X_test))

    # 予測方向の精度
    direction_pred = (test_up_probability >= 0.5).astype(int)
    acc = accuracy_score(yc_test, direction_pred)
    bal_acc = balanced_accuracy_score(yc_test, direction_pred)
    mae = mean_absolute_error(yp_test, test_price_pred)

    # 全ての確定済みデータで最終モデルを再学習
    clf_final = RandomForestClassifier(
        n_estimators=250,
        max_depth=6,
        min_samples_leaf=5,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    )
    reg_final = RandomForestRegressor(
        n_estimators=250,
        max_depth=6,
        min_samples_leaf=5,
        random_state=42,
        n_jobs=-1
    )
    clf_final.fit(X, y_class)
    reg_final.fit(X, y_price)

    latest_x = latest[FEATURE_COLUMNS]
    probabilities = clf_final.predict_proba(latest_x)[0]
    final_classes = list(clf_final.classes_)

    up_probability = (
        float(probabilities[final_classes.index(1)])
        if 1 in final_classes else 0.0
    )
    down_probability = 1.0 - up_probability
    predicted_price = float(reg_final.predict(latest_x)[0])
    current_price = float(latest["Close"].iloc[0])
    change_percent = (predicted_price / current_price - 1) * 100

    if up_probability >= 0.60:
        signal = "上昇優勢（買い検討）"
    elif up_probability <= 0.40:
        signal = "下降優勢（売り検討）"
    else:
        signal = "方向感が弱い（見送り）"

    return {
        "current": current_price,
        "predicted": predicted_price,
        "change": change_percent,
        "up": up_probability,
        "down": down_probability,
        "accuracy": acc,
        "balanced_accuracy": bal_acc,
        "mae": mae,
        "signal": signal,
        "test_count": len(X_test),
        "data_count": len(known),
    }


# =========================================================
# 画面操作
# =========================================================

col_a, col_b = st.columns([2, 1])
with col_a:
    st.write("データ元：Yahoo Finance（USDJPY=X）")
with col_b:
    if st.button("🔄 為替データを更新"):
        st.cache_data.clear()
        st.rerun()

try:
    raw_data = load_data()
    features = make_features(raw_data)
    features = features.dropna(subset=FEATURE_COLUMNS)

    if features.empty:
        st.error("予測に必要なデータがありません。")
        st.stop()

    current_price = float(raw_data["Close"].iloc[-1])
    latest_date = raw_data.index[-1]

    st.subheader("現在の為替情報")
    c1, c2, c3 = st.columns(3)
    c1.metric("USD/JPY 現在価格", f"{current_price:.3f} 円")
    c2.metric("最終データ日", latest_date.strftime("%Y-%m-%d"))
    c3.metric("取得データ数", f"{len(raw_data):,} 日分")

    st.caption(
        "Yahoo Financeの為替データは遅延・欠損する場合があります。"
        "表示価格が取引会社の実際の売買価格と一致するとは限りません。"
    )

    st.divider()
    st.subheader("予測期間別 AI分析")

    if st.button("🤖 すべての期間を予測する", type="primary", use_container_width=True):
        st.session_state["run_forecast"] = True

    if st.session_state.get("run_forecast", False):
        results = {}

        progress = st.progress(0)
        status = st.empty()

        for i, (label, horizon) in enumerate(HORIZONS.items()):
            status.write(f"{label}を分析中...")
            results[label] = train_and_predict(features, horizon)
            progress.progress((i + 1) / len(HORIZONS))

        status.success("予測が完了しました。")
        progress.empty()
        st.session_state["forecast_results"] = results

    if "forecast_results" in st.session_state:
        results = st.session_state["forecast_results"]

        for label, result in results.items():
            with st.container(border=True):
                st.subheader(label)

                p1, p2, p3 = st.columns(3)
                p1.metric(
                    "予測価格",
                    f"{result['predicted']:.3f} 円",
                    f"{result['change']:+.2f}%"
                )
                p2.metric(
                    "上昇確率",
                    f"{result['up'] * 100:.1f}%"
                )
                p3.metric(
                    "下降確率",
                    f"{result['down'] * 100:.1f}%"
                )

                if result["up"] >= 0.60:
                    st.success(result["signal"])
                elif result["up"] <= 0.40:
                    st.error(result["signal"])
                else:
                    st.info(result["signal"])

                st.write("**過去データによる時系列検証**")
                m1, m2, m3 = st.columns(3)
                m1.metric("方向的中率", f"{result['accuracy'] * 100:.1f}%")
                m2.metric("均衡正解率", f"{result['balanced_accuracy'] * 100:.1f}%")
                m3.metric("価格予測MAE", f"{result['mae']:.3f} 円")

                st.caption(
                    f"検証データ：{result['test_count']}件／"
                    f"学習・検証対象データ：{result['data_count']}件。"
                    "過去の検証成績は将来の成績を保証しません。"
                )

        st.divider()
        st.subheader("予測結果の一覧")

        summary_rows = []
        for label, result in results.items():
            summary_rows.append({
                "予測期間": label,
                "予測価格（円）": round(result["predicted"], 3),
                "変化率（%）": round(result["change"], 2),
                "上昇確率（%）": round(result["up"] * 100, 1),
                "下降確率（%）": round(result["down"] * 100, 1),
                "判断": result["signal"],
                "方向的中率（%）": round(result["accuracy"] * 100, 1),
            })

        st.dataframe(
            pd.DataFrame(summary_rows),
            use_container_width=True,
            hide_index=True
        )

        st.info(
            "注意：上昇確率・下降確率はモデル内部の推定値であり、"
            "実際にその確率で相場が動くことを保証するものではありません。"
            "スプレッド、スワップ、約定価格、経済イベントを考慮した"
            "デモ取引での検証を先に行ってください。"
        )

    else:
        st.info("「すべての期間を予測する」を押すと、4つの期間をまとめて分析します。")

    st.divider()
    st.subheader("価格推移")
    st.line_chart(raw_data["Close"].tail(180))

except Exception as e:
    st.error("処理中に問題が発生しました。")
    st.write(str(e))
    st.info(
        "インターネット接続を確認し、少し時間をおいてから"
        "「為替データを更新」を押してください。"
    )

st.caption(
    "本アプリは学習・研究用です。自動発注機能はありません。"
    "実際の取引には利用者自身の確認と判断が必要です。"
)

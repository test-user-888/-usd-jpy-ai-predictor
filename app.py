
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import streamlit as st
import yfinance as yf

from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    mean_absolute_error
)

# =========================================================
# USD/JPY AI予測アプリ Ver.4
# 価格誤差の原因調査・改善版
# =========================================================

st.set_page_config(
    page_title="USD/JPY AI中期予測",
    page_icon="📈",
    layout="wide"
)

st.title("📈 USD/JPY AI中期予測 Ver.4")

st.caption(
    "1日・3日・1週間・2週間後の価格と方向を予測し、"
    "AIの精度を検証するアプリ"
)

st.warning(
    "このアプリは研究・検証用です。"
    "予測価格や確率は将来の結果を保証しません。"
)

HORIZONS = {
    "1日後": 1,
    "3日後": 3,
    "1週間後（5営業日）": 5,
    "2週間後（10営業日）": 10,
}

FEATURE_COLUMNS = [
    "return_1", "return_2", "return_3",
    "return_5", "return_10", "return_20",
    "sma_ratio_5", "sma_ratio_10",
    "sma_ratio_20", "sma_ratio_50",
    "volatility_5", "volatility_10",
    "volatility_20", "rsi_14",
    "momentum_10", "high_low_range",
    "open_close_change"
]


# =========================================================
# データ取得
# =========================================================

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
        raise ValueError("為替データを取得できませんでした。")

    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.get_level_values(0)

    needed = ["Open", "High", "Low", "Close"]

    missing = [
        c for c in needed
        if c not in data.columns
    ]

    if missing:
        raise ValueError(
            "必要な価格データがありません: "
            + ", ".join(missing)
        )

    data = data[needed].copy()

    for col in needed:
        data[col] = pd.to_numeric(
            data[col],
            errors="coerce"
        )

    data = data.dropna()

    data = data[
        ~data.index.duplicated(keep="last")
    ]

    return data.sort_index()


# =========================================================
# AI分析用データ作成
# =========================================================

def make_features(raw):

    df = raw.copy()

    close = df["Close"]

    # 過去の価格変化率
    for n in [1, 2, 3, 5, 10, 20]:

        df[f"return_{n}"] = close.pct_change(n)

    # 移動平均との位置関係
    for n in [5, 10, 20, 50]:

        ma = close.rolling(n).mean()

        df[f"sma_ratio_{n}"] = (
            close / ma - 1
        )

    # 価格変動率
    daily_return = close.pct_change()

    for n in [5, 10, 20]:

        df[f"volatility_{n}"] = (
            daily_return.rolling(n).std()
        )

    # RSI
    delta = close.diff()

    gain = delta.clip(lower=0).rolling(14).mean()

    loss = (
        -delta.clip(upper=0)
    ).rolling(14).mean()

    rs = gain / loss.replace(0, np.nan)

    df["rsi_14"] = (
        100 - (100 / (1 + rs))
    )

    # モメンタム
    df["momentum_10"] = (
        close / close.shift(10) - 1
    )

    # 日中値幅
    df["high_low_range"] = (
        (df["High"] - df["Low"]) / close
    )

    # 始値と終値の変化率
    df["open_close_change"] = (
        (df["Close"] - df["Open"]) / df["Open"]
    )

    df = df.replace(
        [np.inf, -np.inf],
        np.nan
    )

    return df


# =========================================================
# AIモデル
# =========================================================

def train_and_predict(feature_data, horizon):

    work = feature_data.copy()

    # 将来の価格
    work["future_close"] = (
        work["Close"].shift(-horizon)
    )

    # 将来の価格変化率
    work["future_return"] = (
        work["future_close"] / work["Close"] - 1
    )

    # 上昇・下降判定
    work["target_up"] = (
        work["future_return"] > 0
    ).astype(int)

    # 学習対象
    known = work.dropna(
        subset=FEATURE_COLUMNS + [
            "future_close",
            "future_return"
        ]
    ).copy()

    latest = feature_data.dropna(
        subset=FEATURE_COLUMNS
    ).iloc[[-1]].copy()

    if len(known) < 300:
        raise ValueError(
            "学習データが不足しています。"
        )

    X = known[FEATURE_COLUMNS]

    y_class = known["target_up"].astype(int)

    # 価格そのものではなく変化率を学習
    y_return = known["future_return"].astype(float)

    # 時系列順に分割
    split = int(len(known) * 0.80)

    # 予測期間分の空白を設ける
    train_end = split - horizon

    if train_end < 150:
        raise ValueError(
            "学習データが不足しています。"
        )

    if len(known) - split < 30:
        raise ValueError(
            "検証データが不足しています。"
        )

    X_train = X.iloc[:train_end]
    X_test = X.iloc[split:]

    yc_train = y_class.iloc[:train_end]
    yc_test = y_class.iloc[split:]

    yr_train = y_return.iloc[:train_end]
    yr_test = y_return.iloc[split:]

    # 分類モデル
    clf_test = RandomForestClassifier(
        n_estimators=250,
        max_depth=6,
        min_samples_leaf=5,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    )

    # 変化率予測モデル
    reg_test = RandomForestRegressor(
        n_estimators=250,
        max_depth=6,
        min_samples_leaf=5,
        random_state=42,
        n_jobs=-1
    )

    clf_test.fit(X_train, yc_train)

    reg_test.fit(X_train, yr_train)

    # 検証データの予測
    test_prob = clf_test.predict_proba(X_test)

    test_return_pred = reg_test.predict(X_test)

    # 上昇確率
    class_list = list(clf_test.classes_)

    if 1 in class_list:

        up_col = class_list.index(1)

        test_up_probability = test_prob[:, up_col]

    else:

        test_up_probability = np.zeros(len(X_test))

    direction_pred = (
        test_up_probability >= 0.5
    ).astype(int)

    # 方向精度
    acc = accuracy_score(
        yc_test,
        direction_pred
    )

    bal_acc = balanced_accuracy_score(
        yc_test,
        direction_pred
    )

    # 実際の価格
    actual_price = known.loc[
        X_test.index,
        "future_close"
    ].astype(float)

    # 検証時点の現在価格
    current_test_price = known.loc[
        X_test.index,
        "Close"
    ].astype(float)

    # 変化率から価格を計算
    predicted_test_price = (
        current_test_price.values
        * (1 + test_return_pred)
    )

    predicted_test_price = pd.Series(
        predicted_test_price,
        index=X_test.index
    )

    # AIのMAE
    mae = mean_absolute_error(
        actual_price,
        predicted_test_price
    )

    # 単純予測（価格据え置き）のMAE
    baseline_mae = mean_absolute_error(
        actual_price,
        current_test_price
    )

    # 最大誤差
    absolute_errors = np.abs(
        actual_price.values
        - predicted_test_price.values
    )

    max_error = float(
        np.max(absolute_errors)
    )

    # 平均価格
    actual_mean = float(
        actual_price.mean()
    )

    predicted_mean = float(
        predicted_test_price.mean()
    )

    baseline_mean = float(
        current_test_price.mean()
    )

    # 誤差の一覧
    detail = pd.DataFrame({

        "検証日": X_test.index.strftime("%Y-%m-%d"),

        "現在価格": current_test_price.values,

        "実際の将来価格": actual_price.values,

        "AI予測価格": predicted_test_price.values,

        "単純予測価格": current_test_price.values,

        "AI絶対誤差": absolute_errors

    })

    # =====================================================
    # 全確定データで最終モデルを再学習
    # =====================================================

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

    reg_final.fit(X, y_return)

    latest_x = latest[FEATURE_COLUMNS]

    probabilities = clf_final.predict_proba(
        latest_x
    )[0]

    final_classes = list(clf_final.classes_)

    if 1 in final_classes:

        up_probability = float(
            probabilities[final_classes.index(1)]
        )

    else:

        up_probability = 0.0

    down_probability = 1.0 - up_probability

    # 現在価格
    current_price = float(
        latest["Close"].iloc[0]
    )

    # 将来の変化率
    predicted_return = float(
        reg_final.predict(latest_x)[0]
    )

    # 将来価格
    predicted_price = (
        current_price * (1 + predicted_return)
    )

    change_percent = predicted_return * 100

    # 売買方向の参考表示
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

        "baseline_mae": baseline_mae,

        "max_error": max_error,

        "actual_mean": actual_mean,

        "predicted_mean": predicted_mean,

        "baseline_mean": baseline_mean,

        "signal": signal,

        "test_count": len(X_test),

        "data_count": len(known),

        "detail": detail

    }


# =========================================================
# メイン画面
# =========================================================

col_a, col_b = st.columns([2, 1])

with col_a:

    st.write(
        "データ元：Yahoo Finance（USDJPY=X）"
    )

with col_b:

    if st.button("🔄 為替データを更新"):

        st.cache_data.clear()

        st.session_state.pop(
            "forecast_results",
            None
        )

        st.rerun()


try:

    raw_data = load_data()

    features = make_features(raw_data)

    features = features.dropna(
        subset=FEATURE_COLUMNS
    )

    if features.empty:

        st.error("予測用データがありません。")

        st.stop()

    current_price = float(
        raw_data["Close"].iloc[-1]
    )

    latest_date = raw_data.index[-1]

    # =====================================================
    # 現在の為替情報
    # =====================================================

    st.subheader("現在の為替情報")

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "USD/JPY現在価格",
        f"{current_price:.3f} 円"
    )

    c2.metric(
        "最終データ日",
        latest_date.strftime("%Y-%m-%d")
    )

    c3.metric(
        "取得データ数",
        f"{len(raw_data):,} 日分"
    )

    st.caption(
        "為替データはYahoo Financeから取得しています。"
        "実際の取引価格とは異なる場合があります。"
    )

    st.divider()

    # =====================================================
    # AI予測
    # =====================================================

    st.subheader("予測期間別 AI分析")

    if st.button(
        "🤖 すべての期間を予測する",
        type="primary",
        use_container_width=True
    ):

        results = {}

        progress = st.progress(0)

        status = st.empty()

        for i, (label, horizon) in enumerate(
            HORIZONS.items()
        ):

            status.write(
                f"{label}を分析中..."
            )

            results[label] = train_and_predict(
                features,
                horizon
            )

            progress.progress(
                (i + 1) / len(HORIZONS)
            )

        st.session_state["forecast_results"] = results

        status.success("予測が完了しました。")

        progress.empty()

    # =====================================================
    # 結果表示
    # =====================================================

    if "forecast_results" in st.session_state:

        results = st.session_state[
            "forecast_results"
        ]

        for label, result in results.items():

            with st.container(border=True):

                st.subheader(label)

                p1, p2, p3 = st.columns(3)

                p1.metric(
                    "AI予測価格",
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

                st.divider()

                st.write("### 過去データによる精度検証")

                m1, m2, m3 = st.columns(3)

                m1.metric(
                    "方向的中率",
                    f"{result['accuracy'] * 100:.1f}%"
                )

                m2.metric(
                    "均衡正解率",
                    f"{result['balanced_accuracy'] * 100:.1f}%"
                )

                m3.metric(
                    "AI価格MAE",
                    f"{result['mae']:.3f} 円"
                )

                st.write("### MAEの原因調査")

                d1, d2, d3 = st.columns(3)

                d1.metric(
                    "単純予測MAE",
                    f"{result['baseline_mae']:.3f} 円"
                )

                d2.metric(
                    "最大誤差",
                    f"{result['max_error']:.3f} 円"
                )

                d3.metric(
                    "検証件数",
                    f"{result['test_count']} 件"
                )

                st.write("### 価格水準の比較")

                a1, a2, a3 = st.columns(3)

                a1.metric(
                    "実際の平均価格",
                    f"{result['actual_mean']:.3f} 円"
                )

                a2.metric(
                    "AI予測の平均価格",
                    f"{result['predicted_mean']:.3f} 円"
                )

                a3.metric(
                    "単純予測の平均価格",
                    f"{result['baseline_mean']:.3f} 円"
                )

                # AIと単純予測の比較
                if result["mae"] < result["baseline_mae"]:

                    st.success(
                        "AIは単純予測よりMAEが小さくなっています。"
                    )

                else:

                    st.warning(
                        "AIは単純予測を上回っていません。"
                        "モデルの改善が必要です。"
                    )

                # 検証データの価格比較
                st.write("### 実際の価格とAI予測価格")

                chart_data = result["detail"].copy()

                chart_data = chart_data.set_index(
                    "検証日"
                )

                st.line_chart(
                    chart_data[
                        [
                            "実際の将来価格",
                            "AI予測価格",
                            "単純予測価格"
                        ]
                    ]
                )

                # 検証データの詳細
                with st.expander(
                    "検証データの詳細を見る"
                ):

                    st.dataframe(
                        result["detail"].tail(50),
                        use_container_width=True,
                        hide_index=True
                    )

                st.caption(
                    f"学習・検証対象データ："
                    f"{result['data_count']}件。"
                    "検証期間の先頭には予測期間分の"
                    "学習データ除外区間を設けています。"
                )

        # =================================================
        # 全期間の一覧
        # =================================================

        st.divider()

        st.subheader("4期間の予測結果一覧")

        summary_rows = []

        for label, result in results.items():

            summary_rows.append({

                "予測期間": label,

                "予測価格": round(
                    result["predicted"], 3
                ),

                "変化率": round(
                    result["change"], 2
                ),

                "上昇確率": round(
                    result["up"] * 100, 1
                ),

                "方向的中率": round(
                    result["accuracy"] * 100, 1
                ),

                "AI MAE": round(
                    result["mae"], 3
                ),

                "単純予測MAE": round(
                    result["baseline_mae"], 3
                )

            })

        st.dataframe(
            pd.DataFrame(summary_rows),
            use_container_width=True,
            hide_index=True
        )

        st.info(
            "MAEは価格の平均絶対誤差です。"
            "単純予測MAEと比較し、AIが改善しているか確認してください。"
            "過去の成績は将来の利益を保証しません。"
        )

    else:

        st.info(
            "「すべての期間を予測する」を押すと、"
            "4つの期間をまとめて分析します。"
        )

    # =====================================================
    # 為替価格推移
    # =====================================================

    st.divider()

    st.subheader("USD/JPY価格推移")

    st.line_chart(
        raw_data["Close"].tail(180)
    )

except Exception as e:

    st.error(
        "処理中に問題が発生しました。"
    )

    st.write(str(e))

    st.info(
        "インターネット接続を確認して、"
        "為替データを更新してください。"
    )


st.caption(
    "本アプリは研究・検証用です。"
    "自動発注機能はありません。"
    "実際の取引には十分な検証が必要です。"
)

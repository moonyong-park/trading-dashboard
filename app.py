import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from xgboost import XGBClassifier
import feedparser
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from deep_translator import GoogleTranslator
from datetime import datetime

st.set_page_config(page_title="AI 자산 관리 시스템", layout="wide", initial_sidebar_state="expanded")

# 최신 웹 트렌드(Glassmorphism, 미니멀리즘) 반영 CSS
st.markdown("""
<style>
    @import url('https://cdn.jsdelivr.net/gh/orioncactus/pretendard/dist/web/static/pretendard.css');
    html, body, [class*="css"]  { /* 폰트 강제 재정의 */
        font-family: 'Pretendard', 'Inter', -apple-system, sans-serif !important;
    }
    /* Metric(숫자 카드) 디자인 개선 */
    [data-testid="stMetricLabel"] {
        font-size: 13px !important;
        font-weight: 500 !important;
        color: #909090 !important;
    }
    [data-testid="stMetricValue"] {
        font-size: 28px !important;
        font-weight: 800 !important;
        letter-spacing: -1px;
    }
    /* 모던 탭 스타일링 */
    .stTabs [data-baseweb="tab-list"] {
        gap: 20px;
    }
    .stTabs [data-baseweb="tab"] {
        font-weight: 600;
        padding-bottom: 10px;
    }
    h1 {
        font-weight: 800 !important;
        letter-spacing: -1.5px !important;
    }
    h2, h3 {
        font-weight: 700 !important;
        letter-spacing: -1px !important;
    }
</style>
""", unsafe_allow_html=True)

# 금액 한글 변환 헬퍼 함수
def number_to_korean(num):
    if num == 0:
        return "0 원"
    units = ["", "만 ", "억 ", "조 ", "경 "]
    res = []
    unit_idx = 0
    while num > 0:
        chunk = int(num % 10000)
        if chunk > 0:
            res.append(f"{chunk:,}{units[unit_idx]}")
        num //= 10000
        unit_idx += 1
    return "".join(reversed(res)).strip() + " 원"

# 1. 사이드바 설정 (초기 자본 및 종목 선택)
st.sidebar.header("💰 자산 및 전략 설정")
initial_capital = st.sidebar.number_input("초기 투자 원금 (원)", value=10000000, step=1000000)
st.sidebar.caption(f"**현재 설정 원금:** `{number_to_korean(initial_capital)}`")
target_stock = st.sidebar.selectbox("대상 종목", ["SAMSUNG", "HYNIX", "KOSPI"])

# 2. 데이터 수집 및 분석
@st.cache_data(ttl=600) # 10분 주기 캐싱으로 속도와 실시간성 확보
def get_final_system_data():
    tickers = {
        "NAS": "NQ=F",
        "USD": "KRW=X",
        "VIX": "^VIX",
        "SOX": "^SOX",
        "WTI": "CL=F",
        "BRENT": "BZ=F",
        "SAMSUNG": "005930.KS",
        "HYNIX": "000660.KS",
        "KOSPI": "^KS11",
        "KOSDAQ": "^KQ11",
        "US10Y": "^TNX"
    }
    data = yf.download(list(tickers.values()), period="2y")['Close']
    rename_map = {v: k for k, v in tickers.items()}
    data = data.rename(columns=rename_map)
    data = data.ffill()

    # 기술적 보조지표 추출 (MA5, MA20, RSI)
    for target in ["SAMSUNG", "HYNIX", "KOSPI"]:
        if target in data.columns:
            data[f'{target}_MA5'] = data[target].rolling(window=5).mean()
            data[f'{target}_MA20'] = data[target].rolling(window=20).mean()
            delta = data[target].diff()
            up = delta.clip(lower=0)
            down = -1 * delta.clip(upper=0)
            ema_up = up.ewm(com=13, adjust=False).mean()
            ema_down = down.ewm(com=13, adjust=False).mean()
            rs = ema_up / ema_down
            data[f'{target}_RSI'] = 100 - (100 / (1 + rs))
            
    data = data.dropna()
    return data

import concurrent.futures

# 로딩 속도 최적화를 위해 실시간 뉴스 및 번역 결과를 10분(600초) 단위로 캐싱
@st.cache_data(ttl=600, show_spinner="최신 글로벌 뉴스를 수집 및 번역 중입니다...")
def get_global_news_sentiment():
    categories = {
        "📊 거시경제": "global+economy+OR+macroeconomics",
        "📈 증시지표": "stock+market+OR+wall+street",
        "💻 IT/반도체": "semiconductor+OR+AI+artificial+intelligence",
        "🛢️ 원자재/에너지": "crude+oil+OR+energy+OR+commodities"
    }
    
    analyzer = SentimentIntensityAnalyzer()
    
    def fetch_category(cat, query):
        url = f"https://news.google.com/rss/search?q={query}&hl=en-US&gl=US&ceid=US:en"
        feed = feedparser.parse(url)
        cat_news = []
        for entry in feed.entries[:30]:
            score = analyzer.polarity_scores(entry.title)
            cat_news.append({
                "category": cat,
                "title": entry.title,
                "link": entry.link,
                "sentiment_score": score['compound']
            })
        df = pd.DataFrame(cat_news)
        df['impact'] = df['sentiment_score'].abs()
        return df.sort_values(by='impact', ascending=False).head(10).copy()

    # 4개 카테고리 RSS 동시 수집
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as executor:
        futures = [executor.submit(fetch_category, cat, query) for cat, query in categories.items()]
        results = [f.result() for f in concurrent.futures.as_completed(futures)]
        
    df_news_all = pd.concat(results, ignore_index=True)
    
    # 40개 상위 뉴스 제목 한글 병렬 번역
    translator = GoogleTranslator(source='en', target='ko')
    def translate_title(title):
        try:
            return translator.translate(title)
        except Exception:
            return title
            
    with concurrent.futures.ThreadPoolExecutor(max_workers=10) as executor:
        translated = list(executor.map(translate_title, df_news_all['title'].tolist()))
        
    df_news_all['title_ko'] = translated
    avg_sentiment = df_news_all['sentiment_score'].mean()
    
    return df_news_all, avg_sentiment, list(categories.keys())

df_news_all, avg_sentiment, news_categories = get_global_news_sentiment()

price_df = get_final_system_data()

returns = price_df.pct_change()
# 선택 대상 종목 전용 기술적 지표 편입
returns['Target_MA5_Ratio'] = price_df[target_stock] / price_df[f'{target_stock}_MA5']
returns['Target_MA20_Ratio'] = price_df[target_stock] / price_df[f'{target_stock}_MA20']
returns['Target_RSI'] = price_df[f'{target_stock}_RSI']
returns = returns.dropna()

features = ['NAS', 'USD', 'VIX', 'SOX', 'WTI', 'BRENT', 'KOSPI', 'KOSDAQ', 'US10Y', 'Target_MA5_Ratio', 'Target_MA20_Ratio', 'Target_RSI']

# 3. 모델 학습 및 예측 (RF + XGBoost 앙상블)
y = (returns[target_stock].shift(-1) > 0).astype(int)[:-1]
X = returns[features][:-1]
split = int(len(X) * 0.8)

model_rf = RandomForestClassifier(n_estimators=200, random_state=42)
model_xgb = XGBClassifier(n_estimators=200, random_state=42, use_label_encoder=False, eval_metric='logloss')

model_rf.fit(X[:split], y[:split])
model_xgb.fit(X[:split], y[:split])

# 소프트 보팅(Soft Voting) 앙상블 확률 계산
rf_proba = model_rf.predict_proba(X[split:])[:, 1]
xgb_proba = model_xgb.predict_proba(X[split:])[:, 1]
ensemble_proba = (rf_proba + xgb_proba) / 2

# 4. 수익금 시뮬레이션 계산
test_returns = returns[target_stock].iloc[split+1:]
test_preds = (ensemble_proba > 0.5).astype(int)

# 4.5. 1주일(5 영업일) 포어캐스팅 (회귀 모델 활용)
y_future = pd.DataFrame({
    "D1": returns[target_stock].shift(-1),
    "D2": returns[target_stock].shift(-2),
    "D3": returns[target_stock].shift(-3),
    "D4": returns[target_stock].shift(-4),
    "D5": returns[target_stock].shift(-5)
}).dropna()

common_idx = y_future.index.intersection(X.index)
X_reg = X.loc[common_idx]
y_reg = y_future.loc[common_idx]

reg_model = RandomForestRegressor(n_estimators=100, random_state=42)
reg_model.fit(X_reg, y_reg)

future_5d_returns = reg_model.predict(returns[features].iloc[-1:])[0]

current_price = price_df[target_stock].iloc[-1]
forecast_prices = [current_price]
for r in future_5d_returns:
    forecast_prices.append(forecast_prices[-1] * (1 + r))

last_date = price_df.index[-1]
forecast_dates = pd.bdate_range(start=last_date, periods=6)

# 4.6. 중장기(1개월, 3개월, 6개월, 1년) 예측
target_price = price_df[target_stock]
horizons = {"1개월": 21, "1분기": 63, "반기": 126, "1년": 252}
long_term_future = pd.DataFrame({
    name: (target_price.shift(-days) / target_price) - 1 for name, days in horizons.items()
}).dropna()

lt_common_idx = long_term_future.index.intersection(X.index)
X_lt = X.loc[lt_common_idx]
y_lt = long_term_future.loc[lt_common_idx]

if len(X_lt) > 10:
    lt_model = RandomForestRegressor(n_estimators=100, random_state=42)
    lt_model.fit(X_lt, y_lt)
    lt_preds = lt_model.predict(returns[features].iloc[-1:])[0]
else:
    lt_preds = [0, 0, 0, 0]

lt_results = dict(zip(horizons.keys(), lt_preds))

# 전략 수익률: AI가 1(상승)일 때만 해당 종목 수익률 반영
strat_returns = test_preds * test_returns
cum_strat_growth = (1 + strat_returns).cumprod()
final_wealth = initial_capital * cum_strat_growth.iloc[-1]

# 백테스팅 핵심 지표 (MDD, Sharpe Ratio) 계산
historical_max = (initial_capital * cum_strat_growth).cummax()
drawdown = (initial_capital * cum_strat_growth - historical_max) / historical_max
mdd = drawdown.min() * 100

daily_mean = strat_returns.mean()
daily_std = strat_returns.std()
sharpe_ratio = (daily_mean / daily_std) * np.sqrt(252) if daily_std > 0 else 0

# 5. 화면 출력 - 대시보드
st.title(f"⚡ {target_stock} AI Trading Terminal")
st.markdown("<p style='color: #888; margin-top:-20px; margin-bottom: 30px;'>RandomForest & XGBoost 듀얼 딥러닝 기술이 반영된 실시간 글로벌 퀀트 대시보드</p>", unsafe_allow_html=True)

st.sidebar.markdown("---")
app_mode = st.sidebar.radio("📌 메인 메뉴", ["총괄 대시보드", "롱숏나우", "글로벌 지표 동향", "AI 매매 시그널 분석", "마켓 속보 스캐너"])

if app_mode == "총괄 대시보드":
    m1, m2, m3, m4, m5 = st.columns(5)
    with m1:
        st.metric("현재 자산", f"{number_to_korean(int(final_wealth))}")
    with m2:
        profit = final_wealth - initial_capital
        st.metric("누적 수익", f"{number_to_korean(int(profit))}", delta=f"{(profit/initial_capital)*100:.2f}%")
    with m3:
        win_rate = (test_preds == (test_returns > 0)).mean()
        st.metric("앙상블 적중률", f"{win_rate*100:.1f}%")
    with m4:
        st.metric("최대 낙폭(MDD)", f"{mdd:.2f}%", help="투자 기간 중 고점 대비 가장 크게 떨어진 비율(리스크 척도)")
    with m5:
        st.metric("샤프 지수(Sharpe)", f"{sharpe_ratio:.2f}", help="위험 대비 수익률. 1 이상이면 우수, 2 이상이면 매우 뛰어남을 의미합니다.")

    st.markdown("<br>", unsafe_allow_html=True)
    
    # 5.5 향후 1주일 예측 그래프 (모던 레이아웃)
    col_fcst, col_lt = st.columns([2, 1], gap="large")
    
    with col_fcst:
        st.subheader("향후 1주일 주가 예측 곡선")
        fig_fcst = go.Figure()
        
        past_prices = price_df[target_stock].iloc[-14:]
        fig_fcst.add_trace(go.Scatter(x=past_prices.index, y=past_prices.values, name="최근 실제 주가", mode='lines+markers', line=dict(color='rgba(128,128,128,0.7)', width=2)))
        fig_fcst.add_trace(go.Scatter(x=forecast_dates, y=forecast_prices, name="AI 예측 주가", mode='lines+markers', line=dict(color='#00ffcc', width=3, dash='dash')))
        
        fig_fcst.update_layout(
            template=None, 
            yaxis_title="주가 (Point/KRW)", 
            height=300, 
            hovermode="x unified",
            margin=dict(l=0, r=0, t=10, b=0),
            plot_bgcolor='rgba(0,0,0,0)', 
            paper_bgcolor='rgba(0,0,0,0)',
            xaxis=dict(showgrid=False),
            yaxis=dict(showgrid=True, gridcolor='rgba(128,128,128,0.2)')
        )
        st.plotly_chart(fig_fcst, use_container_width=True)

    with col_lt:
        st.subheader("중장기 모멘텀 시뮬레이션")
        st.metric("1개월 전망", f"{number_to_korean(initial_capital * (1 + lt_results['1개월']))}", f"{lt_results['1개월']*100:.2f}%")
        st.metric("1분기 전망", f"{number_to_korean(initial_capital * (1 + lt_results['1분기']))}", f"{lt_results['1분기']*100:.2f}%")
        st.metric("반기 전망", f"{number_to_korean(initial_capital * (1 + lt_results['반기']))}", f"{lt_results['반기']*100:.2f}%")
        st.metric("1년 전망", f"{number_to_korean(initial_capital * (1 + lt_results['1년']))}", f"{lt_results['1년']*100:.2f}%")

    st.markdown("<br>", unsafe_allow_html=True)
    
    # 7. 수익 곡선 시각화
    st.subheader("자산 패스파인더 (Growth Curve)")
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=cum_strat_growth.index, y=initial_capital * cum_strat_growth, 
                             name="AI 전략 추종 자산", line=dict(color='#ffaa00', width=3)))
    fig.add_trace(go.Scatter(x=cum_strat_growth.index, y=initial_capital * (1 + test_returns).cumprod(), 
                             name="시장 단순 보유 (Buy & Hold)", line=dict(color='rgba(128,128,128,0.5)', dash='dot', width=2)))
    
    fig.update_layout(
        template=None, 
        yaxis_title="자산 규모 (KRW)",
        height=350,
        margin=dict(l=0, r=0, t=10, b=0),
        plot_bgcolor='rgba(0,0,0,0)', 
        paper_bgcolor='rgba(0,0,0,0)',
        xaxis=dict(showgrid=False),
        yaxis=dict(showgrid=True, gridcolor='rgba(128,128,128,0.2)')
    )
    st.plotly_chart(fig, use_container_width=True)
    
    # 6. 투자 일지 (Log) 숨김 처리 (Expander)
    st.markdown("<br>", unsafe_allow_html=True)
    with st.expander("매매 복기 및 검증 데이터베이스 (최근 10일)"):
        log_df = pd.DataFrame({
            "날짜": test_returns.index,
            "AI 예측": ["상승" if p == 1 else "하락" for p in test_preds],
            "실제 등락": ["상승" if r > 0 else "하락" for r in test_returns],
            "수익률(%)": (test_returns * 100).round(2)
        }).sort_values(by="날짜", ascending=False)
        log_df['결과'] = np.where(log_df['AI 예측'] == log_df['실제 등락'], "✅ 적중", "❌ 빗나감")
        st.table(log_df.head(10))
        csv = log_df.to_csv(index=False).encode('utf-8-sig')
        st.download_button("Excel 다운로드", csv, f"AI_Trade_Log_{target_stock}.csv", "text/csv")

elif app_mode == "글로벌 지표 동향":
    st.subheader("최근 3개월 간 주요 지표 동향")
    recent_prices = price_df.iloc[-60:]
    
    c1, c2 = st.columns(2)
    with c1:
        fig_nas = go.Figure(go.Scatter(x=recent_prices.index, y=recent_prices['NAS']))
        fig_nas.update_layout(title="나스닥 선물 (NASDAQ)", template=None, height=300)
        st.plotly_chart(fig_nas, use_container_width=True)
        
        fig_vix = go.Figure(go.Scatter(x=recent_prices.index, y=recent_prices['VIX'], line=dict(color='red')))
        fig_vix.update_layout(title="공포지수 (VIX)", template=None, height=300)
        st.plotly_chart(fig_vix, use_container_width=True)
        
        fig_wti = go.Figure(go.Scatter(x=recent_prices.index, y=recent_prices['WTI'], line=dict(color='orange')))
        fig_wti.update_layout(title="WTI 원유 (WTI)", template=None, height=300)
        st.plotly_chart(fig_wti, use_container_width=True)

        fig_kospi = go.Figure(go.Scatter(x=recent_prices.index, y=recent_prices['KOSPI'], line=dict(color='yellow')))
        fig_kospi.update_layout(title="코스피 (KOSPI)", template=None, height=300)
        st.plotly_chart(fig_kospi, use_container_width=True)
        
        fig_us10y = go.Figure(go.Scatter(x=recent_prices.index, y=recent_prices['US10Y'], line=dict(color='pink')))
        fig_us10y.update_layout(title="미국 10년물 국채 금리 (US10Y)", template=None, height=300)
        st.plotly_chart(fig_us10y, use_container_width=True)
        
    with c2:
        fig_usd = go.Figure(go.Scatter(x=recent_prices.index, y=recent_prices['USD'], line=dict(color='green')))
        fig_usd.update_layout(title="원/달러 환율 (USD/KRW)", template=None, height=300)
        st.plotly_chart(fig_usd, use_container_width=True)

        fig_sox = go.Figure(go.Scatter(x=recent_prices.index, y=recent_prices['SOX'], line=dict(color='purple')))
        fig_sox.update_layout(title="필라델피아 반도체 지수 (SOX)", template=None, height=300)
        st.plotly_chart(fig_sox, use_container_width=True)

        fig_brent = go.Figure(go.Scatter(x=recent_prices.index, y=recent_prices['BRENT'], line=dict(color='brown')))
        fig_brent.update_layout(title="브렌트유 (BRENT)", template=None, height=300)
        st.plotly_chart(fig_brent, use_container_width=True)

        fig_kosdaq = go.Figure(go.Scatter(x=recent_prices.index, y=recent_prices['KOSDAQ'], line=dict(color='cyan')))
        fig_kosdaq.update_layout(title="코스닥 (KOSDAQ)", template=None, height=300)
        st.plotly_chart(fig_kosdaq, use_container_width=True)
        
        fig_tgt = go.Figure(go.Scatter(x=recent_prices.index, y=recent_prices[target_stock], line=dict(color='gray')))
        fig_tgt.update_layout(title=f"투자 대상 종목 추이 ({target_stock})", template=None, height=300)
        st.plotly_chart(fig_tgt, use_container_width=True)

elif app_mode == "AI 매매 시그널 분석":
    st.subheader("엔진 연산 웨이트 (Feature Importance)")
    importances = (model_rf.feature_importances_ + model_xgb.feature_importances_) / 2
    # 가로형 막대그래프로 디자인 개선
    fig_imp = go.Figure(go.Bar(x=importances, y=features, orientation='h', marker_color='#00ffcc'))
    fig_imp.update_layout(
        template=None, 
        xaxis_title="데이터 가중치 (Weight)",
        height=350,
        margin=dict(l=0, r=0, t=10, b=0),
        plot_bgcolor='rgba(0,0,0,0)', 
        paper_bgcolor='rgba(0,0,0,0)',
        xaxis=dict(showgrid=True, gridcolor='rgba(128,128,128,0.2)'),
        yaxis=dict(showgrid=False)
    )
    st.plotly_chart(fig_imp, use_container_width=True)
    st.caption("※ 듀얼 AI 앙상블 모델이 이번 주가 방향을 예측할 때 어떤 경제 지표에 가장 큰 가중치를 두어 분석했는지를 수치화한 값입니다.")

    st.markdown("<br>", unsafe_allow_html=True)
    st.subheader("실시간 듀얼 AI 시그널 리포트")
    
    future_input = returns[features].iloc[-1:]
    
    rf_future_prob = model_rf.predict_proba(future_input)[0, 1]
    xgb_future_prob = model_xgb.predict_proba(future_input)[0, 1]
    future_prob_val = (rf_future_prob + xgb_future_prob) / 2
    future_pred = 1 if future_prob_val > 0.5 else 0
    
    pred_dir = "상승 📈" if future_pred == 1 else "하락 📉"
    
    st.markdown(f"**기준일:** `{future_input.index[0].strftime('%Y-%m-%d')}`")
    
    signal_str = ""
    if future_pred == 1 and avg_sentiment > 0.1:
        signal_str = " (+ 글로벌 뉴스 호재로 강력한 상승 동력 🔥)"
    elif future_pred == 1 and avg_sentiment < -0.1:
        signal_str = " (단, 글로벌 경제 뉴스 악재로 불확실성 존재 ⚠️)"
    elif future_pred == 0 and avg_sentiment < -0.1:
        signal_str = " (+ 글로벌 뉴스 악재 겹침으로 강력한 하락 압력 ❄️)"
    elif future_pred == 0 and avg_sentiment > 0.1:
        signal_str = " (단, 글로벌 뉴스 호재로 인한 반등 가능성 💡)"
        
    st.markdown(f"**종합 예측 시그널:** <span style='font-size: 20px; color: #ffaa00;'>**{pred_dir}**</span> {signal_str}", unsafe_allow_html=True)
    
    feat_kor = {
        'NAS': '나스닥', 'USD': '원/달러 환율', 'VIX': '공포지수', 'SOX': '필라델피아 반도체',
        'WTI': 'WTI 원유', 'BRENT': '브렌트유', 'KOSPI': '코스피', 'KOSDAQ': '코스닥', 'US10Y': '미 10년물 국채금리'
    }
    
    conf = future_prob_val if future_pred == 1 else (1 - future_prob_val)
    
    pct_features = [f for f in features if 'Ratio' not in f and 'RSI' not in f]
    todays_pcts = future_input[pct_features].iloc[0]
    max_up_feat = todays_pcts.idxmax()
    max_down_feat = todays_pcts.idxmin()
    max_up_val = todays_pcts.max()
    max_down_val = todays_pcts.min()
    
    summary_parts = []
    
    summary_parts.append(f"🤖 **[AI 앙상블 엔진]** 다중 결정 트리 기반의 랜덤 포레스트(RF)와 높은 정확도의 부스팅 딥러닝 XGBoost를 결합한 듀얼 앙상블 분석 결과, 단기 시장 지표의 자본 쏠림을 고려해 내일 **{target_stock}** 주가가 **'{pred_dir.replace(' 📈','').replace(' 📉','')}'** 방향으로 향할 최종 통계적 확률을 **{conf*100:.1f}%** 수준으로 계산했습니다.")
    
    if max_up_val > 0.005:
        summary_parts.append(f"📊 **[글로벌 시황 특징]** 현재 가장 변동폭이 큰 요인은 **'{feat_kor.get(max_up_feat, max_up_feat)}'** 부문으로, **{max_up_val*100:.2f}%나 급등**하며 다른 글로벌 경제 지표들에 연쇄적인 영향을 미치고 있습니다.")
    if max_down_val < -0.005:
        summary_parts.append(f"📉 **[시장 하방 요인]** 반면, 눈에 띄게 하락세를 띠는 요인은 **'{feat_kor.get(max_down_feat, max_down_feat)}'** 지표로 **{max_down_val*100:.2f}% 급락** 곡선을 기록하고 있습니다.")
        
    target_rsi = future_input['Target_RSI'].iloc[0]
    if target_rsi >= 70:
        summary_parts.append("🔥 **[모멘텀 과열 경고]** 해당 종목의 가격 상승의 상대 강도(RSI)가 70을 초과한 **단기 과매수(Overbought)** 국면입니다. 강한 상승장일 수도 있으나 언제든 단기 차익 매물이 대량 출회될 수 있는 조정 가능 구간이기도 하니 매우 주의하시길 바랍니다.")
    elif target_rsi <= 30:
        summary_parts.append("❄️ **[단기 반등 기대]** 대상 종목의 가격 하락 강도를 나타내는 RSI 지수가 30 이하로 떨어진 **과매도(Oversold)** 상태입니다. 모든 악재가 선반영되어 조만간 저점 매수세가 적극적으로 유입될 수 있는 반등 타점을 노려볼 만합니다.")
    else:
        summary_parts.append(f"⚖️ **[수급 균형 현황]** 현재 매수세와 매도세의 밸런스를 측정하는 RSI 지수는 **{target_rsi:.1f}** 지점을 가리키며 특별한 과열이나 침체 없는 상대적인 박스권 채널(안정세) 내에 안착해 있습니다.")
        
    if avg_sentiment > 0.1:
        summary_parts.append("📰 **[글로벌 뉴스 투심]** 실시간 주요 40대 외신들의 흐름을 동시 분석한 결과, **'호재가 뒷받침되는 긍정적 훈풍'** 여론이 지배적이며, 이로 인해 위험자산 투자 심리가 확실하게 살아나는 모습이 목격됩니다.")
    elif avg_sentiment < -0.1:
        summary_parts.append("📰 **[글로벌 뉴스 투심]** 실시간 미디어 텍스트 분석 결과 **'악재와 관망 심리'**가 우세합니다. 시스템 대외 변동성이 높고 시장의 긴장 상태가 확인되니 리스크 관리에 조금 더 집중하는 편이 타당합니다.")
    else:
        summary_parts.append("📰 **[글로벌 뉴스 투심]** 세계 주요 언론들의 핵심 기사들은 호재와 악재 뚜렷한 한 방향으로 쏠리지 않고 팽팽히 맞서는 **치열한 눈치보기(보합 기조)** 양상을 나타내고 있습니다.")

    final_summary_text = "\n\n".join(summary_parts)
    st.info(final_summary_text)
    
    with st.expander("AI 산출 및 분석 데이터 상세 조회 (오늘자 최신 스냅샷)"):
        # 동적으로 피쳐를 4개씩 출력 (총 12개)
        for i in range(0, len(features), 4):
            cols = st.columns(4)
            for j in range(4):
                if i + j < len(features):
                    feat = features[i + j]
                    val = future_input[feat].iloc[0]
                    
                    if 'Ratio' in feat:
                        val_str = f"{val:.4f}"
                    elif 'RSI' in feat:
                        val_str = f"{val:.1f}"
                    else:
                        val_str = f"{val*100:.2f}%"
                        
                    cols[j].metric(feat.replace('Target_', '대상종목_'), val_str)

elif app_mode == "마켓 속보 스캐너":
    st.subheader("🌍 글로벌 경제 뉴스 센티멘트 (Sentiment) 분석")
    
    # 기준일자 및 실시간 업데이트 시간 명시
    ref_date = returns.index[-1].strftime('%Y-%m-%d')
    current_time = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    st.markdown(f"**뉴스 기준일자:** `{ref_date}` | **마지막 실시간 검색 일시:** `{current_time}`")
    st.info("💡 새로고침할 때마다 분야별 핵심 뉴스 총 40개를 다중 스레드로 고속 스크래핑 후 한글로 재요약(번역)합니다.")
    
    st.markdown("전 세계 시장에 영향을 주는 주요 경제 뉴스를 수집하고 자연어 처리(VADER NLP)를 통해 긍정/부정 감성을 분석합니다.")
    
    sentiment_status = "긍정적 🟢" if avg_sentiment > 0.1 else "부정적 🔴" if avg_sentiment < -0.1 else "중립 ⚪"
    st.metric("현재 4개 분야 주요 뉴스 종합 센티멘트 스코어", f"{avg_sentiment:.3f}", sentiment_status)
    
    st.divider()
    st.subheader("🔥 분야별 시장 임팩트 Top 10 뉴스")
    
    # 분야별 탭 구성
    cat_tabs = st.tabs(list(news_categories))
    
    for idx, cat in enumerate(news_categories):
        with cat_tabs[idx]:
            cat_df = df_news_all[df_news_all['category'] == cat]
            
            # 각 분야별로 상위 10개만 순서대로 출력 (미리 정렬됨)
            for _, row in cat_df.iterrows():
                score = row['sentiment_score']
                if score >= 0.05:
                    label = "🟢 긍정 호재"
                elif score <= -0.05:
                    label = "🔴 부정 악재"
                else:
                    label = "⚪ 중립 소식"
                    
                st.markdown(f"**[{label} | 영향도: {abs(score):.3f}]** [{row['title_ko']}]({row['link']})")
                st.caption(f"🗞️ 영문 원제: {row['title']}")

elif app_mode == "롱숏나우":
    st.markdown("""
    <style>
    .dom-up { color: #ff3333 !important; font-weight: bold; }
    .dom-down { color: #3333ff !important; font-weight: bold; }
    .glob-up { color: #00cc66 !important; font-weight: bold; }
    .glob-down { color: #ff3333 !important; font-weight: bold; }
    .metric-card {
        background-color: rgba(128, 128, 128, 0.05);
        border-radius: 10px;
        padding: 15px;
        margin-bottom: 20px;
        border: 1px solid rgba(128, 128, 128, 0.2);
    }
    </style>
    """, unsafe_allow_html=True)
    
    lsn_tab_dom, lsn_tab_glob = st.tabs(["🇰🇷 국내 시장", "🌍 글로벌 시장"])
    
    with lsn_tab_dom:
        st.subheader("주간/야간 증시 현황")
        recent_prices = price_df.iloc[-40:]
        
        c1, c2 = st.columns(2)
        def render_dom_metric(col, title, ticker_key):
            if ticker_key in recent_prices:
                current = recent_prices[ticker_key].iloc[-1]
                prev = recent_prices[ticker_key].iloc[-2]
                diff = current - prev
                pct = (diff / prev) * 100
                color_class = "dom-up" if diff > 0 else ("dom-down" if diff < 0 else "")
                sign = "+" if diff > 0 else ""
                
                with col:
                    st.markdown(f'''
                    <div class="metric-card">
                        <div style="font-size: 15px; opacity: 0.6;">{title}</div>
                        <div style="font-size: 32px; font-weight: 800;">{current:,.2f}</div>
                        <div class="{color_class}" style="font-size: 18px;">{sign}{diff:,.2f} ({sign}{pct:.2f}%)</div>
                    </div>
                    ''', unsafe_allow_html=True)
                    
                    fig = go.Figure(go.Scatter(x=recent_prices.index, y=recent_prices[ticker_key], 
                           line=dict(color='#ff3333' if diff > 0 else '#3333ff', width=3)))
                    fig.update_layout(template=None, height=180, margin=dict(l=40, r=10, t=10, b=25),
                                      xaxis=dict(visible=True, showgrid=False), yaxis=dict(visible=True, showgrid=True, gridcolor='rgba(128,128,128,0.2)'),
                                      plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)')
                    st.plotly_chart(fig, use_container_width=True)
        
        render_dom_metric(c1, "코스피 (KOSPI)", "KOSPI")
        render_dom_metric(c2, "코스닥 (KOSDAQ)", "KOSDAQ")
        
        st.markdown("<br><h4>국내 증시 자금 흐름 (시뮬레이션)</h4>", unsafe_allow_html=True)
        st.info("실시간 수급 데이터는 시뮬레이션으로 대체됩니다.")
        
    with lsn_tab_glob:
        st.subheader("글로벌 주요 지표")
        gc1, gc2, gc3 = st.columns(3)
        def render_glob_metric(col, title, ticker_key):
            if ticker_key in recent_prices:
                current = recent_prices[ticker_key].iloc[-1]
                prev = recent_prices[ticker_key].iloc[-2]
                diff = current - prev
                pct = (diff / prev) * 100
                color_class = "glob-up" if diff > 0 else ("glob-down" if diff < 0 else "")
                sign = "+" if diff > 0 else ""
                
                with col:
                    st.markdown(f'''
                    <div class="metric-card">
                        <div style="font-size: 14px; opacity: 0.6;">{title}</div>
                        <div style="font-size: 26px; font-weight: 800;">{current:,.2f}</div>
                        <div class="{color_class}" style="font-size: 16px;">{sign}{diff:,.2f} ({sign}{pct:.2f}%)</div>
                    </div>
                    ''', unsafe_allow_html=True)
                    
                    fig = go.Figure(go.Scatter(x=recent_prices.index, y=recent_prices[ticker_key], 
                           line=dict(color='#00cc66' if diff > 0 else '#ff3333', width=2)))
                    fig.update_layout(template=None, height=160, margin=dict(l=40, r=10, t=10, b=25),
                                      xaxis=dict(visible=True, showgrid=False), yaxis=dict(visible=True, showgrid=True, gridcolor='rgba(128,128,128,0.2)'),
                                      plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)')
                    st.plotly_chart(fig, use_container_width=True)

        render_glob_metric(gc1, "나스닥 선물 (NAS)", "NAS")
        render_glob_metric(gc2, "WTI 원유 (WTI)", "WTI")
        render_glob_metric(gc3, "원/달러 환율 (USD)", "USD")
        
        gc4, gc5, gc6 = st.columns(3)
        render_glob_metric(gc4, "공포지수 (VIX)", "VIX")
        render_glob_metric(gc5, "미 10년물 국채 (US10Y)", "US10Y")
        render_glob_metric(gc6, "필라델피아 반도체 (SOX)", "SOX")

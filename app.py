from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).parent
st.set_page_config(page_title='DSE AI Stock Agent', page_icon='📈', layout='wide')
st.title('DSE AI Stock Agent')
st.caption('Technical • Fundamental • Market trend forecasting')
st.warning('Experimental forecasts. Financial publication dates and paid cash dividends are not verified. Not live market data.')
@st.cache_resource
def load_models():
    return (joblib.load(ROOT/'models/horizon_models.pkl'), joblib.load(ROOT/'models/features.pkl'), joblib.load(ROOT/'models/model_metadata.pkl'))
try:
    models, configured_features, meta = load_models()
    features = list(next(iter(models.values())).feature_name_)
    if any(list(m.feature_name_) != features for m in models.values()): raise ValueError("Inconsistent model features")
    horizons = sorted(models)
    if not horizons: raise ValueError('No trained horizons found')
except Exception as e:
    st.error(f'Model loading failed: {e}'); st.stop()
@st.cache_data
def load_data(source):
    d = pd.read_csv(source, usecols=lambda c: c in set(features+['Trading_Code','Date','Financial_Year','Cash_Dividend_Per_Share','Assumed_Available_Date','SMA_20','SMA_50','PE_Ratio']))
    missing = set(features+['Trading_Code','Date'])-set(d.columns)
    if missing: raise ValueError(f'Missing columns: {sorted(missing)}')
    d['Date']=pd.to_datetime(d['Date'], errors='raise')
    d['Trading_Code']=d['Trading_Code'].astype(str).str.strip().str.upper()
    for c in features: d[c]=pd.to_numeric(d[c],errors='coerce')
    return d.replace([np.inf,-np.inf],np.nan).sort_values(['Trading_Code','Date'])
source=ROOT/'data/latest_features.csv'
upload=st.sidebar.file_uploader('Upload enhanced feature CSV',type='csv')
if upload is None and not source.exists():
    st.info('Export latest_features.csv using the Colab cell in README.md, then upload it here or put it in data/.'); st.stop()
try: d=load_data(upload if upload is not None else source)
except Exception as e: st.error(str(e)); st.stop()
if d.empty: st.error('Empty dataset'); st.stop()
latest=d.groupby('Trading_Code').tail(1)
eligible=latest.dropna(subset=['Annual_EPS','Dividend_Percent','Close'])
eligible=eligible[eligible.Close>0]
if eligible.empty: st.error('No shares with EPS, reported dividend and positive close.'); st.stop()
code=st.sidebar.selectbox('Share',sorted(eligible.Trading_Code.unique()))
row=eligible[eligible.Trading_Code==code].tail(1)
r=row.iloc[0]; last=r.Date.normalize()
st.sidebar.caption(f'Last observation: {last.date()}')
mode=st.sidebar.radio('Forecast by',['Trading sessions','Target date'])
if mode=='Trading sessions': h=st.sidebar.selectbox('How far ahead',horizons)
else:
    target=pd.Timestamp(st.sidebar.date_input('Target date',value=(last+pd.Timedelta(days=7)).date(),min_value=(last+pd.Timedelta(days=1)).date()))
    n=int(np.busday_count((last+pd.Timedelta(days=1)).date(),(target+pd.Timedelta(days=1)).date(),weekmask='Sun Mon Tue Wed Thu'))
    if n<1 or n>max(horizons): st.error('Date outside trained horizons.'); st.stop()
    h=min(horizons,key=lambda x:abs(x-n)); st.info(f'Requested approximately {n} sessions; using {h}-session model. Exchange holidays not included.')
forecast,history,ranking,about=st.tabs(['Forecast','History','Market ranking','About'])
with forecast:
    st.subheader(f'{code} · {h} trading sessions')
    try: ret=float(models[h].predict(row[features])[0])
    except Exception as e: st.error(f'Prediction failed: {e}'); st.stop()
    a,b,c=st.columns(3); a.metric('Last close',f'Tk. {r.Close:,.2f}'); b.metric('Predicted close',f'Tk. {r.Close*(1+ret):,.2f}'); c.metric('Predicted price return',f'{ret*100:.2f}%')
    st.caption('Price return excludes dividends, fees and taxes.')
    st.subheader('Fundamentals')
    a,b,c=st.columns(3); a.metric('Annual EPS',f'{r.Annual_EPS:.2f}'); b.metric('Reported dividend',f'{r.Dividend_Percent:.2f}%'); c.metric('P/E ratio',f'{r.PE_Ratio:.2f}' if pd.notna(r.PE_Ratio) else 'Unavailable')
    st.write('Verified cash dividend paid: unavailable' if pd.isna(r.get('Cash_Dividend_Per_Share',np.nan)) else f"Cash dividend per share (dataset): {r['Cash_Dividend_Per_Share']}")
    st.dataframe(row[features].T.rename(columns={row.index[0]:'Value'}),use_container_width=True)
with history:
    hist=d[d.Trading_Code==code].set_index('Date')
    st.line_chart(hist[['Close','SMA_20','SMA_50']]); st.bar_chart(hist['Volume']); st.dataframe(hist.tail(100),use_container_width=True)
with ranking:
    pool=eligible[eligible.Date==d.Date.max()].copy()
    if pool.empty: st.info('No eligible shares on latest dataset date.')
    else:
        pool['Predicted_Return_Pct']=models[h].predict(pool[features])*100
        pool['Predicted_Close']=pool.Close*(1+pool.Predicted_Return_Pct/100)
        table=pool[['Trading_Code','Date','Close','Annual_EPS','Dividend_Percent','Predicted_Close','Predicted_Return_Pct']].sort_values('Predicted_Return_Pct',ascending=False)
        st.dataframe(table,use_container_width=True,hide_index=True)
        st.download_button('Download ranking CSV',table.to_csv(index=False),'ranking.csv','text/csv')
with about:
    st.write(f'{len(features)} actual model features; trained horizons: {horizons}')
    st.warning('Saved configuration lists 69 features, but actual models use seven. Models contain only one or two trees per horizon; accuracy has not been established. Moving averages are display-only.')
    st.write(f'Dataset dates: {d.Date.min().date()} – {d.Date.max().date()}')
    st.write('Market trend is a dataset-derived proxy, not official DSEX. Forecasts are anchored to the last available observation, not today.')
    st.json({**meta, 'actual_model_features': features})

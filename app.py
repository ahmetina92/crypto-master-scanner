import streamlit as st
import pandas as pd
import numpy as np
from binance_api import symbols,candles,liquidity
from scanner_core import calc_fundtrend,supertrend,nostradamus,lorentzian,master_fusion
st.set_page_config(page_title='Crypto Master Scanner Pro',page_icon='🪙',layout='wide')
st.title('🪙 CRYPTO MASTER SCANNER PRO')
st.caption('Binance USDT • Spot / Futures • Deneysel tarama, otomatik emir yok')
with st.sidebar:
    market=st.radio('Piyasa',['Spot','Futures']); top=st.selectbox('Hacme göre kapsam',[50,100,300,'Tümü']); closed=st.checkbox('Sadece kapanmış mumlar'); high=st.checkbox('Yüksek hacim zorunlu'); preset=st.radio('Fusion hassasiyeti',['Agresif','Dengeli','Seçici'],index=1); threshold=st.slider('Fusion minimum puan',40,100,{'Agresif':55,'Dengeli':65,'Seçici':80}[preset],key='score_'+preset)
@st.cache_data(ttl=300)
def get_symbols(m): return symbols(m)
mode=None
for kind in ['Banker Fund','Supertrend','NOSTRADAMUS','Lorentzian','MASTER FUSION']:
    st.markdown('**'+kind+'**')
    for col,tf in zip(st.columns(5),['15m','1h','4h','1d','1w']):
        if col.button(tf,key=kind+tf,use_container_width=True): mode=(kind,tf)
if mode:
    kind,tf=mode
    try: pairs=get_symbols(market); pairs=pairs if top=='Tümü' else pairs[:top]
    except Exception as e: st.error(f'Binance liste bağlantısı başarısız: {e}'); st.stop()
    if not pairs: st.error('Aktif USDT paritesi bulunamadı'); st.stop()
    rows=[]; progress=st.progress(0)
    for i,s in enumerate(pairs):
        row={'Coin':s,'Piyasa':market,'Durum':'Hata','Hata':'','Değer':None,'TradingView':f'https://www.tradingview.com/chart/?symbol=BINANCE%3A{s}'+('.P' if market=='Futures' else ''),'Binance':f'https://www.binance.com/en/trade/{s[:-4]}_USDT' if market=='Spot' else f'https://www.binance.com/en/futures/{s}'}
        try:
            count=2500 if kind in ('Lorentzian','MASTER FUSION') else 300
            f=candles(market,s,tf,count,closed); d=candles(market,s,'1d',1000 if kind=='MASTER FUSION' else 25,closed); row.update(liquidity(d)); details={}
            if kind=='Banker Fund': val=calc_fundtrend(f); hit=val<5; details={'Sinyal yönü':'AL' if hit else ''}
            elif kind=='Supertrend':
                buy,val=supertrend(f); _,prev=supertrend(f.iloc[:-1]); sell=f.Close.iloc[-1]<val and f.Close.iloc[-2]>prev; hit=buy or sell; details={'Sinyal yönü':'AL' if buy else 'SAT' if sell else ''}
            elif kind=='NOSTRADAMUS': hit,val,details=nostradamus(f)
            elif kind=='Lorentzian': hit,val,details=lorentzian(f)
            else: hit,val,details=master_fusion(d,f,tf.upper(),'CRYPTO',row,threshold,high)
            if not np.isfinite(val): raise ValueError('Yetersiz veya geçersiz mum')
            if market=='Futures' and 'Sinyal yönü' in details: details['Sinyal yönü']=details['Sinyal yönü'].replace('AL','LONG').replace('SAT','SHORT')
            row.update(details); row.update({'Durum':'Sinyal' if hit else 'Sinyal yok','Değer':float(val),'Son fiyat':float(f.Close.iloc[-1]),'Mum UTC':str(f.index[-1])})
        except Exception as e: row['Hata']=str(e)[:300]
        rows.append(row); progress.progress((i+1)/len(pairs),text=f'{i+1}/{len(pairs)} — {s}')
    st.session_state['result']=(mode,market,rows)
if 'result' in st.session_state:
    (kind,tf),m,rows=st.session_state['result']; df=pd.DataFrame(rows); hits=df[df.Durum=='Sinyal']; errors=df[df.Durum=='Hata']; st.subheader(f'{m} • {kind} • {tf}'); a,b,c=st.columns(3); a.metric('Hesaplanan',len(df)-len(errors)); b.metric('Sinyal',len(hits)); c.metric('Hata',len(errors))
    if high and 'Day Trade' in hits: hits=hits[hits['Day Trade'].isin(['Uygun','Çok yüksek'])]
    links={x:st.column_config.LinkColumn(x) for x in ['TradingView','Binance']}; st.dataframe(hits,hide_index=True,column_config=links); st.download_button('Sinyalleri CSV indir',hits.to_csv(index=False).encode('utf-8-sig'),'crypto.csv')
    if kind=='MASTER FUSION': st.subheader('En güçlü 20 aday — sinyal değildir'); st.dataframe(df[df.Durum=='Sinyal yok'].sort_values('Değer',ascending=False).head(20),hide_index=True,column_config=links)
    with st.expander('Tüm sonuçlar ve hatalar'): st.dataframe(df,hide_index=True,column_config=links)
    if len(errors)==len(df): st.error('Hiçbir parite hesaplanamadı. Hata sütununu kontrol edin. Binance bölgesel erişim kısıtlaması olabilir.')
st.caption('Güncel mum değişebilir. Fusion puanı başarı olasılığı değildir. RVOL günün tamamına göre ölçülür. Lorentzian geçmiş uzunluğuna duyarlıdır.')

import requests
import pandas as pd
BASE={'Spot':'https://data-api.binance.vision/api/v3','Futures':'https://fapi.binance.com/fapi/v1'}
def get(market,path,**params):
    r=requests.get(BASE[market]+path,params=params,timeout=20)
    if r.status_code == 451:
        raise RuntimeError(f"Binance {market}: sunucu bölgesinden piyasa verisine erişim kısıtlı (HTTP 451).")
    r.raise_for_status(); return r.json()
def symbols(market):
    info=get(market,'/exchangeInfo')['symbols']; tick=get(market,'/ticker/24hr'); volumes={x['symbol']:float(x['quoteVolume']) for x in tick}
    return sorted([x['symbol'] for x in info if x['quoteAsset']=='USDT' and x['status']=='TRADING' and (x.get('isSpotTradingAllowed',True) if market=='Spot' else x.get('contractType')=='PERPETUAL' and x.get('marginAsset')=='USDT')],key=lambda x:volumes.get(x,0),reverse=True)
def candles(market,symbol,interval,count=1000,closed=False):
    rows=[]; end=None
    while len(rows)<count:
        limit=min(1000,count-len(rows)); params=dict(symbol=symbol,interval=interval,limit=limit)
        if end is not None: params['endTime']=end
        batch=get(market,'/klines',**params)
        if not batch: break
        rows=batch+rows; end=batch[0][0]-1
        if len(batch)<limit: break
    f=pd.DataFrame(rows,columns=['Time','Open','High','Low','Close','Volume','End','Quote','Trades','BuyBase','BuyQuote','Ignore'])
    f.index=pd.to_datetime(f.Time,unit='ms',utc=True); f=f[~f.index.duplicated()].sort_index()
    if closed: f=f[f.End.astype('int64')<pd.Timestamp.now(tz='UTC').value//1000000]
    return f[['Open','High','Low','Close','Volume','Quote']].astype(float)
def liquidity(d):
    hist=d[d.index.normalize()<pd.Timestamp.now(tz='UTC').normalize()].tail(20)
    amount=float(hist.Quote.mean()) if len(hist)==20 else float('nan')
    status='Veri yok' if pd.isna(amount) else 'Çok yüksek' if amount>=50e6 else 'Uygun' if amount>=10e6 else 'Orta' if amount>=2e6 else 'Düşük'
    rv=float(d.Quote.iloc[-1]/amount) if amount>0 and d.index[-1].normalize()==pd.Timestamp.now(tz='UTC').normalize() else None
    return {'Day Trade':status,'Ort. günlük hacim':amount,'RVOL (tam gün bazlı)':rv}

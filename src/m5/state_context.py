"""Resumos históricos e calendário usados nas previsões estaduais do LLM.

Execute da raiz do projeto com OPENBLAS_NUM_THREADS=1 python src/state_context.py.
As vendas dos últimos 28 dias ficam ausentes em todas as tabelas.
"""
import numpy as np
import pandas as pd
from prepare import load

STATES = ["CA", "TX", "WI"]
HOLIDAYS = ["MemorialDay", "Father's day"]


def historical_context(f, n):
    """Comparação com dias próximos do mesmo tipo e com anos anteriores."""
    t = f.date
    dow = t.dt.dayofweek
    plain = f.event_name_1.isna() & f.event_name_2.isna()
    print("Histórico recente e calendário futuro")
    print(f.tail(90).to_string(index=False))
    print("Médias pelo dia da semana e SNAP, desde 01/03/2016, sem eventos")
    for s in STATES:
        a = f[s][plain & (t >= "2016-03-01")]
        summary = a.groupby([dow, f["snap_"+s]]).agg(["mean", "std", "count"])
        print(s, summary.round().unstack().to_string())

    print("Histórico em torno de feriados")
    for event in HOLIDAYS:
        event_days = (f.event_name_1 == event) | (f.event_name_2 == event)
        for i in f.index[event_days & (f.index < n)]:
            h = f.loc[i-4:i+2, ["date", "weekday"] + STATES].copy()
            for s in STATES:
                reference = plain & (f["snap_"+s] == 0) & (abs(f.index - i) > 4)
                ratios = []
                for k in h.index:
                    mask = reference & (dow == dow[k]) & (abs(f.index - k) <= 49)
                    ratios.append(f.loc[k, s] / f.loc[mask, s].mean())
                h[s+"_ratio"] = ratios
            print(event, h.round(3).to_string(index=False))

    print("Médias semanais de 2013 em diante, de março até julho")
    weekly = f[STATES].set_index(t).resample("W-SUN").mean()
    w = weekly.index
    print(weekly[(w.year >= 2013) & (w.month >= 3) & (w.month <= 7)].dropna().round().to_string())
    print("Últimos dois anos, de 21/05 até 20/06")
    period = t.dt.year.between(2014, 2015) & t.dt.strftime("%m%d").between("0521", "0620")
    print(f[period].to_string(index=False))


def price_context(ids, y, cal):
    """Verifica mudanças na cesta de preços fornecida no calendário comercial."""
    print("Preços semanais recentes e futuros ponderados por quantidades dos últimos 56 dias")
    wk = cal.wm_yr_wk.tail(119).unique()
    chunks = pd.read_csv("data/sell_prices.csv", chunksize=200000)
    part = pd.concat(df[df.wm_yr_wk.isin(wk)] for df in chunks)
    weekly = part.pivot(index=["store_id", "item_id"], columns="wm_yr_wk", values="sell_price")
    weekly = weekly.reindex(pd.MultiIndex.from_frame(ids[["store_id", "item_id"]]))
    for s in STATES:
        mask = ids.state_id == s
        weights = y[mask, -56:].sum(axis=1)
        prices = weekly.loc[mask.values].to_numpy()
        # As nove semanas de referência terminam na semana do corte.
        rel = prices / np.nanmedian(prices[:, -13:-4], axis=1)[:, None]
        low = np.nansum(weights[:, None] * (rel < 0.95), axis=0) / weights.sum()
        high = np.nansum(weights[:, None] * (rel > 1.05), axis=0) / weights.sum()
        idx = np.nansum(weights[:, None] * (rel - 1), axis=0) / weights.sum()
        table = pd.DataFrame({"Δ%": idx*100, "% baixa": 100*low, "% alta": 100*high}, index=wk)
        print(s, table.round(2).to_string())
        for w in range(-5, 0):
            impact = np.nan_to_num(weights * (rel[:, w] - 1))
            ranking = np.abs(impact).argsort()[-5:]
            print(wk[w], [
                (weekly.loc[mask.values].index[j], round(weights[j]/56, 1).item(),
                 round(rel[j, w], 3).item()) for j in ranking
            ])


def calendar_profiles(f):
    """Perfis descritivos calculados apenas com as vendas históricas."""
    t = f.date
    dow = t.dt.dayofweek
    yr, mo, dom = t.dt.year, t.dt.month, t.dt.day
    plain = f.event_name_1.isna() & f.event_name_2.isna()
    regular = plain.copy()
    for k in f.index[f.event_name_1.isin(HOLIDAYS) | f.event_name_2.isin(HOLIDAYS)]:
        regular.loc[k-3:k+1] = False

    print("Perfis relativos por dia do mês, descontando o dia da semana e o nível local")
    for s in STATES:
        values = f[s]
        local = values.where(plain).rolling(85, center=True, min_periods=16).mean()
        day = (values/local).where(plain & (yr >= 2013))
        dowbase = day.groupby(dow).median()
        monthly = day / dow.map(dowbase)
        table = pd.DataFrame({
            "2013-2016": monthly.groupby(dom).median(),
            "2015-2016": monthly[yr >= 2015].groupby(dom).median(),
            "2016": monthly[yr == 2016].groupby(dom).median(),
        })
        print(s, table.round(3).to_string())
        print("Perfil semanal atual, razão sem efeito do dia do mês")
        z = values / dom.map(table["2013-2016"])
        print(*(z.where(plain & (t >= start)).groupby(dow).mean().round().tolist()
                for start in ("2016-03-01", "2016-05-01")))
        print("Efeito da transição maio-junho em anos anteriores, removidos efeitos do dia do mês, da semana e feriados")
        keep = regular & yr.between(2012, 2015) & mo.isin([5, 6])
        level = z / dow.map(dowbase)
        season = level.where(keep).groupby([yr, mo, (dom-1)//10]).mean().dropna().unstack([1, 2])
        print(season.div(season[(5, 1)], axis=0).round(3).to_string())
        print("Maio e junho 2013–2015 e primavera de 2016, vendas médias ajustadas pelo dia do mês")
        period = (yr.between(2013, 2015) & mo.isin([5, 6])) | ((yr == 2016) & (mo >= 3))
        means = z.where(regular & period).groupby([yr, mo, dow]).mean().dropna()
        print(means.unstack().round().to_string())
        print("Nível semanal, ajustado pelo dia do mês e dia da semana")
        current = level.where(plain & (t >= "2016-02-01"))
        print(current.groupby(t.dt.isocalendar().week).mean().dropna().round().to_string())


if __name__ == "__main__":
    ids, y, cal = load()
    n = y.shape[1]
    cols = ["date", "weekday", "event_name_1", "event_name_2", "snap_CA", "snap_TX", "snap_WI"]
    f = cal[cols].copy()
    for state in STATES:
        f.loc[:n-1, state] = y[ids.state_id == state].sum(axis=0)
    assert f.iloc[n:][STATES].isna().all().all()
    historical_context(f, n)
    price_context(ids, y, cal)
    calendar_profiles(f)

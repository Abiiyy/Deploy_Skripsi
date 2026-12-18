"""Bangun berkas data hasil (precomputed) untuk aplikasi Stock Days.
Memakai dataset yang sama dengan skripsi dan cache SARIMA/ARIMA dari notebook final."""
import os, json, sys
import numpy as np, pandas as pd

DATA_DIR = sys.argv[1] if len(sys.argv) > 1 else '/mnt/user-data/uploads'
CACHE = sys.argv[2] if len(sys.argv) > 2 else '/home/claude/results/.cache'
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data')
def find(suffix): return os.path.join(DATA_DIR, [f for f in os.listdir(DATA_DIR) if f.endswith(suffix)][0])

sales = pd.read_csv(find('dataset_sales_report.csv')); act = pd.read_csv(find('dataset_actual_1-7_sep.csv'))
stock = pd.read_csv(find('dataset_stock_unit.csv')); hol = pd.read_excel(find('Tanggal_Merah_Indonesia_2026.xlsx'))
MONTHS = {'Januari':1,'Februari':2,'Maret':3,'April':4,'Mei':5,'Juni':6,'Juli':7,'Agustus':8,'September':9,'Oktober':10,'November':11,'Desember':12}
def parse_id(s):
    d,m,y = s.split(); return pd.Timestamp(int(y), MONTHS[m], int(d))
hol['date'] = hol['Tanggal'].map(parse_id); hol['cuti'] = hol['Nama'].str.contains('Cuti Bersama', case=False)
for d in (sales, act, stock): d['date'] = pd.to_datetime(d['date'], format='%m/%d/%Y')
for d in (sales, act, stock):
    for c in ('branch_name','series'): d[c] = d[c].str.strip()
NATIONAL = set(hol.loc[~hol.cuti, 'date'])
is_op = lambda d: (d.dayofweek != 6) and (d not in NATIONAL)

days = pd.date_range('2025-01-01','2026-08-31'); T = len(days); day_idx = {d:i for i,d in enumerate(days)}
combos = sales[['branch_name','series']].drop_duplicates().sort_values(['branch_name','series']).reset_index(drop=True)
n0 = len(combos)
extra = sorted(set(zip(stock.branch_name, stock.series)) - set(zip(combos.branch_name, combos.series)))
allc = list(zip(combos.branch_name, combos.series)) + extra
aid = {k:i for i,k in enumerate(allc)}; N = len(allc)
Y = np.zeros((n0, T))
for (b,s,d),n in sales.groupby(['branch_name','series','date']).size().items(): Y[aid[(b,s)], day_idx[d]] = n

fd = pd.date_range('2026-09-01','2026-09-07'); fop = np.array([is_op(d) for d in fd])
Ae = np.zeros((N,7))
for (b,s,d),n in act.groupby(['branch_name','series','date']).size().items():
    if (b,s) in aid: Ae[aid[(b,s)], (d-fd[0]).days] += n
F_base = np.zeros((n0,7))
for k,d in enumerate(fd): F_base[:,k] = Y[:, [day_idx[d - pd.Timedelta(days=7*j)] for j in (1,2,3,4)]].mean(axis=1)
F_base[:, ~fop] = 0
def load(name):
    z = np.load(f'{CACHE}/{name}.npz'); return z['arr_0']
F_s = load('sarima'); F_a = load('arima'); F_s[:, ~fop] = 0; F_a[:, ~fop] = 0

stock_v = np.zeros(N)
for (b,s),n in stock.groupby(['branch_name','series']).size().items(): stock_v[aid[(b,s)]] = n
pad = lambda v: np.r_[v, np.full(N-n0, np.nan)]
aug = (days>='2026-08-01') & (days<='2026-08-31')
ADS = {'MTD Agustus': pad(Y[:,aug].sum(1)/24), 'Baseline': pad(F_base.sum(1)/6), 'SARIMA': pad(F_s.sum(1)/6), 'ARIMA': pad(F_a.sum(1)/6)}
def sd(ads):
    a = np.nan_to_num(ads, nan=0.0)
    with np.errstate(divide='ignore', invalid='ignore'): return np.where(a>0, stock_v/np.where(a>0,a,1), np.inf)
SD = {k: sd(v) for k,v in ADS.items()}
B = stock_v > 0
A = B & np.all([np.isfinite(SD[k]) for k in ADS], axis=0)

# klasifikasi permintaan (ADI, CV^2) pada hari operasional
op_hist = np.array([is_op(d) for d in days]); cls = []
for i in range(N):
    if i >= n0: cls.append('Tanpa riwayat'); continue
    y = Y[i, op_hist]; nz = np.flatnonzero(y>0)
    if len(nz) < 2: cls.append('Data kurang'); continue
    y = y[nz[0]:]; z = y[y>0]; adi = len(y)/len(z); cv2 = (z.std(ddof=0)/z.mean())**2
    cls.append('Smooth' if adi<1.32 and cv2<0.49 else 'Erratic' if adi<1.32 else 'Intermittent' if cv2<0.49 else 'Lumpy')

area_of = pd.concat([sales[['branch_name','area']], stock[['branch_name','area']]]).drop_duplicates('branch_name').set_index('branch_name').area
rows = []
for i,(b,s) in enumerate(allc):
    if not B[i]: continue
    r = dict(cabang=b, area=area_of[b], series=s, stok=int(stock_v[i]), pola_permintaan=cls[i], himpunan_A=bool(A[i]), ada_riwayat=bool(i < n0))
    for k,col in [('MTD Agustus','mtd'),('Baseline','baseline'),('SARIMA','sarima')]:
        r[f'ads_{col}'] = ADS[k][i]; r[f'sd_{col}'] = SD[k][i] if np.isfinite(SD[k][i]) else np.nan
    rows.append(r)
pd.DataFrame(rows).to_csv(f'{OUT}/combos.csv', index=False)

# ramalan harian + aktual 1-7 Sep (644 kombinasi bermodel)
fr = []
for i in range(n0):
    b,s = allc[i]
    for k,d in enumerate(fd):
        fr.append(dict(cabang=b, series=s, tanggal=d.date().isoformat(), operasional=bool(fop[k]), baseline=round(F_base[i,k],4), sarima=round(F_s[i,k],4), arima=round(F_a[i,k],4), aktual=int(Ae[i,k])))
pd.DataFrame(fr).to_csv(f'{OUT}/forecast_daily.csv', index=False)

# riwayat 120 hari terakhir
H = 120; hr = []
for i in range(n0):
    b,s = allc[i]
    for k in range(T-H, T): hr.append((b, s, days[k].date().isoformat(), int(Y[i,k])))
pd.DataFrame(hr, columns=['cabang','series','tanggal','penjualan']).to_csv(f'{OUT}/history_daily.csv.gz', index=False, compression='gzip')

meta = dict(n_unit_stok=int(stock_v.sum()), n_kombinasi_model=n0, n_kombinasi_bersetok=int(B.sum()), n_himpunan_A=int(A.sum()),
            n_cabang=int(sales.branch_name.nunique()), n_series=int(sales.series.nunique()), n_baris_penjualan=int(len(sales)),
            hari_operasional_agustus=int(sum(is_op(d) for d in pd.date_range('2026-08-01','2026-08-31'))),
            hari_operasional_1_7_sep=int(fop.sum()), total_aktual_1_7_sep=int(Ae[:n0].sum()),
            zero_cells_pct=round(float((Y==0).mean()*100),2))
json.dump(meta, open(f'{OUT}/meta.json','w'), indent=1); print(meta)
# cek terhadap Tabel 4.6 skripsi
a = Ae[:n0].sum(1)
for nm,F in [('Baseline',F_base),('SARIMA',F_s),('ARIMA',F_a)]:
    d = F.sum(1)-a; print(nm, 'MAE', round(np.abs(d).mean(),4), 'total', round(F.sum(),2))

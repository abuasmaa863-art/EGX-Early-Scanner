from pathlib import Path
import re
import pandas as pd
import streamlit as st
import yfinance as yf
from scanner import score_latest

BASE = Path(__file__).parent
st.set_page_config(page_title='ماسح البورصة المصرية', page_icon='📈', layout='wide')
st.markdown('''<style>
html, body, [class*="css"] { direction: rtl; }
[data-testid="stAppViewContainer"] { direction: rtl; }
[data-testid="stDataFrame"] { direction: rtl; }
</style>''', unsafe_allow_html=True)
st.title('📈 ماسح الأسهم المبكر — البورصة المصرية')
st.caption('EGX Early Radar V2 | فحص فني فقط، ولا ينفذ أوامر تداول')

watch = pd.read_csv(BASE / 'watchlist.csv').fillna('')

@st.cache_data(ttl=3600, show_spinner=False)
def download_history(ticker: str):
    data = yf.download(ticker, period='1y', interval='1d', auto_adjust=True,
                       progress=False, threads=False, timeout=20)
    if data is None or data.empty:
        raise ValueError('المصدر لم يُرجع بيانات لهذا الرمز')
    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.get_level_values(0)
    data = data.reset_index()
    data.columns = [str(c).strip().lower() for c in data.columns]
    if 'date' not in data.columns and 'datetime' in data.columns:
        data = data.rename(columns={'datetime': 'date'})
    return data

def result_row(symbol, name, history, source):
    result = score_latest(history)
    result.update({'symbol': symbol, 'name': name, 'source': source, 'scan_state': 'تم الفحص', 'error': ''})
    avg = result.get('volume_avg20')
    result['volume_ratio'] = (result['volume'] / avg) if avg and avg > 0 else None
    return result

def uploaded_symbol(filename):
    stem = Path(filename).stem.upper()
    for suffix in ('.EGX_1D', '_1D', '_DAILY'):
        stem = stem.replace(suffix, '')
    return re.split(r'[_ .-]', stem)[0]

with st.sidebar:
    st.header('إعدادات الفحص')
    mode = st.radio('طريقة إدخال البيانات', ['محاولة التحديث التلقائي للأسهم الأربعين', 'رفع ملفات CSV'])
    min_score = st.slider('أقل درجة لعرض النتائج', 0, 100, 0, 5)
    st.caption('التحديث التلقائي يجرب Yahoo Finance بلاحقة .CA. التغطية غير مضمونة لكل أسهم EGX.')
    if st.button('مسح ذاكرة البيانات وإعادة المحاولة', use_container_width=True):
        download_history.clear()
        st.rerun()

results = []
failures = []
if mode == 'محاولة التحديث التلقائي للأسهم الأربعين':
    st.info(f'سيحاول البرنامج جلب بيانات {len(watch)} سهمًا. فشل التحميل لا يعني أن السهم ضعيف.')
    bar = st.progress(0, text='بدء الفحص…')
    for idx, item in watch.iterrows():
        symbol = str(item['symbol']).strip().upper()
        try:
            hist = download_history(str(item['yahoo_symbol']).strip())
            results.append(result_row(symbol, item['name'], hist, 'Yahoo Finance'))
        except Exception as exc:
            failures.append({'الرمز': symbol, 'الشركة': item['name'], 'الحالة': 'تعذر تحميل البيانات', 'التفصيل': str(exc)[:180]})
        bar.progress((idx + 1) / len(watch), text=f'تمت محاولة {idx + 1} من {len(watch)}')
    bar.empty()
else:
    files = st.file_uploader('ارفع ملفات الأسعار اليومية بصيغة CSV (يمكن اختيار أكثر من ملف)',
                             type=['csv'], accept_multiple_files=True)
    if files:
        for file in files:
            symbol = uploaded_symbol(file.name)
            known = watch[watch.symbol.astype(str).str.upper() == symbol]
            name = known.iloc[0]['name'] if not known.empty else symbol
            try:
                results.append(result_row(symbol, name, pd.read_csv(file), 'ملف مرفوع'))
            except Exception as exc:
                failures.append({'الرمز': symbol, 'الشركة': name, 'الحالة': 'ملف غير صالح', 'التفصيل': str(exc)[:180]})
    else:
        st.info('اختر ملفات CSV من جهازك. يجب أن تحتوي على date, open, high, low, close, volume.')

if results:
    all_results = pd.DataFrame(results).sort_values(['score', 'symbol'], ascending=[False, True])
    visible = all_results[all_results.score >= min_score].copy()
    c1, c2, c3, c4 = st.columns(4)
    c1.metric('تم فحصها بنجاح', len(all_results))
    c2.metric('إشارات قوية', int((all_results.status == 'قوي').sum()))
    c3.metric('تحت المراقبة', int((all_results.status == 'مراقبة').sum()))
    c4.metric('تعذر تحميلها', len(failures))
    st.subheader('ترتيب الأسهم حسب الدرجة')
    display = visible[['symbol','name','date','close','score','status','rsi14','volume_ratio','ema9','ema20']].rename(columns={
        'symbol':'الرمز','name':'الشركة','date':'آخر جلسة','close':'الإغلاق','score':'النقاط من 100',
        'status':'التصنيف','rsi14':'RSI 14','volume_ratio':'الحجم ÷ متوسط 20','ema9':'EMA 9','ema20':'EMA 20'})
    st.dataframe(display, use_container_width=True, hide_index=True)
    st.download_button('تنزيل نتائج الفحص CSV', all_results.to_csv(index=False).encode('utf-8-sig'),
                       'egx_scan_results.csv', 'text/csv')
    if not visible.empty:
        selected = st.selectbox('اعرض أسباب نقاط سهم', visible.symbol.tolist())
        record = next(x for x in results if x['symbol'] == selected)
        st.markdown(f"**{record['name']} — {record['score']}/100 — {record['status']}**")
        if record['reasons']:
            for reason in record['reasons']:
                st.write('✓ ' + reason)
        else:
            st.write('لم تتحقق شروط النقاط في آخر جلسة.')
else:
    if mode.startswith('محاولة'):
        st.warning('لم تُحمّل بيانات صالحة حتى الآن. راجع جدول حالات التحميل بالأسفل.')

if failures:
    st.subheader('حالة الأسهم التي لم تكتمل')
    st.dataframe(pd.DataFrame(failures), use_container_width=True, hide_index=True)

st.divider()
st.caption('قوي: 75–100 | مراقبة: 55–74 | ضعيف: أقل من 55. السهم الذي لم تُحمّل بياناته لا يحصل على درجة. النتائج ليست توصية شراء أو بيع.')


# Historical validation panel: uses the exact same scoring engine as the live scanner.
from backtest import evaluate_frame, summarize, complete_cases, HORIZONS

st.divider()
st.header('🧪 الاختبار التاريخي لقواعد الماسح')
st.caption('يقيس أداء الإشارات السابقة بعد 3 و5 و10 جلسات. لا يغيّر قواعد النقاط ولا يمثل توصية تداول.')

base_dir = Path(__file__).parent
historical_parts = []
for csv_path in sorted((base_dir / 'data').glob('*_1d.csv')):
    try:
        historical_parts.append(evaluate_frame(pd.read_csv(csv_path), csv_path.name.split('.')[0]))
    except Exception as exc:
        st.warning(f"تعذر اختبار {csv_path.name}: {str(exc)[:160]}")

extra_files = st.file_uploader(
    'أضف ملفات تاريخية لأسهم أخرى (CSV) لتوسيع الاختبار',
    type=['csv'], accept_multiple_files=True, key='backtest_uploads'
)
if extra_files:
    for uploaded in extra_files:
        try:
            symbol = uploaded_symbol(uploaded.name)
            historical_parts.append(evaluate_frame(pd.read_csv(uploaded), symbol))
        except Exception as exc:
            st.error(f"ملف {uploaded.name} لم يدخل الاختبار: {str(exc)[:180]}")

if historical_parts:
    historical = complete_cases(pd.concat(historical_parts, ignore_index=True))
    if not historical.empty:
        summary = summarize(historical)
        pooled = summary[summary.symbol == 'ALL'].copy()
        total_signals = int(len(historical))
        tested_symbols = sorted(historical.symbol.astype(str).unique())
        m1, m2, m3 = st.columns(3)
        m1.metric('عدد الحالات المختبرة', f'{total_signals:,}')
        m2.metric('عدد الأسهم', len(tested_symbols))
        m3.metric('الفترة التاريخية', f"{historical.date.min():%Y-%m-%d} إلى {historical.date.max():%Y-%m-%d}")

        labels = {'Strong (75+)':'قوي 75 فأكثر', 'Watch (55-74)':'مراقبة 55–74', 'No Signal (<55)':'بدون إشارة أقل من 55'}
        pooled['التصنيف'] = pooled.signal_group.map(labels)
        view_cols = ['التصنيف', 'signals', 'mean_3d_pct', 'mean_5d_pct', 'mean_10d_pct', 'positive_3d_pct', 'positive_5d_pct', 'positive_10d_pct']
        view = pooled[view_cols].rename(columns={
            'signals':'عدد الحالات', 'mean_3d_pct':'متوسط 3 جلسات %', 'mean_5d_pct':'متوسط 5 جلسات %',
            'mean_10d_pct':'متوسط 10 جلسات %', 'positive_3d_pct':'نسبة الصعود 3 جلسات %',
            'positive_5d_pct':'نسبة الصعود 5 جلسات %', 'positive_10d_pct':'نسبة الصعود 10 جلسات %'
        })
        st.subheader('النتيجة الإجمالية')
        st.dataframe(view.round(2), use_container_width=True, hide_index=True)
        st.subheader('تفصيل كل سهم')
        per_symbol = summary[summary.symbol != 'ALL'].copy()
        per_symbol['التصنيف'] = per_symbol.signal_group.map(labels)
        st.dataframe(per_symbol[['symbol','التصنيف','signals','mean_3d_pct','mean_5d_pct','mean_10d_pct','positive_3d_pct','positive_5d_pct','positive_10d_pct']].round(2), use_container_width=True, hide_index=True)
        st.download_button('تنزيل ملخص الاختبار CSV', summary.to_csv(index=False).encode('utf-8-sig'), 'backtest_summary.csv', 'text/csv', key='download_backtest_summary')
        detail_cols = ['symbol','date','close','score','status','signal_group'] + [f'return_{d}d_pct' for d in HORIZONS]
        st.download_button('تنزيل كل الإشارات والعوائد CSV', historical[detail_cols].to_csv(index=False).encode('utf-8-sig'), 'backtest_signals.csv', 'text/csv', key='download_backtest_detail')
        st.caption('كل حالة تقيس تغير الإغلاق بعد عدد الجلسات المحدد. الحالات المتتالية قد تتداخل، والنتائج لا تشمل العمولات أو الانزلاق السعري.')
    else:
        st.info('لا توجد حالات مكتملة؛ نحتاج بيانات يتبعها 10 جلسات على الأقل بعد كل إشارة.')
else:
    st.info('أضف ملفات الأسعار التاريخية إلى مجلد data أو ارفعها هنا لبدء الاختبار.')

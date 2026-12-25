import warnings
import numpy as np, pandas as pd, streamlit as st, plotly.express as px
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from statsmodels.tsa.statespace.sarimax import SARIMAX
warnings.filterwarnings('ignore')
MODELS = ['Baseline','Linear Regression','Random Forest','SARIMAX']
COLORS = ['#3E3124','#8A6F4E','#B89F7A','#6F7360','#C9B99B']
st.set_page_config(page_title='Orange juice demand planner', layout='wide')
px.defaults.color_discrete_sequence = COLORS

@st.cache_data(show_spinner='Training models, about a minute...')
def run_models():
    d = pd.read_csv('orange_juice_sales.csv', parse_dates=['WeekStarting'])
    weeks = pd.date_range(d.WeekStarting.min(), d.WeekStarting.max(), freq='7D')
    idx = pd.MultiIndex.from_product([d.Store.unique(), d.Brand.unique(), weeks], names=['Store','Brand','WeekStarting'])
    f = d.set_index(idx.names).reindex(idx).reset_index()

    prices = f.pivot_table(index=['Store','WeekStarting'], columns='Brand', values='Price')
    prices = prices.groupby(level=0).ffill().bfill()
    prices.columns = ['Price_' + c for c in prices.columns]
    f = f.merge(prices.reset_index(), on=['Store','WeekStarting'], how='left')
    # Own price and advert for missing weeks (needed by the time-series model)
    g = f.groupby(['Store','Brand'])
    f['Price'] = g.Price.transform(lambda s: s.ffill().bfill())
    f['Advert'] = f.Advert.fillna(0)
    comp = [c for c in f if c.startswith('Price_')]
    # fill weeks where a whole store has no data
    f[comp] = f.groupby(['Store','Brand'])[comp].transform(lambda s: s.ffill().bfill())
    f['Month'] = f.WeekStarting.dt.month
    f['LogPrice'] = np.log(f.Price)
    print('Missing weeks:', f.Quantity.isna().sum(), 'of', len(f))
    cols = ['LogPrice','Advert'] + [c for c in f if c.startswith('Price_')]
    X = pd.get_dummies(f[cols + ['Store','Brand','Month']], columns=['Store','Brand','Month'], dtype=float)
    # let each brand react differently to price
    for b in f.Brand.unique():
        X['LogPrice_' + b] = f.LogPrice * (f.Brand == b)

    def forecast(train_end, horizon=12):
        train = (f.WeekStarting <= train_end) & f.Quantity.notna()
        test = (f.WeekStarting > train_end) & (f.WeekStarting <= train_end + pd.Timedelta(weeks=horizon))
        out = f.loc[test, ['Store','Brand','WeekStarting','Quantity','Price','Advert']].copy()
        y = np.log(f.Quantity[train])

        avg = f[train].groupby(['Store','Brand']).Quantity.mean()
        out['Baseline'] = [avg[(s,b)] for s,b in zip(out.Store, out.Brand)]
        lr = LinearRegression().fit(X[train], y)
        rf = RandomForestRegressor(n_estimators=300, min_samples_leaf=3, random_state=42).fit(X[train], y)
        out['Linear Regression'] = np.exp(lr.predict(X[test]))
        out['Random Forest'] = np.exp(rf.predict(X[test]))

        for key, s in f.groupby(['Store','Brand']):
            tr = s[s.WeekStarting <= train_end]
            te = s.loc[s.index.intersection(out.index)]
            full = s[(s.WeekStarting > train_end)].head(horizon)
            m = SARIMAX(np.log(tr.Quantity).values, exog=tr[['LogPrice','Advert']].values,
                        order=(1,0,0), trend='c').fit(disp=False)
            pred = pd.Series(np.exp(m.forecast(len(full), exog=full[['LogPrice','Advert']].values)), index=full.index)
            out.loc[te.index, 'SARIMAX'] = pred[te.index]
        return out.dropna(subset=['Quantity'])


    cut = f.WeekStarting.max() - pd.Timedelta(weeks=12)
    test = forecast(cut)
    val = forecast(cut - pd.Timedelta(weeks=12))
    return f, test, val

f, test, val = run_models()


@st.cache_data
def load_raw():
    return pd.read_csv('orange_juice_sales.csv', parse_dates=['WeekStarting'])

@st.cache_data(show_spinner='Fitting the forecast...')
def what_if(store, brand, prices):
    s = f[(f.Store == store) & (f.Brand == brand)]
    m = SARIMAX(np.log(s.Quantity).values, exog=s[['LogPrice','Advert']].values,
                order=(1,0,0), trend='c').fit(disp=False)
    return pd.DataFrame([(p, label, float(np.exp(m.forecast(1, exog=[[np.log(p), a]]))[0]))
                         for p in prices for a, label in [(0,'No advert'), (1,'Advert')]],
                        columns=['Price','Promotion','Units'])

def show(fig):
    fig.update_layout(paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
                      margin=dict(l=0, r=0, t=50, b=0))
    st.plotly_chart(fig)

d = load_raw()

def errors(res):
    q = res.Quantity
    return pd.DataFrame({n: {'MAE (units)': (q - res[n]).abs().mean(),
                             'RMSE (units)': np.sqrt(((q - res[n])**2).mean()),
                             'Median % error': ((q - res[n]).abs() / q).median() * 100,
                             'WAPE %': (q - res[n]).abs().sum() / q.sum() * 100,
                             'Bias %': (res[n].sum() / q.sum() - 1) * 100}
                         for n in MODELS}).T.round(1)

scores, val_scores = errors(test), errors(val)
best = val_scores['WAPE %'].idxmin()   # chosen on validation, never on the test weeks

st.title('Orange juice demand planner')
st.write("Sales prediction and demand forecasting for Dominick's stores, weekly data, 1990-92.")

st.sidebar.header('Plan next week')
store = st.sidebar.selectbox('Store', sorted(f.Store.unique()))
brand = st.sidebar.selectbox('Brand', sorted(f.Brand.unique()))
s = f[(f.Store == store) & (f.Brand == brand)]
price = st.sidebar.slider('Planned price ($)', float(s.Price.min()), float(s.Price.max()), float(s.Price.median()), 0.01)
advert = st.sidebar.checkbox('Advertised next week')
level = st.sidebar.select_slider('Stock buffer level (%)', [70, 80, 85, 90, 95], 85,
                                 help='Share of past validation errors the buffer would have covered.')

def multiplier(p):
    return (val.Quantity / val[best]).quantile(p / 100)

t_over, t_plan, t_data, t_model, t_action = st.tabs(
    ['Project overview', 'Forecast and stock', 'Data exploration', 'Model accuracy', 'Recommendations'])

with t_over:
    st.subheader('Business problem')
    st.write('Retailers order juice before they know demand. Too little stock loses sales; too much ties up '
             'money and shelf space. Price cuts and adverts make weekly demand swing sharply.')
    st.subheader('Objectives')
    st.markdown('- Forecast weekly units for each store and brand.\n'
                '- Measure how price, advertising and month relate to sales.\n'
                '- Turn each forecast into a stock quantity.')
    st.subheader('Scope and method')
    st.write(f'{d.Store.nunique()} stores, {d.Brand.nunique()} brands, {d.WeekStarting.nunique()} weeks with data. '
             'Clean the data, explore it, compare four models, pick one on a 12-week validation period, '
             'report accuracy on a later 12-week test period, then set stock. This is a predictive model '
             '(Level 2) with a stock decision rule.')

with t_plan:
    if best != 'SARIMAX':
        st.warning(f'Validation now favours {best}; this planner still forecasts with SARIMAX.')
    k = (val.Quantity / val.SARIMAX).quantile(level / 100)
    pred = what_if(store, brand, (price,)).query('Promotion == @label', local_dict={'label': 'Advert' if advert else 'No advert'}).Units.iloc[0]
    a, b, c = st.columns(3)
    a.metric('Forecast units', f'{pred:,.0f}')
    b.metric('Units to stock', f'{np.ceil(pred * k):,.0f}')
    c.metric('Expected revenue', f'${pred * price:,.0f}')
    st.write(f'Stock is the forecast times {k:.2f}. "Next week" means the week after the data ends.')
    st.info('Treat this as a guide: errors are large, so review it against local knowledge before ordering.')
    curve = what_if(store, brand, tuple(np.linspace(s.Price.min(), s.Price.max(), 25)))
    show(px.line(curve, x='Price', y='Units', color='Promotion', title='What if: forecast units by price'))
    st.subheader('Sales history')
    show(px.line(s, x='WeekStarting', y='Quantity', title='Weekly units (gaps are missing weeks)'))
    show(px.line(s, x='WeekStarting', y='Price', title='Weekly price'))

with t_data:
    a, b, c = st.columns(3)
    a.metric('Records', f'{len(d):,}')
    b.metric('Missing store-brand weeks', int(f.Quantity.isna().sum()))
    c.metric('Calendar rows', f'{len(f):,}')
    st.write('Missing sales are left missing and excluded from training and scoring for the regression and '
             'forest models; SARIMAX skips them. Gaps in price are filled from nearby weeks and gaps in '
             'advertising are set to zero.')
    st.subheader('Descriptive statistics')
    st.dataframe(d[['Quantity','Price','Advert']].describe().T.round(2))
    corr = d[['Quantity','Price','Advert']].corr().round(2)
    show(px.imshow(corr, text_auto=True, zmin=-1, zmax=1, color_continuous_scale=['#8A6F4E','#F8F3E8','#3E3124'], title='Correlation'))
    st.caption('Correlation pools all stores and brands and does not prove cause.')
    show(px.line(d.groupby(['WeekStarting','Brand'], as_index=False).Quantity.sum(),
                 x='WeekStarting', y='Quantity', color='Brand', title='Weekly units by brand'))
    med = d.assign(Advert=d.Advert.map({0:'No advert', 1:'Advert'})).groupby(['Brand','Advert'], as_index=False).Quantity.median()
    show(px.bar(med, x='Brand', y='Quantity', color='Advert', barmode='group', title='Median units with and without adverts'))
    month = d.assign(Month=d.WeekStarting.dt.month).groupby(['Month','Brand'], as_index=False).Quantity.median()
    show(px.bar(month, x='Month', y='Quantity', color='Brand', barmode='group', title='Median units by month'))
    st.caption('Just over two years of data, so treat monthly patterns as indicative.')

with t_model:
    st.markdown('- Baseline: the past average for that store and brand.\n'
                '- Linear regression and Random Forest: price, competitor prices, advert, brand, store, month.\n'
                '- SARIMAX (time series): one model per store and brand, using price and advert.')
    st.subheader('Validation (used to choose the model)')
    st.dataframe(val_scores)
    st.subheader('Test (final check)')
    st.dataframe(scores)
    st.write(f'{best} was chosen on validation. Its test WAPE is {scores.loc[best, "WAPE %"]}%, against '
             f'{scores.loc["Baseline", "WAPE %"]}% for the baseline. Lower is better; a negative bias means under-forecasting.')
    show(px.line(test.groupby('WeekStarting')[['Quantity'] + MODELS].sum().reset_index(),
                 x='WeekStarting', y=['Quantity'] + MODELS, title='Test period: actual vs forecast'))

with t_action:
    rows = []
    for p in [70, 80, 85, 90, 95]:
        stock = np.ceil(test[best] * multiplier(p))
        rows.append({'Buffer level %': p, 'Multiplier': round(multiplier(p), 2),
                     'Test weeks covered %': round((stock >= test.Quantity).mean() * 100),
                     'Stock / units sold': round(stock.sum() / test.Quantity.sum(), 1)})
    trade = pd.DataFrame(rows).set_index('Buffer level %')
    lift = d.groupby('Advert').Quantity.median()
    now = trade.loc[level]
    st.subheader('What a manager should do')
    st.markdown(
        f'1. Order with the {best} forecast plus a buffer. At level {level}, the rule covered '
        f'{now["Test weeks covered %"]:.0f}% of test weeks while holding {now["Stock / units sold"]:.1f} times the units sold.\n'
        f'2. Raise stock before advertised weeks. Median sales were {lift[1] / lift[0]:.1f} times those of other weeks, '
        'though price cuts often coincide with adverts.\n'
        '3. Choose the buffer by cost: use higher levels only where a lost sale costs much more than leftover stock.\n'
        '4. Review forecasts weekly and retrain as new sales arrive.')
    st.dataframe(trade)
    plan = test[['Store','Brand','WeekStarting','Price','Advert','Quantity']].assign(
        Forecast=test[best].round(), Stock_to_hold=np.ceil(test[best] * multiplier(level)))
    st.download_button('Download test-period stock plan (CSV)', plan.to_csv(index=False), 'stock_plan.csv', 'text/csv')
    st.subheader('Limitations and future scope')
    st.write('Old data from five stores, large forecast errors, and no cost, holiday or current stock data, so profit '
             'is not optimised. Future prices and adverts are assumed known. Next steps: add costs and holidays, '
             'and test over more periods.')
    st.subheader('Data source')
    st.write("Dominick's Finer Foods orange juice scanner data (James M. Kilts Center, University of Chicago Booth).")

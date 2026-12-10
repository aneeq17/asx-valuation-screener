# ASX Valuation Screener

A Streamlit app that estimates a fair value for ASX-listed stocks and compares it with the current share price.

**Live app:** https://asx-valuation-screener-fhdyyjedou69fhchwtvgrj.streamlit.app/

## What it does

- **Single stock mode:** search any ASX ticker and get a blended fair value, upside or downside to the current price, and a simple BUY / HOLD / SELL signal (more than 15% upside is a BUY, more than 15% downside is a SELL).
- **Full screener mode:** values a list of large ASX stocks in one go and ranks them.
- **Adjustable assumptions:** change the risk-free rate, equity risk premium and terminal growth rate in the sidebar and everything recalculates.

## How the valuation works

Different businesses need different methods, so the app picks based on what the company is:

| Company type | Method | Weight |
|---|---|---|
| Most companies | 5-year DCF on free cash flow | 60% |
| Most companies | EV/EBITDA using sector multiples | 40% |
| Banks and insurers | Justified P/B, using ROE and cost of equity | 100% |

**DCF:** free cash flow = operating cash flow minus capex. Growth comes from the 3-year revenue CAGR (capped between −5% and 25%) and fades over five years. The discount rate is WACC, with cost of equity from CAPM. A Gordon growth terminal value is added on top. The app also produces a WACC vs growth sensitivity table.

**Justified P/B:** fair P/B = (ROE − g) / (Ke − g), using ROE averaged over up to three years. The Big 4 banks get a franchise premium.

**Why banks skip the DCF:** for a bank, debt and cash flow are part of the product itself, so a standard free cash flow DCF doesn't mean much. Valuing them on book value and returns is the usual approach.

## Limitations

- Data comes from Yahoo Finance through `yfinance`. It can be missing or out of date for smaller companies.
- Yahoo often blocks its quote-summary data for cloud servers, so the app falls back to financial statements and price history: beta is estimated from two years of weekly returns against the ASX 200, and dividend yield from the last 12 months of payouts. Westpac (WBC) currently can't be valued because Yahoo's data for it is incomplete.
- The sector multiples and Big 4 premium are fixed assumptions, not live market data.
- It's a screening tool to point out stocks worth a closer look. It isn't investment advice.

## Run it locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

Built by Aneeq Mohamed, Econometrics and Finance, UNSW Sydney.

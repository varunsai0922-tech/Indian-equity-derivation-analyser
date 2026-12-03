"""
╔══════════════════════════════════════════════════════════════╗
║         ANGEL ONE SMART API — LOCAL PROXY SERVER            ║
║         Option Chain Analyzer — Run this every morning      ║
╚══════════════════════════════════════════════════════════════╝

SETUP (one time only):
    pip install flask flask-cors requests

RUN every morning:
    python proxy.py

Then open the HTML analyzer file in your browser.
Proxy runs at: http://localhost:5000
"""

from flask import Flask, request, jsonify, Response
from flask_cors import CORS
import requests
import json
import math
from datetime import datetime, date

app = Flask(__name__)
CORS(app)

ANGEL_BASE   = "https://apiconnect.angelone.in"
SCRIP_MASTER = "https://margincalculator.angelbroking.com/OpenAPI_File/files/OpenAPIScripMaster.json"

_scrip_cache = None
_scrip_date  = None

INDEX_SYMBOLS = {
    "NIFTY 50":     "NIFTY",
    "BANK NIFTY":   "BANKNIFTY",
    "FIN NIFTY":    "FINNIFTY",
    "MIDCAP NIFTY": "MIDCPNIFTY",
    "SENSEX":       "SENSEX",
}

INDEX_TOKENS = {
    "NIFTY 50":     {"token": "99926000", "exchange": "NSE"},
    "BANK NIFTY":   {"token": "99926009", "exchange": "NSE"},
    "FIN NIFTY":    {"token": "99926037", "exchange": "NSE"},
    "MIDCAP NIFTY": {"token": "99926074", "exchange": "NSE"},
    "SENSEX":       {"token": "99919000", "exchange": "BSE"},
}

LOT_SIZES = {
    "NIFTY 50": 65, "BANK NIFTY": 30, "FIN NIFTY": 60,
    "MIDCAP NIFTY": 120, "SENSEX": 20
}

# ══════════════════════════════════════════
#  BLACK-SCHOLES IV CALCULATOR
# ══════════════════════════════════════════

def norm_cdf(x):
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))

def norm_pdf(x):
    return math.exp(-0.5 * x * x) / math.sqrt(2.0 * math.pi)

def bs_price(S, K, T, r, sigma, opt_type):
    if T <= 0 or sigma <= 0:
        return max(0.0, S - K) if opt_type == "CE" else max(0.0, K - S)
    d1 = (math.log(S / K) + (r + 0.5 * sigma**2) * T) / (sigma * math.sqrt(T))
    d2 = d1 - sigma * math.sqrt(T)
    if opt_type == "CE":
        return S * norm_cdf(d1) - K * math.exp(-r * T) * norm_cdf(d2)
    else:
        return K * math.exp(-r * T) * norm_cdf(-d2) - S * norm_cdf(-d1)

def bs_vega_raw(S, K, T, r, sigma):
    """Vega — raw (not divided by 100). Used internally for IV solver."""
    if T <= 0 or sigma <= 0:
        return 1e-10
    d1 = (math.log(S / K) + (r + 0.5 * sigma**2) * T) / (sigma * math.sqrt(T))
    return S * norm_pdf(d1) * math.sqrt(T)

def bs_delta(S, K, T, r, sigma, opt_type):
    if T <= 0 or sigma <= 0:
        return 1.0 if (opt_type == "CE" and S > K) else (0.0 if opt_type == "CE" else -1.0 if S < K else 0.0)
    d1 = (math.log(S / K) + (r + 0.5 * sigma**2) * T) / (sigma * math.sqrt(T))
    return norm_cdf(d1) if opt_type == "CE" else norm_cdf(d1) - 1.0

def bs_gamma(S, K, T, r, sigma):
    if T <= 0 or sigma <= 0:
        return 0.0
    d1 = (math.log(S / K) + (r + 0.5 * sigma**2) * T) / (sigma * math.sqrt(T))
    return norm_pdf(d1) / (S * sigma * math.sqrt(T))

def bs_theta(S, K, T, r, sigma, opt_type):
    if T <= 0 or sigma <= 0:
        return 0.0
    d1 = (math.log(S / K) + (r + 0.5 * sigma**2) * T) / (sigma * math.sqrt(T))
    d2 = d1 - sigma * math.sqrt(T)
    t1 = -(S * norm_pdf(d1) * sigma) / (2.0 * math.sqrt(T))
    if opt_type == "CE":
        return (t1 - r * K * math.exp(-r * T) * norm_cdf(d2)) / 365.0
    else:
        return (t1 + r * K * math.exp(-r * T) * norm_cdf(-d2)) / 365.0

def bs_vega(S, K, T, r, sigma):
    """Vega per 1% change in IV — for display."""
    return bs_vega_raw(S, K, T, r, sigma) / 100.0

def calc_iv(market_price, S, K, T, r, opt_type):
    """
    Newton-Raphson IV solver.
    Returns IV as percentage e.g. 18.5 means 18.5%.
    """
    if market_price <= 0 or S <= 0 or K <= 0 or T <= 0:
        return 0.0
    intrinsic = max(0.0, S - K) if opt_type == "CE" else max(0.0, K - S)
    # If market price is only intrinsic value, IV is near 0
    if market_price <= intrinsic + 0.01:
        return 0.01
    sigma = 0.3  # starting guess 30%
    for _ in range(200):
        price = bs_price(S, K, T, r, sigma, opt_type)
        vega  = bs_vega_raw(S, K, T, r, sigma)   # raw vega (not /100)
        diff  = price - market_price
        if abs(diff) < 0.001:
            break
        if vega < 1e-8:
            # Bisection fallback for very low vega
            sigma = sigma + 0.001 if diff < 0 else sigma - 0.001
        else:
            sigma -= diff / vega
        sigma = max(0.001, min(sigma, 25.0))
    return round(sigma * 100.0, 2)

def calc_greeks(S, K, T, r, iv_pct, opt_type):
    sigma = iv_pct / 100.0
    if sigma <= 0:
        return {"delta": 0, "gamma": 0, "theta": 0, "vega": 0}
    return {
        "delta": round(bs_delta(S, K, T, r, sigma, opt_type), 4),
        "gamma": round(bs_gamma(S, K, T, r, sigma), 6),
        "theta": round(bs_theta(S, K, T, r, sigma, opt_type), 2),
        "vega":  round(bs_vega(S, K, T, r, sigma), 2),
    }

def get_T(expiry_str):
    """
    Time to expiry in years.
    NSE standard formula: T = calendar_days_remaining / 365
    Simple difference between expiry date and today — no intraday fraction.
    Minimum 0.5/365 to avoid division by zero on expiry day itself.
    """
    try:
        exp = datetime.strptime(expiry_str, "%d-%b-%Y").date()
        dte = (exp - date.today()).days
        return max(dte, 0.5) / 365.0
    except:
        return 7.0 / 365.0

def get_dte(expiry_str):
    try:
        exp = datetime.strptime(expiry_str, "%d-%b-%Y").date()
        return max((exp - date.today()).days, 0)
    except:
        return 7

# ══════════════════════════════════════════
#  HELPERS
# ══════════════════════════════════════════

def angel_headers(extra={}):
    h = {
        "Content-Type":     "application/json",
        "Accept":           "application/json",
        "X-UserType":       "USER",
        "X-SourceID":       "WEB",
        "X-ClientLocalIP":  "127.0.0.1",
        "X-ClientPublicIP": "127.0.0.1",
        "X-MACAddress":     "AA:BB:CC:DD:EE:FF",
        "User-Agent":       "Mozilla/5.0 (Windows NT 10.0; Win64; x64)",
    }
    h.update(extra)
    return h

def get_scrip_master():
    global _scrip_cache, _scrip_date
    today = datetime.now().strftime("%Y-%m-%d")
    if _scrip_cache and _scrip_date == today:
        print("Using cached scrip master")
        return _scrip_cache
    print("Downloading scrip master from Angel One...")
    resp = requests.get(SCRIP_MASTER, timeout=30)
    resp.raise_for_status()
    _scrip_cache = resp.json()
    _scrip_date  = today
    print(f"Scrip master loaded: {len(_scrip_cache)} instruments")
    return _scrip_cache

def parse_expiry(expiry_str):
    """Convert 07-Apr-2026 → 07APR2026"""
    try:
        dt = datetime.strptime(expiry_str, "%d-%b-%Y")
        return dt.strftime("%d%b%Y").upper()
    except:
        return expiry_str.upper()

def get_strikes_from_scrip(index_name, expiry_str):
    scrip  = get_scrip_master()
    sym    = INDEX_SYMBOLS.get(index_name, index_name.replace(" ", ""))
    expiry = parse_expiry(expiry_str)
    exch   = "NFO" if index_name != "SENSEX" else "BFO"
    strikes = {}

    for inst in scrip:
        if inst.get("exch_seg") != exch:
            continue
        if inst.get("name") != sym:
            continue
        if inst.get("expiry", "").upper() != expiry:
            continue

        # Determine CE/PE from symbol name (most reliable)
        symbol   = inst.get("symbol", "")
        opt_type = None
        if symbol.endswith("CE"):
            opt_type = "CE"
        elif symbol.endswith("PE"):
            opt_type = "PE"
        if not opt_type:
            continue

        strike = float(inst.get("strike", 0)) / 100
        token  = inst.get("token", "")
        sp = int(strike) if strike == int(strike) else round(strike, 2)

        if sp not in strikes:
            strikes[sp] = {}
        strikes[sp][opt_type] = {
            "token":    token,
            "symbol":   symbol,
            "exchange": exch,
        }

    return strikes

def fetch_spot(jwt, api_key, token, exchange):
    try:
        url  = f"{ANGEL_BASE}/rest/secure/angelbroking/market/v1/quote/"
        body = {"mode": "LTP", "exchangeTokens": {exchange: [token]}}
        hdrs = angel_headers({"Authorization": jwt, "X-PrivateKey": api_key})
        resp = requests.post(url, json=body, headers=hdrs, timeout=10)
        data = resp.json()
        if data.get("status") and data.get("data"):
            fetched = data["data"].get("fetched", [])
            if fetched:
                return fetched[0].get("ltp", 0)
    except Exception as e:
        print(f"Spot fetch error: {e}")
    return 0.0

def fetch_quotes(jwt, api_key, exchange, tokens):
    result = {}
    try:
        url  = f"{ANGEL_BASE}/rest/secure/angelbroking/market/v1/quote/"
        body = {"mode": "FULL", "exchangeTokens": {exchange: tokens}}
        hdrs = angel_headers({"Authorization": jwt, "X-PrivateKey": api_key})
        resp = requests.post(url, json=body, headers=hdrs, timeout=15)
        data = resp.json()
        print(f"QUOTE {exchange} {len(tokens)} tokens — status:{data.get('status')} msg:{data.get('message','')}")
        if data.get("status") and data.get("data"):
            for q in data["data"].get("fetched", []):
                tok = str(q.get("symbolToken") or q.get("token", ""))
                if tok:
                    result[tok] = q
    except Exception as e:
        print(f"Quote fetch error ({exchange}): {e}")
    return result

# ══════════════════════════════════════════
#  LOGIN
# ══════════════════════════════════════════
@app.route("/api/login", methods=["POST"])
def login():
    try:
        body    = request.get_json()
        api_key = body.pop("apikey", "")
        url     = f"{ANGEL_BASE}/rest/auth/angelbroking/user/v1/loginByPassword"
        headers = angel_headers({"X-PrivateKey": api_key})
        resp    = requests.post(url, json=body, headers=headers, timeout=10)
        print(f"LOGIN STATUS: {resp.status_code}")
        return Response(resp.content, status=resp.status_code, mimetype="application/json")
    except Exception as e:
        return jsonify({"status": False, "message": str(e)}), 500

# ══════════════════════════════════════════
#  OPTION CHAIN
# ══════════════════════════════════════════
@app.route("/api/optionchain", methods=["GET"])
def option_chain():
    try:
        jwt      = request.headers.get("Authorization", "")
        api_key  = request.headers.get("X-PrivateKey", "")
        name     = request.args.get("name", "")
        expiry   = request.args.get("expirydate", "")

        print(f"\n=== OPTION CHAIN: {name} | {expiry} ===")

        # Step 1: Get strikes from scrip master
        strikes = get_strikes_from_scrip(name, expiry)
        if not strikes:
            return jsonify({"status": False,
                "message": f"No instruments found for {name} expiry {expiry}. "
                           f"Check expiry date — NIFTY expires Thursdays, SENSEX Fridays."}), 200

        print(f"Found {len(strikes)} strikes")

        # Step 2: Collect tokens by exchange
        nfo_tokens, bfo_tokens = [], []
        for sp, sides in strikes.items():
            for opt_type, info in sides.items():
                if info["exchange"] == "BFO":
                    bfo_tokens.append(info["token"])
                else:
                    nfo_tokens.append(info["token"])

        # Step 3: Spot price
        idx_info = INDEX_TOKENS.get(name, {})
        spot = fetch_spot(jwt, api_key, idx_info["token"], idx_info["exchange"]) if idx_info else 0.0
        print(f"Spot: {spot}")

        # Step 4: Quotes in batches of 50
        quote_data = {}
        for exch_seg, tokens in [("NFO", nfo_tokens), ("BFO", bfo_tokens)]:
            if not tokens:
                continue
            for i in range(0, len(tokens), 50):
                batch = tokens[i:i+50]
                quote_data.update(fetch_quotes(jwt, api_key, exch_seg, batch))

        # Step 5: Build chain with real LTP/OI + BS-calculated IV & Greeks
        r   = 0.065
        T   = get_T(expiry)      # precise time to expiry including intraday fraction
        dte = get_dte(expiry)

        chain = []
        iv_count = 0
        for sp in sorted(strikes.keys()):
            row = {"strikePrice": sp, "expiryDate": expiry}
            for opt_type, info in strikes[sp].items():
                tok = info["token"]
                sym = info["symbol"]
                q   = quote_data.get(tok, {})

                ltp      = q.get("ltp", 0)
                oi       = q.get("opnInterest", 0)
                prev_oi  = q.get("close", 0)   # prev close OI not available separately
                vol      = q.get("tradeVolume", 0)
                net_chg  = q.get("netChange", 0)
                pct_chg  = q.get("percentChange", 0)
                buy_qty  = q.get("totBuyQuan", 0)
                sell_qty = q.get("totSellQuan", 0)

                # OI change direction from buy/sell pressure
                # Positive = more buyers (OI building on buy side)
                oi_chg = buy_qty - sell_qty

                # Bid/Ask from depth
                depth    = q.get("depth", {})
                buy_bk   = depth.get("buy", [{}])
                sell_bk  = depth.get("sell", [{}])
                bid      = buy_bk[0].get("price", 0) if buy_bk else 0
                ask      = sell_bk[0].get("price", 0) if sell_bk else 0

                # Calculate IV using Newton-Raphson on real LTP
                iv = 0.0
                greeks = {"delta": 0, "gamma": 0, "theta": 0, "vega": 0}
                if ltp > 0 and spot > 0:
                    iv = calc_iv(ltp, spot, sp, T, r, opt_type)
                    if iv > 0:
                        greeks = calc_greeks(spot, sp, T, r, iv, opt_type)
                        iv_count += 1

                row[opt_type] = {
                    "strikePrice":          sp,
                    "expiryDate":           expiry,
                    "lastPrice":            ltp,
                    "change":               net_chg,
                    "pChange":              pct_chg,
                    "openInterest":         oi,
                    "changeinOpenInterest": oi_chg,
                    "totalTradedVolume":    vol,
                    "impliedVolatility":    iv,
                    "delta":                greeks["delta"],
                    "gamma":                greeks["gamma"],
                    "theta":                greeks["theta"],
                    "vega":                 greeks["vega"],
                    "bidPrice":             bid,
                    "askPrice":             ask,
                    "openPrice":            q.get("open", 0),
                    "highPrice":            q.get("high", 0),
                    "lowPrice":             q.get("low", 0),
                    "closePrice":           q.get("close", 0),
                    "symbolToken":          tok,
                    "tradingSymbol":        sym,
                }
            chain.append(row)

        print(f"Chain built: {len(chain)} strikes | IV calculated for {iv_count} options")

        return jsonify({
            "status":  True,
            "message": "SUCCESS",
            "data": {
                "underlyingValue": spot,
                "optionChainData": chain,
                "expiryDate":      expiry,
                "name":            name,
                "dte":             dte,
            }
        })

    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({"status": False, "message": str(e)}), 500

# ══════════════════════════════════════════
#  HEALTH CHECK
# ══════════════════════════════════════════
@app.route("/api/ping", methods=["GET"])
def ping():
    return jsonify({"status": True, "message": "Proxy running", "port": 5000})

# ══════════════════════════════════════════
#  START
# ══════════════════════════════════════════
if __name__ == "__main__":
    print()
    print("╔══════════════════════════════════════════════════╗")
    print("║   ANGEL ONE PROXY — OPTION CHAIN ANALYZER       ║")
    print("╠══════════════════════════════════════════════════╣")
    print("║  Proxy running at : http://localhost:5000        ║")
    print("║  Open your HTML file in the browser now         ║")
    print("║  Press Ctrl+C to stop                           ║")
    print("╚══════════════════════════════════════════════════╝")
    print()
    app.run(host="127.0.0.1", port=5000, debug=False)

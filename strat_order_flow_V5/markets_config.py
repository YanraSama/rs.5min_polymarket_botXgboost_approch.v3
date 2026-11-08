import traceback
import requests
import time
import json 

def stream_bin(old_tick, price):

    new_tick = None
    variation = 0
    toggle_poly_btc = False

    try:
            
        toggle_poly_btc = True        
        if old_tick != None and (price- old_tick) > 0 and old_tick > 0:
            variation = (price- old_tick) / old_tick

        if old_tick == None:
            new_tick = price
        
        #print("Price LIVE : ", msg["p"], "$     ", old_tick, "  ", (float(msg["p"]) - old_tick) / old_tick * 100)
        new_tick = price
    
    except Exception as e:
        print(f"❌ WS coupé : {e} — reconnexion dans 3s...")
        traceback.print_exc()

    return new_tick, variation


def stake_search (symbol, tf):

    klines = requests.get(
    "https://api.binance.com/api/v3/klines",
    params={
        "symbol":   f"{symbol}",
        "interval": f"{tf}",
        "limit":    1 + 1,
    }
    ).json()
    bougie_en_cours = klines[-1]
    stake = float(bougie_en_cours[1])

    return stake


#---------------------------------------------------------------------------------------------------------------------------

def get_current_slug(ti, market):
    now = int(time.time())                    # timestamp actuel
    window_start = (now // ti) * ti         # arrondi au multiple de 300 secondes (5 min)
    slug = f"{market}-{window_start}"
    return slug
    
#--------------------------------------------------------------------------------------------------------------------------
   
def get_market(GAMMA_API, ti, market_ud):
    slug = get_current_slug(ti, market_ud)
    
    # Méthode 1 : via events (souvent plus complet)
    response = requests.get(f"{GAMMA_API}/events/slug/{slug}")
    if response.status_code == 200:
        event = response.json()
        # L'event contient souvent les markets
        if event.get("markets"):
            market = event["markets"][0]   # pour les marchés Up/Down, il y en a généralement 2 (Up et Down)
            return market
        
    return None

def find_token(market, ti, market_ud):

    clob_token_ids = market.get("clobTokenIds")   
        
    if isinstance(clob_token_ids, str):
        try:
            # Nettoyage et conversion de la string en vraie liste
            clob_token_ids = json.loads(clob_token_ids.replace("'", '"'))
        except json.JSONDecodeError:
            clob_token_ids = []   # en cas d'erreur     
    
    # Recherche marché -------------------------------------------------------------------------------------------------------------------#
    response = requests.get(
    "https://gamma-api.polymarket.com/markets",
    params={"slug": get_current_slug(ti, market_ud)})
    
    market_data = response.json()[0]
    
    clob_ids = market_data["clobTokenIds"]

    if isinstance(clob_ids, str):
        clob_ids = json.loads(clob_ids.replace("'", '"'))

    yes_token = clob_ids[0]
    no_token  = clob_ids[1]

    return yes_token, no_token

# Kalshi API Quirks & Gotchas

## Critical: `series_ticker` Parameter Required for Some Markets

### The Problem
Some market series (e.g., `KXNCAAMBGAME`, `KXNCAAWBGAME`) are **invisible** when querying `/markets` with `status="open"` alone. They require the `series_ticker` parameter to appear in results.

### Examples

```python
# ❌ BROKEN - Returns 0 basketball games
params = {"status": "open", "limit": 1000}
resp = client._request("GET", "/markets", params=params)
# Basketball games won't appear!

# ✅ CORRECT - Returns basketball games
params = {"limit": 1000, "series_ticker": "KXNCAAMBGAME"}
resp = client._request("GET", "/markets", params=params)
# Now returns 100+ basketball games
```

### Affected Series
Known series requiring `series_ticker` parameter:
- `KXNCAAMBGAME` - Men's college basketball games
- `KXNCAAWBGAME` - Women's college basketball games
- Possibly others (not exhaustively tested)

### Impact
- **Silent failure** - No errors thrown, just returns empty results
- **Inconsistent behavior** - Other series (e.g., `KXNBAWINS`, `KXNFLGAME`) work fine with `status="open"`
- **Breaks prefix-based filtering** - Can't rely on fetching all markets and filtering by ticker prefix

### Recommended Pattern

Always use `series_ticker` when targeting a specific market series:

```python
def scan_markets(series: str, max_price: int):
    params = {
        "limit": 1000,
        "series_ticker": series  # ← Critical for some series
    }
    resp = client._request("GET", "/markets", params=params)

    for market in resp.get("markets", []):
        if market.get("yes_ask", 100) <= max_price:
            # Process market
            pass
```

### When Discovered
November 2025 - Basketball games were invisible to market scanning code, causing strategy to find 0 opportunities despite markets existing at target prices.

---

## Critical: `expected_expiration_time` vs `close_time`

### The Problem
Markets have TWO different time fields with very different meanings:
- **`expected_expiration_time`** - When the **event actually happens** (e.g., when the game is played)
- **`close_time`** - When the **market stops trading** (can be weeks after the event)

For basketball games, markets stay open for **~2 weeks after the game** for settlement.

### Example

```json
{
  "ticker": "KXNCAAMBGAME-25NOV26TNTCUK-TNTC",
  "expected_expiration_time": "2025-11-27T03:00:00Z",  // Game ends in 24 hours
  "close_time": "2025-12-11T00:00:00Z"                 // Market closes in 15 days
}
```

### Impact
If you filter by `close_time` thinking it's when the game happens, your time windows will be completely wrong:
- Looking for "games in next 24 hours" using `close_time` → finds games from 2 weeks ago
- Markets appear to be "upcoming" when the game already happened

### Correct Pattern

```python
# ❌ WRONG - Filters by when market closes
close_time_str = market.get("close_time")
close_ts = datetime.fromisoformat(close_time_str.replace('Z', '+00:00')).timestamp()
hours_until = (close_ts - time.time()) / 3600
if 1 <= hours_until <= 24:
    # This finds markets closing in 24h, NOT games happening in 24h!
    ...

# ✅ CORRECT - Filters by when event actually happens
event_time_str = market.get("expected_expiration_time")
event_ts = datetime.fromisoformat(event_time_str.replace('Z', '+00:00')).timestamp()
hours_until = (event_ts - time.time()) / 3600
if 1 <= hours_until <= 24:
    # Now finds games actually happening in next 24 hours
    ...
```

### When Discovered
November 2025 - Strategy was filtering by `close_time`, making it impossible to find games by when they actually play. Tennessee Tech game happening in 24 hours appeared to be "15 days away".

---

## Critical: Market Status Not Checked

### The Problem
Markets can have different statuses: `initialized`, `active`, `settled`, `closed`, etc. Trading on non-active markets causes 409 Conflict errors.

Markets with status `initialized` have 0¢ bid/ask and cannot be traded.

### Fix
Always filter by `status == "active"`:

```python
# Add after price/time filters
market_status = market.get("status")
if market_status != "active":
    continue
```

### When Discovered
November 2025 - Bot tried to trade on `initialized` markets with 0¢ prices, causing all orders to fail with 409 Conflict.

---

## Critical: WebSocket Not Subscribed to Fill Channel

### The Problem
The WebSocket subscribes to `["orderbook_delta", "ticker"]` but NOT `"fill"`. Without fill subscriptions, the bot never receives fill events and cannot place sell orders after buys execute.

### Impact
- Buy orders execute successfully
- Contracts sit in portfolio forever
- No sell orders are ever placed
- Position state machine waits indefinitely for fills

### Fix
Subscribe to the `"fill"` channel:

```python
msg = {
    "cmd": "subscribe",
    "params": {
        "channels": ["orderbook_delta", "ticker", "fill"],  # Add "fill"
        "market_tickers": tickers
    }
}
```

### When Discovered
November 2025 - Bot successfully bought 30 contracts but never placed sell orders. Investigation revealed zero fill events received despite orders being executed.

---

## Critical: Trading on In-Progress Games (Halftime Buffer)

### The Problem
Basketball games last ~2-2.5 hours with halftime around the 1-hour mark. The API only provides `expected_expiration_time` (when the game starts), not current game status or when it ends.

### Strategy Consideration
Buying underdog contracts late in games (2nd half onward) is risky since losing teams tend to stay losing. However, trading in the **1st half** can be profitable if you get good prices.

### Time Window Configuration
The `min_hours` parameter controls how far into a game you're willing to trade:

```python
# Examples:
min_hours = 2    # Only games starting 2+ hours from now (very safe)
min_hours = 0    # Only games that haven't started yet (safe)
min_hours = -1   # Games up to 1 hour into play (1st half only)
min_hours = -2   # Games up to 2 hours into play (includes 2nd half - RISKY)
```

### Calculating Hours Until Event
```python
event_ts = datetime.fromisoformat(event_time_str.replace('Z', '+00:00')).timestamp()
hours_until_event = (event_ts - current_time) / 3600

# Positive = game hasn't started yet
#  +24 = game starts in 24 hours
#  +1  = game starts in 1 hour
#   0  = game starting right now
# Negative = game already in progress
#  -0.5 = game started 30 minutes ago (1st quarter)
#  -1.0 = game started 1 hour ago (approximately halftime)
#  -2.0 = game started 2 hours ago (4th quarter/overtime)
```

### Recommended Configuration
```python
PennyPicker(
    target_prefix="KXNCAAMBGAME",
    buy=1,
    sell=2,
    min_hours=-1,   # Trade on 1st half games
    max_hours=24    # Don't trade on games >24h away
)
```

This allows trading on:
- ✅ Games starting in 1-24 hours
- ✅ Games in 1st quarter (0-15 min into game)
- ✅ Games in 2nd quarter (15-60 min into game)
- ❌ Games at halftime or later (>60 min into game)

### When Discovered
November 2025 - User wanted to avoid trading on games past halftime where losing teams have low comeback probability.

---

## Critical: Instant Fills Happen Before WebSocket Connects

### The Problem
Orders at 1-2¢ fill **instantly** (within milliseconds), but the WebSocket connection takes ~1-2 seconds to establish and subscribe. This creates a race condition where fills happen before the bot can receive them via WebSocket.

### Impact
- Buy orders execute successfully
- WebSocket never delivers fill event (order filled before connection established)
- Position waits indefinitely for fill event
- No sell orders ever placed
- Contracts sit in portfolio forever

### Example Timeline
```
T+0.0s: Place buy order at 1¢
T+0.1s: Order fills completely (eager sellers)
T+1.5s: WebSocket connects
T+2.0s: Subscribe to ticker
T+∞:    Still waiting for fill event that already happened
```

### Fix: Hybrid Polling + WebSocket
Always poll immediately after placing orders, then use WebSocket as backup:

```python
# After placing order
response = client.place_order(...)
order_id = response['order']['order_id']

# IMMEDIATE POLL (catches instant fills)
await asyncio.sleep(0.5)  # Brief delay for settlement
await poll_order_status(order_id)

# Then wait for WebSocket (catches slower fills)
while filled_qty < target_qty:
    try:
        await asyncio.wait_for(fill_event.wait(), timeout=5.0)
    except asyncio.TimeoutError:
        # Periodic polling as backup
        await poll_order_status(order_id)
```

### When Discovered
November 2025 - Bot bought contracts but never sold them. Orders filled in <500ms but WebSocket didn't connect until 2s later. Position state machine waited indefinitely for fills that already occurred.

### Solution
Added `_poll_order_status()` method that queries `/portfolio/orders/{order_id}` to check fill status. Called:
1. **Immediately** after placing order (0.5s delay) - catches instant fills
2. **Periodically** every 5s in wait loop - backup if WebSocket fails
3. **WebSocket fills** still processed normally - primary mechanism for most orders

This hybrid approach works regardless of WebSocket state or fill timing.

**IMPORTANT**: Kalshi API uses `fill_count` and `initial_count` fields, NOT `count`. The correct code:
```python
order_data = client.get_order(order_id)["order"]
fill_count = order_data.get("fill_count", 0)  # NOT order_data.get("count")
```

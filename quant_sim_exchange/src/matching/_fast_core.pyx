# cython: language_level=3, boundscheck=False, wraparound=False, cdivision=True, initializedcheck=False
"""Cython Joint High-Performance Matching & Double-Entry Clearing Kernel (`_fast_core`).

Fuses:
1. Pre-Risk validation & A-Share Upper-Limit worst-case pre-freeze (`int64_t` exact)
2. Dense Tick-Indexed Price-Time Limit Order Book + O(1) Open-Addressing Cancel Hash Table
3. In-Engine Atomic STP (`CANCEL_OLDEST`, `CANCEL_NEWEST`, `CANCEL_BOTH`) & `FOK+STP` 100% Rollback
4. A-Share 5-Level Immediate-Or-Cancel (`MARKET_5LVL_IOC`) sweep cap & remainder auto-unfreeze
5. Atomic Double-Entry Cash & Security Clearing inside a single `nogil` C execution unit
6. Optional `nogil` C-Struct Event Ring Buffer + O(depth) L2 Snapshot Extractor for Module 3/8.
"""

from libc.stdint cimport int8_t, int32_t, int64_t, uint64_t
from libc.stdlib cimport calloc, free, malloc, realloc
from libc.string cimport memset

DEF OTYPE_LIMIT = 1
DEF OTYPE_MARKET_5LVL_IOC = 2
DEF OTYPE_POST_ONLY = 3

DEF TIF_GTC = 1
DEF TIF_IOC = 2
DEF TIF_FOK = 3

DEF STP_NONE = 0
DEF STP_CANCEL_OLDEST = 1
DEF STP_CANCEL_NEWEST = 2
DEF STP_CANCEL_BOTH = 3

DEF STATUS_ACCEPTED = 1
DEF STATUS_PARTIAL = 2
DEF STATUS_FILLED = 3
DEF STATUS_CANCELED = 4
DEF STATUS_REJECTED_PRICE_BAND = 10
DEF STATUS_REJECTED_CASH = 11
DEF STATUS_REJECTED_POS = 12
DEF STATUS_REJECTED_PARAM = 13
DEF STATUS_REJECTED_DUP_OID = 14

# Event types for Module 3 Market Data & Clearing Feed
DEF EV_ORDER_REST = 1
DEF EV_TRADE_EXEC = 2
DEF EV_ORDER_CANCEL = 3

# Cancel reasons
DEF CX_USER = 1
DEF CX_IOC = 2
DEF CX_5LVL_IOC = 3
DEF CX_FOK_DEPTH = 4
DEF CX_FOK_STP = 5
DEF CX_POST_ONLY = 6
DEF CX_STP = 7

DEF NULL_SLOT = -1
DEF HASH_EMPTY = 0
DEF HASH_TOMBSTONE = -1


cdef struct OrderSlot:
    int64_t order_id
    int64_t limit_px
    int64_t open_qty
    int64_t frozen_cash
    int64_t ts_ns
    int32_t account_id
    int32_t sym_id
    int32_t prev_slot
    int32_t next_slot
    int8_t side


cdef struct PriceLevelNode:
    int64_t total_qty
    int32_t head_slot
    int32_t tail_slot
    int32_t order_count


cdef struct SymbolBookState:
    int64_t lower_px
    int64_t upper_px
    int64_t tick_step
    int64_t last_px
    int64_t cum_volume
    int64_t cum_turnover_micro
    int32_t num_ticks
    int32_t best_bid_idx
    int32_t best_ask_idx
    PriceLevelNode* bid_levels
    PriceLevelNode* ask_levels


cdef struct OrderTerms:
    int64_t price
    int64_t cash_required
    int32_t limit_idx
    int32_t max_levels
    int8_t tif


cdef struct FillEstimate:
    int64_t qty
    int64_t price_times_qty
    int8_t cancel_reason


cdef struct EventRecord:
    int64_t seq_id
    int64_t ts_ns
    int64_t order_id
    int64_t maker_order_id
    int64_t price_tick
    int64_t qty
    int32_t sym_id
    int32_t account_id
    int32_t maker_account_id
    int8_t event_type
    int8_t side
    int8_t reason


cdef inline int64_t muldiv64_ceil_nogil(int64_t a, int64_t b, int64_t denom) noexcept nogil:
    cdef int64_t q = a // denom
    cdef int64_t r = a % denom
    return q * b + (r * b + denom - 1) // denom


cdef inline int64_t calc_worst_freeze_nogil(int64_t limit_px, int64_t qty, int64_t max_fee_ppm) noexcept nogil:
    cdef int64_t unit_notional = limit_px * 100
    cdef int64_t unit_fee = muldiv64_ceil_nogil(unit_notional, max_fee_ppm, 1000000)
    return qty * (unit_notional + unit_fee)


cdef inline uint64_t hash_oid(int64_t oid) noexcept nogil:
    cdef uint64_t x = <uint64_t>oid
    x = (x ^ (x >> 30)) * (<uint64_t>0xBF58476D1CE4E5B9)
    x = (x ^ (x >> 27)) * (<uint64_t>0x94D049BB133111EB)
    x = x ^ (x >> 31)
    return x


cdef class FastClearingExchange:
    """Cython `nogil` Exchange Core fusing Risk, OrderBook, Double-Entry Ledger & Event Ring."""

    cdef public int64_t maker_fee_ppm
    cdef public int64_t taker_fee_ppm
    cdef public int64_t max_fee_ppm
    cdef public int64_t exchange_fee_revenue
    cdef public int64_t equity_initial_issuance
    cdef public int64_t seq_id
    cdef public int64_t total_trades
    cdef public int64_t total_cancels
    cdef public int64_t stp_intercept_count
    cdef public int64_t fok_rollback_count
    cdef public int64_t fok_stp_rollback_count
    cdef public int64_t five_lvl_ioc_cancel_count
    cdef public int64_t post_only_cancel_count
    cdef public int64_t rejected_cash_count
    cdef public int64_t rejected_pos_count
    cdef public int64_t rejected_band_count

    cdef int32_t max_accounts
    cdef int32_t max_symbols
    cdef int32_t num_symbols

    cdef int64_t* cash_avail
    cdef int64_t* cash_frozen
    cdef int64_t* sec_avail
    cdef int64_t* sec_frozen
    cdef int64_t* sec_initial_custody

    cdef int32_t arena_cap
    cdef int32_t free_top
    cdef int32_t active_order_count
    cdef OrderSlot* arena
    cdef int32_t* free_stack

    cdef int32_t hash_cap
    cdef int32_t hash_mask
    cdef int32_t hash_used
    cdef int64_t* hash_keys
    cdef int32_t* hash_vals

    cdef SymbolBookState* books
    cdef public dict sym_to_id
    cdef public list id_to_sym

    # Event ring buffer for Module 3 Market Data Hub
    cdef int8_t enable_event_ring
    cdef int32_t ring_cap
    cdef int32_t ring_mask
    cdef int64_t ring_write_pos
    cdef int64_t ring_read_pos
    cdef EventRecord* event_ring

    def __cinit__(
        self,
        int64_t maker_fee_ppm = 100,
        int64_t taker_fee_ppm = 250,
        int32_t max_accounts = 65536,
        int32_t max_symbols = 64,
        int32_t initial_arena_cap = 131072,
        bint enable_event_ring = False,
        int32_t event_ring_cap = 131072,
    ):
        if maker_fee_ppm < 0 or taker_fee_ppm < 0:
            raise ValueError("Proportional Maker/Taker fee rates must be non-negative")
        if max_accounts <= 1 or max_symbols <= 0 or initial_arena_cap < 1024:
            raise ValueError("Invalid capacity parameters")

        self.maker_fee_ppm = maker_fee_ppm
        self.taker_fee_ppm = taker_fee_ppm
        self.max_fee_ppm = maker_fee_ppm if maker_fee_ppm >= taker_fee_ppm else taker_fee_ppm
        self.exchange_fee_revenue = 0
        self.equity_initial_issuance = 0
        self.seq_id = 0
        self.total_trades = 0
        self.total_cancels = 0
        self.stp_intercept_count = 0
        self.fok_rollback_count = 0
        self.fok_stp_rollback_count = 0
        self.five_lvl_ioc_cancel_count = 0
        self.post_only_cancel_count = 0
        self.rejected_cash_count = 0
        self.rejected_pos_count = 0
        self.rejected_band_count = 0

        self.max_accounts = max_accounts
        self.max_symbols = max_symbols
        self.num_symbols = 0
        self.sym_to_id = {}
        self.id_to_sym = []

        self.cash_avail = <int64_t*>calloc(max_accounts, sizeof(int64_t))
        self.cash_frozen = <int64_t*>calloc(max_accounts, sizeof(int64_t))
        self.sec_avail = <int64_t*>calloc(<size_t>max_symbols * <size_t>max_accounts, sizeof(int64_t))
        self.sec_frozen = <int64_t*>calloc(<size_t>max_symbols * <size_t>max_accounts, sizeof(int64_t))
        self.sec_initial_custody = <int64_t*>calloc(max_symbols, sizeof(int64_t))
        self.books = <SymbolBookState*>calloc(max_symbols, sizeof(SymbolBookState))

        self.arena_cap = initial_arena_cap
        self.active_order_count = 0
        self.arena = <OrderSlot*>calloc(initial_arena_cap, sizeof(OrderSlot))
        self.free_stack = <int32_t*>malloc(initial_arena_cap * sizeof(int32_t))

        cdef int32_t hcap = 1
        while hcap < initial_arena_cap * 4:
            hcap <<= 1
        self.hash_cap = hcap
        self.hash_mask = hcap - 1
        self.hash_used = 0
        self.hash_keys = <int64_t*>calloc(hcap, sizeof(int64_t))
        self.hash_vals = <int32_t*>malloc(hcap * sizeof(int32_t))

        self.enable_event_ring = 1 if enable_event_ring else 0
        cdef int32_t rcap = 1024
        while rcap < event_ring_cap:
            rcap <<= 1
        self.ring_cap = rcap
        self.ring_mask = rcap - 1
        self.ring_write_pos = 0
        self.ring_read_pos = 0
        if self.enable_event_ring:
            self.event_ring = <EventRecord*>calloc(rcap, sizeof(EventRecord))
        else:
            self.event_ring = NULL

        if (
            self.cash_avail == NULL or self.cash_frozen == NULL or self.sec_avail == NULL
            or self.sec_frozen == NULL or self.sec_initial_custody == NULL or self.books == NULL
            or self.arena == NULL or self.free_stack == NULL
            or self.hash_keys == NULL or self.hash_vals == NULL
            or (self.enable_event_ring and self.event_ring == NULL)
        ):
            raise MemoryError("Failed to allocate FastClearingExchange C buffers")

        cdef int32_t i
        for i in range(initial_arena_cap):
            self.free_stack[i] = initial_arena_cap - 1 - i
        self.free_top = initial_arena_cap

    def __dealloc__(self):
        cdef int32_t s
        if self.books != NULL:
            for s in range(self.num_symbols):
                if self.books[s].bid_levels != NULL:
                    free(self.books[s].bid_levels)
                if self.books[s].ask_levels != NULL:
                    free(self.books[s].ask_levels)
            free(self.books)
        if self.cash_avail != NULL:
            free(self.cash_avail)
        if self.cash_frozen != NULL:
            free(self.cash_frozen)
        if self.sec_avail != NULL:
            free(self.sec_avail)
        if self.sec_frozen != NULL:
            free(self.sec_frozen)
        if self.sec_initial_custody != NULL:
            free(self.sec_initial_custody)
        if self.arena != NULL:
            free(self.arena)
        if self.free_stack != NULL:
            free(self.free_stack)
        if self.hash_keys != NULL:
            free(self.hash_keys)
        if self.hash_vals != NULL:
            free(self.hash_vals)
        if self.event_ring != NULL:
            free(self.event_ring)

    cdef inline void _push_event_nogil(
        self,
        int64_t seq_id,
        int64_t ts_ns,
        int8_t ev_type,
        int32_t sym_id,
        int64_t order_id,
        int64_t maker_order_id,
        int32_t acc_id,
        int32_t maker_acc_id,
        int8_t side,
        int64_t px,
        int64_t qty,
        int8_t reason,
    ) noexcept nogil:
        if not self.enable_event_ring:
            return
        cdef int32_t idx = <int32_t>(self.ring_write_pos & <int64_t>self.ring_mask)
        cdef EventRecord* ev = &self.event_ring[idx]
        ev.seq_id = seq_id
        ev.ts_ns = ts_ns
        ev.order_id = order_id
        ev.maker_order_id = maker_order_id
        ev.price_tick = px
        ev.qty = qty
        ev.sym_id = sym_id
        ev.account_id = acc_id
        ev.maker_account_id = maker_acc_id
        ev.event_type = ev_type
        ev.side = side
        ev.reason = reason
        self.ring_write_pos += 1
        if self.ring_write_pos - self.ring_read_pos > self.ring_cap:
            self.ring_read_pos = self.ring_write_pos - self.ring_cap

    def drain_events(self, int32_t max_items = 8192) -> list:
        """Drain unread events from the C ring buffer as lightweight tuples."""
        if not self.enable_event_ring or self.ring_read_pos >= self.ring_write_pos:
            return []
        cdef list out = []
        cdef int32_t count = 0
        cdef int32_t idx
        cdef EventRecord* ev
        while self.ring_read_pos < self.ring_write_pos and count < max_items:
            idx = <int32_t>(self.ring_read_pos & <int64_t>self.ring_mask)
            ev = &self.event_ring[idx]
            out.append((
                ev.seq_id,
                ev.ts_ns,
                ev.event_type,
                ev.sym_id,
                ev.order_id,
                ev.maker_order_id,
                ev.account_id,
                ev.maker_account_id,
                ev.side,
                ev.price_tick,
                ev.qty,
                ev.reason,
            ))
            self.ring_read_pos += 1
            count += 1
        return out

    def register_symbol(
        self,
        str symbol,
        int64_t lower_limit_tick,
        int64_t upper_limit_tick,
        int64_t tick_step = 1,
    ) -> int:
        if symbol in self.sym_to_id:
            raise ValueError(f"Symbol {symbol!r} already registered")
        if self.num_symbols >= self.max_symbols:
            raise RuntimeError("Exceeded max_symbols capacity")
        if lower_limit_tick <= 0 or upper_limit_tick < lower_limit_tick or tick_step <= 0:
            raise ValueError("Invalid price cage ticks or tick_step")
        if (upper_limit_tick - lower_limit_tick) % tick_step != 0:
            raise ValueError("Limit range must be an exact multiple of tick_step")
        cdef int64_t span = (upper_limit_tick - lower_limit_tick) // tick_step + 1
        if span > 2_000_000:
            raise ValueError("Tick span > 2,000,000; set tick_step=100 for 0.01-tick high-priced equities")

        cdef int32_t sid = self.num_symbols
        cdef int32_t nticks = <int32_t>span
        cdef PriceLevelNode* bids = <PriceLevelNode*>calloc(nticks, sizeof(PriceLevelNode))
        cdef PriceLevelNode* asks = <PriceLevelNode*>calloc(nticks, sizeof(PriceLevelNode))
        if bids == NULL or asks == NULL:
            if bids != NULL:
                free(bids)
            if asks != NULL:
                free(asks)
            raise MemoryError("Failed to allocate symbol level tables")

        cdef int32_t i
        for i in range(nticks):
            bids[i].head_slot = NULL_SLOT
            bids[i].tail_slot = NULL_SLOT
            asks[i].head_slot = NULL_SLOT
            asks[i].tail_slot = NULL_SLOT

        self.books[sid].lower_px = lower_limit_tick
        self.books[sid].upper_px = upper_limit_tick
        self.books[sid].tick_step = tick_step
        self.books[sid].last_px = (lower_limit_tick + upper_limit_tick) // 2
        self.books[sid].cum_volume = 0
        self.books[sid].cum_turnover_micro = 0
        self.books[sid].num_ticks = nticks
        self.books[sid].best_bid_idx = -1
        self.books[sid].best_ask_idx = nticks
        self.books[sid].bid_levels = bids
        self.books[sid].ask_levels = asks

        self.sym_to_id[symbol] = sid
        self.id_to_sym.append(symbol)
        self.num_symbols += 1
        return sid

    def deposit_cash(self, int32_t account_id, int64_t amount_micro) -> None:
        if account_id < 0 or account_id >= self.max_accounts or amount_micro <= 0:
            raise ValueError("Invalid account_id or deposit amount")
        self.cash_avail[account_id] += amount_micro
        self.equity_initial_issuance -= amount_micro

    def deposit_security(self, int32_t account_id, int32_t sym_id, int64_t qty) -> None:
        if account_id < 0 or account_id >= self.max_accounts or sym_id < 0 or sym_id >= self.num_symbols or qty <= 0:
            raise ValueError("Invalid account_id, sym_id, or qty")
        self.sec_avail[sym_id * self.max_accounts + account_id] += qty
        self.sec_initial_custody[sym_id] -= qty

    def transfer_cash(self, int32_t from_account_id, int32_t to_account_id, int64_t amount_micro) -> None:
        """Atomic double-entry cash transfer preserving sum(cash) + fee + issuance == 0."""
        if (
            from_account_id < 0
            or from_account_id >= self.max_accounts
            or to_account_id < 0
            or to_account_id >= self.max_accounts
        ):
            raise ValueError("Invalid account_id for cash transfer")
        if amount_micro < 0:
            raise ValueError("Transfer amount_micro must be non-negative")
        if amount_micro == 0 or from_account_id == to_account_id:
            return
        if self.cash_avail[from_account_id] < amount_micro:
            raise ValueError("Insufficient available cash for transfer")
        self.cash_avail[from_account_id] -= amount_micro
        self.cash_avail[to_account_id] += amount_micro

    def transfer_security(
        self,
        int32_t from_account_id,
        int32_t to_account_id,
        int32_t sym_id,
        int64_t qty,
    ) -> None:
        """Atomic double-entry security transfer preserving sum(sec) + custody == 0."""
        if (
            from_account_id < 0
            or from_account_id >= self.max_accounts
            or to_account_id < 0
            or to_account_id >= self.max_accounts
            or sym_id < 0
            or sym_id >= self.num_symbols
        ):
            raise ValueError("Invalid account_id or sym_id for security transfer")
        if qty < 0:
            raise ValueError("Transfer qty must be non-negative")
        if qty == 0 or from_account_id == to_account_id:
            return
        cdef int32_t from_idx = sym_id * self.max_accounts + from_account_id
        cdef int32_t to_idx = sym_id * self.max_accounts + to_account_id
        if self.sec_avail[from_idx] < qty:
            raise ValueError("Insufficient available security for transfer")
        self.sec_avail[from_idx] -= qty
        self.sec_avail[to_idx] += qty

    def get_cash_available(self, int32_t account_id) -> int:
        return self.cash_avail[account_id]

    def get_cash_frozen(self, int32_t account_id) -> int:
        return self.cash_frozen[account_id]

    def get_sec_available(self, int32_t account_id, int32_t sym_id) -> int:
        return self.sec_avail[sym_id * self.max_accounts + account_id]

    def get_sec_frozen(self, int32_t account_id, int32_t sym_id) -> int:
        return self.sec_frozen[sym_id * self.max_accounts + account_id]

    def best_bid_tick(self, int32_t sym_id) -> int | None:
        cdef SymbolBookState* bk = &self.books[sym_id]
        self._refresh_best_bid_nogil(bk)
        if bk.best_bid_idx < 0:
            return None
        return bk.lower_px + bk.best_bid_idx * bk.tick_step

    def best_ask_tick(self, int32_t sym_id) -> int | None:
        cdef SymbolBookState* bk = &self.books[sym_id]
        self._refresh_best_ask_nogil(bk)
        if bk.best_ask_idx >= bk.num_ticks:
            return None
        return bk.lower_px + bk.best_ask_idx * bk.tick_step

    def snapshot_l2(self, int32_t sym_id, int32_t depth = 10) -> dict:
        """Fast O(depth) L2 snapshot directly from dense C price level arrays."""
        if sym_id < 0 or sym_id >= self.num_symbols:
            raise ValueError("Invalid sym_id")
        cdef SymbolBookState* bk = &self.books[sym_id]
        self._refresh_best_bid_nogil(bk)
        self._refresh_best_ask_nogil(bk)

        cdef list bids = []
        cdef list asks = []
        cdef int32_t idx = bk.best_bid_idx
        cdef int32_t cnt = 0
        while idx >= 0 and cnt < depth:
            if bk.bid_levels[idx].total_qty > 0:
                bids.append((
                    bk.lower_px + idx * bk.tick_step,
                    bk.bid_levels[idx].total_qty,
                    bk.bid_levels[idx].order_count,
                ))
                cnt += 1
            idx -= 1

        idx = bk.best_ask_idx
        cnt = 0
        while idx < bk.num_ticks and cnt < depth:
            if bk.ask_levels[idx].total_qty > 0:
                asks.append((
                    bk.lower_px + idx * bk.tick_step,
                    bk.ask_levels[idx].total_qty,
                    bk.ask_levels[idx].order_count,
                ))
                cnt += 1
            idx += 1

        return {
            "symbol": self.id_to_sym[sym_id],
            "sym_id": sym_id,
            "last_seq_id": int(self.seq_id),
            "last_price_tick": int(bk.last_px),
            "lower_limit_tick": int(bk.lower_px),
            "upper_limit_tick": int(bk.upper_px),
            "tick_step": int(bk.tick_step),
            "cum_volume": int(bk.cum_volume),
            "cum_turnover_micro": int(bk.cum_turnover_micro),
            "bids": bids,
            "asks": asks,
        }

    def queue_ahead_qty(self, int64_t order_id):
        """Shares still resting before this order in its own price-level FIFO."""
        cdef int32_t slot = self._hash_get_nogil(order_id)
        cdef int64_t ahead = 0
        if slot == NULL_SLOT:
            return None
        slot = self.arena[slot].prev_slot
        while slot != NULL_SLOT:
            ahead += self.arena[slot].open_qty
            slot = self.arena[slot].prev_slot
        return ahead

    def list_open_orders(self, int32_t account_id = -1, int32_t sym_id = -1, int32_t limit = 200) -> list:
        """Return active resting orders filtered optionally by account_id and sym_id."""
        cdef list res = []
        cdef int32_t i, slot
        cdef OrderSlot* s
        for i in range(self.hash_cap):
            if self.hash_keys[i] > 0:
                slot = self.hash_vals[i]
                s = &self.arena[slot]
                if s.open_qty > 0:
                    if (account_id < 0 or s.account_id == account_id) and (sym_id < 0 or s.sym_id == sym_id):
                        res.append({
                            "order_id": int(s.order_id),
                            "account_id": int(s.account_id),
                            "symbol": self.id_to_sym[s.sym_id],
                            "sym_id": int(s.sym_id),
                            "side": "BUY" if s.side == 1 else "SELL",
                            "price_tick": int(s.limit_px),
                            "open_qty": int(s.open_qty),
                            "frozen_cash_micro": int(s.frozen_cash),
                            "ts_ns": int(s.ts_ns),
                        })
                        if len(res) >= limit:
                            break
        return res

    cdef int _grow_arena_nogil(self) noexcept nogil:
        cdef int32_t old_cap = self.arena_cap
        cdef int32_t new_cap = old_cap * 2
        cdef OrderSlot* new_arena = <OrderSlot*>realloc(self.arena, <size_t>new_cap * sizeof(OrderSlot))
        if new_arena == NULL:
            return -1
        self.arena = new_arena
        memset(&self.arena[old_cap], 0, <size_t>old_cap * sizeof(OrderSlot))

        cdef int32_t* new_stack = <int32_t*>realloc(self.free_stack, <size_t>new_cap * sizeof(int32_t))
        if new_stack == NULL:
            return -1
        self.free_stack = new_stack

        cdef int32_t i
        for i in range(old_cap):
            self.free_stack[self.free_top + i] = new_cap - 1 - i
        self.free_top += old_cap
        self.arena_cap = new_cap
        return 0

    cdef int _rehash_nogil(self, int32_t new_cap) noexcept nogil:
        cdef int64_t* new_keys = <int64_t*>calloc(new_cap, sizeof(int64_t))
        cdef int32_t* new_vals = <int32_t*>malloc(<size_t>new_cap * sizeof(int32_t))
        if new_keys == NULL or new_vals == NULL:
            if new_keys != NULL:
                free(new_keys)
            if new_vals != NULL:
                free(new_vals)
            return -1

        cdef int32_t new_mask = new_cap - 1
        cdef int32_t i, idx
        cdef int64_t k
        cdef int32_t used = 0
        for i in range(self.hash_cap):
            k = self.hash_keys[i]
            if k > 0:
                idx = <int32_t>(hash_oid(k) & <uint64_t>new_mask)
                while new_keys[idx] != HASH_EMPTY:
                    idx = (idx + 1) & new_mask
                new_keys[idx] = k
                new_vals[idx] = self.hash_vals[i]
                used += 1

        free(self.hash_keys)
        free(self.hash_vals)
        self.hash_keys = new_keys
        self.hash_vals = new_vals
        self.hash_cap = new_cap
        self.hash_mask = new_mask
        self.hash_used = used
        return 0

    cdef inline int32_t _hash_get_nogil(self, int64_t oid) noexcept nogil:
        cdef int32_t mask = self.hash_mask
        cdef int32_t idx = <int32_t>(hash_oid(oid) & <uint64_t>mask)
        cdef int64_t k
        while True:
            k = self.hash_keys[idx]
            if k == oid:
                return self.hash_vals[idx]
            if k == HASH_EMPTY:
                return NULL_SLOT
            idx = (idx + 1) & mask

    cdef inline int _hash_put_nogil(self, int64_t oid, int32_t slot) noexcept nogil:
        if self.hash_used * 2 >= self.hash_cap:
            if self._rehash_nogil(self.hash_cap * 2) < 0:
                return -1
        cdef int32_t mask = self.hash_mask
        cdef int32_t idx = <int32_t>(hash_oid(oid) & <uint64_t>mask)
        cdef int32_t first_tomb = -1
        cdef int64_t k
        while True:
            k = self.hash_keys[idx]
            if k == HASH_EMPTY:
                if first_tomb >= 0:
                    self.hash_keys[first_tomb] = oid
                    self.hash_vals[first_tomb] = slot
                else:
                    self.hash_keys[idx] = oid
                    self.hash_vals[idx] = slot
                    self.hash_used += 1
                return 0
            elif k == HASH_TOMBSTONE:
                if first_tomb < 0:
                    first_tomb = idx
            elif k == oid:
                return -2
            idx = (idx + 1) & mask

    cdef inline int32_t _hash_pop_nogil(self, int64_t oid) noexcept nogil:
        cdef int32_t mask = self.hash_mask
        cdef int32_t idx = <int32_t>(hash_oid(oid) & <uint64_t>mask)
        cdef int64_t k
        cdef int32_t slot
        while True:
            k = self.hash_keys[idx]
            if k == oid:
                slot = self.hash_vals[idx]
                self.hash_keys[idx] = HASH_TOMBSTONE
                return slot
            if k == HASH_EMPTY:
                return NULL_SLOT
            idx = (idx + 1) & mask

    cdef inline void _refresh_best_bid_nogil(self, SymbolBookState* bk) noexcept nogil:
        while bk.best_bid_idx >= 0 and bk.bid_levels[bk.best_bid_idx].total_qty == 0:
            bk.best_bid_idx -= 1

    cdef inline void _refresh_best_ask_nogil(self, SymbolBookState* bk) noexcept nogil:
        while bk.best_ask_idx < bk.num_ticks and bk.ask_levels[bk.best_ask_idx].total_qty == 0:
            bk.best_ask_idx += 1

    cdef inline void _unlink_slot_nogil(self, int32_t slot, PriceLevelNode* lvl) noexcept nogil:
        cdef OrderSlot* s = &self.arena[slot]
        cdef int32_t p = s.prev_slot
        cdef int32_t n = s.next_slot
        if p == NULL_SLOT:
            lvl.head_slot = n
        else:
            self.arena[p].next_slot = n
        if n == NULL_SLOT:
            lvl.tail_slot = p
        else:
            self.arena[n].prev_slot = p

        lvl.total_qty -= s.open_qty
        lvl.order_count -= 1
        self._hash_pop_nogil(s.order_id)

        s.open_qty = 0
        s.frozen_cash = 0
        s.prev_slot = NULL_SLOT
        s.next_slot = NULL_SLOT
        self.free_stack[self.free_top] = slot
        self.free_top += 1
        self.active_order_count -= 1

    cdef inline bint _valid_order_args(self, int32_t account_id, int32_t sym_id,
                                      int8_t side, int64_t qty) noexcept nogil:
        return (0 <= account_id < self.max_accounts and 0 <= sym_id < self.num_symbols
                and side in (1, -1) and qty > 0)

    cdef inline int _check_order_risk(self, SymbolBookState* bk, int32_t account_id,
                                      int32_t sym_id, int8_t side, int8_t order_type,
                                      int8_t tif, int64_t price_tick, int64_t qty,
                                      OrderTerms* terms, int64_t released = 0) noexcept nogil:
        cdef int64_t unit_cost
        terms.price = price_tick
        terms.tif = tif
        terms.max_levels = 0
        terms.cash_required = 0
        if order_type == OTYPE_MARKET_5LVL_IOC:
            terms.price = bk.upper_px if side == 1 else bk.lower_px
            terms.tif = TIF_IOC
            terms.max_levels = 5
        elif (price_tick < bk.lower_px or price_tick > bk.upper_px
              or (price_tick - bk.lower_px) % bk.tick_step != 0):
            return STATUS_REJECTED_PRICE_BAND

        terms.limit_idx = <int32_t>((terms.price - bk.lower_px) // bk.tick_step)
        if side == 1:
            unit_cost = calc_worst_freeze_nogil(terms.price, 1, self.max_fee_ppm)
            if unit_cost <= 0 or qty > (self.cash_avail[account_id] + released) // unit_cost:
                return STATUS_REJECTED_CASH
            terms.cash_required = unit_cost * qty
        elif self.sec_avail[sym_id * self.max_accounts + account_id] + released < qty:
            return STATUS_REJECTED_POS
        return 0

    cdef void _estimate_fills(self, SymbolBookState* bk, int32_t account_id, int8_t side,
                              int8_t order_type, OrderTerms* terms, int64_t qty,
                              int8_t stp_mode, FillEstimate* estimate) noexcept nogil:
        cdef int32_t idx = bk.best_ask_idx if side == 1 else bk.best_bid_idx
        cdef PriceLevelNode* levels = bk.ask_levels if side == 1 else bk.bid_levels
        cdef int32_t touched = 0
        cdef int32_t slot
        cdef int64_t fill
        estimate.qty = 0
        estimate.price_times_qty = 0
        estimate.cancel_reason = 0

        while (idx <= terms.limit_idx if side == 1 else idx >= terms.limit_idx):
            slot = levels[idx].head_slot
            idx += side
            if slot == NULL_SLOT:
                continue
            if order_type == OTYPE_POST_ONLY:
                estimate.cancel_reason = CX_POST_ONLY
                return
            if terms.max_levels and touched == terms.max_levels:
                break
            touched += 1
            while slot != NULL_SLOT:
                if stp_mode != STP_NONE and self.arena[slot].account_id == account_id:
                    if terms.tif == TIF_FOK:
                        estimate.cancel_reason = CX_FOK_STP
                        break
                    if stp_mode != STP_CANCEL_OLDEST:
                        estimate.cancel_reason = CX_STP
                        return
                else:
                    fill = min(qty - estimate.qty, self.arena[slot].open_qty)
                    estimate.qty += fill
                    estimate.price_times_qty += fill * self.arena[slot].limit_px
                    if estimate.qty == qty:
                        return
                slot = self.arena[slot].next_slot
            if estimate.cancel_reason == CX_FOK_STP:
                break

        if terms.tif == TIF_FOK:
            estimate.qty = 0
            estimate.price_times_qty = 0
            if estimate.cancel_reason == 0:
                estimate.cancel_reason = CX_FOK_DEPTH
        elif terms.tif == TIF_IOC:
            estimate.cancel_reason = CX_5LVL_IOC if order_type == OTYPE_MARKET_5LVL_IOC else CX_IOC

    def preview_order(self, int32_t account_id, int32_t sym_id, int8_t side,
                      int8_t order_type, int8_t tif, int64_t price_tick, int64_t qty,
                      int8_t stp_mode=STP_CANCEL_OLDEST):
        """Read the FIFO queues without reserving balances, consuming IDs or emitting events."""
        if not self._valid_order_args(account_id, sym_id, side, qty):
            return STATUS_REJECTED_PARAM, 0, 0, 0
        cdef SymbolBookState* bk = &self.books[sym_id]
        cdef OrderTerms terms
        cdef int status = self._check_order_risk(bk, account_id, sym_id, side, order_type,
                                                 tif, price_tick, qty, &terms)
        if status:
            return status, 0, 0, 0
        cdef FillEstimate estimate
        self._estimate_fills(bk, account_id, side, order_type, &terms, qty, stp_mode, &estimate)
        if estimate.cancel_reason:
            status = STATUS_CANCELED
        elif estimate.qty == qty:
            status = STATUS_FILLED
        elif estimate.qty:
            status = STATUS_PARTIAL
        else:
            status = STATUS_ACCEPTED
        return status, estimate.qty, estimate.price_times_qty, estimate.cancel_reason

    cdef int32_t _submit_order_nogil(
        self,
        int64_t order_id,
        int32_t account_id,
        int32_t sym_id,
        int8_t side,
        int8_t order_type,
        int8_t tif,
        int64_t price_tick,
        int64_t qty,
        int8_t stp_mode,
        int64_t ts_ns,
    ) noexcept nogil:
        if order_id <= 0 or not self._valid_order_args(account_id, sym_id, side, qty):
            return STATUS_REJECTED_PARAM
        if self._hash_get_nogil(order_id) != NULL_SLOT:
            return STATUS_REJECTED_DUP_OID

        cdef SymbolBookState* bk = &self.books[sym_id]
        cdef OrderTerms terms
        cdef int risk = self._check_order_risk(bk, account_id, sym_id, side, order_type,
                                               tif, price_tick, qty, &terms)
        if risk:
            if risk == STATUS_REJECTED_PRICE_BAND:
                self.rejected_band_count += 1
            elif risk == STATUS_REJECTED_CASH:
                self.rejected_cash_count += 1
            else:
                self.rejected_pos_count += 1
            return risk
        cdef int64_t eff_px = terms.price
        cdef int8_t eff_tif = terms.tif
        cdef int32_t max_lvls = terms.max_levels
        cdef int32_t limit_idx = terms.limit_idx
        cdef int32_t sec_offset = sym_id * self.max_accounts
        cdef int64_t taker_frozen_cash = terms.cash_required
        if side == 1:
            self.cash_avail[account_id] -= taker_frozen_cash
            self.cash_frozen[account_id] += taker_frozen_cash
        else:
            self.sec_avail[sec_offset + account_id] -= qty
            self.sec_frozen[sec_offset + account_id] += qty

        if order_type == OTYPE_POST_ONLY:
            if side == 1:
                self._refresh_best_ask_nogil(bk)
                if bk.best_ask_idx < bk.num_ticks and limit_idx >= bk.best_ask_idx:
                    self.cash_frozen[account_id] -= taker_frozen_cash
                    self.cash_avail[account_id] += taker_frozen_cash
                    self.total_cancels += 1
                    self.post_only_cancel_count += 1
                    self.seq_id += 1
                    self._push_event_nogil(self.seq_id, ts_ns, EV_ORDER_CANCEL, sym_id, order_id, 0, account_id, 0, side, eff_px, qty, CX_POST_ONLY)
                    return STATUS_CANCELED
            else:
                self._refresh_best_bid_nogil(bk)
                if bk.best_bid_idx >= 0 and limit_idx <= bk.best_bid_idx:
                    self.sec_frozen[sec_offset + account_id] -= qty
                    self.sec_avail[sec_offset + account_id] += qty
                    self.total_cancels += 1
                    self.post_only_cancel_count += 1
                    self.seq_id += 1
                    self._push_event_nogil(self.seq_id, ts_ns, EV_ORDER_CANCEL, sym_id, order_id, 0, account_id, 0, side, eff_px, qty, CX_POST_ONLY)
                    return STATUS_CANCELED

        cdef FillEstimate fok
        if eff_tif == TIF_FOK:
            self._estimate_fills(bk, account_id, side, order_type, &terms, qty, stp_mode, &fok)
            if fok.cancel_reason:
                if side == 1:
                    self.cash_frozen[account_id] -= taker_frozen_cash
                    self.cash_avail[account_id] += taker_frozen_cash
                else:
                    self.sec_frozen[sec_offset + account_id] -= qty
                    self.sec_avail[sec_offset + account_id] += qty
                self.total_cancels += 1
                self.fok_rollback_count += 1
                if fok.cancel_reason == CX_FOK_STP:
                    self.fok_stp_rollback_count += 1
                    self.stp_intercept_count += 1
                self.seq_id += 1
                self._push_event_nogil(self.seq_id, ts_ns, EV_ORDER_CANCEL, sym_id, order_id, 0, account_id, 0, side, eff_px, qty, fok.cancel_reason)
                return STATUS_CANCELED

        cdef int64_t rem_qty = qty
        cdef int32_t touched_lvls = 0
        cdef int32_t last_opp_idx = -2
        cdef int32_t opp_idx, maker_slot, maker_acc
        cdef PriceLevelNode* opp_lvl
        cdef OrderSlot* m_slot
        cdef int64_t fill_qty, exec_px, notional, buy_fee, sell_fee, m_oid, m_open, m_px
        cdef int64_t new_buy_open, req_frozen_after, frozen_release, buyer_refund

        while rem_qty > 0:
            if side == 1:
                self._refresh_best_ask_nogil(bk)
                opp_idx = bk.best_ask_idx
                if opp_idx >= bk.num_ticks or opp_idx > limit_idx:
                    break
                opp_lvl = &bk.ask_levels[opp_idx]
            else:
                self._refresh_best_bid_nogil(bk)
                opp_idx = bk.best_bid_idx
                if opp_idx < 0 or opp_idx < limit_idx:
                    break
                opp_lvl = &bk.bid_levels[opp_idx]

            if opp_idx != last_opp_idx:
                if max_lvls > 0 and touched_lvls >= max_lvls:
                    break
                touched_lvls += 1
                last_opp_idx = opp_idx

            maker_slot = opp_lvl.head_slot
            if maker_slot == NULL_SLOT:
                opp_lvl.total_qty = 0
                continue

            m_slot = &self.arena[maker_slot]
            maker_acc = m_slot.account_id
            m_oid = m_slot.order_id
            m_open = m_slot.open_qty
            m_px = m_slot.limit_px

            if stp_mode != STP_NONE and maker_acc == account_id:
                self.stp_intercept_count += 1
                if stp_mode == STP_CANCEL_OLDEST:
                    if side == 1:
                        self.sec_frozen[sec_offset + maker_acc] -= m_open
                        self.sec_avail[sec_offset + maker_acc] += m_open
                    else:
                        self.cash_frozen[maker_acc] -= m_slot.frozen_cash
                        self.cash_avail[maker_acc] += m_slot.frozen_cash
                    self._unlink_slot_nogil(maker_slot, opp_lvl)
                    self.total_cancels += 1
                    self.seq_id += 1
                    self._push_event_nogil(self.seq_id, ts_ns, EV_ORDER_CANCEL, sym_id, m_oid, 0, maker_acc, 0, -side, m_px, m_open, CX_STP)
                    continue
                elif stp_mode == STP_CANCEL_NEWEST:
                    if side == 1:
                        self.cash_frozen[account_id] -= taker_frozen_cash
                        self.cash_avail[account_id] += taker_frozen_cash
                        taker_frozen_cash = 0
                    else:
                        self.sec_frozen[sec_offset + account_id] -= rem_qty
                        self.sec_avail[sec_offset + account_id] += rem_qty
                    self.total_cancels += 1
                    self.seq_id += 1
                    self._push_event_nogil(self.seq_id, ts_ns, EV_ORDER_CANCEL, sym_id, order_id, 0, account_id, 0, side, eff_px, rem_qty, CX_STP)
                    return STATUS_CANCELED
                elif stp_mode == STP_CANCEL_BOTH:
                    if side == 1:
                        self.sec_frozen[sec_offset + maker_acc] -= m_open
                        self.sec_avail[sec_offset + maker_acc] += m_open
                        self.cash_frozen[account_id] -= taker_frozen_cash
                        self.cash_avail[account_id] += taker_frozen_cash
                        taker_frozen_cash = 0
                    else:
                        self.cash_frozen[maker_acc] -= m_slot.frozen_cash
                        self.cash_avail[maker_acc] += m_slot.frozen_cash
                        self.sec_frozen[sec_offset + account_id] -= rem_qty
                        self.sec_avail[sec_offset + account_id] += rem_qty
                    self._unlink_slot_nogil(maker_slot, opp_lvl)
                    self.total_cancels += 2
                    self.seq_id += 1
                    self._push_event_nogil(self.seq_id, ts_ns, EV_ORDER_CANCEL, sym_id, m_oid, 0, maker_acc, 0, -side, m_px, m_open, CX_STP)
                    self.seq_id += 1
                    self._push_event_nogil(self.seq_id, ts_ns, EV_ORDER_CANCEL, sym_id, order_id, 0, account_id, 0, side, eff_px, rem_qty, CX_STP)
                    return STATUS_CANCELED

            fill_qty = rem_qty if rem_qty < m_open else m_open
            exec_px = bk.lower_px + opp_idx * bk.tick_step
            notional = exec_px * fill_qty * 100

            if side == 1:
                buy_fee = muldiv64_ceil_nogil(notional, self.taker_fee_ppm, 1000000)
                sell_fee = muldiv64_ceil_nogil(notional, self.maker_fee_ppm, 1000000)

                new_buy_open = rem_qty - fill_qty
                req_frozen_after = calc_worst_freeze_nogil(eff_px, new_buy_open, self.max_fee_ppm)
                frozen_release = taker_frozen_cash - req_frozen_after
                buyer_refund = frozen_release - (notional + buy_fee)

                self.cash_frozen[account_id] -= frozen_release
                self.cash_avail[account_id] += buyer_refund
                self.cash_avail[maker_acc] += (notional - sell_fee)
                self.exchange_fee_revenue += (buy_fee + sell_fee)

                self.sec_frozen[sec_offset + maker_acc] -= fill_qty
                self.sec_avail[sec_offset + account_id] += fill_qty

                taker_frozen_cash = req_frozen_after
            else:
                buy_fee = muldiv64_ceil_nogil(notional, self.maker_fee_ppm, 1000000)
                sell_fee = muldiv64_ceil_nogil(notional, self.taker_fee_ppm, 1000000)

                new_buy_open = m_open - fill_qty
                req_frozen_after = calc_worst_freeze_nogil(m_px, new_buy_open, self.max_fee_ppm)
                frozen_release = m_slot.frozen_cash - req_frozen_after
                buyer_refund = frozen_release - (notional + buy_fee)

                self.cash_frozen[maker_acc] -= frozen_release
                self.cash_avail[maker_acc] += buyer_refund
                self.cash_avail[account_id] += (notional - sell_fee)
                self.exchange_fee_revenue += (buy_fee + sell_fee)

                self.sec_frozen[sec_offset + account_id] -= fill_qty
                self.sec_avail[sec_offset + maker_acc] += fill_qty

                m_slot.frozen_cash = req_frozen_after

            bk.last_px = exec_px
            bk.cum_volume += fill_qty
            bk.cum_turnover_micro += notional
            rem_qty -= fill_qty
            self.total_trades += 1
            self.seq_id += 1
            self._push_event_nogil(self.seq_id, ts_ns, EV_TRADE_EXEC, sym_id, order_id, m_oid, account_id, maker_acc, side, exec_px, fill_qty, 0)

            if fill_qty == m_open:
                self._unlink_slot_nogil(maker_slot, opp_lvl)
            else:
                m_slot.open_qty -= fill_qty
                opp_lvl.total_qty -= fill_qty

        if rem_qty == 0:
            return STATUS_FILLED

        cdef int8_t cx_reason
        if eff_tif == TIF_IOC or order_type == OTYPE_MARKET_5LVL_IOC:
            if side == 1:
                self.cash_frozen[account_id] -= taker_frozen_cash
                self.cash_avail[account_id] += taker_frozen_cash
            else:
                self.sec_frozen[sec_offset + account_id] -= rem_qty
                self.sec_avail[sec_offset + account_id] += rem_qty
            self.total_cancels += 1
            if order_type == OTYPE_MARKET_5LVL_IOC:
                self.five_lvl_ioc_cancel_count += 1
            self.seq_id += 1
            cx_reason = CX_5LVL_IOC if order_type == OTYPE_MARKET_5LVL_IOC else CX_IOC
            self._push_event_nogil(self.seq_id, ts_ns, EV_ORDER_CANCEL, sym_id, order_id, 0, account_id, 0, side, eff_px, rem_qty, cx_reason)
            return STATUS_CANCELED

        if self.free_top == 0:
            if self._grow_arena_nogil() < 0:
                return STATUS_REJECTED_PARAM
        self.free_top -= 1
        cdef int32_t new_slot = self.free_stack[self.free_top]
        cdef OrderSlot* ns = &self.arena[new_slot]
        ns.order_id = order_id
        ns.limit_px = eff_px
        ns.open_qty = rem_qty
        ns.frozen_cash = taker_frozen_cash
        ns.ts_ns = ts_ns
        ns.account_id = account_id
        ns.sym_id = sym_id
        ns.side = side
        ns.next_slot = NULL_SLOT

        cdef PriceLevelNode* rest_lvl
        if side == 1:
            rest_lvl = &bk.bid_levels[limit_idx]
            if limit_idx > bk.best_bid_idx:
                bk.best_bid_idx = limit_idx
        else:
            rest_lvl = &bk.ask_levels[limit_idx]
            if limit_idx < bk.best_ask_idx:
                bk.best_ask_idx = limit_idx

        ns.prev_slot = rest_lvl.tail_slot
        if rest_lvl.tail_slot == NULL_SLOT:
            rest_lvl.head_slot = new_slot
        else:
            self.arena[rest_lvl.tail_slot].next_slot = new_slot
        rest_lvl.tail_slot = new_slot
        rest_lvl.total_qty += rem_qty
        rest_lvl.order_count += 1
        self.active_order_count += 1
        self._hash_put_nogil(order_id, new_slot)
        self.seq_id += 1
        self._push_event_nogil(self.seq_id, ts_ns, EV_ORDER_REST, sym_id, order_id, 0, account_id, 0, side, eff_px, rem_qty, 0)

        return STATUS_PARTIAL if rem_qty < qty else STATUS_ACCEPTED

    cdef int32_t _cancel_order_nogil(self, int64_t order_id, int64_t ts_ns) noexcept nogil:
        cdef int32_t slot = self._hash_get_nogil(order_id)
        if slot == NULL_SLOT:
            return 0
        cdef OrderSlot* s = &self.arena[slot]
        cdef int32_t sym_id = s.sym_id
        cdef int32_t acc = s.account_id
        cdef int8_t side = s.side
        cdef int64_t lpx = s.limit_px
        cdef int64_t oqty = s.open_qty
        cdef SymbolBookState* bk = &self.books[sym_id]
        cdef int32_t idx = <int32_t>((lpx - bk.lower_px) // bk.tick_step)
        cdef PriceLevelNode* lvl

        if side == 1:
            self.cash_frozen[acc] -= s.frozen_cash
            self.cash_avail[acc] += s.frozen_cash
            lvl = &bk.bid_levels[idx]
        else:
            self.sec_frozen[sym_id * self.max_accounts + acc] -= oqty
            self.sec_avail[sym_id * self.max_accounts + acc] += oqty
            lvl = &bk.ask_levels[idx]

        self._unlink_slot_nogil(slot, lvl)
        self.total_cancels += 1
        self.seq_id += 1
        self._push_event_nogil(self.seq_id, ts_ns, EV_ORDER_CANCEL, sym_id, order_id, 0, acc, 0, side, lpx, oqty, CX_USER)
        return 1

    def submit_order(
        self,
        int64_t order_id,
        int32_t account_id,
        int32_t sym_id,
        int8_t side,
        int8_t order_type,
        int8_t tif,
        int64_t price_tick,
        int64_t qty,
        int8_t stp_mode = STP_CANCEL_OLDEST,
        int64_t ts_ns = 0,
    ) -> int:
        cdef int32_t rc
        with nogil:
            rc = self._submit_order_nogil(
                order_id, account_id, sym_id, side, order_type, tif, price_tick, qty, stp_mode, ts_ns
            )
        return rc

    def replace_order(self, int64_t old_id, int64_t order_id, int64_t expected_open_qty,
                      int32_t account_id, int32_t sym_id, int8_t side, int8_t order_type,
                      int8_t tif, int64_t price_tick, int64_t qty, int8_t stp_mode, int64_t ts_ns):
        """Validate against the current remainder, then cancel/re-enter without yielding."""
        cdef int32_t slot = self._hash_get_nogil(old_id)
        cdef OrderSlot* old
        cdef OrderTerms terms
        cdef FillEstimate estimate
        cdef int risk
        if slot == NULL_SLOT:
            raise ValueError("原委托已成交或已撤销")
        old = &self.arena[slot]
        if (old.account_id != account_id or old.sym_id != sym_id or old.side != side
                or old.open_qty != expected_open_qty):
            raise ValueError("原单余量已变，请重新打开改单")
        if price_tick == old.limit_px and qty == old.open_qty:
            raise ValueError("请修改委托价或剩余数量")
        if (order_id <= 0 or self._hash_get_nogil(order_id) != NULL_SLOT or qty <= 0
                or tif != TIF_GTC or order_type not in (OTYPE_LIMIT, OTYPE_POST_ONLY)):
            raise ValueError("改单参数无效")
        risk = self._check_order_risk(&self.books[sym_id], account_id, sym_id, side, order_type,
                                      tif, price_tick, qty, &terms,
                                      old.frozen_cash if side == 1 else old.open_qty)
        if risk == STATUS_REJECTED_CASH:
            raise ValueError("可用资金不足")
        if risk == STATUS_REJECTED_POS:
            raise ValueError("可卖持仓不足")
        if risk:
            raise ValueError("价格超出涨跌停范围或不符合最小报价单位")
        self._estimate_fills(&self.books[sym_id], account_id, side, order_type, &terms, qty,
                             stp_mode, &estimate)
        if estimate.cancel_reason == CX_POST_ONLY:
            raise ValueError("仅挂单委托不能立即成交")
        if estimate.cancel_reason:
            raise ValueError("改单将触发自成交保护")
        self._cancel_order_nogil(old_id, ts_ns)
        return self._submit_order_nogil(order_id, account_id, sym_id, side, order_type, tif,
                                        price_tick, qty, stp_mode, ts_ns)

    def cancel_order(self, int64_t order_id, int64_t ts_ns = 0) -> bool:
        cdef int32_t ok
        with nogil:
            ok = self._cancel_order_nogil(order_id, ts_ns)
        return ok == 1

    def run_batch_nogil(
        self,
        const int8_t[::1] op_codes,
        const int64_t[::1] order_ids,
        const int32_t[::1] account_ids,
        const int32_t[::1] sym_ids,
        const int8_t[::1] sides,
        const int8_t[::1] order_types,
        const int8_t[::1] tifs,
        const int64_t[::1] price_ticks,
        const int64_t[::1] qtys,
        const int8_t[::1] stp_modes,
    ) -> None:
        cdef Py_ssize_t n = op_codes.shape[0]
        cdef Py_ssize_t i
        with nogil:
            for i in range(n):
                if op_codes[i] == 1:
                    self._submit_order_nogil(
                        order_ids[i],
                        account_ids[i],
                        sym_ids[i],
                        sides[i],
                        order_types[i],
                        tifs[i],
                        price_ticks[i],
                        qtys[i],
                        stp_modes[i],
                        <int64_t>i,
                    )
                else:
                    self._cancel_order_nogil(order_ids[i], <int64_t>i)

    def verify_global_invariants(self) -> dict:
        cdef int64_t sum_cash_avail = 0
        cdef int64_t sum_cash_frozen = 0
        cdef int32_t a, s, idx, cur
        for a in range(self.max_accounts):
            if self.cash_avail[a] < 0 or self.cash_frozen[a] < 0:
                raise AssertionError(
                    f"Negative cash balance on account {a}: avail={self.cash_avail[a]}, frozen={self.cash_frozen[a]}"
                )
            sum_cash_avail += self.cash_avail[a]
            sum_cash_frozen += self.cash_frozen[a]

        cdef int64_t cash_drift = (
            sum_cash_avail + sum_cash_frozen + self.exchange_fee_revenue + self.equity_initial_issuance
        )
        if cash_drift != 0:
            raise AssertionError(f"GLOBAL CASH DRIFT DETECTED: {cash_drift}")

        cdef int64_t sum_sec_avail, sum_sec_frozen, sec_drift
        cdef int64_t arena_frozen_cash = 0
        cdef int64_t book_open_shares
        cdef SymbolBookState* bk

        for s in range(self.num_symbols):
            sum_sec_avail = 0
            sum_sec_frozen = 0
            for a in range(self.max_accounts):
                if self.sec_avail[s * self.max_accounts + a] < 0 or self.sec_frozen[s * self.max_accounts + a] < 0:
                    raise AssertionError(f"Negative security balance on sym={s}, acc={a}")
                sum_sec_avail += self.sec_avail[s * self.max_accounts + a]
                sum_sec_frozen += self.sec_frozen[s * self.max_accounts + a]

            sec_drift = sum_sec_avail + sum_sec_frozen + self.sec_initial_custody[s]
            if sec_drift != 0:
                raise AssertionError(f"GLOBAL SECURITY DRIFT ON sym={s}: {sec_drift}")

            bk = &self.books[s]
            book_open_shares = 0
            for idx in range(bk.num_ticks):
                cur = bk.bid_levels[idx].head_slot
                while cur != NULL_SLOT:
                    arena_frozen_cash += self.arena[cur].frozen_cash
                    cur = self.arena[cur].next_slot
                cur = bk.ask_levels[idx].head_slot
                while cur != NULL_SLOT:
                    book_open_shares += self.arena[cur].open_qty
                    cur = self.arena[cur].next_slot

            if book_open_shares != sum_sec_frozen:
                raise AssertionError(
                    f"Ask LOB shares ({book_open_shares}) != frozen shares ({sum_sec_frozen}) on sym={s}"
                )

        if arena_frozen_cash != sum_cash_frozen:
            raise AssertionError(
                f"Bid LOB frozen cash ({arena_frozen_cash}) != ledger frozen cash ({sum_cash_frozen})"
            )

        return {
            "cash_net_drift": int(cash_drift),
            "total_user_cash_micro": int(sum_cash_avail + sum_cash_frozen),
            "exchange_fee_micro": int(self.exchange_fee_revenue),
            "total_trades": int(self.total_trades),
            "total_cancels": int(self.total_cancels),
            "active_resting_orders": int(self.active_order_count),
            "stp_intercept_count": int(self.stp_intercept_count),
            "fok_rollback_count": int(self.fok_rollback_count),
            "fok_stp_rollback_count": int(self.fok_stp_rollback_count),
            "five_lvl_ioc_cancel_count": int(self.five_lvl_ioc_cancel_count),
            "post_only_cancel_count": int(self.post_only_cancel_count),
            "rejected_cash_count": int(self.rejected_cash_count),
            "rejected_pos_count": int(self.rejected_pos_count),
            "rejected_band_count": int(self.rejected_band_count),
        }

    def get_audit_dashboard(self) -> dict:
        """Detailed real-time Risk Control & Double-Entry Ledger Conservation Snapshot."""
        cdef int64_t sum_cash_avail = 0
        cdef int64_t sum_cash_frozen = 0
        cdef int32_t a, s, idx, cur
        cdef list frozen_accounts = []

        for a in range(self.max_accounts):
            sum_cash_avail += self.cash_avail[a]
            sum_cash_frozen += self.cash_frozen[a]
            if self.cash_frozen[a] > 0 or (a in (1, 2) and self.cash_avail[a] > 0):
                frozen_accounts.append({
                    "account_id": int(a),
                    "cash_avail_micro": int(self.cash_avail[a]),
                    "cash_frozen_micro": int(self.cash_frozen[a]),
                })

        cdef int64_t cash_drift = (
            sum_cash_avail + sum_cash_frozen + self.exchange_fee_revenue + self.equity_initial_issuance
        )

        cdef list sym_audits = []
        cdef int64_t s_avail, s_frozen, s_drift, ask_open
        cdef SymbolBookState* bk
        cdef bint all_sec_ok = True

        for s in range(self.num_symbols):
            s_avail = 0
            s_frozen = 0
            for a in range(self.max_accounts):
                s_avail += self.sec_avail[s * self.max_accounts + a]
                s_frozen += self.sec_frozen[s * self.max_accounts + a]
            s_drift = s_avail + s_frozen + self.sec_initial_custody[s]
            if s_drift != 0:
                all_sec_ok = False

            bk = &self.books[s]
            ask_open = 0
            for idx in range(bk.num_ticks):
                cur = bk.ask_levels[idx].head_slot
                while cur != NULL_SLOT:
                    ask_open += self.arena[cur].open_qty
                    cur = self.arena[cur].next_slot

            sym_audits.append({
                "symbol": self.id_to_sym[s],
                "initial_custody_shares": int(-self.sec_initial_custody[s]),
                "sum_avail_shares": int(s_avail),
                "sum_frozen_shares": int(s_frozen),
                "lob_ask_open_shares": int(ask_open),
                "sec_drift_shares": int(s_drift),
                "bijection_ok": bool(ask_open == s_frozen and s_drift == 0),
            })

        return {
            "passed": bool(cash_drift == 0 and all_sec_ok),
            "cash_ledger": {
                "initial_issued_micro": int(-self.equity_initial_issuance),
                "sum_user_avail_micro": int(sum_cash_avail),
                "sum_user_frozen_micro": int(sum_cash_frozen),
                "exchange_fee_micro": int(self.exchange_fee_revenue),
                "cash_drift_micro": int(cash_drift),
            },
            "risk_counters": {
                "stp_intercept_count": int(self.stp_intercept_count),
                "fok_rollback_count": int(self.fok_rollback_count),
                "fok_stp_rollback_count": int(self.fok_stp_rollback_count),
                "five_lvl_ioc_cancel_count": int(self.five_lvl_ioc_cancel_count),
                "post_only_cancel_count": int(self.post_only_cancel_count),
                "rejected_cash_count": int(self.rejected_cash_count),
                "rejected_pos_count": int(self.rejected_pos_count),
                "rejected_band_count": int(self.rejected_band_count),
                "total_trades": int(self.total_trades),
                "total_cancels": int(self.total_cancels),
                "active_resting_orders": int(self.active_order_count),
                "seq_id": int(self.seq_id),
            },
            "securities_ledger": sym_audits,
            "frozen_accounts": frozen_accounts[:24],
        }

    def export_state(self) -> dict:
        """Losslessly serialize full exchange ledger, symbol states, and FIFO resting orders."""
        cdef list cash_rows = []
        cdef list sec_rows = []
        cdef list sym_rows = []
        cdef list resting_orders = []
        cdef int32_t a, s, idx, cur
        cdef SymbolBookState* bk
        cdef OrderSlot* sl

        for a in range(self.max_accounts):
            if self.cash_avail[a] != 0 or self.cash_frozen[a] != 0:
                cash_rows.append((int(a), int(self.cash_avail[a]), int(self.cash_frozen[a])))

        for s in range(self.num_symbols):
            bk = &self.books[s]
            sym_rows.append({
                "sym_id": int(s),
                "symbol": self.id_to_sym[s],
                "lower_px": int(bk.lower_px),
                "upper_px": int(bk.upper_px),
                "tick_step": int(bk.tick_step),
                "last_px": int(bk.last_px),
                "cum_volume": int(bk.cum_volume),
                "cum_turnover_micro": int(bk.cum_turnover_micro),
                "sec_initial_custody": int(self.sec_initial_custody[s]),
            })
            for a in range(self.max_accounts):
                if self.sec_avail[s * self.max_accounts + a] != 0 or self.sec_frozen[s * self.max_accounts + a] != 0:
                    sec_rows.append((
                        int(s),
                        int(a),
                        int(self.sec_avail[s * self.max_accounts + a]),
                        int(self.sec_frozen[s * self.max_accounts + a]),
                    ))

            # Export resting orders in exact FIFO head -> tail order per level!
            for idx in range(bk.num_ticks):
                cur = bk.bid_levels[idx].head_slot
                while cur != NULL_SLOT:
                    sl = &self.arena[cur]
                    resting_orders.append((
                        int(sl.order_id), int(sl.account_id), int(s), 1,
                        int(sl.limit_px), int(sl.open_qty), int(sl.frozen_cash), int(sl.ts_ns),
                    ))
                    cur = sl.next_slot
                cur = bk.ask_levels[idx].head_slot
                while cur != NULL_SLOT:
                    sl = &self.arena[cur]
                    resting_orders.append((
                        int(sl.order_id), int(sl.account_id), int(s), -1,
                        int(sl.limit_px), int(sl.open_qty), int(sl.frozen_cash), int(sl.ts_ns),
                    ))
                    cur = sl.next_slot

        return {
            "scalars": {
                "maker_fee_ppm": int(self.maker_fee_ppm),
                "taker_fee_ppm": int(self.taker_fee_ppm),
                "exchange_fee_revenue": int(self.exchange_fee_revenue),
                "equity_initial_issuance": int(self.equity_initial_issuance),
                "seq_id": int(self.seq_id),
                "total_trades": int(self.total_trades),
                "total_cancels": int(self.total_cancels),
                "stp_intercept_count": int(self.stp_intercept_count),
                "fok_rollback_count": int(self.fok_rollback_count),
                "fok_stp_rollback_count": int(self.fok_stp_rollback_count),
                "five_lvl_ioc_cancel_count": int(self.five_lvl_ioc_cancel_count),
                "post_only_cancel_count": int(self.post_only_cancel_count),
                "rejected_cash_count": int(self.rejected_cash_count),
                "rejected_pos_count": int(self.rejected_pos_count),
                "rejected_band_count": int(self.rejected_band_count),
            },
            "symbols": sym_rows,
            "cash_balances": cash_rows,
            "sec_balances": sec_rows,
            "resting_orders": resting_orders,
        }

    def restore_state(self, dict state) -> dict:
        """Atomically restore exchange ledger & FIFO resting order queues, then verify 0 drift."""
        cdef list sym_rows = state["symbols"]
        if len(sym_rows) != self.num_symbols:
            raise ValueError("Snapshot symbol count does not match current exchange instance")

        cdef int32_t s, i, idx, new_slot, acc_id, side_i
        cdef SymbolBookState* bk
        for s in range(self.num_symbols):
            if sym_rows[s]["symbol"] != self.id_to_sym[s]:
                raise ValueError(f"Snapshot symbol mismatch at index {s}")
            bk = &self.books[s]
            if bk.lower_px != <int64_t>sym_rows[s]["lower_px"] or bk.upper_px != <int64_t>sym_rows[s]["upper_px"]:
                raise ValueError("Snapshot price cage mismatch")

        # 1. Clear all balances, order slots, hash table, and price levels
        memset(self.cash_avail, 0, <size_t>self.max_accounts * sizeof(int64_t))
        memset(self.cash_frozen, 0, <size_t>self.max_accounts * sizeof(int64_t))
        memset(self.sec_avail, 0, <size_t>self.max_symbols * <size_t>self.max_accounts * sizeof(int64_t))
        memset(self.sec_frozen, 0, <size_t>self.max_symbols * <size_t>self.max_accounts * sizeof(int64_t))
        memset(self.sec_initial_custody, 0, <size_t>self.max_symbols * sizeof(int64_t))
        memset(self.arena, 0, <size_t>self.arena_cap * sizeof(OrderSlot))
        memset(self.hash_keys, 0, <size_t>self.hash_cap * sizeof(int64_t))
        self.hash_used = 0
        self.active_order_count = 0
        self.ring_write_pos = 0
        self.ring_read_pos = 0

        for i in range(self.arena_cap):
            self.free_stack[i] = self.arena_cap - 1 - i
        self.free_top = self.arena_cap

        for s in range(self.num_symbols):
            bk = &self.books[s]
            for idx in range(bk.num_ticks):
                bk.bid_levels[idx].total_qty = 0
                bk.bid_levels[idx].order_count = 0
                bk.bid_levels[idx].head_slot = NULL_SLOT
                bk.bid_levels[idx].tail_slot = NULL_SLOT
                bk.ask_levels[idx].total_qty = 0
                bk.ask_levels[idx].order_count = 0
                bk.ask_levels[idx].head_slot = NULL_SLOT
                bk.ask_levels[idx].tail_slot = NULL_SLOT
            bk.best_bid_idx = -1
            bk.best_ask_idx = bk.num_ticks
            bk.last_px = <int64_t>sym_rows[s]["last_px"]
            bk.cum_volume = <int64_t>sym_rows[s]["cum_volume"]
            bk.cum_turnover_micro = <int64_t>sym_rows[s]["cum_turnover_micro"]
            self.sec_initial_custody[s] = <int64_t>sym_rows[s]["sec_initial_custody"]

        # 2. Restore scalars
        cdef dict sc = state["scalars"]
        self.maker_fee_ppm = <int64_t>sc["maker_fee_ppm"]
        self.taker_fee_ppm = <int64_t>sc["taker_fee_ppm"]
        self.max_fee_ppm = self.maker_fee_ppm if self.maker_fee_ppm >= self.taker_fee_ppm else self.taker_fee_ppm
        self.exchange_fee_revenue = <int64_t>sc["exchange_fee_revenue"]
        self.equity_initial_issuance = <int64_t>sc["equity_initial_issuance"]
        self.seq_id = <int64_t>sc["seq_id"]
        self.total_trades = <int64_t>sc["total_trades"]
        self.total_cancels = <int64_t>sc["total_cancels"]
        self.stp_intercept_count = <int64_t>sc.get("stp_intercept_count", 0)
        self.fok_rollback_count = <int64_t>sc.get("fok_rollback_count", 0)
        self.fok_stp_rollback_count = <int64_t>sc.get("fok_stp_rollback_count", 0)
        self.five_lvl_ioc_cancel_count = <int64_t>sc.get("five_lvl_ioc_cancel_count", 0)
        self.post_only_cancel_count = <int64_t>sc.get("post_only_cancel_count", 0)
        self.rejected_cash_count = <int64_t>sc.get("rejected_cash_count", 0)
        self.rejected_pos_count = <int64_t>sc.get("rejected_pos_count", 0)
        self.rejected_band_count = <int64_t>sc.get("rejected_band_count", 0)

        # 3. Restore account cash & security balances
        for acc_py, ca_py, cf_py in state["cash_balances"]:
            acc_id = <int32_t>acc_py
            self.cash_avail[acc_id] = <int64_t>ca_py
            self.cash_frozen[acc_id] = <int64_t>cf_py

        for s_py, acc_py, sa_py, sf_py in state["sec_balances"]:
            s = <int32_t>s_py
            acc_id = <int32_t>acc_py
            self.sec_avail[s * self.max_accounts + acc_id] = <int64_t>sa_py
            self.sec_frozen[s * self.max_accounts + acc_id] = <int64_t>sf_py

        # 4. Re-link FIFO resting orders
        cdef OrderSlot* ns
        cdef PriceLevelNode* rest_lvl
        cdef int64_t oid, lpx, oqty, fcash, tns
        for oid_py, acc_py, s_py, side_py, lpx_py, oqty_py, fcash_py, tns_py in state["resting_orders"]:
            if self.free_top == 0:
                if self._grow_arena_nogil() < 0:
                    raise MemoryError("Failed to grow arena during snapshot restore")
            self.free_top -= 1
            new_slot = self.free_stack[self.free_top]
            oid = <int64_t>oid_py
            acc_id = <int32_t>acc_py
            s = <int32_t>s_py
            side_i = <int8_t>side_py
            lpx = <int64_t>lpx_py
            oqty = <int64_t>oqty_py
            fcash = <int64_t>fcash_py
            tns = <int64_t>tns_py

            ns = &self.arena[new_slot]
            ns.order_id = oid
            ns.account_id = acc_id
            ns.sym_id = s
            ns.side = side_i
            ns.limit_px = lpx
            ns.open_qty = oqty
            ns.frozen_cash = fcash
            ns.ts_ns = tns
            ns.next_slot = NULL_SLOT

            bk = &self.books[s]
            idx = <int32_t>((lpx - bk.lower_px) // bk.tick_step)
            if side_i == 1:
                rest_lvl = &bk.bid_levels[idx]
                if idx > bk.best_bid_idx:
                    bk.best_bid_idx = idx
            else:
                rest_lvl = &bk.ask_levels[idx]
                if idx < bk.best_ask_idx:
                    bk.best_ask_idx = idx

            ns.prev_slot = rest_lvl.tail_slot
            if rest_lvl.tail_slot == NULL_SLOT:
                rest_lvl.head_slot = new_slot
            else:
                self.arena[rest_lvl.tail_slot].next_slot = new_slot
            rest_lvl.tail_slot = new_slot
            rest_lvl.total_qty += oqty
            rest_lvl.order_count += 1
            self.active_order_count += 1
            self._hash_put_nogil(oid, new_slot)

        return self.verify_global_invariants()

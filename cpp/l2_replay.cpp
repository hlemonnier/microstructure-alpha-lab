#include "l2_replay.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <new>

namespace lob_forge {

namespace {

constexpr int64_t kMaxTickValue = std::numeric_limits<int64_t>::max() / 4;

// Larger events are checked and applied in best-first order; smaller ones update the book level by level.
constexpr size_t kSmallEventLevels = 16;
// Book levels per event level up to which rebuilding both sides beats one search and shift per level.
constexpr size_t kMergeBookRatio = 32;

inline double quiet_nan() noexcept {
    return std::numeric_limits<double>::quiet_NaN();
}

void restore_level(
    std::vector<BookLevelTicks> &levels,
    bool ascending,
    int64_t price_ticks,
    bool had_previous,
    int64_t old_size_ticks
) noexcept {
    if (ascending) {
        auto it = std::lower_bound(
            levels.begin(),
            levels.end(),
            price_ticks,
            [](const BookLevelTicks &lvl, int64_t px) { return lvl.price_ticks < px; }
        );
        const bool found = (it != levels.end() && it->price_ticks == price_ticks);
        if (had_previous) {
            if (found) {
                it->size_ticks = old_size_ticks;
            } else {
                levels.insert(it, BookLevelTicks{price_ticks, old_size_ticks});
            }
        } else if (found) {
            levels.erase(it);
        }
    } else {
        auto it = std::lower_bound(
            levels.begin(),
            levels.end(),
            price_ticks,
            [](const BookLevelTicks &lvl, int64_t px) { return lvl.price_ticks > px; }
        );
        const bool found = (it != levels.end() && it->price_ticks == price_ticks);
        if (had_previous) {
            if (found) {
                it->size_ticks = old_size_ticks;
            } else {
                levels.insert(it, BookLevelTicks{price_ticks, old_size_ticks});
            }
        } else if (found) {
            levels.erase(it);
        }
    }
}

// Best bid is the highest price, best ask the lowest.
inline bool is_better(uint8_t side, int64_t a, int64_t b) noexcept {
    return side == L2_SIDE_BID ? a > b : a < b;
}

// Write `book` (worst level first) updated with the best-first `levels` of `Side` to `out` in one pass.
template <uint8_t Side>
void merge_side(
    const std::vector<BookLevelTicks> &book,
    const L2LevelTicks *levels,
    size_t num_levels,
    std::vector<BookLevelTicks> &out
) {
    out.resize(book.size() + num_levels);
    const BookLevelTicks *src = book.data();
    const BookLevelTicks *const src_end = src + book.size();
    BookLevelTicks *dst = out.data();
    for (size_t i = num_levels; i-- > 0;) {
        const L2LevelTicks &lvl = levels[i];
        if (lvl.side != Side) {
            continue;
        }
        while (src != src_end && is_better(Side, lvl.price_ticks, src->price_ticks)) {
            *dst++ = *src++;
        }
        if (src != src_end && src->price_ticks == lvl.price_ticks) {
            ++src;
        }
        if (lvl.size_ticks > 0) {
            *dst++ = BookLevelTicks{lvl.price_ticks, lvl.size_ticks};
        }
    }
    dst = std::copy(src, src_end, dst);
    out.resize(static_cast<size_t>(dst - out.data()));
}

}  // namespace

bool AtomicOrderBook::is_valid_config(const Config &config) noexcept {
    return config.price_scale > 0 && config.price_scale <= kMaxTickValue &&
           config.size_scale > 0 && config.size_scale <= kMaxTickValue &&
           config.max_sequence_step > 0 &&
           config.ofi_levels > 0 && config.ofi_levels <= 1024;
}

AtomicOrderBook::AtomicOrderBook(const Config &config)
    : config_(is_valid_config(config) ? config : Config{}) {
    bids_.reserve(64);
    asks_.reserve(64);
    scratch_bids_.reserve(64);
    scratch_asks_.reserve(64);
    staged_levels_.reserve(64);
    sorted_levels_.reserve(64);
    undo_log_.reserve(32);
    prev_top_bids_.reserve(static_cast<size_t>(config_.ofi_levels));
    prev_top_asks_.reserve(static_cast<size_t>(config_.ofi_levels));
    build_metrics(L2_OK, 0.0, 0.0, last_metrics_);
}

void AtomicOrderBook::reset() noexcept {
    bids_.clear();
    asks_.clear();
    scratch_bids_.clear();
    scratch_asks_.clear();
    staged_levels_.clear();
    sorted_levels_.clear();
    undo_log_.clear();
    prev_top_bids_.clear();
    prev_top_asks_.clear();
    in_event_ = false;
    staged_error_ = L2_OK;
    initialized_ = false;
    needs_resnapshot_ = false;
    has_last_timestamp_ = false;
    has_last_local_timestamp_ = false;
    last_timestamp_ = -1;
    last_local_timestamp_ = -1;
    last_sequence_ = -1;
    last_update_id_ = -1;
    segment_ = -1;
    events_applied_ = 0;
    events_rejected_ = 0;
    build_metrics(L2_OK, 0.0, 0.0, last_metrics_);
}

int32_t AtomicOrderBook::quantize_price(double price, int64_t scale, int64_t &out_ticks) noexcept {
    if (!std::isfinite(price) || price <= 0.0) {
        return L2_ERR_INVALID_PRICE;
    }
    const double scaled = price * static_cast<double>(scale);
    if (!std::isfinite(scaled) || scaled >= static_cast<double>(kMaxTickValue)) {
        return L2_ERR_PRECISION_OVERFLOW;
    }
    const int64_t ticks = static_cast<int64_t>(std::floor(scaled + 0.5));
    if (ticks <= 0 || ticks >= kMaxTickValue) {
        return L2_ERR_INVALID_PRICE;
    }
    out_ticks = ticks;
    return L2_OK;
}

int32_t AtomicOrderBook::quantize_size(double size, int64_t scale, int64_t &out_ticks) noexcept {
    if (!std::isfinite(size) || size < 0.0) {
        return L2_ERR_INVALID_SIZE;
    }
    if (size == 0.0) {
        out_ticks = 0;
        return L2_OK;
    }
    const double scaled = size * static_cast<double>(scale);
    if (!std::isfinite(scaled) || scaled >= static_cast<double>(kMaxTickValue)) {
        return L2_ERR_PRECISION_OVERFLOW;
    }
    const int64_t ticks = static_cast<int64_t>(std::floor(scaled + 0.5));
    if (ticks <= 0 || ticks >= kMaxTickValue) {
        return L2_ERR_INVALID_SIZE;
    }
    out_ticks = ticks;
    return L2_OK;
}

const char *AtomicOrderBook::error_message(int32_t error_code) noexcept {
    switch (error_code) {
        case L2_OK:
            return "ok";
        case L2_ERR_NULL_POINTER:
            return "null pointer argument";
        case L2_ERR_EMPTY_EVENT:
            return "empty L2 event";
        case L2_ERR_INVALID_EVENT_TYPE:
            return "event_type must be snapshot or delta";
        case L2_ERR_INVALID_SIDE:
            return "side must be bid or ask";
        case L2_ERR_INVALID_PRICE:
            return "price must be finite and positive";
        case L2_ERR_INVALID_SIZE:
            return "size must be finite and non-negative";
        case L2_ERR_INVALID_TIMESTAMP:
            return "timestamp must be a non-negative integer";
        case L2_ERR_MISSING_SEQUENCE:
            return "sequence or update_id is required";
        case L2_ERR_BACKWARD_TIMESTAMP:
            return "exchange_timestamp moved backward";
        case L2_ERR_BACKWARD_LOCAL_TIMESTAMP:
            return "local_timestamp moved backward";
        case L2_ERR_DUPLICATE_LEVEL_IN_EVENT:
            return "duplicate update of side/price in one message";
        case L2_ERR_NEEDS_RESNAPSHOT:
            return "delta requires an initial valid snapshot or resnapshot";
        case L2_ERR_BACKWARD_SEQUENCE:
            return "sequence moved backward";
        case L2_ERR_DUPLICATE_SEQUENCE:
            return "duplicate update or backward sequence";
        case L2_ERR_SEQUENCE_GAP:
            return "sequence gap requires resnapshot";
        case L2_ERR_CROSSED_BOOK:
            return "crossed book after atomic message";
        case L2_ERR_EVENT_NOT_BEGUN:
            return "no active staged event; call begin_event first";
        case L2_ERR_INVALID_CONFIG:
            return "invalid order book configuration";
        case L2_ERR_PRECISION_OVERFLOW:
            return "price or size overflows int64 tick representation";
        default:
            return "unknown L2 error";
    }
}

int32_t AtomicOrderBook::begin_event(const L2EventHeader &header) noexcept {
    staged_levels_.clear();
    staged_header_ = header;
    staged_error_ = L2_OK;
    in_event_ = true;
    return L2_OK;
}

int32_t AtomicOrderBook::add_level_ticks(uint8_t side, int64_t price_ticks, int64_t size_ticks) noexcept {
    if (!in_event_) {
        return L2_ERR_EVENT_NOT_BEGUN;
    }
    if (side != L2_SIDE_BID && side != L2_SIDE_ASK) {
        if (staged_error_ == L2_OK) {
            staged_error_ = L2_ERR_INVALID_SIDE;
        }
        return L2_ERR_INVALID_SIDE;
    }
    if (price_ticks <= 0 || price_ticks >= kMaxTickValue) {
        if (staged_error_ == L2_OK) {
            staged_error_ = L2_ERR_INVALID_PRICE;
        }
        return L2_ERR_INVALID_PRICE;
    }
    if (size_ticks < 0 || size_ticks >= kMaxTickValue) {
        if (staged_error_ == L2_OK) {
            staged_error_ = L2_ERR_INVALID_SIZE;
        }
        return L2_ERR_INVALID_SIZE;
    }
    L2LevelTicks lvl{};
    lvl.side = side;
    lvl.price_ticks = price_ticks;
    lvl.size_ticks = size_ticks;
    staged_levels_.push_back(lvl);
    return L2_OK;
}

int32_t AtomicOrderBook::add_level_double(uint8_t side, double price, double size) noexcept {
    if (!in_event_) {
        return L2_ERR_EVENT_NOT_BEGUN;
    }
    if (side != L2_SIDE_BID && side != L2_SIDE_ASK) {
        if (staged_error_ == L2_OK) {
            staged_error_ = L2_ERR_INVALID_SIDE;
        }
        return L2_ERR_INVALID_SIDE;
    }
    int64_t price_ticks = 0;
    const int32_t price_err = quantize_price(price, config_.price_scale, price_ticks);
    if (price_err != L2_OK) {
        if (staged_error_ == L2_OK) {
            staged_error_ = price_err;
        }
        return price_err;
    }
    int64_t size_ticks = 0;
    const int32_t size_err = quantize_size(size, config_.size_scale, size_ticks);
    if (size_err != L2_OK) {
        if (staged_error_ == L2_OK) {
            staged_error_ = size_err;
        }
        return size_err;
    }
    return add_level_ticks(side, price_ticks, size_ticks);
}

void AtomicOrderBook::abort_event() noexcept {
    staged_levels_.clear();
    staged_error_ = L2_OK;
    in_event_ = false;
}

int32_t AtomicOrderBook::commit_event(L2EventMetrics *out_metrics) noexcept {
    if (!in_event_) {
        if (out_metrics != nullptr) {
            build_metrics(L2_ERR_EVENT_NOT_BEGUN, 0.0, 0.0, *out_metrics);
        }
        return L2_ERR_EVENT_NOT_BEGUN;
    }
    in_event_ = false;
    if (staged_error_ != L2_OK) {
        const int32_t err = staged_error_;
        staged_error_ = L2_OK;
        staged_levels_.clear();
        return fail_closed(err, out_metrics);
    }
    const int32_t rc = apply_event_ticks(
        staged_header_,
        staged_levels_.empty() ? nullptr : staged_levels_.data(),
        staged_levels_.size(),
        out_metrics
    );
    staged_levels_.clear();
    return rc;
}

int32_t AtomicOrderBook::validate_header(const L2EventHeader &header) const noexcept {
    if (header.event_type != L2_EVENT_SNAPSHOT && header.event_type != L2_EVENT_DELTA) {
        return L2_ERR_INVALID_EVENT_TYPE;
    }
    if (header.exchange_timestamp < 0 || header.local_timestamp < -1) {
        return L2_ERR_INVALID_TIMESTAMP;
    }
    if (header.sequence < -1 || header.update_id < -1 || (header.sequence < 0 && header.update_id < 0)) {
        return L2_ERR_MISSING_SEQUENCE;
    }
    if (has_last_timestamp_ && header.exchange_timestamp < last_timestamp_) {
        return L2_ERR_BACKWARD_TIMESTAMP;
    }
    if (has_last_local_timestamp_ && header.local_timestamp >= 0 && header.local_timestamp < last_local_timestamp_) {
        return L2_ERR_BACKWARD_LOCAL_TIMESTAMP;
    }
    return L2_OK;
}

int32_t AtomicOrderBook::validate_staged_levels(const L2LevelTicks *&levels, size_t num_levels) noexcept {
    if (num_levels == 0) {
        return L2_ERR_EMPTY_EVENT;
    }
    if (levels == nullptr) {
        return L2_ERR_NULL_POINTER;
    }
    for (size_t i = 0; i < num_levels; ++i) {
        const L2LevelTicks &lvl = levels[i];
        if (lvl.side != L2_SIDE_BID && lvl.side != L2_SIDE_ASK) {
            return L2_ERR_INVALID_SIDE;
        }
        if (lvl.price_ticks <= 0 || lvl.price_ticks >= kMaxTickValue) {
            return L2_ERR_INVALID_PRICE;
        }
        if (lvl.size_ticks < 0 || lvl.size_ticks >= kMaxTickValue) {
            return L2_ERR_INVALID_SIZE;
        }
    }
    // Check for duplicate (side, price_ticks) within the same atomic event.
    if (num_levels <= kSmallEventLevels) {
        for (size_t i = 0; i < num_levels; ++i) {
            for (size_t j = i + 1; j < num_levels; ++j) {
                if (levels[i].side == levels[j].side && levels[i].price_ticks == levels[j].price_ticks) {
                    return L2_ERR_DUPLICATE_LEVEL_IN_EVENT;
                }
            }
        }
    } else {
        // Feeds send each side best-first, and that strict order already rules out duplicates.
        bool best_first = true;
        int64_t last_bid = kMaxTickValue;
        int64_t last_ask = 0;
        for (size_t i = 0; i < num_levels; ++i) {
            int64_t &last = levels[i].side == L2_SIDE_BID ? last_bid : last_ask;
            best_first &= is_better(levels[i].side, last, levels[i].price_ticks);
            last = levels[i].price_ticks;
        }
        if (!best_first) {
            sorted_levels_.assign(levels, levels + num_levels);
            std::sort(
                sorted_levels_.begin(),
                sorted_levels_.end(),
                [](const L2LevelTicks &a, const L2LevelTicks &b) {
                    return a.side != b.side ? a.side < b.side : is_better(a.side, a.price_ticks, b.price_ticks);
                }
            );
            for (size_t i = 1; i < num_levels; ++i) {
                if (sorted_levels_[i].side == sorted_levels_[i - 1].side &&
                    sorted_levels_[i].price_ticks == sorted_levels_[i - 1].price_ticks) {
                    return L2_ERR_DUPLICATE_LEVEL_IN_EVENT;
                }
            }
            levels = sorted_levels_.data();
        }
    }
    return L2_OK;
}

int32_t AtomicOrderBook::fail_closed(int32_t error_code, L2EventMetrics *out_metrics) noexcept {
    // Strictly fail closed: NEVER mutate committed book levels or sequence/timestamp cursors.
    // Mark uninitialized / needs_resnapshot so every subsequent delta is rejected until a valid snapshot arrives.
    initialized_ = false;
    needs_resnapshot_ = true;
    ++events_rejected_;
    build_metrics(error_code, 0.0, 0.0, last_metrics_);
    if (out_metrics != nullptr) {
        *out_metrics = last_metrics_;
    }
    return error_code;
}

void AtomicOrderBook::apply_single_delta(uint8_t side, int64_t price_ticks, int64_t size_ticks) {
    if (side == L2_SIDE_BID) {
        // bids_ sorted ascending by price_ticks; back() is best bid.
        if (bids_.empty() || price_ticks > bids_.back().price_ticks) {
            if (size_ticks > 0) {
                undo_log_.push_back(UndoEntry{L2_SIDE_BID, false, price_ticks, 0});
                bids_.push_back(BookLevelTicks{price_ticks, size_ticks});
            }
            return;
        }
        if (bids_.back().price_ticks == price_ticks) {
            undo_log_.push_back(UndoEntry{L2_SIDE_BID, true, price_ticks, bids_.back().size_ticks});
            if (size_ticks == 0) {
                bids_.pop_back();
            } else {
                bids_.back().size_ticks = size_ticks;
            }
            return;
        }
        auto it = std::lower_bound(
            bids_.begin(),
            bids_.end() - 1,
            price_ticks,
            [](const BookLevelTicks &lvl, int64_t px) { return lvl.price_ticks < px; }
        );
        if (it != bids_.end() && it->price_ticks == price_ticks) {
            undo_log_.push_back(UndoEntry{L2_SIDE_BID, true, price_ticks, it->size_ticks});
            if (size_ticks == 0) {
                bids_.erase(it);
            } else {
                it->size_ticks = size_ticks;
            }
        } else if (size_ticks > 0) {
            undo_log_.push_back(UndoEntry{L2_SIDE_BID, false, price_ticks, 0});
            bids_.insert(it, BookLevelTicks{price_ticks, size_ticks});
        }
    } else {
        // asks_ sorted descending by price_ticks; back() is best ask.
        if (asks_.empty() || price_ticks < asks_.back().price_ticks) {
            if (size_ticks > 0) {
                undo_log_.push_back(UndoEntry{L2_SIDE_ASK, false, price_ticks, 0});
                asks_.push_back(BookLevelTicks{price_ticks, size_ticks});
            }
            return;
        }
        if (asks_.back().price_ticks == price_ticks) {
            undo_log_.push_back(UndoEntry{L2_SIDE_ASK, true, price_ticks, asks_.back().size_ticks});
            if (size_ticks == 0) {
                asks_.pop_back();
            } else {
                asks_.back().size_ticks = size_ticks;
            }
            return;
        }
        auto it = std::lower_bound(
            asks_.begin(),
            asks_.end() - 1,
            price_ticks,
            [](const BookLevelTicks &lvl, int64_t px) { return lvl.price_ticks > px; }
        );
        if (it != asks_.end() && it->price_ticks == price_ticks) {
            undo_log_.push_back(UndoEntry{L2_SIDE_ASK, true, price_ticks, it->size_ticks});
            if (size_ticks == 0) {
                asks_.erase(it);
            } else {
                it->size_ticks = size_ticks;
            }
        } else if (size_ticks > 0) {
            undo_log_.push_back(UndoEntry{L2_SIDE_ASK, false, price_ticks, 0});
            asks_.insert(it, BookLevelTicks{price_ticks, size_ticks});
        }
    }
}

void AtomicOrderBook::rollback_deltas() noexcept {
    for (auto it = undo_log_.rbegin(); it != undo_log_.rend(); ++it) {
        if (it->side == L2_SIDE_BID) {
            restore_level(bids_, true, it->price_ticks, it->had_previous, it->old_size_ticks);
        } else {
            restore_level(asks_, false, it->price_ticks, it->had_previous, it->old_size_ticks);
        }
    }
    undo_log_.clear();
}

void AtomicOrderBook::compute_ofi(bool is_new_epoch, double &out_ofi_l1, double &out_multi_level_ofi) const noexcept {
    if (is_new_epoch) {
        out_ofi_l1 = 0.0;
        out_multi_level_ofi = 0.0;
        return;
    }
    const double scale = static_cast<double>(config_.size_scale);
    double ofi_l1_ticks = 0.0;
    double ofi_sum_ticks = 0.0;
    const size_t k = static_cast<size_t>(config_.ofi_levels);
    const size_t n_bids = bids_.size();
    const size_t n_asks = asks_.size();
    const size_t n_prev_bids = prev_top_bids_.size();
    const size_t n_prev_asks = prev_top_asks_.size();

    for (size_t i = 0; i < k; ++i) {
        double eb = 0.0;
        const bool has_cb = i < n_bids;
        const bool has_pb = i < n_prev_bids;
        if (has_cb && has_pb) {
            const BookLevelTicks &cb = bids_[n_bids - 1 - i];
            const BookLevelTicks &pb = prev_top_bids_[i];
            if (cb.price_ticks > pb.price_ticks) {
                eb = static_cast<double>(cb.size_ticks);
            } else if (cb.price_ticks == pb.price_ticks) {
                eb = static_cast<double>(cb.size_ticks - pb.size_ticks);
            } else {
                eb = -static_cast<double>(pb.size_ticks);
            }
        } else if (has_cb) {
            eb = static_cast<double>(bids_[n_bids - 1 - i].size_ticks);
        } else if (has_pb) {
            eb = -static_cast<double>(prev_top_bids_[i].size_ticks);
        }

        double ea = 0.0;
        const bool has_ca = i < n_asks;
        const bool has_pa = i < n_prev_asks;
        if (has_ca && has_pa) {
            const BookLevelTicks &ca = asks_[n_asks - 1 - i];
            const BookLevelTicks &pa = prev_top_asks_[i];
            if (ca.price_ticks < pa.price_ticks) {
                ea = static_cast<double>(ca.size_ticks);
            } else if (ca.price_ticks == pa.price_ticks) {
                ea = static_cast<double>(ca.size_ticks - pa.size_ticks);
            } else {
                ea = -static_cast<double>(pa.size_ticks);
            }
        } else if (has_ca) {
            ea = static_cast<double>(asks_[n_asks - 1 - i].size_ticks);
        } else if (has_pa) {
            ea = -static_cast<double>(prev_top_asks_[i].size_ticks);
        }

        const double level_ofi = eb - ea;
        if (i == 0) {
            ofi_l1_ticks = level_ofi;
        }
        ofi_sum_ticks += level_ofi;
    }

    out_ofi_l1 = ofi_l1_ticks / scale;
    out_multi_level_ofi = ofi_sum_ticks / scale;
}

void AtomicOrderBook::snapshot_prev_top_k() {
    prev_top_bids_.clear();
    prev_top_asks_.clear();
    const size_t k = static_cast<size_t>(config_.ofi_levels);
    const size_t nb = std::min(k, bids_.size());
    const size_t na = std::min(k, asks_.size());
    for (size_t i = 0; i < nb; ++i) {
        prev_top_bids_.push_back(bids_[bids_.size() - 1 - i]);
    }
    for (size_t i = 0; i < na; ++i) {
        prev_top_asks_.push_back(asks_[asks_.size() - 1 - i]);
    }
}

void AtomicOrderBook::build_metrics(
    int32_t error_code,
    double ofi_l1,
    double multi_level_ofi,
    L2EventMetrics &out
) const noexcept {
    const double p_scale = static_cast<double>(config_.price_scale);
    const double s_scale = static_cast<double>(config_.size_scale);
    const double nan = quiet_nan();

    out.error_code = error_code;
    out.bid_levels = static_cast<int32_t>(bids_.size());
    out.ask_levels = static_cast<int32_t>(asks_.size());
    out.segment = segment_;
    out.initialized = initialized_ ? 1 : 0;
    out.needs_resnapshot = needs_resnapshot_ ? 1 : 0;

    const bool has_bid = !bids_.empty();
    const bool has_ask = !asks_.empty();

    if (has_bid) {
        out.best_bid_ticks = bids_.back().price_ticks;
        out.best_bid = static_cast<double>(bids_.back().price_ticks) / p_scale;
        out.best_bid_size = static_cast<double>(bids_.back().size_ticks) / s_scale;
    } else {
        out.best_bid_ticks = 0;
        out.best_bid = nan;
        out.best_bid_size = 0.0;
    }

    if (has_ask) {
        out.best_ask_ticks = asks_.back().price_ticks;
        out.best_ask = static_cast<double>(asks_.back().price_ticks) / p_scale;
        out.best_ask_size = static_cast<double>(asks_.back().size_ticks) / s_scale;
    } else {
        out.best_ask_ticks = 0;
        out.best_ask = nan;
        out.best_ask_size = 0.0;
    }

    if (has_bid && has_ask) {
        out.spread_ticks = out.best_ask_ticks - out.best_bid_ticks;
        out.mid = 0.5 * (out.best_bid + out.best_ask);
        const double top_total = out.best_bid_size + out.best_ask_size;
        if (top_total > 0.0) {
            out.microprice = (out.best_bid * out.best_ask_size + out.best_ask * out.best_bid_size) / top_total;
            out.top_imbalance = (out.best_bid_size - out.best_ask_size) / top_total;
        } else {
            out.microprice = nan;
            out.top_imbalance = nan;
        }

        const size_t k = static_cast<size_t>(config_.ofi_levels);
        const size_t nb = std::min(k, bids_.size());
        const size_t na = std::min(k, asks_.size());
        double bid_depth = 0.0;
        double ask_depth = 0.0;
        for (size_t i = 0; i < nb; ++i) {
            bid_depth += static_cast<double>(bids_[bids_.size() - 1 - i].size_ticks);
        }
        for (size_t i = 0; i < na; ++i) {
            ask_depth += static_cast<double>(asks_[asks_.size() - 1 - i].size_ticks);
        }
        const double total_depth = bid_depth + ask_depth;
        out.depth_imbalance_k = total_depth > 0.0 ? (bid_depth - ask_depth) / total_depth : nan;
    } else {
        out.spread_ticks = -1;
        out.mid = nan;
        out.microprice = nan;
        out.top_imbalance = nan;
        out.depth_imbalance_k = nan;
    }

    out.ofi_l1 = ofi_l1;
    out.multi_level_ofi = multi_level_ofi;
}

int32_t AtomicOrderBook::apply_event_ticks(
    const L2EventHeader &header,
    const L2LevelTicks *levels,
    size_t num_levels,
    L2EventMetrics *out_metrics
) noexcept {
    if (num_levels == 0) {
        return fail_closed(L2_ERR_EMPTY_EVENT, out_metrics);
    }
    const int32_t header_err = validate_header(header);
    if (header_err != L2_OK) {
        return fail_closed(header_err, out_metrics);
    }
    const int32_t levels_err = validate_staged_levels(levels, num_levels);
    if (levels_err != L2_OK) {
        return fail_closed(levels_err, out_metrics);
    }

    const bool use_update_id = (header.update_id >= 0);
    const int64_t primary = use_update_id ? header.update_id : header.sequence;
    const int64_t previous = use_update_id ? last_update_id_ : last_sequence_;

    if (header.event_type == L2_EVENT_DELTA) {
        if (!initialized_) {
            return fail_closed(L2_ERR_NEEDS_RESNAPSHOT, out_metrics);
        }
        if (last_sequence_ >= 0 && header.sequence >= 0 && header.sequence < last_sequence_) {
            return fail_closed(L2_ERR_BACKWARD_SEQUENCE, out_metrics);
        }
        if (previous >= 0 && primary >= 0) {
            if (primary == previous) {
                return fail_closed(L2_ERR_DUPLICATE_SEQUENCE, out_metrics);
            }
            if (primary < previous) {
                return fail_closed(L2_ERR_BACKWARD_SEQUENCE, out_metrics);
            }
            if (primary - previous > config_.max_sequence_step) {
                return fail_closed(L2_ERR_SEQUENCE_GAP, out_metrics);
            }
        }
    }

    if (header.event_type == L2_EVENT_SNAPSHOT) {
        scratch_bids_.clear();
        scratch_asks_.clear();
        for (size_t i = 0; i < num_levels; ++i) {
            if (levels[i].size_ticks == 0) {
                continue;
            }
            if (levels[i].side == L2_SIDE_BID) {
                scratch_bids_.push_back(BookLevelTicks{levels[i].price_ticks, levels[i].size_ticks});
            } else {
                scratch_asks_.push_back(BookLevelTicks{levels[i].price_ticks, levels[i].size_ticks});
            }
        }
        std::sort(
            scratch_bids_.begin(),
            scratch_bids_.end(),
            [](const BookLevelTicks &a, const BookLevelTicks &b) { return a.price_ticks < b.price_ticks; }
        );
        std::sort(
            scratch_asks_.begin(),
            scratch_asks_.end(),
            [](const BookLevelTicks &a, const BookLevelTicks &b) { return a.price_ticks > b.price_ticks; }
        );
        if (!scratch_bids_.empty() && !scratch_asks_.empty() &&
            scratch_bids_.back().price_ticks >= scratch_asks_.back().price_ticks) {
            return fail_closed(L2_ERR_CROSSED_BOOK, out_metrics);
        }
        bids_.swap(scratch_bids_);
        asks_.swap(scratch_asks_);
    } else if (num_levels > kSmallEventLevels &&
               (bids_.size() + asks_.size()) / kMergeBookRatio <= num_levels) {
        merge_side<L2_SIDE_BID>(bids_, levels, num_levels, scratch_bids_);
        merge_side<L2_SIDE_ASK>(asks_, levels, num_levels, scratch_asks_);
        if (!scratch_bids_.empty() && !scratch_asks_.empty() &&
            scratch_bids_.back().price_ticks >= scratch_asks_.back().price_ticks) {
            return fail_closed(L2_ERR_CROSSED_BOOK, out_metrics);
        }
        bids_.swap(scratch_bids_);
        asks_.swap(scratch_asks_);
    } else {
        undo_log_.clear();
        for (size_t i = 0; i < num_levels; ++i) {
            apply_single_delta(levels[i].side, levels[i].price_ticks, levels[i].size_ticks);
        }
        if (!bids_.empty() && !asks_.empty() &&
            bids_.back().price_ticks >= asks_.back().price_ticks) {
            rollback_deltas();
            return fail_closed(L2_ERR_CROSSED_BOOK, out_metrics);
        }
        undo_log_.clear();
    }

    const bool new_epoch = (!initialized_ || previous < 0 || primary < 0 || primary - previous != 1);
    const bool reset_ofi_epoch = (header.event_type == L2_EVENT_SNAPSHOT && new_epoch);

    double ofi_l1 = 0.0;
    double multi_level_ofi = 0.0;
    compute_ofi(reset_ofi_epoch, ofi_l1, multi_level_ofi);
    snapshot_prev_top_k();

    last_timestamp_ = header.exchange_timestamp;
    has_last_timestamp_ = true;
    if (header.local_timestamp >= 0) {
        last_local_timestamp_ = header.local_timestamp;
        has_last_local_timestamp_ = true;
    }
    last_sequence_ = header.sequence;
    last_update_id_ = header.update_id;
    initialized_ = true;
    needs_resnapshot_ = false;
    if (reset_ofi_epoch) {
        ++segment_;
    }
    ++events_applied_;

    build_metrics(L2_OK, ofi_l1, multi_level_ofi, last_metrics_);
    if (out_metrics != nullptr) {
        *out_metrics = last_metrics_;
    }
    return L2_OK;
}

int32_t AtomicOrderBook::apply_event_doubles(
    const L2EventHeader &header,
    const L2LevelDouble *levels,
    size_t num_levels,
    L2EventMetrics *out_metrics
) noexcept {
    if (num_levels == 0) {
        return fail_closed(L2_ERR_EMPTY_EVENT, out_metrics);
    }
    if (levels == nullptr) {
        return fail_closed(L2_ERR_NULL_POINTER, out_metrics);
    }
    const int32_t header_err = validate_header(header);
    if (header_err != L2_OK) {
        return fail_closed(header_err, out_metrics);
    }

    staged_levels_.clear();
    staged_levels_.reserve(num_levels);
    for (size_t i = 0; i < num_levels; ++i) {
        if (levels[i].side != L2_SIDE_BID && levels[i].side != L2_SIDE_ASK) {
            staged_levels_.clear();
            return fail_closed(L2_ERR_INVALID_SIDE, out_metrics);
        }
        int64_t price_ticks = 0;
        const int32_t p_err = quantize_price(levels[i].price, config_.price_scale, price_ticks);
        if (p_err != L2_OK) {
            staged_levels_.clear();
            return fail_closed(p_err, out_metrics);
        }
        int64_t size_ticks = 0;
        const int32_t s_err = quantize_size(levels[i].size, config_.size_scale, size_ticks);
        if (s_err != L2_OK) {
            staged_levels_.clear();
            return fail_closed(s_err, out_metrics);
        }
        L2LevelTicks t{};
        t.side = levels[i].side;
        t.price_ticks = price_ticks;
        t.size_ticks = size_ticks;
        staged_levels_.push_back(t);
    }
    const int32_t rc = apply_event_ticks(header, staged_levels_.data(), staged_levels_.size(), out_metrics);
    staged_levels_.clear();
    return rc;
}

size_t AtomicOrderBook::copy_bids(L2BookLevelOut *out_levels, size_t max_levels) const noexcept {
    if (out_levels == nullptr || max_levels == 0 || bids_.empty()) {
        return 0;
    }
    const double p_scale = static_cast<double>(config_.price_scale);
    const double s_scale = static_cast<double>(config_.size_scale);
    const size_t count = std::min(max_levels, bids_.size());
    for (size_t i = 0; i < count; ++i) {
        const BookLevelTicks &lvl = bids_[bids_.size() - 1 - i];
        out_levels[i].price_ticks = lvl.price_ticks;
        out_levels[i].size_ticks = lvl.size_ticks;
        out_levels[i].price = static_cast<double>(lvl.price_ticks) / p_scale;
        out_levels[i].size = static_cast<double>(lvl.size_ticks) / s_scale;
    }
    return count;
}

size_t AtomicOrderBook::copy_asks(L2BookLevelOut *out_levels, size_t max_levels) const noexcept {
    if (out_levels == nullptr || max_levels == 0 || asks_.empty()) {
        return 0;
    }
    const double p_scale = static_cast<double>(config_.price_scale);
    const double s_scale = static_cast<double>(config_.size_scale);
    const size_t count = std::min(max_levels, asks_.size());
    for (size_t i = 0; i < count; ++i) {
        const BookLevelTicks &lvl = asks_[asks_.size() - 1 - i];
        out_levels[i].price_ticks = lvl.price_ticks;
        out_levels[i].size_ticks = lvl.size_ticks;
        out_levels[i].price = static_cast<double>(lvl.price_ticks) / p_scale;
        out_levels[i].size = static_cast<double>(lvl.size_ticks) / s_scale;
    }
    return count;
}

}  // namespace lob_forge

// ============================================================================
// C ABI Wrapper Implementation
// ============================================================================

struct L2BookHandle {
    lob_forge::AtomicOrderBook book;
    explicit L2BookHandle(const lob_forge::Config &cfg) : book(cfg) {}
};

extern "C" {

L2BookHandle *l2_book_create(
    int64_t price_scale,
    int64_t size_scale,
    int64_t max_sequence_step,
    int32_t ofi_levels
) {
    lob_forge::Config cfg;
    cfg.price_scale = price_scale > 0 ? price_scale : lob_forge::kDefaultPriceScale;
    cfg.size_scale = size_scale > 0 ? size_scale : lob_forge::kDefaultSizeScale;
    cfg.max_sequence_step = max_sequence_step;
    cfg.ofi_levels = ofi_levels;
    if (price_scale <= 0 || size_scale <= 0 || !lob_forge::AtomicOrderBook::is_valid_config(cfg)) {
        return nullptr;
    }
    return new (std::nothrow) L2BookHandle(cfg);
}

void l2_book_destroy(L2BookHandle *handle) {
    delete handle;
}

void l2_book_reset(L2BookHandle *handle) {
    if (handle != nullptr) {
        handle->book.reset();
    }
}

int32_t l2_book_begin_event(L2BookHandle *handle, const L2EventHeader *header) {
    if (handle == nullptr || header == nullptr) {
        return L2_ERR_NULL_POINTER;
    }
    return handle->book.begin_event(*header);
}

int32_t l2_book_add_level_ticks(
    L2BookHandle *handle,
    uint8_t side,
    int64_t price_ticks,
    int64_t size_ticks
) {
    if (handle == nullptr) {
        return L2_ERR_NULL_POINTER;
    }
    return handle->book.add_level_ticks(side, price_ticks, size_ticks);
}

int32_t l2_book_add_level_double(
    L2BookHandle *handle,
    uint8_t side,
    double price,
    double size
) {
    if (handle == nullptr) {
        return L2_ERR_NULL_POINTER;
    }
    return handle->book.add_level_double(side, price, size);
}

int32_t l2_book_commit_event(L2BookHandle *handle, L2EventMetrics *out_metrics) {
    if (handle == nullptr) {
        return L2_ERR_NULL_POINTER;
    }
    return handle->book.commit_event(out_metrics);
}

void l2_book_abort_event(L2BookHandle *handle) {
    if (handle != nullptr) {
        handle->book.abort_event();
    }
}

int32_t l2_book_reject_event(L2BookHandle *handle, int32_t error_code) {
    if (handle == nullptr) {
        return L2_ERR_NULL_POINTER;
    }
    return handle->book.reject_event(error_code);
}

int32_t l2_book_apply_event_ticks(
    L2BookHandle *handle,
    const L2EventHeader *header,
    const L2LevelTicks *levels,
    size_t num_levels,
    L2EventMetrics *out_metrics
) {
    if (handle == nullptr || header == nullptr) {
        return L2_ERR_NULL_POINTER;
    }
    return handle->book.apply_event_ticks(*header, levels, num_levels, out_metrics);
}

int32_t l2_book_apply_event_doubles(
    L2BookHandle *handle,
    const L2EventHeader *header,
    const L2LevelDouble *levels,
    size_t num_levels,
    L2EventMetrics *out_metrics
) {
    if (handle == nullptr || header == nullptr) {
        return L2_ERR_NULL_POINTER;
    }
    return handle->book.apply_event_doubles(*header, levels, num_levels, out_metrics);
}

size_t l2_book_apply_stream_ticks(
    L2BookHandle *handle,
    const L2EventHeader *headers,
    const size_t *level_offsets,
    size_t num_events,
    const L2LevelTicks *levels,
    size_t total_levels,
    L2EventMetrics *out_metrics,
    int32_t stop_on_error
) {
    if (handle == nullptr || headers == nullptr || level_offsets == nullptr) {
        return 0;
    }
    size_t processed = 0;
    for (size_t i = 0; i < num_events; ++i) {
        const size_t start = level_offsets[i];
        const size_t end = level_offsets[i + 1];
        L2EventMetrics *dst = out_metrics != nullptr ? &out_metrics[i] : nullptr;
        if (start > end || end > total_levels) {
            handle->book.apply_event_ticks(headers[i], nullptr, 0, dst);
            ++processed;
            if (stop_on_error != 0) {
                break;
            }
            continue;
        }
        const size_t count = end - start;
        const L2LevelTicks *ptr = (count > 0 && levels != nullptr) ? (levels + start) : nullptr;
        const int32_t rc = handle->book.apply_event_ticks(headers[i], ptr, count, dst);
        ++processed;
        if (rc != L2_OK && stop_on_error != 0) {
            break;
        }
    }
    return processed;
}

size_t l2_book_apply_stream_doubles(
    L2BookHandle *handle,
    const L2EventHeader *headers,
    const size_t *level_offsets,
    size_t num_events,
    const L2LevelDouble *levels,
    size_t total_levels,
    L2EventMetrics *out_metrics,
    int32_t stop_on_error
) {
    if (handle == nullptr || headers == nullptr || level_offsets == nullptr) {
        return 0;
    }
    size_t processed = 0;
    for (size_t i = 0; i < num_events; ++i) {
        const size_t start = level_offsets[i];
        const size_t end = level_offsets[i + 1];
        L2EventMetrics *dst = out_metrics != nullptr ? &out_metrics[i] : nullptr;
        if (start > end || end > total_levels) {
            handle->book.apply_event_doubles(headers[i], nullptr, 0, dst);
            ++processed;
            if (stop_on_error != 0) {
                break;
            }
            continue;
        }
        const size_t count = end - start;
        const L2LevelDouble *ptr = (count > 0 && levels != nullptr) ? (levels + start) : nullptr;
        const int32_t rc = handle->book.apply_event_doubles(headers[i], ptr, count, dst);
        ++processed;
        if (rc != L2_OK && stop_on_error != 0) {
            break;
        }
    }
    return processed;
}

int32_t l2_book_get_metrics(const L2BookHandle *handle, L2EventMetrics *out_metrics) {
    if (handle == nullptr || out_metrics == nullptr) {
        return L2_ERR_NULL_POINTER;
    }
    *out_metrics = handle->book.metrics();
    return L2_OK;
}

size_t l2_book_get_bids(const L2BookHandle *handle, L2BookLevelOut *out_levels, size_t max_levels) {
    if (handle == nullptr) {
        return 0;
    }
    return handle->book.copy_bids(out_levels, max_levels);
}

size_t l2_book_get_asks(const L2BookHandle *handle, L2BookLevelOut *out_levels, size_t max_levels) {
    if (handle == nullptr) {
        return 0;
    }
    return handle->book.copy_asks(out_levels, max_levels);
}

int64_t l2_book_events_applied(const L2BookHandle *handle) {
    return handle != nullptr ? handle->book.events_applied() : 0;
}

int64_t l2_book_events_rejected(const L2BookHandle *handle) {
    return handle != nullptr ? handle->book.events_rejected() : 0;
}

const char *l2_book_error_message(int32_t error_code) {
    return lob_forge::AtomicOrderBook::error_message(error_code);
}

size_t l2_book_abi_metrics_size(void) {
    return sizeof(L2EventMetrics);
}

}  // extern "C"

#ifdef L2_REPLAY_BUILD_CLI

#include <cerrno>
#include <chrono>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <tuple>
#include <unordered_map>

namespace {

std::string trim_cr(std::string s) {
    while (!s.empty() && (s.back() == '\r' || s.back() == '\n' || s.back() == ' ' || s.back() == '\t')) {
        s.pop_back();
    }
    size_t start = 0;
    while (start < s.size() && (s[start] == ' ' || s[start] == '\t')) {
        ++start;
    }
    return start > 0 ? s.substr(start) : s;
}

std::vector<std::string> split_csv_line(const std::string &line) {
    std::vector<std::string> cells;
    std::string cell;
    std::stringstream ss(line);
    while (std::getline(ss, cell, ',')) {
        cells.push_back(trim_cr(cell));
    }
    if (!line.empty() && line.back() == ',') {
        cells.emplace_back();
    }
    return cells;
}

bool parse_int64_strict(const std::string &value, int64_t &out) {
    if (value.empty()) {
        return false;
    }
    errno = 0;
    char *end = nullptr;
    const long long parsed = std::strtoll(value.c_str(), &end, 10);
    if (errno != 0 || end == value.c_str() || *end != '\0') {
        return false;
    }
    out = static_cast<int64_t>(parsed);
    return true;
}

bool parse_double_strict(const std::string &value, double &out) {
    if (value.empty()) {
        return false;
    }
    errno = 0;
    char *end = nullptr;
    const double parsed = std::strtod(value.c_str(), &end);
    if (errno != 0 || end == value.c_str() || *end != '\0' || !std::isfinite(parsed)) {
        return false;
    }
    out = parsed;
    return true;
}

std::string get_cell(
    const std::vector<std::string> &cells,
    const std::unordered_map<std::string, size_t> &columns,
    const std::string &name
) {
    auto it = columns.find(name);
    if (it == columns.end() || it->second >= cells.size()) {
        return "";
    }
    return cells[it->second];
}

struct CsvRow {
    std::string event_type;
    std::string side;
    std::string venue;
    std::string symbol;
    double price = 0.0;
    double size = 0.0;
    int64_t exchange_timestamp = -1;
    int64_t local_timestamp = -1;
    int64_t sequence = -1;
    int64_t update_id = -1;
};

using EventKey = std::tuple<std::string, std::string, std::string, int64_t, int64_t, int64_t, int64_t>;

EventKey make_event_key(const CsvRow &r) {
    return EventKey{
        r.venue,
        r.symbol,
        r.event_type,
        r.exchange_timestamp,
        r.local_timestamp,
        r.sequence,
        r.update_id,
    };
}

void print_opt_double(std::ostream &os, double v) {
    if (std::isfinite(v)) {
        // Ten digits would merge distinct prices such as 65432.12345678 and 65432.12345679.
        os << std::setprecision(std::numeric_limits<double>::digits10) << v;
    }
}

int run_cli_benchmark(int64_t num_events) {
    if (num_events < 2) {
        std::cerr << "num_events must be >= 2\n";
        return 2;
    }
    lob_forge::Config cfg;
    cfg.price_scale = 100;  // 1-cent ticks ($0.01)
    cfg.size_scale = 10000;
    cfg.max_sequence_step = 1;
    cfg.ofi_levels = 5;

    std::vector<L2EventHeader> headers(static_cast<size_t>(num_events));
    std::vector<size_t> offsets(static_cast<size_t>(num_events) + 1, 0);
    std::vector<L2LevelTicks> levels;
    levels.reserve(static_cast<size_t>(num_events) * 2 + 64);

    // Build initial 20-level snapshot.
    const int64_t base_mid = 5000000;  // $50,000.00 in cent ticks
    headers[0] = L2EventHeader{L2_EVENT_SNAPSHOT, {}, 1700000000000LL, 1700000000001LL, 1, 1};
    for (int i = 0; i < 20; ++i) {
        levels.push_back(L2LevelTicks{L2_SIDE_BID, {}, base_mid - 1 - i, 10000 + i * 500});
        levels.push_back(L2LevelTicks{L2_SIDE_ASK, {}, base_mid + 1 + i, 10000 + i * 500});
    }
    offsets[1] = levels.size();

    // Deterministic SplitMix64 stream of realistic multi-level deltas.
    uint64_t rng = 0x9e3779b97f4a7c15ULL;
    auto next_u64 = [&rng]() -> uint64_t {
        rng += 0x9e3779b97f4a7c15ULL;
        uint64_t z = rng;
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    };

    int64_t bid_cap = base_mid - 1;
    int64_t ask_floor = base_mid + 1;
    for (int64_t e = 1; e < num_events; ++e) {
        headers[static_cast<size_t>(e)] = L2EventHeader{
            L2_EVENT_DELTA,
            {},
            1700000000000LL + e * 5,
            1700000000001LL + e * 5,
            e + 1,
            e + 1,
        };
        const uint64_t r = next_u64();
        const int n_lvl = 1 + static_cast<int>(r % 4);
        for (int j = 0; j < n_lvl; ++j) {
            const uint64_t r2 = next_u64();
            const uint8_t side = static_cast<uint8_t>(r2 & 1ULL);
            const int64_t depth_offset = static_cast<int64_t>((r2 >> 4) % 20);
            const int64_t px = side == L2_SIDE_BID ? (bid_cap - depth_offset) : (ask_floor + depth_offset);
            // Keep top-of-book non-empty most of the time while exercising inserts, updates, and deletions.
            const bool do_delete = (depth_offset > 0) && (((r2 >> 16) % 6ULL) == 0ULL);
            const int64_t sz = do_delete ? 0 : (1000 + static_cast<int64_t>((r2 >> 20) % 50000));
            bool dup = false;
            for (size_t k = offsets[static_cast<size_t>(e)]; k < levels.size(); ++k) {
                if (levels[k].side == side && levels[k].price_ticks == px) {
                    dup = true;
                    break;
                }
            }
            if (!dup) {
                levels.push_back(L2LevelTicks{side, {}, px, sz});
            }
        }
        if (levels.size() == offsets[static_cast<size_t>(e)]) {
            levels.push_back(L2LevelTicks{L2_SIDE_BID, {}, bid_cap, 15000});
        }
        offsets[static_cast<size_t>(e) + 1] = levels.size();
    }

    lob_forge::AtomicOrderBook book(cfg);
    std::vector<L2EventMetrics> out(static_cast<size_t>(num_events));

    const auto t0 = std::chrono::steady_clock::now();
    for (int64_t e = 0; e < num_events; ++e) {
        const size_t start = offsets[static_cast<size_t>(e)];
        const size_t count = offsets[static_cast<size_t>(e) + 1] - start;
        book.apply_event_ticks(headers[static_cast<size_t>(e)], levels.data() + start, count, &out[static_cast<size_t>(e)]);
    }
    const auto t1 = std::chrono::steady_clock::now();
    const double seconds = std::chrono::duration<double>(t1 - t0).count();
    const double eps = static_cast<double>(num_events) / seconds;
    const double ns_per_event = (seconds * 1e9) / static_cast<double>(num_events);

    double checksum = 0.0;
    for (const auto &m : out) {
        if (std::isfinite(m.mid)) {
            checksum += m.mid * 1e-6 + m.multi_level_ofi * 1e-3;
        }
    }

    std::cout << std::fixed << std::setprecision(4)
              << "{\"num_events\": " << num_events
              << ", \"total_level_updates\": " << levels.size()
              << ", \"events_applied\": " << book.events_applied()
              << ", \"events_rejected\": " << book.events_rejected()
              << ", \"seconds\": " << std::setprecision(6) << seconds
              << ", \"events_per_sec\": " << std::setprecision(1) << eps
              << ", \"ns_per_event\": " << std::setprecision(2) << ns_per_event
              << ", \"checksum\": " << std::setprecision(6) << checksum
              << "}\n";
    return 0;
}

}  // namespace

int main(int argc, char **argv) {
    if (argc >= 2 && std::string(argv[1]) == "--benchmark") {
        int64_t n = 100000;
        if (argc >= 3 && !parse_int64_strict(argv[2], n)) {
            std::cerr << "invalid benchmark event count\n";
            return 2;
        }
        return run_cli_benchmark(n);
    }

    if (argc < 2 || argc > 3) {
        std::cerr << "usage: l2_replay <normalized_l2_csv> [max_sequence_step]\n"
                  << "       l2_replay --benchmark [num_events]\n";
        return 2;
    }

    const std::string path = argv[1];
    int64_t max_step = 1;
    if (argc == 3 && (!parse_int64_strict(argv[2], max_step) || max_step <= 0)) {
        std::cerr << "max_sequence_step must be a positive integer\n";
        return 2;
    }

    std::ifstream input(path);
    if (!input) {
        std::cerr << "cannot open " << path << "\n";
        return 1;
    }

    std::string header_line;
    if (!std::getline(input, header_line)) {
        std::cerr << "empty csv\n";
        return 1;
    }
    const auto headers = split_csv_line(header_line);
    std::unordered_map<std::string, size_t> columns;
    for (size_t i = 0; i < headers.size(); ++i) {
        columns[headers[i]] = i;
    }

    lob_forge::Config cfg;
    cfg.max_sequence_step = max_step;
    lob_forge::AtomicOrderBook book(cfg);

    std::cout << "event_index,event_type,rows,error_code,error,segment,needs_resnapshot,"
              << "bid_levels,ask_levels,best_bid,best_ask,spread_ticks,mid,microprice,"
              << "top_imbalance,multi_level_ofi,depth_imbalance_k\n";

    std::vector<CsvRow> pending;
    EventKey current_key;
    bool has_pending = false;
    std::string venue;
    std::string symbol;
    int64_t event_index = 0;
    int64_t row_index = 0;

    auto flush_event = [&]() {
        if (pending.empty()) {
            return;
        }
        ++event_index;
        const CsvRow &first = pending[0];
        L2EventHeader hdr{};
        if (first.event_type == "snapshot") {
            hdr.event_type = L2_EVENT_SNAPSHOT;
        } else if (first.event_type == "delta") {
            hdr.event_type = L2_EVENT_DELTA;
        } else {
            hdr.event_type = 255;
        }
        hdr.exchange_timestamp = first.exchange_timestamp;
        hdr.local_timestamp = first.local_timestamp;
        hdr.sequence = first.sequence;
        hdr.update_id = first.update_id;

        std::vector<L2LevelDouble> lvls;
        lvls.reserve(pending.size());
        for (const CsvRow &r : pending) {
            L2LevelDouble d{};
            if (r.side == "bid") {
                d.side = L2_SIDE_BID;
            } else if (r.side == "ask") {
                d.side = L2_SIDE_ASK;
            } else {
                d.side = 255;
            }
            d.price = r.price;
            d.size = r.size;
            lvls.push_back(d);
        }

        L2EventMetrics m{};
        const int32_t rc = book.apply_event_doubles(hdr, lvls.data(), lvls.size(), &m);
        std::cout << event_index << ","
                  << first.event_type << ","
                  << pending.size() << ","
                  << rc << ","
                  << lob_forge::AtomicOrderBook::error_message(rc) << ","
                  << m.segment << ","
                  << m.needs_resnapshot << ","
                  << m.bid_levels << ","
                  << m.ask_levels << ",";
        print_opt_double(std::cout, m.best_bid);
        std::cout << ",";
        print_opt_double(std::cout, m.best_ask);
        std::cout << "," << m.spread_ticks << ",";
        print_opt_double(std::cout, m.mid);
        std::cout << ",";
        print_opt_double(std::cout, m.microprice);
        std::cout << ",";
        print_opt_double(std::cout, m.top_imbalance);
        std::cout << ",";
        print_opt_double(std::cout, m.multi_level_ofi);
        std::cout << ",";
        print_opt_double(std::cout, m.depth_imbalance_k);
        std::cout << "\n";
        pending.clear();
        has_pending = false;
    };

    std::string line;
    while (std::getline(input, line)) {
        if (trim_cr(line).empty()) {
            continue;
        }
        ++row_index;
        const auto cells = split_csv_line(line);
        CsvRow r;
        r.event_type = get_cell(cells, columns, "event_type");
        r.side = get_cell(cells, columns, "side");
        r.venue = get_cell(cells, columns, "venue");
        r.symbol = get_cell(cells, columns, "symbol");

        if (!parse_double_strict(get_cell(cells, columns, "price"), r.price) ||
            !parse_double_strict(get_cell(cells, columns, "size"), r.size) ||
            !parse_int64_strict(get_cell(cells, columns, "exchange_timestamp"), r.exchange_timestamp)) {
            std::cerr << "invalid numeric value at row " << row_index << "\n";
            return 1;
        }

        const std::string local_ts = get_cell(cells, columns, "local_timestamp");
        if (!local_ts.empty() && !parse_int64_strict(local_ts, r.local_timestamp)) {
            std::cerr << "invalid local_timestamp at row " << row_index << "\n";
            return 1;
        }
        const std::string seq = get_cell(cells, columns, "sequence");
        if (!seq.empty() && !parse_int64_strict(seq, r.sequence)) {
            std::cerr << "invalid sequence at row " << row_index << "\n";
            return 1;
        }
        const std::string upd = get_cell(cells, columns, "update_id");
        if (!upd.empty() && !parse_int64_strict(upd, r.update_id)) {
            std::cerr << "invalid update_id at row " << row_index << "\n";
            return 1;
        }

        if (row_index == 1) {
            venue = r.venue;
            symbol = r.symbol;
        } else if (r.venue != venue || r.symbol != symbol) {
            std::cerr << "mixed venue/symbol in one replay stream at row " << row_index << "\n";
            return 1;
        }

        const EventKey k = make_event_key(r);
        if (has_pending && k != current_key) {
            flush_event();
        }
        current_key = k;
        has_pending = true;
        pending.push_back(std::move(r));
    }
    flush_event();
    return 0;
}

#endif  // L2_REPLAY_BUILD_CLI

#ifndef LOB_FORGE_L2_REPLAY_HPP
#define LOB_FORGE_L2_REPLAY_HPP

#include <cstddef>
#include <cstdint>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct L2BookHandle L2BookHandle;

enum L2EventTypeC {
    L2_EVENT_SNAPSHOT = 0,
    L2_EVENT_DELTA = 1
};

enum L2SideC {
    L2_SIDE_BID = 0,
    L2_SIDE_ASK = 1
};

enum L2ErrorCodeC {
    L2_OK = 0,
    L2_ERR_NULL_POINTER = 1,
    L2_ERR_EMPTY_EVENT = 2,
    L2_ERR_INVALID_EVENT_TYPE = 3,
    L2_ERR_INVALID_SIDE = 4,
    L2_ERR_INVALID_PRICE = 5,
    L2_ERR_INVALID_SIZE = 6,
    L2_ERR_INVALID_TIMESTAMP = 7,
    L2_ERR_MISSING_SEQUENCE = 8,
    L2_ERR_BACKWARD_TIMESTAMP = 9,
    L2_ERR_BACKWARD_LOCAL_TIMESTAMP = 10,
    L2_ERR_DUPLICATE_LEVEL_IN_EVENT = 11,
    L2_ERR_NEEDS_RESNAPSHOT = 12,
    L2_ERR_BACKWARD_SEQUENCE = 13,
    L2_ERR_DUPLICATE_SEQUENCE = 14,
    L2_ERR_SEQUENCE_GAP = 15,
    L2_ERR_CROSSED_BOOK = 16,
    L2_ERR_EVENT_NOT_BEGUN = 17,
    L2_ERR_INVALID_CONFIG = 18,
    L2_ERR_PRECISION_OVERFLOW = 19
};

typedef struct L2LevelTicks {
    uint8_t side;
    uint8_t _pad[7];
    int64_t price_ticks;
    int64_t size_ticks;
} L2LevelTicks;

typedef struct L2LevelDouble {
    uint8_t side;
    uint8_t _pad[7];
    double price;
    double size;
} L2LevelDouble;

typedef struct L2EventHeader {
    uint8_t event_type;
    uint8_t _pad[7];
    int64_t exchange_timestamp;
    int64_t local_timestamp;
    int64_t sequence;
    int64_t update_id;
} L2EventHeader;

typedef struct L2BookLevelOut {
    int64_t price_ticks;
    int64_t size_ticks;
    double price;
    double size;
} L2BookLevelOut;

typedef struct L2EventMetrics {
    int32_t error_code;
    int32_t bid_levels;
    int32_t ask_levels;
    int32_t segment;
    int32_t initialized;
    int32_t needs_resnapshot;
    int64_t best_bid_ticks;
    int64_t best_ask_ticks;
    int64_t spread_ticks;
    double best_bid;
    double best_ask;
    double best_bid_size;
    double best_ask_size;
    double mid;
    double microprice;
    double top_imbalance;
    double ofi_l1;
    double multi_level_ofi;
    double depth_imbalance_k;
} L2EventMetrics;

L2BookHandle *l2_book_create(
    int64_t price_scale,
    int64_t size_scale,
    int64_t max_sequence_step,
    int32_t ofi_levels
);
void l2_book_destroy(L2BookHandle *handle);
void l2_book_reset(L2BookHandle *handle);

int32_t l2_book_begin_event(L2BookHandle *handle, const L2EventHeader *header);
int32_t l2_book_add_level_ticks(
    L2BookHandle *handle,
    uint8_t side,
    int64_t price_ticks,
    int64_t size_ticks
);
int32_t l2_book_add_level_double(
    L2BookHandle *handle,
    uint8_t side,
    double price,
    double size
);
int32_t l2_book_commit_event(L2BookHandle *handle, L2EventMetrics *out_metrics);
void l2_book_abort_event(L2BookHandle *handle);
/* Fail closed on an event that the caller found invalid before it reached the engine. */
int32_t l2_book_reject_event(L2BookHandle *handle, int32_t error_code);

int32_t l2_book_apply_event_ticks(
    L2BookHandle *handle,
    const L2EventHeader *header,
    const L2LevelTicks *levels,
    size_t num_levels,
    L2EventMetrics *out_metrics
);
int32_t l2_book_apply_event_doubles(
    L2BookHandle *handle,
    const L2EventHeader *header,
    const L2LevelDouble *levels,
    size_t num_levels,
    L2EventMetrics *out_metrics
);

size_t l2_book_apply_stream_ticks(
    L2BookHandle *handle,
    const L2EventHeader *headers,
    const size_t *level_offsets,
    size_t num_events,
    const L2LevelTicks *levels,
    size_t total_levels,
    L2EventMetrics *out_metrics,
    int32_t stop_on_error
);
size_t l2_book_apply_stream_doubles(
    L2BookHandle *handle,
    const L2EventHeader *headers,
    const size_t *level_offsets,
    size_t num_events,
    const L2LevelDouble *levels,
    size_t total_levels,
    L2EventMetrics *out_metrics,
    int32_t stop_on_error
);

int32_t l2_book_get_metrics(const L2BookHandle *handle, L2EventMetrics *out_metrics);
size_t l2_book_get_bids(const L2BookHandle *handle, L2BookLevelOut *out_levels, size_t max_levels);
size_t l2_book_get_asks(const L2BookHandle *handle, L2BookLevelOut *out_levels, size_t max_levels);
int64_t l2_book_events_applied(const L2BookHandle *handle);
int64_t l2_book_events_rejected(const L2BookHandle *handle);
const char *l2_book_error_message(int32_t error_code);
size_t l2_book_abi_metrics_size(void);

#ifdef __cplusplus
}  // extern "C"
#endif

#ifdef __cplusplus

#include <vector>

namespace lob_forge {

static_assert(sizeof(L2LevelTicks) == 24, "L2LevelTicks ABI size mismatch");
static_assert(sizeof(L2LevelDouble) == 24, "L2LevelDouble ABI size mismatch");
static_assert(sizeof(L2EventHeader) == 40, "L2EventHeader ABI size mismatch");
static_assert(sizeof(L2BookLevelOut) == 32, "L2BookLevelOut ABI size mismatch");
static_assert(sizeof(L2EventMetrics) == 128, "L2EventMetrics ABI size mismatch");

constexpr int64_t kDefaultPriceScale = 100'000'000LL;
constexpr int64_t kDefaultSizeScale = 100'000'000LL;
constexpr int64_t kDefaultMaxSequenceStep = 1LL;
constexpr int32_t kDefaultOfiLevels = 5;

struct BookLevelTicks {
    int64_t price_ticks;
    int64_t size_ticks;
};

struct Config {
    int64_t price_scale = kDefaultPriceScale;
    int64_t size_scale = kDefaultSizeScale;
    int64_t max_sequence_step = kDefaultMaxSequenceStep;
    int32_t ofi_levels = kDefaultOfiLevels;
};

class AtomicOrderBook {
public:
    explicit AtomicOrderBook(const Config &config = Config{});

    static bool is_valid_config(const Config &config) noexcept;

    void reset() noexcept;

    int32_t begin_event(const L2EventHeader &header) noexcept;
    int32_t add_level_ticks(uint8_t side, int64_t price_ticks, int64_t size_ticks) noexcept;
    int32_t add_level_double(uint8_t side, double price, double size) noexcept;
    int32_t commit_event(L2EventMetrics *out_metrics = nullptr) noexcept;
    void abort_event() noexcept;
    int32_t reject_event(int32_t error_code) noexcept { return fail_closed(error_code, nullptr); }

    int32_t apply_event_ticks(
        const L2EventHeader &header,
        const L2LevelTicks *levels,
        size_t num_levels,
        L2EventMetrics *out_metrics = nullptr
    ) noexcept;

    int32_t apply_event_doubles(
        const L2EventHeader &header,
        const L2LevelDouble *levels,
        size_t num_levels,
        L2EventMetrics *out_metrics = nullptr
    ) noexcept;

    L2EventMetrics metrics() const noexcept { return last_metrics_; }
    size_t copy_bids(L2BookLevelOut *out_levels, size_t max_levels) const noexcept;
    size_t copy_asks(L2BookLevelOut *out_levels, size_t max_levels) const noexcept;

    int64_t price_scale() const noexcept { return config_.price_scale; }
    int64_t size_scale() const noexcept { return config_.size_scale; }
    int64_t max_sequence_step() const noexcept { return config_.max_sequence_step; }
    int32_t ofi_levels() const noexcept { return config_.ofi_levels; }
    int64_t events_applied() const noexcept { return events_applied_; }
    int64_t events_rejected() const noexcept { return events_rejected_; }
    bool initialized() const noexcept { return initialized_; }
    bool needs_resnapshot() const noexcept { return needs_resnapshot_; }
    int32_t segment() const noexcept { return segment_; }

    static int32_t quantize_price(double price, int64_t scale, int64_t &out_ticks) noexcept;
    static int32_t quantize_size(double size, int64_t scale, int64_t &out_ticks) noexcept;
    static const char *error_message(int32_t error_code) noexcept;

private:
    struct UndoEntry {
        uint8_t side;
        bool had_previous;
        int64_t price_ticks;
        int64_t old_size_ticks;
    };

    int32_t validate_header(const L2EventHeader &header) const noexcept;
    // Points `levels` at a best-first copy when a large event is not already in that order.
    int32_t validate_staged_levels(const L2LevelTicks *&levels, size_t num_levels) noexcept;
    int32_t fail_closed(int32_t error_code, L2EventMetrics *out_metrics) noexcept;
    void apply_single_delta(uint8_t side, int64_t price_ticks, int64_t size_ticks);
    void rollback_deltas() noexcept;
    void build_metrics(int32_t error_code, double ofi_l1, double multi_level_ofi, L2EventMetrics &out) const noexcept;
    void compute_ofi(bool is_new_epoch, double &out_ofi_l1, double &out_multi_level_ofi) const noexcept;
    void snapshot_prev_top_k();

    Config config_;

    // bids_ sorted ascending by price_ticks -> best bid is bids_.back() (O(1)).
    // asks_ sorted descending by price_ticks -> best ask is asks_.back() (O(1)).
    std::vector<BookLevelTicks> bids_;
    std::vector<BookLevelTicks> asks_;

    // Reusable scratch buffers to avoid hot-path allocations.
    std::vector<BookLevelTicks> scratch_bids_;
    std::vector<BookLevelTicks> scratch_asks_;
    std::vector<L2LevelTicks> staged_levels_;
    std::vector<L2LevelTicks> sorted_levels_;
    std::vector<UndoEntry> undo_log_;

    // Previous committed top-K levels for multi-level Cont-Kukanov-Stoikov OFI.
    std::vector<BookLevelTicks> prev_top_bids_;
    std::vector<BookLevelTicks> prev_top_asks_;

    bool in_event_ = false;
    L2EventHeader staged_header_{};
    int32_t staged_error_ = L2_OK;

    bool initialized_ = false;
    bool needs_resnapshot_ = false;
    bool has_last_timestamp_ = false;
    bool has_last_local_timestamp_ = false;
    int64_t last_timestamp_ = -1;
    int64_t last_local_timestamp_ = -1;
    int64_t last_sequence_ = -1;
    int64_t last_update_id_ = -1;
    int32_t segment_ = -1;

    int64_t events_applied_ = 0;
    int64_t events_rejected_ = 0;
    L2EventMetrics last_metrics_{};
};

}  // namespace lob_forge

#endif  // __cplusplus

#endif  // LOB_FORGE_L2_REPLAY_HPP

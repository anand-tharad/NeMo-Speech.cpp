// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include "pipeline.h"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <filesystem>
#include <functional>
#include <future>
#include <initializer_list>
#include <iostream>
#include <map>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <vector>

#include "itn_align.h"
#include "pnc_model.h"
#include "pnc_runner.h"
#include "runtime.h"

namespace nemo_speech::asr::postproc {
namespace {

// Keep one record per rewrite, including when the transcript contains newlines.
std::string
itn_log_value(const std::string& value) {
    constexpr char hex[] = "0123456789abcdef";
    std::string escaped = "\"";
    for (unsigned char c : value) {
        if (c == '"' || c == '\\') {
            escaped += '\\';
            escaped += static_cast<char>(c);
        } else if (c < 0x20 || c == 0x7f) {
            escaped += "\\u00";
            escaped += hex[c >> 4];
            escaped += hex[c & 0x0f];
        } else {
            escaped += static_cast<char>(c);
        }
    }
    return escaped + '"';
}

#ifdef NEMO_SPEECH_WITH_NORM
bool
has_runtime_fars(const std::filesystem::path& dir) {
    return std::filesystem::is_regular_file(dir / "tokenize_and_classify.far") &&
           std::filesystem::is_regular_file(dir / "verbalize.far");
}
#endif

std::string
normalize_language_code(const std::string& language_code) {
    std::string normalized;
    normalized.reserve(language_code.size());
    for (unsigned char c : language_code) {
        if (c == '_') {
            normalized.push_back('-');
        } else if (!std::isspace(c)) {
            normalized.push_back(static_cast<char>(std::tolower(c)));
        }
    }
    return normalized;
}

// Verbatim/no-punctuation rendering for enable_automatic_punctuation=false:
// lowercase and drop sentence punctuation, while keeping word characters,
// digits, apostrophes/hyphens, the profanity mask ('*'), other symbols, and
// non-ASCII (UTF-8) bytes. A no-op on already-plain CTC output; strips the
// casing + punctuation a self-punctuating model bakes in.
std::string
strip_formatting(const std::string& in) {
    static const std::string kDrop = ".,?!;:\"()[]{}";  // sentence punctuation
    std::string out;
    out.reserve(in.size());
    bool pending_space = false;
    for (unsigned char c : in) {
        if (c == ' ') {
            pending_space = !out.empty();  // collapse runs; suppress leading
            continue;
        }
        if (c < 0x80 && kDrop.find(static_cast<char>(c)) != std::string::npos)
            continue;  // drop punctuation
        const char ch =
            (c >= 'A' && c <= 'Z') ? static_cast<char>(c - 'A' + 'a') : static_cast<char>(c);
        if (pending_space) {
            out.push_back(' ');
            pending_space = false;
        }
        out.push_back(ch);
    }
    return out;
}

std::string
sanitize_punctuation_spacing(const std::string& in) {
    static const std::string kAttachLeft = ".,?!;:%)]}-";
    static const std::string kAttachRight = "([{-";
    std::string out;
    out.reserve(in.size());
    for (size_t i = 0; i < in.size(); ++i) {
        const unsigned char c = static_cast<unsigned char>(in[i]);
        if (c < 0x80 && kAttachLeft.find(static_cast<char>(c)) != std::string::npos) {
            while (!out.empty() && out.back() == ' ') out.pop_back();
        }
        out.push_back(static_cast<char>(c));
        if (c < 0x80 && kAttachRight.find(static_cast<char>(c)) != std::string::npos) {
            while (i + 1 < in.size() && in[i + 1] == ' ') ++i;
        }
    }
    return out;
}

}  // namespace

struct Postprocessor::ItnRegistry {
    explicit ItnRegistry(const std::string& configured_dir) {
        if (configured_dir.empty())
            return;
#ifdef NEMO_SPEECH_WITH_NORM
        std::error_code ec;
        const std::filesystem::path root = std::filesystem::canonical(configured_dir, ec);
        if (ec || !std::filesystem::is_directory(root))
            throw std::runtime_error("ITN: cannot resolve grammar directory: " + configured_dir);
        if (has_runtime_fars(root)) {
            fallback = std::make_unique<Itn>(root.string());
            return;
        }
        for (const auto& entry : std::filesystem::directory_iterator(root)) {
            if (!entry.is_directory() || !has_runtime_fars(entry.path()))
                continue;
            const std::string language = normalize_language_code(entry.path().filename().string());
            const auto [it, inserted] = grammar_dirs.emplace(language, entry.path().string());
            if (!inserted) {
                throw std::runtime_error(
                    "ITN: duplicate normalized language directory '" + language +
                    "': " + it->second + " and " + entry.path().string());
            }
        }
        if (grammar_dirs.empty()) {
            throw std::runtime_error(
                "ITN: no two-FAR grammar directories found under " + root.string());
        }
        GGMLF_LOG_INFO(
            "[itn] discovered %zu language grammar directories under %s\n", grammar_dirs.size(),
            root.string().c_str());
#else
        // Preserve the existing warning for a configured grammar in a build
        // without text-normalization support.
        fallback = std::make_unique<Itn>(configured_dir);
#endif
    }

    const Itn* select(const std::string& requested_language) const {
        if (fallback)
            return fallback.get();
        if (grammar_dirs.empty())
            return nullptr;

        const std::string language = normalize_language_code(requested_language);
        if (language == "auto")
            return nullptr;  // The recognizer replaces auto with its detected code.

        auto find_path = [&](const std::string& key) -> const std::string* {
            const auto it = grammar_dirs.find(key);
            return it == grammar_dirs.end() ? nullptr : &it->second;
        };
        const std::string* path = nullptr;
        if (!language.empty()) {
            path = find_path(language);
            if (!path) {
                const size_t separator = language.find('-');
                if (separator != std::string::npos)
                    path = find_path(language.substr(0, separator));
            }
        } else {
            path = find_path("en-us");
            if (!path)
                path = find_path("en");
            if (!path && grammar_dirs.size() == 1)
                path = &grammar_dirs.begin()->second;
        }
        if (!path)
            return nullptr;

        std::lock_guard<std::mutex> lock(mu);
        const auto found = loaded.find(*path);
        if (found != loaded.end())
            return found->second.get();
        auto normalizer = std::make_unique<Itn>(*path);
        const Itn* selected = normalizer.get();
        loaded.emplace(*path, std::move(normalizer));
        return selected;
    }

    std::unique_ptr<Itn> fallback;
    std::map<std::string, std::string> grammar_dirs;
    mutable std::mutex mu;
    mutable std::map<std::string, std::unique_ptr<Itn>> loaded;
};

class Postprocessor::Executor {
   public:
    Executor(int workers, int max_queue) : max_queue_(static_cast<size_t>(std::max(1, max_queue))) {
        workers = std::max(1, workers);
        threads_.reserve(static_cast<size_t>(workers));
        for (int i = 0; i < workers; ++i) threads_.emplace_back([this] { worker(); });
    }

    ~Executor() {
        {
            std::lock_guard<std::mutex> lock(mu_);
            stopping_ = true;
        }
        has_work_.notify_all();
        has_room_.notify_all();
        for (auto& thread : threads_) thread.join();
    }

    std::string run(std::function<std::string()> fn, double* queue_ms) {
        if (current_ == this)
            return fn();
        using Clock = std::chrono::steady_clock;
        const auto submitted = Clock::now();
        auto task = std::make_shared<std::packaged_task<std::string()>>(
            [fn = std::move(fn), submitted, queue_ms] {
                if (queue_ms) {
                    *queue_ms =
                        std::chrono::duration<double, std::milli>(Clock::now() - submitted).count();
                }
                return fn();
            });
        auto future = task->get_future();
        {
            std::unique_lock<std::mutex> lock(mu_);
            has_room_.wait(lock, [&] { return stopping_ || queue_.size() < max_queue_; });
            if (stopping_)
                throw std::runtime_error("postprocessing executor is stopping");
            queue_.emplace_back([task] { (*task)(); });
        }
        has_work_.notify_one();
        return future.get();
    }

   private:
    void worker() {
        current_ = this;
        for (;;) {
            std::function<void()> task;
            {
                std::unique_lock<std::mutex> lock(mu_);
                has_work_.wait(lock, [&] { return stopping_ || !queue_.empty(); });
                if (stopping_ && queue_.empty())
                    break;
                task = std::move(queue_.front());
                queue_.pop_front();
            }
            has_room_.notify_one();
            task();
        }
        current_ = nullptr;
    }

    static thread_local Executor* current_;
    size_t max_queue_;
    std::mutex mu_;
    std::condition_variable has_work_, has_room_;
    std::deque<std::function<void()>> queue_;
    std::vector<std::thread> threads_;
    bool stopping_ = false;
};

thread_local Postprocessor::Executor* Postprocessor::Executor::current_ = nullptr;

Postprocessor::Postprocessor(
    const PostprocConfig& cfg, ggml_runtime::BackendManager* bm, bool model_self_punctuates,
    const BatchingConfig& batching)
    : profanity_(cfg.profanity_list_path), itn_(std::make_unique<ItnRegistry>(cfg.itn_model_dir)) {
    if (!cfg.pnc_model_path.empty()) {
        if (model_self_punctuates) {
            std::cerr << "[pnc] WARNING: model emits its own punctuation/capitalization; "
                         "ignoring --pnc-model (the PnC BERT targets plain-text CTC models; "
                         "stacking it here would double/garble punctuation).\n";
        } else if (bm == nullptr) {
            std::cerr << "[pnc] WARNING: --pnc-model set but no backend; PnC disabled.\n";
        } else {
            pnc_model_ = std::make_unique<pnc::PncModel>(*bm, cfg.pnc_model_path, batching);
            pnc_runner_ = std::make_unique<pnc::PncRunner>(pnc_model_.get());
        }
    }
    executor_ = std::make_unique<Executor>(cfg.cpu_workers, cfg.max_queue_depth);
}

Postprocessor::~Postprocessor() = default;

BatchMetrics
Postprocessor::pnc_batch_metrics() const {
    return pnc_model_ ? pnc_model_->batch_metrics() : BatchMetrics{};
}

std::string
Postprocessor::apply(
    const std::string& transcript, const AsrRequestOptions& opts, std::vector<WordTiming>* words,
    const std::string& language_code, std::string* transcript_no_itn) const {
    static const bool t_log = std::getenv("NEMO_SPEECH_TIMING") != nullptr;
    const auto begin = std::chrono::steady_clock::now();
    double queue_ms = 0.0;
    auto text = executor_->run(
        [this, &transcript, &opts, words, &language_code, transcript_no_itn] {
            return apply_cpu(transcript, opts, words, language_code, transcript_no_itn);
        },
        &queue_ms);

    const auto pnc_begin = std::chrono::steady_clock::now();
    if (pnc_runner_ && opts.enable_automatic_punctuation)
        text = pnc_runner_->postprocess(text);
    const auto pnc_end = std::chrono::steady_clock::now();

    if (opts.preserve_model_formatting) {
        // the model's own formatting (Canary)
    } else if (opts.enable_automatic_punctuation) {
        text = sanitize_punctuation_spacing(text);
    } else {
        text = strip_formatting(text);
    }

    if (t_log) {
        const double total_ms =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - begin)
                .count();
        const double pnc_ms =
            std::chrono::duration<double, std::milli>(pnc_end - pnc_begin).count();
        std::fprintf(
            stderr, "[timing] postproc-dispatch queue=%.2f pnc=%.2f total=%.2f ms\n", queue_ms,
            pnc_ms, total_ms);
    }
    return text;
}

std::string
Postprocessor::apply_cpu(
    const std::string& transcript, const AsrRequestOptions& opts, std::vector<WordTiming>* words,
    const std::string& language_code, std::string* transcript_no_itn) const {
    std::string text = transcript;

    static const bool t_log = std::getenv("NEMO_SPEECH_TIMING") != nullptr;
    using _clk = std::chrono::steady_clock;
    const auto _t0 = _clk::now();

    // Ordering matches Riva: profanity, ITN, then PnC.
    if (opts.profanity_filter && profanity_.enabled()) {
        text = profanity_.mask(text);
        if (words) {
            for (auto& w : *words) w.word = profanity_.mask(w.word);
        }
    }
    if (transcript_no_itn)
        *transcript_no_itn = text;
    const auto _t1 = _clk::now();
    const Itn* normalizer = itn_->select(language_code);
    if (normalizer && normalizer->enabled() && !opts.verbatim_transcripts) {
        const auto rewrite_begin = _clk::now();
        std::string alignment;
        const std::string normalized =
            normalizer->normalize(text, words && !words->empty() ? &alignment : nullptr);
        const auto rewrite_end = _clk::now();
        if (words && !words->empty() && normalized != text)
            update_word_timings(*words, alignment);
        const auto alignment_end = _clk::now();
        static const bool log_itn = [] {
            const char* value = std::getenv("NEMO_SPEECH_LOG_ITN");
            return value && std::string(value) == "1";
        }();
        static const bool time_itn = [] {
            const char* value = std::getenv("NEMO_SPEECH_TIME_ITN");
            return value && std::string(value) == "1";
        }();
        const char* source = (log_itn || time_itn) ? std::getenv("NEMO_SPEECH_ITN_LOG_SOURCE") : nullptr;
        const auto timestamp_ms = (log_itn || time_itn)
            ? std::chrono::duration_cast<std::chrono::milliseconds>(
                  std::chrono::system_clock::now().time_since_epoch()).count()
            : 0;
        if (time_itn) {
            using Milliseconds = std::chrono::duration<double, std::milli>;
            std::fprintf(
                stderr,
                "{\"event\":\"asr_itn_timing\",\"timestamp_unix_ms\":%lld,"
                "\"request_id\":%s,\"source\":%s,\"language\":%s,"
                "\"input_bytes\":%zu,\"lookup_ms\":%.3f,\"rewrite_ms\":%.3f,"
                "\"word_remap_ms\":%.3f,\"itn_ms\":%.3f}\n",
                static_cast<long long>(timestamp_ms), itn_log_value(opts.request_id).c_str(),
                itn_log_value(source ? source : "").c_str(),
                itn_log_value(language_code).c_str(),
                text.size(), Milliseconds(rewrite_begin - _t1).count(),
                Milliseconds(rewrite_end - rewrite_begin).count(),
                Milliseconds(alignment_end - rewrite_end).count(),
                Milliseconds(alignment_end - _t1).count());
        }
        if (log_itn) {
            const auto record =
                "{\"event\":\"asr_itn\",\"timestamp_unix_ms\":" + std::to_string(timestamp_ms) +
                ",\"request_id\":" + itn_log_value(opts.request_id) +
                ",\"source\":" + itn_log_value(source ? source : "") +
                ",\"language\":" + itn_log_value(language_code) +
                ",\"transcript_no_itn\":" + itn_log_value(text) +
                ",\"transcript_itn\":" + itn_log_value(normalized) + "}\n";
            std::fputs(record.c_str(), stderr);
        }
        text = normalized;
    }
    const auto _t2 = _clk::now();
    if (t_log) {
        auto ms = [](auto a, auto b) {
            return std::chrono::duration<double, std::milli>(b - a).count();
        };
        std::fprintf(
            stderr, "[timing] postproc-cpu chars=%zu profanity=%.2f itn=%.2f ms\n", text.size(),
            ms(_t0, _t1), ms(_t1, _t2));
    }
    return text;
}

// ---------------------------------------------------------------- overlay ----

const Itn*
Postprocessor::itn_for(const AsrRequestOptions& opts, const std::string& language_code) const {
    if (opts.verbatim_transcripts || (opts.profanity_filter && profanity_.enabled()))
        return nullptr;
    const Itn* normalizer = itn_->select(language_code);
    return normalizer && normalizer->enabled() ? normalizer : nullptr;
}

std::string
Postprocessor::finish_after_itn(std::string text, const AsrRequestOptions& opts) const {
    if (pnc_runner_ && opts.enable_automatic_punctuation)
        text = pnc_runner_->postprocess(text);
    return opts.enable_automatic_punctuation ? sanitize_punctuation_spacing(text)
                                             : strip_formatting(text);
}

namespace {

constexpr size_t kUnstableTailWords = 2;  // never freeze the newest words

std::vector<std::string>
split_words(const std::string& text) {
    std::vector<std::string> out;
    size_t i = 0;
    while (i < text.size()) {
        while (i < text.size() && text[i] == ' ') ++i;
        size_t j = i;
        while (j < text.size() && text[j] != ' ') ++j;
        if (j > i)
            out.emplace_back(text, i, j - i);
        i = j;
    }
    return out;
}

std::string
join_words(const std::vector<std::string>& words, size_t begin, size_t end) {
    std::string out;
    for (size_t i = begin; i < end; ++i) {
        if (!out.empty())
            out += ' ';
        out += words[i];
    }
    return out;
}

std::string
join_parts(std::initializer_list<const std::string*> parts) {
    std::string out;
    for (const auto* part : parts) {
        if (part->empty())
            continue;
        if (!out.empty())
            out += ' ';
        out += *part;
    }
    return out;
}

std::vector<std::string>
split_tabs(const std::string& line) {
    std::vector<std::string> out(1);
    for (char c : line) {
        if (c == '\t')
            out.emplace_back();
        else
            out.back() += c;
    }
    return out;
}

// One grammar token from ShowLinks: how many input words it covers, and whether
// it is a plain word (one word in, the same word out).
struct LinkToken {
    size_t words = 0;
    bool plain = false;
};

struct RawToken {
    int id = 0;
    long first = -1;  // input offsets from the Token line (<first,last>)
    long last = -1;
};

// Covering of `spans` (each word's [start, end) offsets) by tokens in order; empty
// unless every word belongs to exactly one token and tokens cover whole words.
std::vector<LinkToken>
cover(const std::vector<RawToken>& tokens, const std::map<int, std::vector<std::string>>& written,
      const std::vector<std::pair<long, long>>& spans, const std::vector<std::string>& words) {
    std::vector<LinkToken> out;
    size_t next = 0;
    for (const auto& token : tokens) {
        if (token.first < 0)
            continue;  // no offsets: nothing to place
        size_t begin = next;
        while (next < spans.size() && spans[next].first <= token.last && token.first < spans[next].second)
            ++next;
        if (next == begin)
            continue;  // whitespace or punctuation token
        if (spans[begin].first < token.first && begin > 0 && token.first < spans[begin].second)
            return {};  // a token starting inside a word
        const auto it = written.find(token.id);
        const bool plain = next - begin == 1 && it != written.end() && it->second.size() == 1 &&
                           it->second.front() == words[begin];
        out.push_back({next - begin, plain});
    }
    if (next != spans.size())
        return {};
    return out;
}

// Tokens of `words`, in order. Offsets on the Token lines (inclusive) count an ASCII
// char as 1 and any other code point as 2; bytes and code points are fallbacks.
// Empty when no scheme covers every word exactly once.
std::vector<LinkToken>
parse_links(const std::string& links, const std::vector<std::string>& words) {
    std::vector<RawToken> tokens;
    std::map<int, std::vector<std::string>> written;
    size_t pos = 0;
    while (pos < links.size()) {
        size_t end = links.find('\n', pos);
        if (end == std::string::npos)
            end = links.size();
        std::string line = links.substr(pos, end - pos);
        pos = end + 1;
        if (!line.empty() && line.back() == '\r')
            line.pop_back();
        const auto f = split_tabs(line);
        try {
            if (line.rfind("Token:", 0) == 0 && f.size() >= 4) {
                RawToken token;
                token.id = std::stoi(f[1]);
                long values[2] = {-1, -1};
                int found = 0;
                for (size_t k = 0; k < f[3].size() && found < 2;) {
                    if (std::isdigit(static_cast<unsigned char>(f[3][k]))) {
                        size_t used = 0;
                        values[found++] = std::stol(f[3].substr(k), &used);
                        k += used;
                    } else {
                        ++k;
                    }
                }
                if (found == 2) {
                    token.first = values[0];
                    token.last = values[1];
                }
                tokens.push_back(token);
            } else if (line.rfind("Word:", 0) == 0 && f.size() >= 4) {
                written[std::stoi(f[3])].push_back(f[2]);
            }
        }
        catch (const std::exception&) {
            return {};
        }
    }
    std::vector<std::pair<long, long>> units, bytes, points;
    long unit = 0, byte = 0, point = 0;
    for (const auto& word : words) {
        long word_units = 0, word_points = 0;
        for (unsigned char c : word) {
            if ((c & 0xC0) == 0x80)
                continue;
            ++word_points;
            word_units += c < 0x80 ? 1 : 2;
        }
        units.emplace_back(unit, unit + word_units);
        bytes.emplace_back(byte, byte + static_cast<long>(word.size()));
        points.emplace_back(point, point + word_points);
        unit += word_units + 1;
        byte += static_cast<long>(word.size()) + 1;
        point += word_points + 1;
    }
    for (const auto* spans : {&units, &bytes, &points}) {
        auto out = cover(tokens, written, *spans, words);
        if (!out.empty())
            return out;
    }
    return {};
}

void
debug_links(const std::string& text, const std::string& links) {
    static const bool on = [] {
        const char* value = std::getenv("NEMO_SPEECH_ITN_DEBUG");
        return value && std::string(value) == "1";
    }();
    if (on) {
        std::fprintf(stderr, "{\"event\":\"asr_itn_links_unparsed\",\"text\":%s,\"links\":%s}\n",
                     itn_log_value(text).c_str(), itn_log_value(links).c_str());
    }
}

}  // namespace

bool
IncrementalItn::enabled() {
    static const bool on = [] {
        const char* value = std::getenv("NEMO_SPEECH_ITN_PARTIALS");
        return value && std::string(value) == "1";
    }();
    return on;
}

void
IncrementalItn::reset() {
    frozen_words_.clear();
    frozen_itn_.clear();
    prev_words_.clear();
    last_raw_.clear();
    last_display_.clear();
    partials_ = 0;
    partial_ms_ = 0.0;
}

std::string
IncrementalItn::partial(const Itn& itn, const std::string& raw) {
    if (raw == last_raw_)
        return last_display_;
    const auto begin = std::chrono::steady_clock::now();
    const auto words = split_words(raw);
    if (words.size() < frozen_words_.size() ||
        !std::equal(frozen_words_.begin(), frozen_words_.end(), words.begin())) {
        // ASR revised frozen text: start over from the beginning.
        frozen_words_.clear();
        frozen_itn_.clear();
    }
    size_t stable = 0;
    while (stable < words.size() && stable < prev_words_.size() && words[stable] == prev_words_[stable])
        ++stable;
    prev_words_ = words;

    const size_t frozen = frozen_words_.size();
    const size_t tail = words.size() - frozen;
    size_t cut = 0;               // tail words to freeze now
    size_t shown_end = tail;      // tail words shown written; the rest stays spoken
    bool parsed = false;
    if (tail > 0) {
        const std::vector<std::string> tail_words(words.begin() + frozen, words.end());
        const std::string tail_text = join_words(words, frozen, words.size());
        const std::string links = itn.alignment(tail_text);
        const auto tokens = parse_links(links, tail_words);
        parsed = !tokens.empty();
        if (!parsed)
            debug_links(tail_text, links);
        if (parsed) {
            // A grammar span stays spoken until a stable word follows it: a new last
            // word may be a fragment ("ट्वेंटी फाइ") that will still join the span.
            size_t end = 0;
            for (const auto& token : tokens) {
                const size_t start = end;
                end += token.words;
                if (!token.plain && frozen + end >= stable) {
                    shown_end = start;
                    break;
                }
            }
            const size_t eligible_end = std::min(stable, words.size() > kUnstableTailWords
                                                             ? words.size() - kUnstableTailWords
                                                             : size_t{0});
            const size_t limit = eligible_end > frozen ? eligible_end - frozen : 0;
            size_t boundary = 0;
            for (size_t i = 0; i + 1 < tokens.size(); ++i) {
                boundary += tokens[i].words;
                if (boundary > limit)
                    break;
                if (tokens[i].plain && tokens[i + 1].plain)
                    cut = boundary;
            }
        }
    }
    if (cut > 0) {
        const std::string span_itn = itn.normalize(join_words(words, frozen, frozen + cut));
        frozen_itn_ = join_parts({&frozen_itn_, &span_itn});
        frozen_words_.insert(frozen_words_.end(), words.begin() + frozen, words.begin() + frozen + cut);
    }
    const size_t from = frozen + cut;
    const size_t written_end = parsed ? frozen + shown_end : words.size();
    std::string written_tail;
    std::string spoken_tail;
    if (written_end > from) {
        written_tail = itn.normalize(join_words(words, from, written_end));
        spoken_tail = join_words(words, written_end, words.size());
    } else {
        spoken_tail = join_words(words, from, words.size());
    }
    last_display_ = join_parts({&frozen_itn_, &written_tail, &spoken_tail});
    last_raw_ = raw;
    ++partials_;
    partial_ms_ += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - begin).count();
    return last_display_;
}

std::string
IncrementalItn::final_text(const Itn& itn, const std::string& raw, const std::string& request_id) {
    const auto begin = std::chrono::steady_clock::now();
    const auto words = split_words(raw);
    if (words.size() < frozen_words_.size() ||
        !std::equal(frozen_words_.begin(), frozen_words_.end(), words.begin())) {
        frozen_words_.clear();
        frozen_itn_.clear();
    }
    const std::string rest = join_words(words, frozen_words_.size(), words.size());
    const std::string rest_itn = rest.empty() ? std::string() : itn.normalize(rest);
    const std::string out = join_parts({&frozen_itn_, &rest_itn});
    static const bool time_itn = [] {
        const char* value = std::getenv("NEMO_SPEECH_TIME_ITN");
        return value && std::string(value) == "1";
    }();
    if (time_itn) {
        const char* source = std::getenv("NEMO_SPEECH_ITN_LOG_SOURCE");
        std::fprintf(
            stderr,
            "{\"event\":\"asr_itn_incremental\",\"request_id\":%s,\"source\":%s,"
            "\"input_bytes\":%zu,\"converted_bytes\":%zu,\"frozen_words\":%zu,\"itn_ms\":%.3f,"
            "\"partials\":%d,\"partial_itn_ms\":%.3f}\n",
            itn_log_value(request_id).c_str(), itn_log_value(source ? source : "").c_str(),
            raw.size(), rest.size(), frozen_words_.size(),
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - begin).count(),
            partials_, partial_ms_);
    }
    reset();
    return out;
}

}  // namespace nemo_speech::asr::postproc

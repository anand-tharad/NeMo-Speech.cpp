// SPDX-License-Identifier: Apache-2.0
// ContextBiasingTree scoring, including boosting_min_depth.
#include <cmath>
#include <cstdio>
#include <cstdlib>

#include "context_biasing.h"

using nemo_speech::asr::ContextBiasingTree;

namespace {
int failures = 0;

void check(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++failures;
    }
}

float score(const ContextBiasingTree::StepBoost& sb, int token) {
    for (const auto& kv : sb.specials)
        if (kv.first == token)
            return kv.second;
    return sb.base;
}

bool near(float a, float b) { return std::fabs(a - b) < 1e-5f; }
}  // namespace

int main() {
    const int bare = 5;  // stands in for the bare word-start piece
    // Phrase A starts with the bare piece, phrase B with a real piece.
    const std::vector<std::vector<int>> phrases{{bare, 10, 11, 12}, {20, 21, 22}};
    const std::vector<float> scores{1.0f, 1.0f};

    ContextBiasingTree stock;
    stock.build(phrases, scores, 2.0f);
    const auto root = stock.step_boost(ContextBiasingTree::kRoot);
    check(near(score(root, bare), 1.0f), "stock: bare first piece boosted at root");
    check(near(score(root, 20), 1.0f), "stock: real first piece boosted at root");

    ContextBiasingTree md;
    md.build(phrases, scores, 2.0f, /*min_depth=*/1, bare);
    const auto r = md.step_boost(ContextBiasingTree::kRoot);
    check(near(score(r, bare), 0.0f), "min_depth 1: bare piece not boosted");
    check(near(score(r, 20), 0.0f), "min_depth 1: first real piece not boosted");
    int s = md.advance(ContextBiasingTree::kRoot, bare);
    check(near(score(md.step_boost(s), 10), 0.0f), "min_depth 1: first real piece after bare not boosted");
    s = md.advance(s, 10);
    check(near(score(md.step_boost(s), 11), 2.0f + std::log(2.0f)), "min_depth 1: second real piece boosted");
    int b = md.advance(ContextBiasingTree::kRoot, 20);
    check(near(score(md.step_boost(b), 21), 2.0f + std::log(2.0f)), "min_depth 1: B second piece boosted");
    // Abandoning a partial match nets to zero: after bare,10,11 an off-trie token returns the banked score.
    s = md.advance(s, 11);
    const float banked = 2.0f + std::log(2.0f);
    check(near(md.step_boost(s).base, -banked), "min_depth 1: abandoning undoes the partial boost");

    ContextBiasingTree md2;
    md2.build(phrases, scores, 2.0f, /*min_depth=*/2, bare);
    int t = md2.advance(md2.advance(ContextBiasingTree::kRoot, bare), 10);
    check(near(score(md2.step_boost(t), 11), 0.0f), "min_depth 2: second real piece not boosted");
    t = md2.advance(t, 11);
    check(near(score(md2.step_boost(t), 12), 2.0f + std::log(3.0f)), "min_depth 2: third real piece boosted");

    if (failures)
        return EXIT_FAILURE;
    std::printf("context_biasing: all checks passed\n");
    return EXIT_SUCCESS;
}

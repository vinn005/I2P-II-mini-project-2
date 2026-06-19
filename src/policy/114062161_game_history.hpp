#pragma once
#include <cstdint>
#include <vector>

/* Game-agnostic position history tracking.
 * Recording is game-agnostic (push/pop hash counts).
 * Utilization is game-specific (state reads history for eval/repetition). */
struct GameHistory {
    // Optimization: using vector for better NPS performance
    std::vector<uint64_t> hashes;

    // Reserve memory during initialization to decrease RAM usage
    GameHistory() { hashes.reserve(256); }

    void push(uint64_t hash) { hashes.push_back(hash); }

    void pop(uint64_t hash) { 
        (void)hash;
        if (!hashes.empty()) hashes.pop_back();
    }

    int count(uint64_t hash) const {
        int c = 0;
        for (uint64_t h : hashes) {
            if (h == hash) c++;
        }
        return c;
    }

    bool is_repetition(uint64_t hash, int limit = 4) const {
        return count(hash) >= limit;
    }

    void clear() { hashes.clear(); }
};

#include "scheduler_host.hpp"
#include <algorithm>
#include <array>
#include <cassert>
#include <iostream>
#include <map>
#include <numeric>
#include <vector>

using namespace megamok::sched;
struct Task
{
    uint32_t g, q, c;
    BwdTile  t;
};
uint64_t cases = 0, tiles = 0, empty_cases = 0, multi_cases = 0, empty_cta_passes = 0;

template<int BM, int H, int I, int LE, int EPW, int SMS, int CAP>
void check(const std::array<int, LE>& rows, uint32_t shared, bool emit)
{
    using S = MoEBackwardScheduler<BM, H, I, LE, EPW, SMS, CAP>;
    S              plan(rows.data(), shared, CAP);
    uint32_t       first[LE + 1];
    const uint32_t np         = plan.plan_passes(first);
    const uint32_t total_rows = std::accumulate(rows.begin(), rows.end(), 0u);
    assert(np >= 1 && np <= LE);
    assert((np > 1) == (total_rows > CAP));
    std::vector<Task> ts;
    std::vector<int>  done(np, 0);
    for (int b = 0; b < SMS; ++b)
    {
        blockIdx.x = b;
        S        s(rows.data(), shared, CAP);
        uint32_t index = 0, pass_tiles = 0;
        s.for_each_tile([&](const BwdTile& t) {
            ++pass_tiles;
            if (b%2 == 0) ts.push_back(Task{uint32_t(b/2) + index * (SMS/2), s.current_pass, uint32_t(b/2), t});
            ++index; }, [&](uint32_t q) {
            ++done[q];
            if (!pass_tiles) ++empty_cta_passes;
            pass_tiles = 0; });
    }
    for (auto d : done)
        assert(d == SMS);
    std::sort(ts.begin(), ts.end(), [](auto& a, auto& b) { return a.g < b.g; });
    using Key = std::pair<uint32_t, uint32_t>;
    std::map<Key, std::vector<uint32_t>> replay, b1, b2;
    std::map<Key, uint32_t>              need_b1, need_replay;
    for (uint32_t j = 0; j < ts.size(); ++j)
    {
        const auto& task = ts[j];
        const auto& t    = task.t;
        assert(task.g == j);
        assert(t.num_rows > 0 && t.num_rows % 256 == 0);
        const bool sh = t.expert == LE;
        assert(!sh || (task.q == 0 && t.row_begin == CAP && t.num_rows == shared));
        assert(sh || t.row_begin + t.num_rows <= CAP);
        const Key key{task.q, (t.row_begin + t.n_block * BM) / BM};
        switch (t.phase)
        {
        case BwdPhase::L1Replay:
            assert(task.q > 0 && !sh);
            replay[key].push_back(j);
            break;
        case BwdPhase::DgradDown:
            b1[key].push_back(j);
            break;
        case BwdPhase::DgradUp:
            b2[key].push_back(j);
            break;
        default:
            break;
        }
    }
    auto require = [&](const auto& producers, Key key, uint32_t target, uint32_t consumer) {
        auto it = producers.find(key);
        assert(it != producers.end());
        assert(2 * it->second.size() == target);   // each cluster has two publishing CTAs
        assert(it->second.back() < consumer);      // every wait points to an earlier global tile
    };
    for (const auto& task : ts)
    {
        const auto& t  = task.t;
        const bool  sh = t.expert == LE;
        const Key   key{task.q, (t.row_begin + t.n_block * BM) / BM};
        if (t.phase == BwdPhase::DgradDown && task.q > 0 && !sh)
            require(replay, key, 2 * I / 128, task.g);
        if (t.phase == BwdPhase::DgradUp)
            require(b1, key, I / 128, task.g);
        if (t.phase == BwdPhase::WgradUp || t.phase == BwdPhase::WgradDown)
            for (uint32_t b = t.row_begin / BM; b < (t.row_begin + t.num_rows) / BM; ++b)
                require(b1, {task.q, b}, I / 128, task.g);
    }
    for (const auto& [k, v] : b1)
        assert(2 * v.size() == I / 128);
    for (const auto& [k, v] : b2)
        assert(2 * v.size() == H / 128);
    for (const auto& [k, v] : replay)
        assert(2 * v.size() == 2 * I / 128);
    ++cases;
    tiles += ts.size();
    empty_cases += total_rows == 0;
    multi_cases += np > 1;
    if (emit)
    {
        std::cout << "{\"bm\":" << BM << ",\"h\":" << H << ",\"i\":" << I << ",\"sms\":" << SMS << ",\"cap\":" << CAP
                  << ",\"shared\":" << shared << ",\"np\":" << np << ",\"rows\":[";
        for (int e = 0; e < LE; ++e)
            std::cout << (e ? "," : "") << rows[e];
        std::cout << "],\"tasks\":[";
        for (uint32_t j = 0; j < ts.size(); ++j)
        {
            const auto& a = ts[j];
            const auto& t = a.t;
            std::cout << (j ? "," : "") << "[" << a.g << "," << a.q << "," << a.c << "," << int(t.phase) << "," << t.expert << "," << t.row_begin
                      << "," << t.num_rows << "," << t.n_block << "," << t.m_pair << "]";
        }
        std::cout << "]}\n";
    }
}

template<int BM, int H, int I, int LE, int EPW, int SMS, int CAP>
void enumerate(bool emit)
{
    uint32_t count = 1;
    for (int e = 0; e < LE; ++e)
        count *= 3;
    for (uint32_t v = 0; v < count; ++v)
    {
        std::array<int, LE> rows{};
        auto                x = v;
        for (int e = 0; e < LE; ++e)
        {
            rows[e] = (x % 3) * (CAP / 2);
            x /= 3;
        }
        // Emit representative sparse and pass-boundary cases, while checking all row vectors.
        bool selected = emit && (v == 0 || v == 1 || v == 2 || v == count - 1 || v == count / 3 || v == count / 2 || v == count - 3);
        for (uint32_t shared : {0u, 512u})
            check<BM, H, I, LE, EPW, SMS, CAP>(rows, shared, selected);
    }
}

int main(int argc, char**)
{
    bool emit = argc > 1;
    enumerate<32, 256, 256, 4, 1, 2, 512>(emit);
    enumerate<64, 256, 256, 4, 2, 8, 512>(emit);
    enumerate<128, 256, 256, 4, 1, 2, 512>(emit);
    enumerate<128, 2048, 512, 4, 4, 148, 1024>(emit);
    enumerate<256, 256, 256, 4, 1, 4, 512>(emit);
    enumerate<256, 2048, 512, 4, 2, 8, 1024>(emit);
    enumerate<256, 2048, 512, 4, 4, 148, 512>(emit);
    enumerate<128, 2048, 512, 8, 1, 8, 512>(emit);
    enumerate<256, 2048, 512, 8, 2, 148, 1024>(emit);
    enumerate<256, 2048, 512, 8, 8, 4, 512>(emit);
    std::cerr << "cases=" << cases << " tiles=" << tiles << " empty_cases=" << empty_cases
              << " multi_pass_cases=" << multi_cases << " empty_cta_passes=" << empty_cta_passes << "\n";
}

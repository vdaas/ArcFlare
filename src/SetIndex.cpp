// RED stub: every entry point throws. Replaced by the real implementation in the next commit.
#include "arcflare/SetIndex.hpp"

#include <stdexcept>

namespace ArcFlare {

[[noreturn]] static void nyi() { throw std::logic_error("SetIndex: not implemented"); }

uint32_t setIntersectScalar(const uint32_t*, uint32_t, const uint32_t*, uint32_t) { nyi(); }
uint32_t setIntersect(const uint32_t*, uint32_t, const uint32_t*, uint32_t) { nyi(); }
float setJaccardDist(const uint32_t*, uint32_t, const uint32_t*, uint32_t) { nyi(); }
const char* setKernelName() { return "none"; }
void minhashSigScalar(const uint32_t*, uint32_t, uint32_t, uint64_t, uint64_t*) { nyi(); }
void minhashSig(const uint32_t*, uint32_t, uint32_t, uint64_t, uint64_t*) { nyi(); }
uint32_t sigHamming(const uint64_t*, const uint64_t*, uint32_t) { nyi(); }

struct SetIndex::Impl {};
SetIndex::SetIndex(const SetIndexParams&) : impl_(new Impl) {}
SetIndex::~SetIndex() = default;
SetIndex::SetIndex(SetIndex&&) noexcept = default;
SetIndex& SetIndex::operator=(SetIndex&&) noexcept = default;
void SetIndex::build(const uint64_t*, const uint32_t*, uint32_t, int) { nyi(); }
uint32_t SetIndex::search(const uint32_t*, uint32_t, uint32_t, const SetSearchParams&,
                          uint32_t*, float*) const { nyi(); }
void SetIndex::save(const std::string&) const { nyi(); }
void SetIndex::load(const std::string&) { nyi(); }
uint32_t SetIndex::size() const { nyi(); }

}  // namespace ArcFlare

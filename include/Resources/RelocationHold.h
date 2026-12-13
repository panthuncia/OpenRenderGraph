#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>

namespace org {
class Resource;
}

namespace org::relocation {

// What a hold is for. A report prints it.
enum class HoldReason : uint8_t {
    Upload,        // An upload staged or queued, and not yet in its queue.
    OutsideWork,   // Work recorded outside the graphs (ExternalClient::Record) and not yet submitted.
    NativeHandle,  // Somebody uses the resource's native handle, device address or descriptor without following its moves.
    Count
};
const char* HoldReasonName(HoldReason value) noexcept;

// Keeps a resource where it is: no commit moves or replaces it while a hold on it lives. Any thread.
//
// ORG takes its own holds for uploads and for work recorded outside the graphs. Take one yourself only to use a resource's native
// handle or address outside ORG, and take it before you read them:
//   relocation::Hold hold(buffer, relocation::HoldReason::NativeHandle);
//   if (!hold.Ready()) return;  // a commit was moving it already: try again later
//   Use(buffer->GetAPIResource());
// To keep a resource in place for good, pin it instead (BackedResource::SetRelocationClass).
class Hold {
public:
    Hold() = default;
    Hold(std::shared_ptr<Resource> resource, HoldReason reason) noexcept;
    Hold(Hold&& other) noexcept;
    Hold& operator=(Hold&& other) noexcept;
    Hold(const Hold&) = delete;
    Hold& operator=(const Hold&) = delete;
    ~Hold();
    void Reset() noexcept;
    explicit operator bool() const noexcept { return m_resource != nullptr; }
    // False while a commit that had the resource before this hold is still moving it: its native resource may change any moment. Always
    // true on the thread that runs the commits. A holder elsewhere comes back later. It may wait (Resource::WaitWhileRelocating) only
    // on a thread that the commits' thread never waits for.
    bool Ready() const noexcept;

private:
    std::shared_ptr<Resource> m_resource;
    HoldReason m_reason = HoldReason::Upload;
};

} // namespace org::relocation

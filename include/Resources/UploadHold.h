#pragma once

#include <memory>

namespace org {
class Resource;
}

namespace org::relocation {

// An upload's hold on a resource (Resource::AddUploadHold): the resource does not move while it lives. The copy-queue uploader
// takes one when a copy is queued and drops it when the copy's batch finishes (relocation-design.md 4.2, finding 4). Any thread.
class UploadHold {
public:
    UploadHold() = default;
    explicit UploadHold(std::shared_ptr<Resource> resource) noexcept;
    UploadHold(UploadHold&& other) noexcept;
    UploadHold& operator=(UploadHold&& other) noexcept;
    UploadHold(const UploadHold&) = delete;
    UploadHold& operator=(const UploadHold&) = delete;
    ~UploadHold();
    void Reset() noexcept;
    explicit operator bool() const noexcept { return m_resource != nullptr; }

private:
    std::shared_ptr<Resource> m_resource;
};

} // namespace org::relocation

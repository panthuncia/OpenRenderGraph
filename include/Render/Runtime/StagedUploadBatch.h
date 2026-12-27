#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <string_view>
#include <vector>

#include <rhi.h>
#include <rhi_helpers.h>

#include "Render/Runtime/UploadTypes.h"
#include "Resources/RelocationHold.h"

namespace org {
class Buffer;
}

namespace org::runtime {

// What a staged upload writes into, when that is more than the buffer: a range that others in the buffer have neighbours of. The
// batch keeps it from Stage on, so the bytes can't be given to somebody else while the copy is still to come.
class StagedOwner {
public:
    virtual ~StagedOwner() = default;
    // The copy was submitted, and the GPU is past everything that was submitted with it. Not called for a batch that was dropped.
    virtual void Copied() const noexcept = 0;
};
using StagedOwners = std::vector<std::shared_ptr<const StagedOwner>>;

// Buffer uploads staged away from the upload service's owner thread. A producer that builds an upload payload on a
// worker writes it straight into upload memory here. Later, the owner queues the whole batch with
// IUploadService::SubmitStagedUploads. The owner copies nothing. It only records the copies. A batch that is never
// submitted is simply dropped.
//
// A batch belongs to one producer at a time. The service holds a submitted batch until the GPU is done with its
// frame slot. A producer that keeps batches to reuse their memory resets a batch only when it holds the last
// reference (use_count() == 1).
class StagedUploadBatch {
public:
    struct Entry {
        UploadTarget target;
        size_t dstOffset = 0;
        size_t size = 0;
        std::shared_ptr<Buffer> page;
        size_t pageOffset = 0;
        bool owned = false;  // an owner was given: the target is forgotten once the copies are recorded
    };

    // A texture's contents, for a texture no queue has used yet. Its copies leave it in the Common layout. The host that
    // records them first seeds its state ledger with Common for the texture (GraphHost), so the texture's first execution
    // starts from the state the copies leave.
    struct TextureCopy {
        uint32_t mip = 0, slice = 0, z = 0;
        rhi::CopyableFootprint footprint{};  // offset is in the page
    };
    struct TextureEntry {
        UploadTarget target;
        std::shared_ptr<Buffer> page;
        uint32_t mips = 1, layers = 1;  // the subresources the copies' barriers cover
        std::vector<TextureCopy> copies;
    };

    // A pool drops a free batch whose last payload was larger, rather than keep it with all its pages.
    static constexpr size_t kMaxReusedBytes = size_t{32} << 20;

    // pageSize: the size of each upload page the batch allocates (a larger entry gets a page of its own).
    static std::shared_ptr<StagedUploadBatch> Create(size_t pageSize = size_t{4} << 20);
    ~StagedUploadBatch();
    StagedUploadBatch(const StagedUploadBatch&) = delete;
    StagedUploadBatch& operator=(const StagedUploadBatch&) = delete;

    // Returns staging for `size` bytes that the owner will copy to `target` at `dstOffset`. It is persistently mapped,
    // write-combined upload memory. Write it, but never read it back.
    std::byte* Stage(UploadTarget target, size_t dstOffset, size_t size);
    std::byte* Stage(UploadTarget target, size_t dstOffset, const void* data, size_t size);
    // Stages `size` bytes and zeros up to `paddedSize`, so that neighbours in the target are neighbours here too and become one copy.
    // Every call keeps its owner, also when its bytes join the entry before.
    void StageOwned(UploadTarget target, size_t dstOffset, const void* data, size_t size, size_t paddedSize,
        std::shared_ptr<const StagedOwner> owner);
    // Stages every given subresource of a fresh texture (see TextureEntry). The arguments are those of
    // rhi::helpers::PlanTextureUploadSubresources. False when the format has no copy layout or nothing was given.
    bool StageTexture(UploadTarget target, rhi::Format format, uint32_t width, uint32_t height, uint32_t depthOrLayers, uint32_t mips,
        uint32_t arraySize, std::span<const rhi::helpers::SubresourceData> subresources);
    // Forgets the entries, for the next payload. It keeps as many pages as the most that one of its last kKeptPayloads payloads
    // filled, and lets go of the rest: a load's burst fills many pages, and a batch kept for reuse would hold them through the play
    // that follows, where a payload fills one or two.
    void Reset();
    // For a free batch that a producer passes over: only the producer holds it, so the GPU is past its copies. Forgets the payload, so
    // that the batch keeps no buffer or texture alive that its owners have left. Also lets go of every page once no reset of any batch
    // picked this one for its last kIdleResets resets: only a burst needed it. The batch stays usable, after a Reset.
    void TrimIdle() noexcept;
    // Lets the targets move again (relocation::Hold). A staged target may not be replaced before its bytes are copied: they would go to
    // the resource its users have left. Called once the copies are recorded: from then on the list they are in orders the move
    // behind them. RecordCopies does it for batches it records whole.
    // The owners that are still here are retired (RetireOwners), and their entries' targets forgotten: a batch that waits to be used
    // again must not keep a buffer alive that its owners have left.
    void ReleaseTargets() noexcept;
    // Takes the batches' owners, for a recorder that knows later than at the recording whether the copies were submitted. It gives
    // them to RetireOwners then, or drops them.
    static StagedOwners TakeOwners(std::span<const std::shared_ptr<StagedUploadBatch>> batches);
    // The copies are on their way to the GPU: once it is past them, each owner's Copied is called and the owner let go.
    static void RetireOwners(StagedOwners&& owners);

    const std::vector<Entry>& Entries() const noexcept { return m_entries; }
    const std::vector<TextureEntry>& Textures() const noexcept { return m_textures; }
    bool Empty() const noexcept { return m_entries.empty() && m_textures.empty(); }
    size_t Bytes() const noexcept { return m_bytes; }
    // The mapped pages it keeps for reuse, and their capacity: what a pool of batches holds between payloads.
    size_t PageCount() const noexcept { return m_pages.size(); }
    size_t PageBytes() const noexcept {
        size_t bytes = 0;
        for (const auto& page : m_pages) bytes += page.capacity;
        return bytes;
    }

    // Records the copies of a_batches into a_list, in order. A copy that overlaps an earlier copy gets a barrier before
    // it. There are none in steady state. Every target must be a pointer target with a backing. A copy past the end of a
    // buffer's backing is logged under a_owner. Returns the number of copies recorded.
    // Texture entries follow the buffer copies: every texture goes from Undefined to CopyDest, takes its copies, and goes on to
    // Common.
    // a_include is optional. When given, only the entries whose destination backing it accepts are recorded, in their
    // original order. Use it to split the batches' copies between lists by destination, and call ReleaseTargets after the last one.
    // Batches with textures cannot be split.
    static size_t RecordCopies(rhi::CommandList& a_list, std::span<const std::shared_ptr<StagedUploadBatch>> a_batches, std::string_view a_owner,
        const std::function<bool(rhi::ResourceHandle)>& a_include = {});
    // Appends each entry's destination backing, one per entry in recording order. The backing is the target's buffer as
    // it is now. Returns false when a target is not a pointer target with a backing, or a batch holds a texture. Then nothing
    // is known about where the batches write, and the copies go on one list.
    static bool AppendDestinations(std::span<const std::shared_ptr<StagedUploadBatch>> a_batches, std::vector<rhi::ResourceHandle>& a_out);

private:
    explicit StagedUploadBatch(size_t pageSize) : m_pageSize(pageSize) {}
    static constexpr size_t kKeptPayloads = 16;
    static constexpr uint64_t kIdleResets = 4096;
    struct Page {
        std::shared_ptr<Buffer> buffer;
        std::byte* mapped = nullptr;
        size_t capacity = 0;
        size_t used = 0;
    };
    // `size` bytes at an `alignment` multiple in a page, and the page.
    std::byte* Allocate(size_t size, size_t alignment, std::shared_ptr<Buffer>& outPage, size_t& outOffset);
    // Clears the entries and what they hold. The pages stay, with their use counts, which the next Reset reads.
    void ForgetPayload() noexcept;
    // Unmaps and lets go of the pages from `kept` on. Copies already recorded keep their own references to the buffers.
    void ReleasePagesFrom(size_t kept) noexcept;
    std::vector<Page> m_pages;
    uint32_t m_recentPages[kKeptPayloads] = {};  // the pages each of the last payloads filled, oldest overwritten
    size_t m_recentAt = 0;
    uint64_t m_lastReset = 0;  // s_resets at this batch's last reset
    size_t m_current = 0;
    std::vector<Entry> m_entries;
    std::vector<TextureEntry> m_textures;
    std::vector<relocation::Hold> m_holds;  // one per run of entries with one target
    void HoldTarget(const UploadTarget& target);
    std::byte* Add(UploadTarget target, size_t dstOffset, size_t size, bool owned);
    StagedOwners m_owners;
    bool m_owned = false;  // an entry has an owner, here or taken
    size_t m_bytes = 0;
    size_t m_pageSize;
};

} // namespace org::runtime

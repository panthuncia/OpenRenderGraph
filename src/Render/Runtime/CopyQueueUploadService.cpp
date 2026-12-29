#include "Render/Runtime/CopyQueueUploadService.h"

#include <algorithm>
#include <atomic>
#include <cstring>
#include <format>
#include <map>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>

#include <rhi_helpers.h>
#include <spdlog/spdlog.h>
#include <BasicTelemetry/Telemetry.h>
#include <BasicTelemetry/Tracy.h>

#include "OpenRenderGraph/DeviceMemory.h"
#include "OpenRenderGraph/Runtime.h"
#include "Resources/PixelBuffer.h"
#include "Resources/Relocation.h"
#include "Resources/Resource.h"
#include "Resources/ResourceStateTracker.h"
#include "OpenRenderGraph/ThreadIdentity.h"
#include "Render/Validation/Memcheck.h"
#include "Render/Capture/Journal.h"

namespace org::runtime {

namespace {
	constexpr size_t kRegionAlignment = 16;

	// The byte ranges of one buffer a batch writes: begin to end, disjoint, neighbours joined.
	class WrittenRanges {
	public:
		bool Overlaps(size_t begin, size_t end) const {
			const auto after = m_ranges.lower_bound(end);
			return after != m_ranges.begin() && std::prev(after)->second > begin;
		}
		void Add(size_t begin, size_t end) {
			const auto after = m_ranges.upper_bound(begin);
			if (after != m_ranges.begin() && std::prev(after)->second >= begin) {
				auto& last = std::prev(after)->second;
				last = (std::max)(last, end);
			} else {
				m_ranges.emplace_hint(after, begin, end);
			}
		}

	private:
		std::map<size_t, size_t> m_ranges;
	};

	size_t AlignUp(size_t value, size_t alignment) noexcept {
		return (value + alignment - 1) & ~(alignment - 1);
	}

	// The zeroed buffer texture fills read. A band of rows of one subresource must fit in it.
	constexpr uint64_t kZeroSourceBytes = uint64_t{ 4 } << 20;

	bool IsDepthFormat(rhi::Format format) noexcept {
		switch (format) {
		case rhi::Format::D32_Float:
		case rhi::Format::D24_UNorm_S8_UInt:
		case rhi::Format::D32_Float_S8X24_UInt:
		case rhi::Format::D16_UNorm:
			return true;
		default:
			return false;
		}
	}

	// Whether `texture` may be zero-filled on the copy queue. Its RHI description answers when it has one. A PixelBuffer of
	// a kind that has none (a 3D texture) answers from its own description.
	bool ZeroFillable(const Resource& texture) {
		rhi::ResourceDesc desc{};
		if (texture.TryGetRHIResourceDesc(desc)) {
			return desc.type != rhi::ResourceType::Buffer && desc.queueSharing == rhi::QueueSharing::Concurrent &&
				desc.texture.sampleCount <= 1 && !IsDepthFormat(desc.texture.format) &&
				(desc.resourceFlags & rhi::RF_AllowDepthStencil) == 0;
		}
		const auto* pixels = dynamic_cast<const PixelBuffer*>(&texture);
		if (!pixels) return false;
		const auto& description = pixels->GetDescription();
		return description.queueSharing == rhi::QueueSharing::Concurrent && description.sampleCount <= 1 && !description.hasDSV &&
			!IsDepthFormat(description.format);
	}

	// The copies that zero one subresource from the zero source, in bands that each fit in it. A band's rows are a multiple of
	// four, so a block-compressed texture is copied in whole blocks.
	bool AppendZeroCopies(std::vector<rhi::BufferTextureCopyFootprint>& out, rhi::ResourceHandle zero,
		uint32_t mip, uint32_t slice, const rhi::CopyableFootprint& footprint, uint64_t zeroBytes) {
		if (!footprint.rowPitch || !footprint.width || !footprint.height || !footprint.depth) return false;
		rhi::BufferTextureCopyFootprint copy{};
		copy.buffer = zero;
		copy.mip = mip;
		copy.arraySlice = slice;
		copy.footprint = { 0, footprint.rowPitch, footprint.width, footprint.height, 1 };
		// Bytes are counted as rowPitch per texel row, which is more than a block-compressed row needs.
		const uint64_t sliceBytes = uint64_t{ footprint.rowPitch } * footprint.height;
		if (sliceBytes <= zeroBytes) {
			const uint32_t perCopy = static_cast<uint32_t>((std::min<uint64_t>)(footprint.depth, zeroBytes / sliceBytes));
			for (uint32_t z = 0; z < footprint.depth; z += perCopy) {
				copy.z = z;
				copy.footprint.depth = (std::min)(perCopy, footprint.depth - z);
				out.push_back(copy);
			}
			return true;
		}
		const uint32_t band = static_cast<uint32_t>((zeroBytes / footprint.rowPitch) & ~uint64_t{ 3 });
		if (band == 0) return false;
		for (uint32_t z = 0; z < footprint.depth; ++z) {
			for (uint32_t y = 0; y < footprint.height; y += band) {
				copy.z = z;
				copy.y = y;
				copy.footprint.height = (std::min)(band, footprint.height - y);
				out.push_back(copy);
			}
		}
		return true;
	}
}

CopyQueueUploadService::CopyQueueUploadService() = default;

CopyQueueUploadService::~CopyQueueUploadService() {
	Cleanup();
	// A producer may have put a page back after an earlier Cleanup.
	for (auto& slot : m_openPages) TakeOpenPage(slot);
	std::lock_guard lock(m_wakeHandle->mutex);
	m_wakeHandle->service = nullptr;
}

bool CopyQueueUploadService::AnyWatched() const {
	for (const auto& batch : m_inFlight)
		for (const auto& copy : batch.copies)
			if (copy.ticket && copy.ticket->Watched()) return true;
	return false;
}

void CopyQueueUploadService::Initialize(rhi::Device device, rhi::Queue copyQueue, Config config) {
	if (m_initialized.load(std::memory_order_acquire)) return;
	if (!device || !copyQueue) {
		spdlog::error("CopyQueueUploadService: cannot initialize without a device and a copy queue");
		return;
	}
	m_device = device;
	m_copyQueue = copyQueue;
	m_config = std::move(config);
	m_config.pageBytes = (std::max)(m_config.pageBytes, size_t{ 64 } * 1024);
	m_config.maxInFlightBatches = (std::max)(m_config.maxInFlightBatches, size_t{ 1 });
	m_config.maxBatchCopies = (std::max)(m_config.maxBatchCopies, size_t{ 1 });

	m_timeline = std::make_shared<rhi::TimelinePtr>();
	if (rhi::Failed(m_device.CreateTimeline(*m_timeline, 0, m_config.debugName.c_str())) || !*m_timeline) {
		m_timeline.reset();
		spdlog::error("CopyQueueUploadService '{}': timeline creation failed", m_config.debugName);
		return;
	}
	m_nextTimelineValue.store(0, std::memory_order_release);
	m_lastSubmittedValue.store(0, std::memory_order_release);

	m_inFlightCount.store(0, std::memory_order_release);
	{
		std::lock_guard lock(m_statsMutex);
		m_stats = {};
	}

	// Made once and kept until the service goes: a producer that passed Initialized() may still wake it after a Cleanup.
	if (!m_wake && rhi::Failed(m_device.CreateCompletionWait(m_wake))) {
		m_timeline.reset();
		spdlog::error("CopyQueueUploadService '{}': completion wait creation failed", m_config.debugName);
		return;
	}
	{
		std::lock_guard lock(m_wakeHandle->mutex);
		m_wakeHandle->service = this;
	}

	m_initialized.store(true, std::memory_order_release);
	m_submitter = std::jthread([this](std::stop_token stopToken) { SubmitterMain(stopToken); });
}

// ---------------------------------------------------------------------------
// Pages

std::shared_ptr<CopyQueueUploadService::StagingPage> CopyQueueUploadService::CreatePage(size_t capacity, bool dedicated) {
	auto page = std::make_shared<StagingPage>();
	page->capacity = capacity;
	page->dedicated = dedicated;
	page->index = m_nextPageIndex.fetch_add(1, std::memory_order_relaxed);
	auto desc = rhi::helpers::ResourceDesc::Buffer(rhi::ContentLifetime::Transient, capacity, rhi::HeapType::Upload, {}, m_config.debugName.c_str());
	desc.queueSharing = rhi::QueueSharing::Concurrent;
	if (rhi::Failed(memory::CreateCommittedResource(m_device, desc, page->buffer)) || !page->buffer) {
		spdlog::error("CopyQueueUploadService '{}': upload page creation failed bytes={}", m_config.debugName, capacity);
		return {};
	}
	{
		std::lock_guard lock(m_pageMutex);
		m_allPages.push_back(page);
	}
	m_livePages.fetch_add(1, std::memory_order_acq_rel);
	{
		std::lock_guard lock(m_statsMutex);
		++m_stats.pagesCreated;
	}
	basic_telemetry::AddCounter("ORG.Upload.Worker.PagesCreated");
	basic_telemetry::AddCounter("ORG.Upload.Worker.PageBytesCreated", static_cast<std::int64_t>(capacity));
	return page;
}

std::shared_ptr<CopyQueueUploadService::StagingPage> CopyQueueUploadService::AcquirePage() {
	bool held = false;
	{
		std::lock_guard lock(m_pageMutex);
		if (!m_freePages.empty()) {
			auto page = std::move(m_freePages.back());
			m_freePages.pop_back();
			return page;
		}
		held = !m_closedPages.empty();
	}
	// Pages a batch in flight holds come back only when the submitter completes it: it waits on the GPU for them from now on.
	if (held && !m_pageWanted.exchange(true, std::memory_order_acq_rel)) Wake();
	return CreatePage(m_config.pageBytes, false);
}

std::shared_ptr<CopyQueueUploadService::StagingPage> CopyQueueUploadService::TakeOpenPage(std::atomic<StagingPage*>& slot) noexcept {
	if (!slot.load(std::memory_order_relaxed)) return {};
	// Acquire: the bytes and the tail the last holder wrote are visible to this one.
	auto* page = slot.exchange(nullptr, std::memory_order_acquire);
	return page ? std::move(page->self) : nullptr;
}

std::shared_ptr<CopyQueueUploadService::StagingPage> CopyQueueUploadService::TakePage(size_t bytes) {
	for (auto& slot : m_openPages) {
		auto page = TakeOpenPage(slot);
		// A page a Cleanup emptied is dropped, not closed: closed pages are used again.
		if (!page || !page->buffer) continue;
		if (page->tail + bytes <= page->capacity) return page;
		ClosePage(std::move(page));
		break;
	}
	return AcquirePage();
}

void CopyQueueUploadService::PutBackPage(std::shared_ptr<StagingPage> page) {
	auto* raw = page.get();
	raw->self = std::move(page);
	for (auto& slot : m_openPages) {
		StagingPage* empty = nullptr;
		if (!slot.load(std::memory_order_relaxed) && slot.compare_exchange_strong(empty, raw, std::memory_order_release, std::memory_order_relaxed)) return;
	}
	ClosePage(std::move(raw->self));
}

void CopyQueueUploadService::FreeIdlePages() {
	if (m_livePages.load(std::memory_order_acquire) <= m_config.maxIdlePages) return;
	std::vector<std::shared_ptr<StagingPage>> freed; // released after the lock
	for (auto& slot : m_openPages) {
		auto page = TakeOpenPage(slot);
		if (!page || !page->buffer) continue;
		// A producer staged into it and has not queued the copy yet. Its batch's completion comes back here.
		if (page->pendingRegions.load(std::memory_order_acquire) != 0) {
			PutBackPage(std::move(page));
			continue;
		}
		page->tail = 0;
		std::lock_guard lock(m_pageMutex);
		m_freePages.push_back(std::move(page));
	}
	std::lock_guard lock(m_pageMutex);
	while (m_freePages.size() > m_config.maxIdlePages) {
		freed.push_back(std::move(m_freePages.back()));
		m_freePages.pop_back();
		m_livePages.fetch_sub(1, std::memory_order_acq_rel);
	}
}

void CopyQueueUploadService::ClosePage(std::shared_ptr<StagingPage> page) {
	if (!page) return;
	page->closed.store(true, std::memory_order_release);
	std::lock_guard lock(m_pageMutex);
	m_closedPages.push_back(std::move(page));
}

bool CopyQueueUploadService::RetirePages() {
	std::vector<std::shared_ptr<StagingPage>> closed;
	{
		std::lock_guard lock(m_pageMutex);
		closed.swap(m_closedPages);
		if (m_allPages.size() > 256) {
			std::erase_if(m_allPages, [](const auto& weak) { return weak.expired(); });
		}
	}
	std::vector<std::shared_ptr<StagingPage>> stillPending;
	uint64_t recycled = 0;
	uint64_t dropped = 0;
	for (auto& page : closed) {
		if (page->pendingRegions.load(std::memory_order_acquire) != 0) {
			stillPending.push_back(std::move(page));
			continue;
		}
		std::lock_guard lock(m_pageMutex);
		if (page->dedicated || page->capacity != m_config.pageBytes || m_freePages.size() >= m_config.maxFreePages) {
			++dropped;
			m_livePages.fetch_sub(1, std::memory_order_acq_rel);
			continue; // released with the last reference
		}
		page->tail = 0;
		page->closed.store(false, std::memory_order_release);
		m_freePages.push_back(std::move(page));
		++recycled;
	}
	if (!stillPending.empty()) {
		std::lock_guard lock(m_pageMutex);
		for (auto& page : stillPending) m_closedPages.push_back(std::move(page));
	}
	if (recycled != 0 || dropped != 0) {
		std::lock_guard lock(m_statsMutex);
		m_stats.pagesRecycled += recycled;
		m_stats.pagesDropped += dropped;
	}
	if (recycled != 0) basic_telemetry::AddCounter("ORG.Upload.Worker.PagesRecycled", static_cast<std::int64_t>(recycled));
	return !stillPending.empty();
}

// Stages up to chunkBytes from the segment cursor into one page region.
bool CopyQueueUploadService::StageChunk(std::span<const StreamingUploadSegment> segments,
	size_t& segmentIndex, size_t& segmentOffset, size_t chunkBytes,
	std::shared_ptr<StagingPage>& outPage, size_t& outOffset) {
	auto page = TakePage(chunkBytes);
	if (!page) return false;
	const size_t offset = page->tail;
	page->tail = AlignUp(offset + chunkBytes, kRegionAlignment);
	page->pendingRegions.fetch_add(1, std::memory_order_acq_rel);

	void* mapped = nullptr;
	page->buffer->Map(&mapped, 0, page->capacity);
	if (!mapped) {
		page->pendingRegions.fetch_sub(1, std::memory_order_acq_rel);
		PutBackPage(std::move(page));
		spdlog::error("CopyQueueUploadService '{}': upload page map failed", m_config.debugName);
		return false;
	}
	size_t written = 0;
	while (written < chunkBytes && segmentIndex < segments.size()) {
		const auto& segment = segments[segmentIndex];
		const size_t available = segment.size - segmentOffset;
		const size_t take = (std::min)(available, chunkBytes - written);
		if (take != 0 && segment.data) {
			std::memcpy(static_cast<uint8_t*>(mapped) + offset + written,
				static_cast<const uint8_t*>(segment.data) + segmentOffset, take);
		}
		written += take;
		segmentOffset += take;
		if (segmentOffset >= segment.size) {
			++segmentIndex;
			segmentOffset = 0;
		}
	}
	page->buffer->Unmap(offset, chunkBytes);
	outPage = page;
	PutBackPage(std::move(page));
	outOffset = offset;
	return written == chunkBytes;
}

// ---------------------------------------------------------------------------
// Producer API

void CopyQueueUploadService::Enqueue(PendingCopy&& copy) {
	// Held from here until FinishBatch drops the entry, so a relocation commit leaves both resources where they are meanwhile.
	if (copy.destination && !copy.destinationHold) copy.destinationHold = relocation::Hold(copy.destination, relocation::HoldReason::Upload);
	if (copy.source && !copy.sourceHold) copy.sourceHold = relocation::Hold(copy.source, relocation::HoldReason::Upload);
	m_intake.Push(std::move(copy));
}

std::shared_ptr<TrackedUploadTicket> CopyQueueUploadService::QueueBufferUpload(
	std::span<const StreamingUploadSegment> segments, size_t totalSize,
	org::WorkerOwnedDestination destination, size_t dstOffset) {
	if (!Initialized() || !destination.resource || totalSize == 0 || segments.empty()) return {};
	size_t sum = 0;
	for (const auto& segment : segments) {
		if (segment.data == nullptr && segment.size != 0) return {};
		sum += segment.size;
	}
	if (sum != totalSize) return {};
	BT_ZONE_SCOPE("CopyQueueUploadService::QueueBufferUpload");
	BT_ZONE_VALUE(static_cast<int64_t>(totalSize));

	// An upload larger than a page is split into page-sized chunks. The chunks
	// share the producer thread's pages. The ticket rides on the last chunk.
	// Batches complete in order, so the ticket completes after every chunk.
	auto ticket = std::make_shared<TrackedUploadTicket>();
	const auto queued = std::chrono::steady_clock::now();
	size_t segmentIndex = 0;
	size_t segmentOffset = 0;
	size_t remaining = totalSize;
	size_t cursor = 0;
	while (remaining != 0) {
		const size_t chunk = (std::min)(remaining, m_config.pageBytes);
		PendingCopy copy;
		if (!StageChunk(segments, segmentIndex, segmentOffset, chunk, copy.page, copy.srcOffset)) {
			ticket->Cancel();
			return ticket;
		}
		copy.destination = destination.resource;
		copy.dstOffset = dstOffset + cursor;
		copy.size = chunk;
		copy.queued = queued;
		remaining -= chunk;
		cursor += chunk;
		if (remaining == 0) copy.ticket = ticket;
		Enqueue(std::move(copy));
	}
	Wake();
	return ticket;
}

std::shared_ptr<TrackedUploadTicket> CopyQueueUploadService::QueueBufferUploadRanges(
	std::span<const StreamingUploadRange> ranges, org::WorkerOwnedDestination destination) {
	if (!Initialized() || !destination.resource || ranges.empty()) return {};
	size_t totalSize = 0;
	for (const auto& range : ranges) {
		if (range.data == nullptr && range.size != 0) return {};
		totalSize += range.size;
	}
	if (totalSize == 0) return {};
	BT_ZONE_SCOPE("CopyQueueUploadService::QueueBufferUploadRanges");
	BT_ZONE_VALUE(static_cast<int64_t>(totalSize));

	// Create one entry per staging page that the ranges land on. The pages are taken the same way StageChunk takes
	// them. Each page is mapped once while it takes ranges, with one copy region per range.
	// The ticket rides on the last entry. Batches complete in order, so the ticket completes after every range.
	auto ticket = std::make_shared<TrackedUploadTicket>();
	const auto queued = std::chrono::steady_clock::now();
	PendingCopy entry;
	uint8_t* mapped = nullptr;
	size_t mappedFrom = 0;
	size_t writtenEnd = 0;
	bool pushed = false;
	// Opens an entry on a page with room for the bytes and maps the page. The page is this call's until closeEntry.
	// rangeCount is the number of ranges the entry may take.
	const auto openEntry = [&](size_t bytes, size_t rangeCount) -> bool {
		auto page = TakePage(bytes);
		if (!page) return false;
		void* pointer = nullptr;
		page->buffer->Map(&pointer, 0, page->capacity);
		if (!pointer) {
			PutBackPage(std::move(page));
			spdlog::error("CopyQueueUploadService '{}': upload page map failed", m_config.debugName);
			return false;
		}
		page->pendingRegions.fetch_add(1, std::memory_order_acq_rel);
		entry.destination = destination.resource;
		entry.queued = queued;
		entry.regions.reserve(rangeCount);
		mapped = static_cast<uint8_t*>(pointer);
		mappedFrom = writtenEnd = page->tail;
		entry.page = std::move(page);
		return true;
	};
	// Unmaps the bytes written to the open entry, then pushes the entry onto the intake.
	const auto closeEntry = [&](bool last) {
		entry.page->buffer->Unmap(mappedFrom, writtenEnd - mappedFrom);
		PutBackPage(entry.page);
		if (last) entry.ticket = ticket;
		Enqueue(std::move(entry));
		entry = PendingCopy{};
		pushed = true;
	};
	for (size_t i = 0; i < ranges.size(); ++i) {
		const auto& range = ranges[i];
		size_t done = 0;
		while (done < range.size) {
			// A range larger than a page is split into page-sized chunks, as QueueBufferUpload splits.
			const size_t chunk = (std::min)(range.size - done, m_config.pageBytes);
			if (entry.page && entry.page->tail + chunk > entry.page->capacity) closeEntry(false);
			if (!entry.page && !openEntry(chunk, ranges.size() - i)) {
				if (pushed) Wake();
				ticket->Cancel();
				return ticket;
			}
			auto& page = *entry.page;
			const size_t offset = page.tail;
			std::memcpy(mapped + offset, static_cast<const uint8_t*>(range.data) + done, chunk);
			page.tail = AlignUp(offset + chunk, kRegionAlignment);
			writtenEnd = offset + chunk;
			entry.regions.push_back({ offset, range.dstOffset + done, chunk });
			entry.size += chunk;
			done += chunk;
		}
	}
	closeEntry(true);
	Wake();
	return ticket;
}

std::shared_ptr<TrackedUploadTicket> CopyQueueUploadService::QueueBufferCopyRanges(std::shared_ptr<Resource> source,
	std::span<const StreamingCopyRange> ranges, org::WorkerOwnedDestination destination) {
	if (!Initialized() || !source || !destination.resource || source == destination.resource) return {};
	BT_ZONE_SCOPE("CopyQueueUploadService::QueueBufferCopyRanges");

	// One entry and no staging page. Each range becomes one region, which the GPU reads from the source. Ranges are not
	// split, because nothing is staged. So this entry alone may exceed maxBatchBytes and maxBatchCopies. The regions of a
	// ranges entry may do the same.
	auto ticket = std::make_shared<TrackedUploadTicket>();
	PendingCopy entry;
	entry.regions.reserve(ranges.size());
	for (const auto& range : ranges) {
		if (range.size == 0) continue;
		entry.regions.push_back({ range.srcOffset, range.dstOffset, range.size });
		entry.size += range.size;
	}
	BT_ZONE_VALUE(static_cast<int64_t>(entry.size));
	// When there is nothing to copy, the ticket rides an entry with no copies. That entry has no source and no destination,
	// so it needs no barriers and has no hazard. The ticket still completes in order, on the service's timeline.
	if (!entry.regions.empty()) {
		entry.source = std::move(source);
		entry.destination = std::move(destination.resource);
	}
	entry.ticket = ticket;
	entry.queued = std::chrono::steady_clock::now();
	Enqueue(std::move(entry));
	Wake();
	return ticket;
}

std::shared_ptr<const CopyQueueUploadService::ZeroSource> CopyQueueUploadService::AcquireZeroSource() {
	std::lock_guard lock(m_zeroMutex);
	if (m_zeroSource) return m_zeroSource;
	auto source = std::make_shared<ZeroSource>();
	source->bytes = kZeroSourceBytes;
	auto desc = rhi::helpers::ResourceDesc::Buffer(rhi::ContentLifetime::Transient, source->bytes, rhi::HeapType::Upload, {}, "CopyQueueUploads zero source");
	desc.queueSharing = rhi::QueueSharing::Concurrent;
	if (rhi::Failed(memory::CreateCommittedResource(m_device, desc, source->buffer)) || !source->buffer) {
		spdlog::error("CopyQueueUploadService '{}': zero source creation failed bytes={}", m_config.debugName, source->bytes);
		return {};
	}
	void* mapped = nullptr;
	source->buffer->Map(&mapped, 0, source->bytes);
	if (!mapped) {
		spdlog::error("CopyQueueUploadService '{}': zero source map failed", m_config.debugName);
		return {};
	}
	std::memset(mapped, 0, static_cast<size_t>(source->bytes));
	source->buffer->Unmap(0, source->bytes);
	m_zeroSource = std::move(source);
	return m_zeroSource;
}

std::shared_ptr<TrackedUploadTicket> CopyQueueUploadService::QueueTextureZeroFill(org::WorkerOwnedDestination destination) {
	if (!Initialized() || !destination.resource || !destination.resource->HasLayout()) return {};
	auto& texture = *destination.resource;
	if (!ZeroFillable(texture)) {
		spdlog::error("CopyQueueUploadService '{}': '{}' cannot be zero-filled on the copy queue. It must be a concurrent, "
			"single-sampled colour texture", m_config.debugName, texture.GetName());
		return {};
	}
	// Held before the texture is looked at. A commit may be moving it already, and the commits' thread may be waiting for this one, so
	// nothing waits here: the copies name their texture when the worker records them.
	relocation::Hold hold(destination.resource, relocation::HoldReason::Upload);
	// A resource with representations on other devices would be filled on the primary device only.
	const auto instances = texture.GetRepresentationInstances();
	if (instances.size() != 1 || instances.front() != BackendInstanceId::Primary) return {};
	const uint32_t mips = texture.GetMipLevels();
	const uint32_t slices = texture.GetArraySize();
	// The footprints are the same in whichever memory the texture ends up.
	const auto version = CaptureBackingVersion(texture);
	const auto handle = version ? version->allocation.resource.GetHandle() : rhi::ResourceHandle{};
	if (!mips || !slices || !handle.valid()) return {};
	BT_ZONE_SCOPE("CopyQueueUploadService::QueueTextureZeroFill");

	std::vector<rhi::CopyableFootprint> footprints(size_t{ mips } * slices);
	rhi::FootprintRangeDesc range{};
	range.texture = handle;
	range.mipCount = mips;
	range.arraySize = slices;
	const auto info = m_device.GetCopyableFootprints(range, footprints.data(), static_cast<uint32_t>(footprints.size()));
	if (info.count != footprints.size()) return {};
	auto zero = AcquireZeroSource();
	if (!zero) return {};

	PendingCopy entry;
	const auto zeroHandle = zero->buffer->GetHandle();
	// Footprints come slice by slice, with each slice's mips in order (the D3D12 subresource order).
	for (uint32_t slice = 0; slice < slices; ++slice) {
		for (uint32_t mip = 0; mip < mips; ++mip) {
			const auto& footprint = footprints[size_t{ slice } * mips + mip];
			if (!AppendZeroCopies(entry.textureCopies, zeroHandle, mip, slice, footprint, zero->bytes)) return {};
			entry.size += uint64_t{ footprint.rowPitch } * footprint.height * footprint.depth;
		}
	}
	BT_ZONE_VALUE(static_cast<int64_t>(entry.size));
	// The texture is fresh, so nothing else reads its tracker now. The graph's first use starts where the copies leave it.
	if (auto* tracker = texture.GetStateTracker())
		tracker->Reset(RangeSpec{}, ResourceState{ rhi::ResourceAccessType::Common, rhi::ResourceLayout::Common, rhi::ResourceSyncState::All });
	auto ticket = std::make_shared<TrackedUploadTicket>();
	entry.destinationHold = std::move(hold);
	entry.destination = std::move(destination.resource);
	entry.zeroSource = std::move(zero);
	entry.textureMips = mips;
	entry.textureSlices = slices;
	entry.ticket = ticket;
	entry.queued = std::chrono::steady_clock::now();
	Enqueue(std::move(entry));
	Wake();
	return ticket;
}

std::shared_ptr<TrackedUploadTicket> CopyQueueUploadService::QueueTextureFill(org::WorkerOwnedDestination destination,
	const org::TextureFillWriter& writer) {
	if (!Initialized() || !writer || !destination.resource || !destination.resource->HasLayout()) return {};
	auto& texture = *destination.resource;
	if (!ZeroFillable(texture)) {
		spdlog::error("CopyQueueUploadService '{}': '{}' cannot be filled on the copy queue. It must be a concurrent, "
			"single-sampled colour texture", m_config.debugName, texture.GetName());
		return {};
	}
	// Held before the texture is looked at. A commit may be moving it already, and the commits' thread may be waiting for this one, so
	// nothing waits here: the copies name their texture when the worker records them.
	relocation::Hold hold(destination.resource, relocation::HoldReason::Upload);
	// A resource with representations on other devices would be filled on the primary device only.
	const auto instances = texture.GetRepresentationInstances();
	if (instances.size() != 1 || instances.front() != BackendInstanceId::Primary) return {};
	const uint32_t mips = texture.GetMipLevels();
	const uint32_t slices = texture.GetArraySize();
	// The footprints are the same in whichever memory the texture ends up.
	const auto version = CaptureBackingVersion(texture);
	const auto handle = version ? version->allocation.resource.GetHandle() : rhi::ResourceHandle{};
	if (!mips || !slices || !handle.valid()) return {};
	BT_ZONE_SCOPE("CopyQueueUploadService::QueueTextureFill");

	std::vector<rhi::CopyableFootprint> footprints(size_t{ mips } * slices);
	rhi::FootprintRangeDesc range{};
	range.texture = handle;
	range.mipCount = mips;
	range.arraySize = slices;
	const auto info = m_device.GetCopyableFootprints(range, footprints.data(), static_cast<uint32_t>(footprints.size()));
	if (info.count != footprints.size() || !info.totalBytes) return {};

	// A staging buffer of its own, laid out as the footprints say, so each subresource is one copy. Its batch frees it.
	auto source = std::make_shared<ZeroSource>();
	source->bytes = info.totalBytes;
	auto desc = rhi::helpers::ResourceDesc::Buffer(rhi::ContentLifetime::Transient, source->bytes, rhi::HeapType::Upload, {}, "CopyQueueUploads texture fill");
	desc.queueSharing = rhi::QueueSharing::Concurrent;
	if (rhi::Failed(memory::CreateCommittedResource(m_device, desc, source->buffer)) || !source->buffer) {
		spdlog::error("CopyQueueUploadService '{}': the fill buffer of '{}' could not be made ({} bytes)", m_config.debugName, texture.GetName(),
			source->bytes);
		return {};
	}
	void* mapped = nullptr;
	source->buffer->Map(&mapped, 0, source->bytes);
	if (!mapped) {
		spdlog::error("CopyQueueUploadService '{}': the fill buffer of '{}' could not be mapped", m_config.debugName, texture.GetName());
		return {};
	}
	bool written = true;
	PendingCopy entry;
	const auto sourceHandle = source->buffer->GetHandle();
	// Footprints come slice by slice, with each slice's mips in order (the D3D12 subresource order).
	for (uint32_t slice = 0; slice < slices && written; ++slice) {
		for (uint32_t mip = 0; mip < mips && written; ++mip) {
			const auto& footprint = footprints[size_t{ slice } * mips + mip];
			if (!footprint.rowPitch || !footprint.width || !footprint.height || !footprint.depth) {
				written = false;
				break;
			}
			written = writer(mip, slice, footprint.width, footprint.height, footprint.depth, footprint.rowPitch,
				static_cast<std::byte*>(mapped) + footprint.offset);
			rhi::BufferTextureCopyFootprint copy{};
			copy.buffer = sourceHandle;
			copy.mip = mip;
			copy.arraySlice = slice;
			copy.footprint = footprint;
			entry.textureCopies.push_back(copy);
			entry.size += uint64_t{ footprint.rowPitch } * footprint.height * footprint.depth;
		}
	}
	source->buffer->Unmap(0, source->bytes);
	if (!written) {
		spdlog::error("CopyQueueUploadService '{}': the contents of '{}' could not be written", m_config.debugName, texture.GetName());
		return {};
	}
	BT_ZONE_VALUE(static_cast<int64_t>(entry.size));
	// The texture is fresh, so nothing else reads its tracker now. The graph's first use starts where the copies leave it.
	if (auto* tracker = texture.GetStateTracker())
		tracker->Reset(RangeSpec{}, ResourceState{ rhi::ResourceAccessType::Common, rhi::ResourceLayout::Common, rhi::ResourceSyncState::All });
	auto ticket = std::make_shared<TrackedUploadTicket>();
	entry.destinationHold = std::move(hold);
	entry.destination = std::move(destination.resource);
	entry.zeroSource = std::move(source);
	entry.textureMips = mips;
	entry.textureSlices = slices;
	entry.ticket = ticket;
	entry.queued = std::chrono::steady_clock::now();
	Enqueue(std::move(entry));
	Wake();
	return ticket;
}

// ---------------------------------------------------------------------------
// Submitter

CopyQueueUploadService::CommandPair CopyQueueUploadService::AcquireCommandPair() {
	if (!m_freePairs.empty()) {
		auto pair = std::move(m_freePairs.back());
		m_freePairs.pop_back();
		return pair;
	}
	CommandPair pair;
	// Create the allocator for the queue the lists are submitted to. A dedicated upload queue may be in a different family
	// than the device's copy queue. One allocator serves every list, because each command pool costs driver memory.
	if (!m_listAllocator && rhi::Failed(m_device.CreateCommandAllocator(m_copyQueue, m_listAllocator))) {
		m_listAllocator = {};
		spdlog::error("CopyQueueUploadService '{}': copy command allocator creation failed", m_config.debugName);
		return {};
	}
	const bool shared = m_listAllocator->SupportsSharedLists();
	if ((!shared && rhi::Failed(m_device.CreateCommandAllocator(m_copyQueue, pair.allocator))) ||
		rhi::Failed(m_device.CreateCommandList(rhi::QueueKind::Copy, shared ? m_listAllocator.Get() : pair.allocator.Get(), pair.list))) {
		spdlog::error("CopyQueueUploadService '{}': copy command list creation failed", m_config.debugName);
		return {};
	}
	return pair;
}

void CopyQueueUploadService::RecycleCommandPair(CommandPair&& pair) {
	if (!pair.list) return;
	if (pair.allocator) {
		pair.allocator->Recycle();
		pair.list->Recycle(pair.allocator.Get());
	} else if (m_listAllocator) {
		// Resets only this list. The others of the shared allocator may still run on the GPU.
		pair.list->Recycle(m_listAllocator.Get());
	} else {
		return;
	}
	if (m_freePairs.size() < m_config.maxInFlightBatches + 1) {
		m_freePairs.push_back(std::move(pair));
	}
}

std::shared_ptr<TrackedUploadTicket> CopyQueueUploadService::QueueSignal(std::shared_ptr<rhi::TimelinePtr> timeline, uint64_t value) {
	if (!Initialized() || !timeline || !*timeline || value == 0) return {};
	auto ticket = std::make_shared<TrackedUploadTicket>();
	PendingCopy signal;
	signal.signalTimeline = std::move(timeline);
	signal.signalValue = value;
	signal.ticket = ticket;
	signal.queued = std::chrono::steady_clock::now();
	Enqueue(std::move(signal));
	Wake();
	return ticket;
}

bool CopyQueueUploadService::QueueWait(std::span<const std::pair<std::shared_ptr<rhi::TimelinePtr>, uint64_t>> points) {
	if (!Initialized()) return false;
	PendingCopy wait;
	for (const auto& [timeline, value] : points)
		if (timeline && *timeline && value) wait.waits.emplace_back(timeline, value);
	if (wait.waits.empty()) return true;
	wait.queued = std::chrono::steady_clock::now();
	Enqueue(std::move(wait));
	Wake();
	return true;
}

bool CopyQueueUploadService::CollectBatch(Batch& batch) {
	batch.copies.clear();
	batch.bytes = 0;
	PendingCopy copy;
	size_t regions = 0; // copy regions. A ranges entry counts each of its regions.
	// A batch records no barriers between its copies. So it must never hold both a write and a read of one resource, nor two writes
	// of the same bytes: copies in one list are unordered without a barrier, and the later write has to win.
	// These entries end the batch:
	// - a buffer copy whose source an earlier entry writes,
	// - an entry that writes a resource an earlier copy reads,
	// - an entry that writes bytes an earlier copy writes,
	// - a wait entry (it holds only what was queued after it),
	// - an entry whose resource a move still copies: the batch waits for that copy, which may run behind graph work that waits for
	//   an earlier entry's signal. The entry holds its resource, so no other move of it can start once this was asked.
	// That entry is carried over, unclaimed, and opens the next batch. A write against a read is checked by whole resources, which is
	// conservative and cheap. Two writes are checked by bytes, because a producer's uploads into one buffer are mostly disjoint.
	std::unordered_map<Resource*, WrittenRanges> written;
	std::unordered_set<Resource*> read;
	const auto writesAgain = [&](const PendingCopy& next) {
		const auto found = next.destination ? written.find(next.destination.get()) : written.end();
		if (found == written.end()) return false;
		if (!next.textureCopies.empty()) return true;
		if (next.regions.empty()) return found->second.Overlaps(next.dstOffset, next.dstOffset + next.size);
		return std::ranges::any_of(next.regions,
			[&](const CopyRegion& region) { return found->second.Overlaps(region.dstOffset, region.dstOffset + region.size); });
	};
	const auto moving = [](const std::shared_ptr<Resource>& resource) {
		rhi::TimelinePoint point{};
		return resource && relocation::Service::Get().MoveInFlight(*resource, point);
	};
	while (regions < m_config.maxBatchCopies) {
		if (m_carried) {
			copy = std::move(*m_carried);
			m_carried.reset();
		} else {
			if (!batch.copies.empty() && m_intake.Count() == 0) break;
			if (!m_intake.Pop(copy)) break;
		}
		// A wait also ends the batch: the whole batch waits for it, and the entries queued before it must not. Graph work may wait
		// for those (their signals, the batch's value) and the wait may be for that graph work: a cycle (copy-queue-sealed-stall).
		// A second zero fill of one texture would put two barriers from Undefined in one batch, so it ends the batch too.
		if (!batch.copies.empty() && (!copy.waits.empty() || (copy.source && written.contains(copy.source.get())) ||
				(copy.destination && read.contains(copy.destination.get())) ||
				writesAgain(copy) ||
				moving(copy.destination) || moving(copy.source))) {
			m_carried = std::move(copy);
			break;
		}
		if (copy.ticket) {
			auto expected = TrackedUploadTicketState::Queued;
			if (!copy.ticket->state.compare_exchange_strong(expected, TrackedUploadTicketState::Claimed,
					std::memory_order_acq_rel, std::memory_order_acquire)) {
				// Cancelled before it was claimed: release the staging region.
				if (copy.page) copy.page->pendingRegions.fetch_sub(1, std::memory_order_acq_rel);
				std::lock_guard lock(m_statsMutex);
				++m_stats.copiesCancelled;
				continue;
			}
			copy.ticket->NotifyChanged();
		}
		if (copy.destination) {
			auto& ranges = written[copy.destination.get()];
			if (copy.textureCopies.empty()) {
				if (copy.regions.empty()) ranges.Add(copy.dstOffset, copy.dstOffset + copy.size);
				for (const auto& region : copy.regions) ranges.Add(region.dstOffset, region.dstOffset + region.size);
			}
		}
		if (copy.source) read.insert(copy.source.get());
		batch.bytes += copy.size;
		regions += !copy.textureCopies.empty() ? copy.textureCopies.size() : copy.regions.empty() ? 1 : copy.regions.size();
		batch.copies.push_back(std::move(copy));
		if (batch.bytes >= m_config.maxBatchBytes) break;
	}
	return !batch.copies.empty();
}

bool CopyQueueUploadService::RecordAndSubmit(Batch& batch) {
	BT_ZONE_SCOPE("CopyQueueUploadService::RecordAndSubmit");
	BT_ZONE_VALUE(static_cast<int64_t>(batch.bytes));
	batch.pair = AcquireCommandPair();
	if (!batch.pair.list) {
		FinishBatch(batch, true);
		return false;
	}
	auto& list = batch.pair.list.Get();
#if ORG_ENABLE_MEMCHECK
	memcheck::Annotate(list, memcheck::AnnotateAccesses(rhi::memcheck::ListKind::Upload, "ORG copy-queue uploads", {}));
#endif

	// The relocation lock-out. Each entry holds its resources from its queueing (Enqueue), so no commit starts moving them now.
	// A commit that started before the entry was queued is waited out here, before any native resource is taken: the switch is
	// short and the commit never waits for this thread. Its copy may still run on the GPU, so the batch waits for it.
	std::vector<rhi::TimelinePoint> relocationWaits;
	{
		auto& relocations = relocation::Service::Get();
		const auto lockOut = [&](const std::shared_ptr<Resource>& resource) {
			if (!resource) return;
			resource->WaitWhileRelocating();
			rhi::TimelinePoint point{};
			if (relocations.MoveInFlight(*resource, point)) relocationWaits.push_back(point);
		};
		for (const auto& copy : batch.copies) {
			lockOut(copy.destination);
			lockOut(copy.source);
		}
	}

	// Record barriers on each side of the copies. There is one barrier per
	// distinct destination (to CopyDest) and one per distinct buffer copy source
	// (to CopySource). CollectBatch keeps the two sets disjoint. The same barriers
	// are legal on both backends. Buffers have no layout. Destinations and sources
	// are both QueueSharing::Concurrent, so no queue-family transfer is needed.
	std::vector<rhi::BufferBarrier> barriers;
	std::unordered_set<Resource*> seen;
	barriers.reserve(batch.copies.size());
	const auto addBarrier = [&](const std::shared_ptr<Resource>& resource, rhi::ResourceAccessType access) {
		if (!resource || !seen.insert(resource.get()).second) return;
		rhi::BufferBarrier barrier{};
		barrier.buffer = resource->GetAPIResource().GetHandle();
		barrier.beforeSync = rhi::ResourceSyncState::All;
		barrier.afterSync = rhi::ResourceSyncState::Copy;
		barrier.beforeAccess = rhi::ResourceAccessType::Common;
		barrier.afterAccess = access;
		barriers.push_back(barrier);
	};
	// A zero-filled texture is fresh. It goes from Undefined to CopyDest, and on to Common after its copies.
	std::vector<rhi::TextureBarrier> textureBarriers;
	for (const auto& copy : batch.copies) {
		if (!copy.textureCopies.empty()) {
			rhi::TextureBarrier barrier{};
			barrier.texture = copy.destination->GetAPIResource().GetHandle();
			barrier.range = { 0, copy.textureMips, 0, copy.textureSlices };
			barrier.beforeSync = rhi::ResourceSyncState::None;
			barrier.afterSync = rhi::ResourceSyncState::Copy;
			barrier.beforeAccess = rhi::ResourceAccessType::None;
			barrier.afterAccess = rhi::ResourceAccessType::CopyDest;
			barrier.beforeLayout = rhi::ResourceLayout::Undefined;
			barrier.afterLayout = rhi::ResourceLayout::CopyDest;
			barrier.discard = true;
			textureBarriers.push_back(barrier);
			continue;
		}
		addBarrier(copy.destination, rhi::ResourceAccessType::CopyDest);
		if (copy.destination) addBarrier(copy.source, rhi::ResourceAccessType::CopySource);
	}
	if (!barriers.empty() || !textureBarriers.empty()) {
		list.Barriers({ .textures = { textureBarriers.data(), static_cast<uint32_t>(textureBarriers.size()) },
			.buffers = { barriers.data(), static_cast<uint32_t>(barriers.size()) } });
	}
	// The relocation overlap check: the uploader works outside the ledgers, so a copy of a resource that is moving is caught
	// here. Each resource is noted as its native resource is taken, and checked again just before the submission.
	std::vector<std::pair<Resource*, uint64_t>> relocationNotes;
	if (auto& relocations = relocation::Service::Get(); relocations.OverlapCheck()) {
		for (const auto& copy : batch.copies) {
			if (!copy.destination) continue;
			if (const auto noted = relocations.NoteUploadRecorded(*copy.destination, "a copy into it")) relocationNotes.emplace_back(copy.destination.get(), noted);
			if (copy.source)
				if (const auto noted = relocations.NoteUploadRecorded(*copy.source, "a copy from it")) relocationNotes.emplace_back(copy.source.get(), noted);
		}
	}
	size_t regions = 0;
	for (const auto& copy : batch.copies) {
		if (!copy.destination) continue;
		if (!copy.textureCopies.empty()) {
			const auto texture = copy.destination->GetAPIResource().GetHandle();
			for (auto region : copy.textureCopies) {
				region.texture = texture;
				list.CopyBufferToTexture(region);
			}
			regions += copy.textureCopies.size();
			continue;
		}
		if (copy.source) {
			// A buffer copy entry: its regions read the source.
			const auto dst = copy.destination->GetAPIResource().GetHandle();
			const auto src = copy.source->GetAPIResource().GetHandle();
			for (const auto& region : copy.regions) {
				list.CopyBufferRegion(dst, region.dstOffset, src, region.srcOffset, region.size);
			}
			regions += copy.regions.size();
			continue;
		}
		if (!copy.page) continue;
		if (copy.regions.empty()) {
			list.CopyBufferRegion(copy.destination->GetAPIResource().GetHandle(), copy.dstOffset,
				copy.page->buffer->GetHandle(), copy.srcOffset, copy.size);
			++regions;
			continue;
		}
		const auto dst = copy.destination->GetAPIResource().GetHandle();
		const auto src = copy.page->buffer->GetHandle();
		for (const auto& region : copy.regions) {
			list.CopyBufferRegion(dst, region.dstOffset, src, region.srcOffset, region.size);
		}
		regions += copy.regions.size();
	}
	for (auto& barrier : barriers) {
		barrier.beforeSync = rhi::ResourceSyncState::Copy;
		barrier.afterSync = rhi::ResourceSyncState::All;
		barrier.beforeAccess = barrier.afterAccess; // CopyDest or CopySource
		barrier.afterAccess = rhi::ResourceAccessType::Common;
	}
	for (auto& barrier : textureBarriers) {
		barrier.beforeSync = rhi::ResourceSyncState::Copy;
		barrier.afterSync = rhi::ResourceSyncState::All;
		barrier.beforeAccess = rhi::ResourceAccessType::CopyDest;
		barrier.afterAccess = rhi::ResourceAccessType::Common;
		barrier.beforeLayout = rhi::ResourceLayout::CopyDest;
		barrier.afterLayout = rhi::ResourceLayout::Common;
		barrier.discard = false;
	}
	if (!barriers.empty() || !textureBarriers.empty()) {
		list.Barriers({ .textures = { textureBarriers.data(), static_cast<uint32_t>(textureBarriers.size()) },
			.buffers = { barriers.data(), static_cast<uint32_t>(barriers.size()) } });
	}
	list.End();

	batch.timelineValue = m_nextTimelineValue.fetch_add(1, std::memory_order_acq_rel) + 1;
	auto timeline = m_timeline;
	for (auto& copy : batch.copies) {
		if (!copy.ticket) continue;
		std::lock_guard ticketLock(copy.ticket->timelineMutex);
		copy.ticket->timelineOwner = timeline;
		copy.ticket->timelineValue = batch.timelineValue;
		copy.ticket->isTimelineComplete = [timeline](uint64_t value) {
			return timeline && *timeline && (*timeline)->GetCompletedValue() >= value;
		};
		copy.ticket->onWatched = [handle = std::weak_ptr<WakeHandle>(m_wakeHandle)] {
			if (const auto live = handle.lock()) {
				std::lock_guard lock(live->mutex);
				if (live->service) live->service->Wake();
			}
		};
	}
	const rhi::CommandList lists[] = { batch.pair.list.Get() };
	// Signal the batch's own value first. Then signal each signal entry's timeline, at the largest value the batch carries
	// for it.
	std::vector<rhi::TimelinePoint> signals{ { (*timeline)->GetHandle(), batch.timelineValue } };
	size_t externalSignals = 0;
	for (const auto& copy : batch.copies) {
		if (!copy.signalTimeline) continue;
		const auto handle = (*copy.signalTimeline)->GetHandle();
		auto found = std::find_if(signals.begin() + 1, signals.end(), [&](const rhi::TimelinePoint& a_point) {
			return a_point.t.index == handle.index && a_point.t.generation == handle.generation;
		});
		if (found == signals.end()) signals.push_back({ handle, copy.signalValue });
		else found->value = (std::max)(found->value, copy.signalValue);
		++externalSignals;
	}
	// Collect the wait entries' points. Each timeline waits for the largest value any entry asks for. The whole batch waits.
	// So copies queued before a wait in the same batch also start later.
	std::vector<rhi::TimelinePoint> waits;
	for (const auto& copy : batch.copies) {
		for (const auto& [waitTimeline, value] : copy.waits) {
			const auto handle = (*waitTimeline)->GetHandle();
			auto found = std::find_if(waits.begin(), waits.end(), [&](const rhi::TimelinePoint& a_point) {
				return a_point.t.index == handle.index && a_point.t.generation == handle.generation;
			});
			if (found == waits.end()) waits.push_back({ handle, value });
			else found->value = (std::max)(found->value, value);
		}
	}
	// The waits are met here, on this thread, before the submission: the submission then carries only reached waits. A wait inside
	// Submit would hold what the RHI holds there (its device's timeline lock, which every timeline query takes) for as long as the
	// GPU takes, and a host that orders a queue it shares on the CPU waits inside Submit. The order is the same: batches go to the
	// one queue in order, so a wait on the queue holds the later batches as this one does. Bounded: past it, the waits stay on the
	// submission, for the GPU.
	for (const auto& copy : batch.copies) {
		for (const auto& [waitTimeline, value] : copy.waits) {
			if (!waitTimeline || !*waitTimeline || (*waitTimeline)->GetCompletedValue() >= value) continue;
			if ((*waitTimeline)->HostWait(value, 10'000) != rhi::Result::Ok) {
				spdlog::warn("CopyQueueUploadService '{}': a wait was not reached in 10 s (timeline t{} wants {}, at {}); it stays on the submission",
					m_config.debugName, (*waitTimeline)->GetHandle().index, value, (*waitTimeline)->GetCompletedValue());
			}
		}
	}
	// A move's copy is already submitted on its queue (the commit submits before it switches), so the GPU wait is safe.
	waits.insert(waits.end(), relocationWaits.begin(), relocationWaits.end());
	for (const auto& [resource, noted] : relocationNotes) relocation::Service::Get().NoteUploadSubmitted(*resource, noted, "a copy");
	const capture::Naming naming(m_config.debugName.c_str());
	if (rhi::Failed(m_copyQueue.Submit(lists, { .waits = { waits.data(), static_cast<uint32_t>(waits.size()) },
			.signals = { signals.data(), static_cast<uint32_t>(signals.size()) } }))) {
		spdlog::error("CopyQueueUploadService '{}': copy queue submission failed{}", m_config.debugName,
			externalSignals ? std::format("; {} external signals dropped (their waiters will not proceed)", externalSignals) : std::string());
		FinishBatch(batch, true);
		return false;
	}
	m_lastSubmittedValue.store(batch.timelineValue, std::memory_order_release);
	const auto now = std::chrono::steady_clock::now();
	for (auto& copy : batch.copies) {
		if (!copy.ticket) continue;
		auto expected = TrackedUploadTicketState::Claimed;
		if (copy.ticket->state.compare_exchange_strong(expected, TrackedUploadTicketState::Submitted,
				std::memory_order_release, std::memory_order_acquire)) {
			copy.ticket->NotifyChanged();
		}
		basic_telemetry::Record("ORG.Upload.Worker.SubmitLatencyUs",
			std::chrono::duration_cast<std::chrono::microseconds>(now - copy.queued).count());
	}
	{
		std::lock_guard lock(m_statsMutex);
		++m_stats.batchesSubmitted;
		m_stats.copiesSubmitted += regions;
		m_stats.bytesSubmitted += batch.bytes;
	}
	basic_telemetry::AddCounter("ORG.Upload.Worker.BatchesSubmitted");
	basic_telemetry::AddCounter("ORG.Upload.Worker.BytesSubmitted", static_cast<std::int64_t>(batch.bytes));
	return true;
}

void CopyQueueUploadService::FinishBatch(Batch& batch, bool cancelled) {
	for (auto& copy : batch.copies) {
		if (copy.page) copy.page->pendingRegions.fetch_sub(1, std::memory_order_acq_rel);
		if (!copy.ticket) continue;
		if (cancelled) {
			copy.ticket->Cancel();
		} else {
			(void)copy.ticket->Complete();
		}
	}
	if (cancelled) {
		std::lock_guard lock(m_statsMutex);
		m_stats.copiesCancelled += batch.copies.size();
	}
	batch.copies.clear();
	if (batch.pair.list) RecycleCommandPair(std::move(batch.pair));
}

void CopyQueueUploadService::CompleteFinishedBatches(uint64_t completedValue) {
	while (!m_inFlight.empty() && m_inFlight.front().timelineValue <= completedValue) {
		auto batch = std::move(m_inFlight.front());
		m_inFlight.pop_front();
		FinishBatch(batch, false);
		m_inFlightCount.store(m_inFlight.size(), std::memory_order_release);
	}
}

void CopyQueueUploadService::Wake() noexcept {
	if (const auto result = m_wake->Notify(); rhi::Failed(result)) {
		static std::atomic<bool> logged{ false };
		if (!logged.exchange(true))
			spdlog::error("CopyQueueUploadService '{}': waking the submitter failed ({})", m_config.debugName, static_cast<int>(result));
	}
}

void CopyQueueUploadService::NotifyIdle() {
	{ std::lock_guard lock(m_idleMutex); }
	m_idle.notify_all();
}

void CopyQueueUploadService::SubmitterMain(std::stop_token stopToken) {
	NameCurrentThread(L"ORG copy-queue submit");
	try {
		for (;;) {
			// Taken before the thread looks for work: a wake after this ends the sleep below at once.
			const uint64_t seen = m_wake->WakeVersion();
			if (!m_inFlight.empty()) {
				CompleteFinishedBatches((*m_timeline)->GetCompletedValue());
			}
			bool submittedAny = false;
			while (m_inFlight.size() < m_config.maxInFlightBatches &&
				(m_intake.Count() != 0 || m_carried) && !stopToken.stop_requested()) {
				Batch batch;
				m_holdsEntries.store(true, std::memory_order_release);
				if (!CollectBatch(batch)) break;
				if (RecordAndSubmit(batch)) {
					m_inFlight.push_back(std::move(batch));
					m_inFlightCount.store(m_inFlight.size(), std::memory_order_release);
					submittedAny = true;
				}
			}
			const bool pagesHeld = RetirePages();
			// A wanted page came back, or none is held any more.
			if (!pagesHeld) m_pageWanted.store(false, std::memory_order_release);
			if (m_inFlight.empty() && !m_carried) {
				m_holdsEntries.store(false, std::memory_order_release);
				if (m_intake.Count() == 0) {
					NotifyIdle();
					FreeIdlePages();
				}
			}
			if (stopToken.stop_requested() && m_inFlight.empty()) break;
			if (submittedAny) continue;
			// Sleep until a producer (or Cleanup) wakes the thread. Nothing polls. Batches in flight complete when it next wakes,
			// unless something needs a completion now: then the oldest batch's completion ends the sleep too.
			const bool slotsFull = m_inFlight.size() >= m_config.maxInFlightBatches && (m_intake.Count() != 0 || m_carried);
			const bool needCompletion = slotsFull || (pagesHeld && m_pageWanted.load(std::memory_order_acquire)) ||
				m_livePages.load(std::memory_order_acquire) > m_config.maxIdlePages || m_idleWaiters.load(std::memory_order_acquire) != 0 || stopToken.stop_requested() || AnyWatched();
			rhi::TimelinePoint oldest{};
			uint32_t points = 0;
			if (!m_inFlight.empty() && needCompletion) {
				oldest = { (*m_timeline)->GetHandle(), m_inFlight.front().timelineValue };
				points = 1;
			}
			if (rhi::Failed(m_wake->Wait({ &oldest, points }, seen))) {
				throw std::runtime_error("the wait for the copy queue's completion failed");
			}
		}
	} catch (const std::exception& error) {
		// No call returns this: the thread is the uploader's own. Its copies stay queued and never complete.
		spdlog::error("CopyQueueUploadService '{}': submitter stopped after exception: {}", m_config.debugName, error.what());
		org::Runtime::ReportError("copy-queue uploader '" + m_config.debugName + "' stopped: " + error.what());
	} catch (...) {
		spdlog::error("CopyQueueUploadService '{}': submitter stopped after unknown exception", m_config.debugName);
		org::Runtime::ReportError("copy-queue uploader '" + m_config.debugName + "' stopped after an unknown exception");
	}
}

// ---------------------------------------------------------------------------

bool CopyQueueUploadService::WaitIdle(uint32_t timeoutMs) {
	if (!Initialized()) return true;
	std::unique_lock lock(m_idleMutex);
	const auto idle = [this] {
		// The intake first: an entry leaves it only after the flag is set.
		return m_intake.Count() == 0 && !m_holdsEntries.load(std::memory_order_acquire);
	};
	if (idle()) return true;
	// Counted before the wake: the submitter then waits on the GPU for the batches in flight.
	m_idleWaiters.fetch_add(1, std::memory_order_acq_rel);
	struct Leave {
		std::atomic<uint32_t>& waiters;
		~Leave() { waiters.fetch_sub(1, std::memory_order_acq_rel); }
	} leave{ m_idleWaiters };
	Wake();
	if (timeoutMs == UINT32_MAX) {
		m_idle.wait(lock, idle);
		return true;
	}
	return m_idle.wait_for(lock, std::chrono::milliseconds(timeoutMs), idle);
}

CopyQueueUploadService::Stats CopyQueueUploadService::GetStats() const {
	Stats stats;
	{
		std::lock_guard lock(m_statsMutex);
		stats = m_stats;
	}
	stats.queuedCopies = m_intake.Count();
	stats.inFlightBatches = m_inFlightCount.load(std::memory_order_acquire);
	{
		std::lock_guard lock(m_pageMutex);
		stats.freePages = m_freePages.size();
		stats.closedPages = m_closedPages.size();
	}
	return stats;
}

void CopyQueueUploadService::Cleanup() {
	if (!m_initialized.exchange(false, std::memory_order_acq_rel)) return;
	// From here on, producers see !Initialized() and get null tickets. A
	// producer that already staged bytes still pushes its entry. The drain
	// below cancels it.
	if (m_submitter.joinable()) {
		m_submitter.request_stop();
		Wake();
		m_submitter.join();
	}
	// Drain the carried entry first, because it comes before the intake. Then drain the intake.
	if (m_carried) {
		if (m_carried->ticket) m_carried->ticket->Cancel();
		if (m_carried->page) m_carried->page->pendingRegions.fetch_sub(1, std::memory_order_acq_rel);
		m_carried.reset();
	}
	PendingCopy copy;
	while (m_intake.Pop(copy)) {
		if (copy.ticket) copy.ticket->Cancel();
		if (copy.page) copy.page->pendingRegions.fetch_sub(1, std::memory_order_acq_rel);
	}
	for (auto& batch : m_inFlight) FinishBatch(batch, true);
	m_inFlight.clear();
	m_inFlightCount.store(0, std::memory_order_release);
	m_holdsEntries.store(false, std::memory_order_release);
	if (m_timeline && *m_timeline) {
		const auto last = m_lastSubmittedValue.load(std::memory_order_acquire);
		if (last != 0) (void)(*m_timeline)->HostWait(last);
	}
	m_freePairs.clear();
	m_listAllocator = {};
	{
		std::lock_guard lock(m_zeroMutex);
		m_zeroSource.reset();
	}
	for (auto& slot : m_openPages) TakeOpenPage(slot);
	{
		std::lock_guard lock(m_pageMutex);
		m_freePages.clear();
		m_closedPages.clear();
		// A producer that staged during this call may still hold a page or put
		// it back. Drop the GPU buffer now so nothing outlives the device.
		for (auto& weak : m_allPages) {
			if (auto page = weak.lock()) page->buffer.Reset();
		}
		m_allPages.clear();
	}
	m_livePages.store(0, std::memory_order_release);
	m_timeline.reset();
}

} // namespace org::runtime

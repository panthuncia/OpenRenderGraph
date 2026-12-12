#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>

namespace org {

// Decides how long the submission thread may keep tickets back to submit them as one group (GraphHost::Desc::holdTicketSubmissions).
// A queue has work ahead while the GPU has not finished everything up to the submission before the last one. The last one then
// still has all its work to do, so a group that is submitted as soon as that changes reaches the queue before it runs dry.
class SubmitHold {
public:
	// One bit per queue, for the queues a ticket submits to. kOtherQueue stands for a queue that is not followed here.
	static constexpr size_t kMostQueues = 8;
	static constexpr uint64_t kOtherQueue = uint64_t{1} << 63;

	// After a group is submitted: the last value given out on a queue's timeline.
	void NoteSubmitted(size_t queue, uint64_t last) noexcept {
		auto& values = m_queues[queue];
		if (last <= values.last) return;
		values.before = values.last;
		values.last = last;
	}
	// The value at which a queue stops having work ahead. 0 when it has none.
	uint64_t Until(size_t queue) const noexcept { return m_queues[queue].before; }

	// Whether every queue named in `queues` has work ahead. completed(queue) gives the value its timeline has reached, and
	// UINT64_MAX when the device is lost.
	template <class Completed>
	bool HasWorkAhead(uint64_t queues, Completed&& completed) const {
		if (!queues || (queues & kOtherQueue)) return false;
		for (size_t queue = 0; queue < kMostQueues; ++queue)
			if ((queues >> queue & 1) && completed(queue) >= Until(queue)) return false;
		return true;
	}

private:
	struct Values {
		uint64_t before = 0, last = 0;
	};
	std::array<Values, kMostQueues> m_queues{};
};

}  // namespace org

#pragma once

// Kept state: what an extension keeps across graph builds (Module_Resource_Ownership.md, the Persistent lifetime class).
//
// A host makes a new extension instance for every graph it builds (GraphHost::AddExtension). Some modules have state that must
// outlive one instance, such as a temporal fit or a persistent atlas. Without a store, the host holds that state in a field of its
// own type per module and hands it to each new instance. With it, the extension asks the graph for its state by its own
// registration id (RenderGraph::KeptState), and the host names no module type.
//
// - An entry is made with T's default constructor the first time its id asks, and lives until it is dropped (Drop, Clear) or the
//   store goes. GraphHost keeps one store for every graph it builds, so the state outlives the graphs and the extension instances.
// - Removing an extension from a host does not drop its state: a host may remove and add its extensions again to change the set
//   (BasicRenderer does), and the module carries on. Drop it on device loss, or when the module goes for good.
// - One id holds one type. Asking for another type throws.
// - Thread-safe. The entries' own contents are their module's to synchronise: the graphs of several epochs may build in parallel.

#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <string_view>
#include <typeindex>
#include <typeinfo>
#include <unordered_map>

namespace org {

class KeptStateStore {
public:
	template<class T>
	std::shared_ptr<T> Get(std::string_view id) {
		std::scoped_lock lock(m_mutex);
		auto [found, inserted] = m_entries.try_emplace(std::string(id), Entry{ std::type_index(typeid(T)), nullptr });
		if (inserted) found->second.state = std::make_shared<T>();
		else if (found->second.type != std::type_index(typeid(T)))
			throw std::logic_error("Kept state '" + std::string(id) + "' holds " + found->second.type.name() + ", not " + typeid(T).name());
		return std::static_pointer_cast<T>(found->second.state);
	}
	// Whether the id holds state.
	bool Contains(std::string_view id) const {
		std::scoped_lock lock(m_mutex);
		return m_entries.contains(std::string(id));
	}
	// Drops the id's state. Holders of its shared_ptr keep the object until they let it go. The next Get makes a new one.
	void Drop(std::string_view id) {
		std::shared_ptr<void> dropped;
		std::scoped_lock lock(m_mutex);
		if (const auto found = m_entries.find(std::string(id)); found != m_entries.end()) {
			dropped = std::move(found->second.state);
			m_entries.erase(found);
		}
	}
	void Clear() {
		std::unordered_map<std::string, Entry> dropped;
		std::scoped_lock lock(m_mutex);
		dropped.swap(m_entries);
	}

private:
	struct Entry {
		std::type_index type;
		std::shared_ptr<void> state;
	};
	mutable std::mutex m_mutex;
	std::unordered_map<std::string, Entry> m_entries;
};

} // namespace org

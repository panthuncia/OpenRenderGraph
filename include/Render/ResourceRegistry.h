#pragma once
#include "Resources/ResourceIdentifier.h"
#include <cassert>
#include <functional>
#include <memory>
#include <map>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <algorithm>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <variant>
#include <vector>
#include <charconv>
#include <spdlog/spdlog.h>

#include "Render/PassInputs.h"
#include "Resources/Resource.h"
#include "Resources/ResourceStateTracker.h"
#include "Interfaces/IResourceResolver.h"
#include "Render/RenderGraph/ModuleBindings.h"


namespace org {

class Resource;

template <class T>
class SharedOrWeakPtr
{
public:
    using Shared = std::shared_ptr<T>;
    using Weak = std::weak_ptr<T>;
    using Variant = std::variant<Shared, Weak>;

    SharedOrWeakPtr() noexcept : m_ptr(Shared{}) {}
    SharedOrWeakPtr(Shared sp) noexcept : m_ptr(std::move(sp)) {}
    SharedOrWeakPtr(Weak wp) noexcept : m_ptr(std::move(wp)) {}

    explicit operator bool() const noexcept
    {
        if (const auto* sp = std::get_if<Shared>(&m_ptr))
            return static_cast<bool>(*sp);
        return static_cast<bool>(std::get<Weak>(m_ptr).lock());
    }

    // NON-RETAINING for weak_ptr:
    // Safe ONLY if something else is guaranteed to own the object while you use the returned pointer.
    T* get() const noexcept
    {
        if (const auto* sp = std::get_if<Shared>(&m_ptr))
            return sp->get();

        auto sp = std::get<Weak>(m_ptr).lock();
        return sp.get(); // may dangle immediately if sp was the last owner
    }

    struct ArrowProxy
    {
        Shared hold;
        T* operator->() const noexcept { return hold.get(); }
        explicit operator bool() const noexcept { return static_cast<bool>(hold); }
    };

    // Retains for the duration of the full "->" expression
    ArrowProxy operator->() const noexcept
    {
        ArrowProxy p{ lock_shared() };
        assert(p.hold && "SharedOrWeakPtr: operator-> on null/expired pointer");
        return p;
    }

    Shared lock_shared() const noexcept
    {
        if (const auto* sp = std::get_if<Shared>(&m_ptr))
            return *sp;
        return std::get<Weak>(m_ptr).lock();
    }

private:
    Variant m_ptr;
};


using OnResourceChangedFn = std::function<void(ResourceIdentifier, std::shared_ptr<Resource>)>;

// TODO: Actually use Epoch?
class ResourceRegistry {

    struct ResourceKey {
        uint32_t idx = 0;
    };

    struct Slot {
        SharedOrWeakPtr<Resource> resource;
        Resource* rawPointer = nullptr;
        uint32_t generation = 1;
        ResourceIdentifier id; // for debug / access checks / reverse mapping
        bool alive = false;
    };

    std::vector<Slot> slots;
    std::vector<uint32_t> freeList;

    // Interning map: ResourceIdentifier -> ResourceKey
    std::unordered_map<ResourceIdentifier, ResourceKey, ResourceIdentifier::Hasher> intern;

public:

    class RegistryHandle {
    public:
		RegistryHandle(ResourceKey k, 
            uint32_t gen, 
            uint64_t ep, 
            uint64_t globalIdx,
            uint32_t numMips = 0, 
            uint32_t arraySz = 0)
            : key(k),
    	generation(gen), 
        //tracker(tracker),
    	epoch(ep), 
    	globalResourceIndex(globalIdx),
    	numMipLevels(numMips), 
    	arraySize(arraySz) {}
		RegistryHandle() = default;
    	const ResourceKey& GetKey() const { return key; }
        uint32_t GetGeneration() const { return generation; }
        uint64_t GetEpoch() const { return epoch; }
        uint64_t GetGlobalResourceID() const { return globalResourceIndex; }
        uint32_t GetNumMipLevels() const { return numMipLevels; }
        uint32_t GetArraySize() const { return arraySize; }
        bool operator==(const RegistryHandle& other) const noexcept {
            return globalResourceIndex == other.globalResourceIndex;
        }
        friend inline org::Hash64 HashValue(const RegistryHandle& handle) {
            return static_cast<org::Hash64>(handle.GetGlobalResourceID());
        }
		//SymbolicTracker* GetStateTracker() const { return tracker; }
        // For ephemeral handles that bypass registry storage
        static RegistryHandle MakeEphemeral(Resource* raw) {
            RegistryHandle h;
            h.key = ResourceKey{ kEphemeralSlotIndex };
            h.generation = 0;
            h.epoch = 0;
            h.globalResourceIndex = raw->GetGlobalResourceID();
            //h.tracker = raw->GetStateTracker();
            h.numMipLevels = raw->GetMipLevels();
            h.arraySize = raw->GetArraySize();
            h.ephemeralPtr = raw;
            return h;
        }
        Resource* GetEphemeralPtr() const { return ephemeralPtr; }
        bool IsEphemeral() const { return key.idx == kEphemeralSlotIndex && generation == 0; }
    private:
    	ResourceKey key{};
        uint32_t generation = 0;   // for stale detection
        //SymbolicTracker* tracker;
        uint64_t epoch = 0;
        uint64_t globalResourceIndex; // For convenience

        uint32_t numMipLevels;
        uint32_t arraySize;
        Resource* ephemeralPtr = nullptr;  // Only set for ephemeral handles
    };

    void RegisterResolver(ResourceIdentifier const& id, std::shared_ptr<IResourceResolver> resolver) {
        m_resolvers[id] = std::move(resolver);
    }

    std::shared_ptr<IResourceResolver> GetResolver(ResourceIdentifier const& id) const {
        if (auto it = m_resolvers.find(id); it != m_resolvers.end()) {
            return it->second;
        }
        return nullptr;
    }

    bool HasResolver(ResourceIdentifier const& id) const {
        return m_resolvers.contains(id);
    }

    ResourceKey InternKey(ResourceIdentifier const& id) {
        if (auto it = intern.find(id); it != intern.end()) return it->second;

        uint32_t idx;
        if (!freeList.empty()) { idx = freeList.back(); freeList.pop_back(); }
        else { idx = (uint32_t)slots.size(); slots.emplace_back(); }

        slots[idx].id = id;
        slots[idx].alive = true;
        ResourceKey key{ idx };
        intern.emplace(id, key);
        return key;
    }

    RegistryHandle MakeEphemeralHandle(Resource* res) const {
        if (!res) {
            return RegistryHandle({}, 0, 0, 0, 0, 0);
        }

		// If the resource is already registered, return a normal handle
        // TODO: Is this fully valid? Or should we error? The user probably isn't doing this intentionally.
        if (auto existingHandle = GetHandleFor(res); existingHandle.has_value()) {
			spdlog::warn("Making ephemeral handle for already-registered resource '{}'. Returning normal handle instead.", res->GetName());
            return existingHandle.value();
		}

        // Use a sentinel index that won't collide with real slots
        // The handle is valid for dispatch purposes but won't resolve through the registry
        return RegistryHandle(
            ResourceKey{ kEphemeralSlotIndex },  // sentinel value
            0,  // generation 0
            m_epoch,
            res->GetGlobalResourceID(),
            res->GetMipLevels(),
            res->GetArraySize()
        );
    }

    RegistryHandle RegisterOrUpdate(ResourceIdentifier const& id, std::shared_ptr<Resource> res) {
        ResourceKey key = InternKey(id);
        Slot& s = slots[key.idx];

        const bool isSameResource = s.alive && s.rawPointer == res.get();

        // If this slot previously pointed at a different resource pointer,
        // remove its reverse-map entry so stale pointer->handle lookups
        // do not survive replacement.
        if (s.rawPointer && !isSameResource) {
            ForgetReverseMapping(s.rawPointer);
        }

        s.resource = res;
        s.rawPointer = res.get();

        // Preserve handle stability when the same resource object is re-registered.
        // Dynamic declaration refreshes routinely re-register stable resources during
        // CompileFrame, and bumping generation in that case invalidates cached handles
        // that were still valid for the same underlying object.
        if (!isSameResource) {
            s.generation++; // bump on first registration or true replacement
        }

        s.alive = true;
        s.id = id;

        RegistryHandle h(key,
            s.generation,
            m_epoch,
            res->GetGlobalResourceID(),
            res->GetMipLevels(), 
            res->GetArraySize());

        resourceToHandle[s.rawPointer] = h;
        concreteToHandle[res->GetGlobalResourceID()] = h;

        return h;
    }

    RegistryHandle RegisterAnonymous(const std::shared_ptr<Resource>& res) {
        return RegisterAnonymousBase(res);
    }

    RegistryHandle RegisterAnonymousWeak(const std::weak_ptr<Resource>& res) {
        return RegisterAnonymousBase(res);
	}

    std::optional<RegistryHandle> GetHandleFor(Resource* res) const {
		if (res == nullptr) return std::nullopt;
        if (auto it = resourceToHandle.find(res); it != resourceToHandle.end()) {
            return it->second;
		}
		return std::nullopt;
    }

    bool IsAnonymous(const RegistryHandle& h) const noexcept {
        if (h.IsEphemeral()) {
            return false;
        }
        if (h.GetKey().idx >= slots.size()) {
            return false;
        }

        const Slot& s = slots[h.GetKey().idx];
        if (!s.alive) {
            return false;
        }

        return s.id.segments.empty();
    }

    bool IsAnonymous(Resource* res) const noexcept {
        auto handle = GetHandleFor(res);
        return handle.has_value() && IsAnonymous(*handle);
    }

    std::optional<RegistryHandle> GetHandleFor(ResourceIdentifier const& id) const {
        auto it = intern.find(id);
        if (it == intern.end()) {
            return std::nullopt;
        }
        const ResourceKey key = it->second;
        if (key.idx >= slots.size()) {
            return std::nullopt;
        }
        const Slot& s = slots[key.idx];
        return GetHandleFor(s.resource.get());
    }

    void ReclaimExpiredAnonymous() {
        for (uint32_t idx = 0; idx < slots.size(); ++idx) {
            Slot& s = slots[idx];
            if (!s.alive) {
                continue;
            }
            if (!s.id.segments.empty()) {
                continue;
            }
            if (s.resource) {
                continue;
            }

            if (s.rawPointer) {
                ForgetReverseMapping(s.rawPointer);
                s.rawPointer = nullptr;
            }

            s.resource = SharedOrWeakPtr<Resource>{};
            s.alive = false;
            ++s.generation;
            m_anonymousSlotChanges.push_back(idx);
            freeList.push_back(idx);
        }
    }

    void TakeAnonymousSlotChanges(std::vector<uint32_t>& out) {
        if (!out.empty()) {
            out.clear();
        }
        if (m_anonymousSlotChanges.empty()) {
            return;
        }

        out = std::move(m_anonymousSlotChanges);
        m_anonymousSlotChanges.clear();
        std::sort(out.begin(), out.end());
        out.erase(std::unique(out.begin(), out.end()), out.end());
    }

    RegistryHandle MakeHandle(ResourceIdentifier const& id) const {
        auto it = intern.find(id);
        if (it == intern.end()) {
            // Numeric compatibility is resolved lazily, not interned once per
            // resource in every pass declaration. ID zero is a valid resource.
            const auto text = id.ToString();
            uint64_t concreteID = 0;
            const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), concreteID);
            if (error == std::errc{} && end == text.data() + text.size()) {
                if (auto concrete = concreteToHandle.find(concreteID);
                    concrete != concreteToHandle.end() && IsValid(concrete->second)) return concrete->second;
            }
            return RegistryHandle({}, 0, 0, 0, 0, 0);
        }

        const ResourceKey key = it->second;
        if (key.idx >= slots.size()) return RegistryHandle({}, 0, 0, 0, 0, 0);

        const Slot& s = slots[key.idx];
        if (!s.alive || !s.resource) return RegistryHandle({}, 0, 0, 0, 0, 0);

        RegistryHandle h(
            key,
            s.generation,
            m_epoch,
            s.resource->GetGlobalResourceID(),
                s.resource->GetMipLevels(), 
                s.resource->GetArraySize());

        return h;
    }

    Resource* Resolve(const RegistryHandle h) {
        if (h.IsEphemeral()) {
            return h.GetEphemeralPtr();
        }
        if (h.GetKey().idx >= slots.size()) {
            return nullptr;
        }
        Slot& s = slots[h.GetKey().idx];
        if (!s.alive || !s.resource) {
            return nullptr;
        }
        if (s.generation != h.GetGeneration()) {
            return nullptr; // stale handle
        }
        return s.resource.get();
    }

    Resource const* Resolve(RegistryHandle h) const {
        return const_cast<ResourceRegistry*>(this)->Resolve(h);
    }

    // allow "floating" handles that follow replacements
    Resource* Resolve(ResourceKey k) {
        if (k.idx >= slots.size()) return nullptr;
        Slot& s = slots[k.idx];
        return (s.alive ? s.resource.get() : nullptr);
    }

    bool IsValid(RegistryHandle h) const noexcept {
        if (h.GetKey().idx >= slots.size()) return false;
        const Slot& s = slots[h.GetKey().idx];
        return s.alive && s.resource && s.generation == h.GetGeneration();
    }

    std::string DescribeHandle(RegistryHandle h) const {
        std::ostringstream oss;
        if (h.IsEphemeral()) {
            oss << "ephemeral ptr=" << static_cast<const void*>(h.GetEphemeralPtr())
                << " resourceId=" << h.GetGlobalResourceID();
            return oss.str();
        }

        oss << "keyIdx=" << h.GetKey().idx
            << " handleGeneration=" << h.GetGeneration()
            << " handleEpoch=" << h.GetEpoch()
            << " handleResourceId=" << h.GetGlobalResourceID();

        if (h.GetKey().idx >= slots.size()) {
            oss << " slot=<out-of-range>";
            return oss.str();
        }

        const Slot& s = slots[h.GetKey().idx];
        const auto shared = s.resource.lock_shared();
        oss << " slotAlive=" << (s.alive ? 1 : 0)
            << " slotGeneration=" << s.generation
            << " slotId='" << s.id.ToString() << "'"
            << " slotRawPointer=" << static_cast<const void*>(s.rawPointer)
            << " slotHasResource=" << (shared ? 1 : 0);
        if (shared) {
            oss << " slotResourceId=" << shared->GetGlobalResourceID()
                << " slotResourceName='" << shared->GetName() << "'";
        }
        return oss.str();
    }

    // Unchecked: no declared-prefix enforcement. For RenderGraph/internal use.
    std::shared_ptr<Resource> RequestShared(ResourceIdentifier const& id) const {
		auto it = intern.find(id);
        if (it == intern.end()) {
            return nullptr;
        }
		const ResourceKey key = it->second;
        if (key.idx >= slots.size()) {
            return nullptr;
        }
        const Slot& s = slots[key.idx];
        if (!s.alive || !s.resource) {
            return nullptr;
        }
		return s.resource.lock_shared();
    }

    template<class T>
    std::shared_ptr<T> RequestSharedAs(ResourceIdentifier const& id) const {
        auto base = RequestShared(id);
        return std::dynamic_pointer_cast<T>(base);
    }

private:
    uint64_t m_epoch = 0;
    std::vector<uint32_t> m_anonymousSlotChanges;
    std::unordered_map<Resource*, RegistryHandle> resourceToHandle;
    std::unordered_map<uint64_t, RegistryHandle> concreteToHandle;

    void ForgetReverseMapping(Resource* pointer) {
        const auto old = resourceToHandle.find(pointer);
        if (old == resourceToHandle.end()) return;
        // Use the saved handle, never dereference an expired anonymous pointer.
        const auto concrete = concreteToHandle.find(old->second.GetGlobalResourceID());
        if (concrete != concreteToHandle.end() &&
            concrete->second.GetKey().idx == old->second.GetKey().idx &&
            concrete->second.GetGeneration() == old->second.GetGeneration()) concreteToHandle.erase(concrete);
        resourceToHandle.erase(old);
    }
	static constexpr uint32_t kEphemeralSlotIndex = UINT32_MAX;
    std::unordered_map<ResourceIdentifier, std::shared_ptr<IResourceResolver>, ResourceIdentifier::Hasher> m_resolvers;

    RegistryHandle RegisterAnonymousBase(SharedOrWeakPtr<Resource> res) {
        uint32_t idx;
        if (!freeList.empty()) { idx = freeList.back(); freeList.pop_back(); }
        else { idx = (uint32_t)slots.size(); slots.emplace_back(); }

        Slot& s = slots[idx];

        // If slot previously held a resource, remove reverse mapping.
        if (s.rawPointer) {
            ForgetReverseMapping(s.rawPointer);
        }

        s.resource = std::move(res);
        s.rawPointer = s.resource.get();
        s.generation++;
        s.alive = true;
        s.id = {};
        m_anonymousSlotChanges.push_back(idx);

        RegistryHandle h(
            ResourceKey{ idx },
            s.generation,
            m_epoch,
            s.resource->GetGlobalResourceID(),
            s.resource->GetMipLevels(),
            s.resource->GetArraySize()
        );

        resourceToHandle[s.rawPointer] = h;
        concreteToHandle[h.GetGlobalResourceID()] = h;
        return h;
    }
};

class ResourceRegistryView {
    ResourceRegistry& _global;
    std::vector<ResourceIdentifier>  _allowedPrefixes;
	std::unordered_set<uint64_t> _allowedConcreteResourceIDs;
	std::vector<std::function<bool(uint64_t)>> _allowedConcretePredicates;
	// The module bindings of the pass's extension, or null. The allowed prefixes hold the names the pass declared, which are
	// its logical names. So the access check uses the name the pass asks for, and the registry is asked for the host name.
	std::shared_ptr<const ModuleBindingScope> _moduleBindings;
    uint64_t epoch = 0; // guard

	const ResourceIdentifier& HostIdentifier(ResourceIdentifier const& id) const {
		return _moduleBindings && _moduleBindings->Translates() ? _moduleBindings->ToHost(id) : id;
	}
public:
	void AllowConcreteResourceID(uint64_t id) { _allowedConcreteResourceIDs.insert(id); }
	void SetModuleBindings(std::shared_ptr<const ModuleBindingScope> bindings) { _moduleBindings = std::move(bindings); }
	void AllowConcretePredicate(std::function<bool(uint64_t)> predicate) {
		_allowedConcretePredicates.push_back(std::move(predicate));
	}
    // allowed may contain BOTH leaf-ids *and* namespace-prefix ids
    template<class Iterable>
    ResourceRegistryView(ResourceRegistry& R, Iterable const& allowed)
        : _global(R)
    {
        for (auto const& id : allowed)
            _allowedPrefixes.push_back(id);
    }

    ResourceRegistryView(ResourceRegistry& global)
        : _global(global) {
    }

	// Move constructor
    ResourceRegistryView(ResourceRegistryView&& other) noexcept
        : _global(other._global),
          _allowedPrefixes(std::move(other._allowedPrefixes)),
          _allowedConcreteResourceIDs(std::move(other._allowedConcreteResourceIDs)),
          _allowedConcretePredicates(std::move(other._allowedConcretePredicates)),
          _moduleBindings(std::move(other._moduleBindings)),
          epoch(other.epoch) {
	}

    template<class T>
    T* Resolve(const ResourceRegistry::RegistryHandle h) const {
        if (h.GetEpoch() != epoch) {
            return nullptr;
        }
        Resource* r = _global.Resolve(h);
        auto casted = dynamic_cast<T*>(r);
        if (!casted) {
            throw std::runtime_error("Resource handle type mismatch");
        }
        return casted;
    }

    ResourceRegistry::RegistryHandle RequestHandle(ResourceIdentifier const& id) const {
        // prefix check (same as Request<T>)
        bool ok = false;
        for (auto const& prefix : _allowedPrefixes) {
            if (id == prefix || id.hasPrefix(prefix)) { ok = true; break; }
        }
		if (!ok) {
			const std::string text = id.ToString();
			uint64_t concreteID = 0;
			const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), concreteID);
			ok = error == std::errc{} && end == text.data() + text.size()
				&& _allowedConcreteResourceIDs.contains(concreteID);
			if (!ok && error == std::errc{} && end == text.data() + text.size()) {
				for (const auto& predicate : _allowedConcretePredicates)
					if (predicate && predicate(concreteID)) { ok = true; break; }
			}
		}
        if (!ok) {
            throw std::runtime_error(
                "Access denied to \"" + id.ToString() + "\" (not declared)");
        }

        // mint handle from registry (key+generation), then stamp view epoch
        auto h = _global.MakeHandle(HostIdentifier(id));
        if (h.GetGeneration() == 0) {
            throw std::runtime_error("Unknown resource: \"" + id.ToString() + "\"");
        }
        if (h.GetGeneration() == 0) {
            // Shouldn't happen if base != nullptr, but keeps behavior robust.
            throw std::runtime_error("Failed to mint handle for: \"" + id.ToString() + "\"");
        }

        //h.epoch = epoch;
        return h;
    }
    
    template<class T>
    T* RequestPtr(ResourceIdentifier const& id) const {
        auto h = RequestHandle(id);
        if (!IsValid(h)) return nullptr;
        return Resolve<T>(h);
    }

    std::shared_ptr<Resource> RequestShared(ResourceIdentifier const& id) const {
        auto h = RequestHandle(id);
        if (!IsValid(h)) return nullptr;
        return _global.RequestShared(HostIdentifier(id));
    }

    template<class T>
    std::shared_ptr<T> RequestSharedAs(ResourceIdentifier const& id) const {
        return std::dynamic_pointer_cast<T>(RequestShared(id));
    }

    // The resolver behind a declared name, or null when the name is a resource's.
    std::shared_ptr<IResourceResolver> FindResolver(ResourceIdentifier const& id) const {
        return _global.GetResolver(HostIdentifier(id));
    }

    std::shared_ptr<IResourceResolver> RequestResolver(ResourceIdentifier const& id) const {
        // Prefix check (same as resources)
        bool ok = false;
        for (auto const& prefix : _allowedPrefixes) {
            if (id == prefix || id.hasPrefix(prefix)) { ok = true; break; }
        }
        if (!ok) {
            throw std::runtime_error(
                "Access denied to resolver \"" + id.ToString() + "\" (not declared)");
        }

        auto resolver = _global.GetResolver(HostIdentifier(id));
        if (!resolver) {
            throw std::runtime_error("Unknown resolver: \"" + id.ToString() + "\"");
        }
        return resolver;
    }

    template<typename T>
    std::vector<std::shared_ptr<T>> ResolveAs(ResourceIdentifier const& id) const {
        auto resolver = RequestResolver(id);
        return resolver->ResolveAs<T>();
    }

    bool IsValid(ResourceRegistry::RegistryHandle h) const noexcept {
        if (h.GetGeneration() == 0) return false;
        if (h.GetEpoch() != epoch)  return false;

        // Delegate to registry for slot checks
        return _global.IsValid(h);
    }

    // let the pass declare an entire namespace at once:
    bool DeclaredNamespace(ResourceIdentifier const& ns) const {
        for (auto const& p : _allowedPrefixes)
            if (p == ns) return true;
        return false;
    }
};


} // namespace org

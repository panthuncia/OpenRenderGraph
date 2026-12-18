#pragma once
#include <concepts>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <typeinfo>
#include <utility>
#include <vector>

#include <spdlog/spdlog.h>

#include "RenderPasses/Base/RenderPass.h"

namespace org {

// The declaration implementation is currently the superset graphics builder;
// queue preference and declared operations determine the compiler queue class.
// Keeping this alias here gives pass authors one API while graph storage is
// collapsed from its historical graphics/compute/copy variants.
using PassBuilder = RenderPassBuilder;
using PassPrepareContext = FramePreparationContext;
using PassRecordContext = RecordingContext;

template<class Data>
concept OwnedPassFrameData = std::movable<Data>
    && !std::is_pointer_v<Data>
    && !std::is_reference_v<Data>;

struct EmptyPassFrameData {};
struct NoPassBindings {};

// One author-facing pass contract for synchronous and asynchronous execution:
//
//   Bindings Declare(PassBuilder&);                                  // tokens and pipelines; immutable until rebuild
//   void Update(const UpdateExecutionContext&);                      // optional: resizes and other structural work
//   FrameData Prepare(const Bindings&, const PassPrepareContext&);        // optional: this frame's values
//   static void Record(const Bindings&, const FrameData&, PassRecordContext&);
//   void Revision(std::vector<uint64_t>&) const;                     // optional: opts into kept-recording reuse
//   static bool SkipsAtExecution(const Bindings&, const FrameData&, const PassRecordContext&);  // optional, see below
//
// Update and Prepare run on the preparation owner, one frame at a time, and may change the pass. Record runs
// later, possibly on a worker, and may be replayed. It reads only its arguments. It resolves everything else
// through the context, against the frame the packet was prepared for. That includes declared views, resources and
// pipelines. A pass without declared bindings writes `void Declare(PassBuilder&)`,
// `FrameData Prepare(const PassPrepareContext&)` and `static void Record(const FrameData&, PassRecordContext&)`
// (or `static void Record(PassRecordContext&)` without frame data).
//
// Revision appends what Record's output depends on beyond its bindings and the frame's resources: settings,
// pass state, pipeline generations. While it stays equal, a kept recording of the pass may be submitted again
// instead of recording anew. A pass without it is never part of a kept recording. The revision audit
// (RenderGraph::SetKeptRecordingAudit) checks it by preparing anyway and comparing FrameData, so give FrameData an
// `operator==` (a defaulted one is enough).
//
// SkipsAtExecution is asked only when the pass is recorded at execution (ExternalPassDesc::RecordAtExecution), after the run's
// commit. True means the pass has nothing to do this run: its recorder records the barriers around it and nothing else (no
// Record, no debug label, no timestamps). A pass without declared bindings writes
// `static bool SkipsAtExecution(const FrameData&, const PassRecordContext&)`.
//
// `static constexpr bool kRecordKeyedBySkip = true;` (optional, with SkipsAtExecution): Record's commands for a run depend on
// the run only through SkipsAtExecution's answer. A gated copy or clear is such a pass. A kept recording's late batch made only
// of such passes keeps its list while the answers stay the same (PreparedPass::KeyedBySkip).
// `static uint64_t RecordKeyAtExecution(const Bindings&, const FrameData&, const PassRecordContext&);` (optional, with
// kRecordKeyedBySkip): what else Record's commands depend on, as a key, such as a hash of a run's draw list whose values a latch
// carries. The kept list is reused only while the keys stay the same too. It may read only Run().
// `static constexpr bool kRecordOnWorker = true;` (optional, with RecordAtExecution): in an inline late batch, the pass may be
// recorded on a late recording worker rather than the thread that committed its run (PreparedPass::RecordsOnWorker). Record
// may then read only Run(), its bindings and frame data, and state that stays unchanged until the next frame begins.
// `static bool RecordOnWorker();` (optional, instead of kRecordOnWorker): the same, decided when the pass is prepared, for a
// pass whose application chooses at run time.
// `static std::shared_ptr<const PassSkipGroup> SkipGroup(const FrameData&);` (optional, with SkipsAtExecution): the group the
// pass skips with (PassSkipGroup), or null.
// `static void WhenRecordable(const Bindings&, const FrameData&, const PassRecordContext&, std::function<void()> open);`
// (optional, with kRecordOnWorker; undeclared: without the bindings): for a pass whose Record needs inputs its run's commit
// started but may not have finished, such as culls on a pool. It calls open once, when they are in for Run(): at once, or on
// the thread that brings the last. A late recording job goes to a worker only then (PreparedPass::WhenRecordable). It may read
// only Run().
template<class Derived, OwnedPassFrameData FrameData = EmptyPassFrameData, class Bindings = NoPassBindings>
class TypedRenderGraphPass : public RenderPass {
public:
    using PreparedData = FrameData;

    bool UsesTypedPreparation() const noexcept final { return true; }

    static constexpr bool kHasRevision = requires(const Derived& pass, std::vector<uint64_t>& out) {
        { pass.Revision(out) } -> std::same_as<void>;
    };

    bool RevisionHash(uint64_t& hash) const final {
        if constexpr (kHasRevision) {
            // Kept per thread: asked for every pass of a stage each frame, so it allocates nothing once it has grown.
            thread_local std::vector<uint64_t> revision;
            revision.clear();
            static_cast<const Derived*>(this)->Revision(revision);
            uint64_t value = 1469598103934665603ull;
            for (const auto word : revision) value = (value ^ word) * 1099511628211ull;
            hash = value ^ revision.size();
            return true;
        } else {
            (void)hash;
            return false;
        }
    }

    bool RevisionRows(std::vector<uint64_t>& rows) const final {
        if constexpr (kHasRevision) {
            rows.clear();
            static_cast<const Derived*>(this)->Revision(rows);
            return true;
        } else {
            (void)rows;
            return false;
        }
    }

    PreparedPass PrepareFrame(FramePreparationContext& context) final {
        context.resourceUses = context.preparedResourceUses ? context.preparedResourceUses : this->ResourceUses();
        auto collector = std::make_shared<PreparedDependencyCollector>();
        auto typedContext = context;
        typedContext.dependencyCollector = collector;
        std::shared_ptr<const DeclaredRecordingScope> scope;
        if (context.bindings && context.resourceSlots) {
            auto declared = std::make_shared<DeclaredRecordingScope>();
            declared->layout = context.resourceUses;
            declared->views = context.ResolveDeclaredViewTable();
            declared->namedGroupViews = context.ResolveNamedGroupViews();
            declared->backendInstance = context.backendInstance;
            scope = std::move(declared);
        }
        if constexpr (!std::same_as<Bindings, NoPassBindings>) {
            static_assert(std::copy_constructible<Bindings>, "Declared bindings must be values");
            const auto declaredBindings = context.preparedBindings
                ? std::static_pointer_cast<const Bindings>(context.preparedBindings) : m_declaredBindings;
            if (!declaredBindings || !scope) throw std::logic_error("Declared pass prepared without resolved declarations");
            FrameData data = [&]() -> FrameData {
                if constexpr (requires(Derived& pass, const Bindings& bindings, const PassPrepareContext& prepare) {
                    { pass.Prepare(bindings, prepare) } -> std::same_as<FrameData>;
                }) return static_cast<Derived*>(this)->Prepare(*declaredBindings, typedContext);
                else {
                    static_assert(std::same_as<FrameData, EmptyPassFrameData>,
                        "Declared passes with frame data require FrameData Prepare(const Bindings&, const PassPrepareContext&)");
                    return {};
                }
            }();
            return PreparedPass::FromTyped<DeclaredRecorder>(
                DeclaredFrame{*declaredBindings, std::move(data), context.bindings, context.resourceSlots, std::move(scope)},
                std::move(*collector).Freeze(), context.invocationArena);
        } else {
            FrameData data = [&]() -> FrameData {
                if constexpr (requires(Derived& pass, const PassPrepareContext& prepare) {
                    { pass.Prepare(prepare) } -> std::same_as<FrameData>;
                }) return static_cast<Derived*>(this)->Prepare(typedContext);
                else {
                    static_assert(std::same_as<FrameData, EmptyPassFrameData>,
                        "Passes with frame data require FrameData Prepare(const PassPrepareContext&)");
                    return {};
                }
            }();
            return PreparedPass::FromTyped<UndeclaredRecorder>(
                UndeclaredFrame{std::move(data), context.bindings, context.resourceSlots, std::move(scope)},
                std::move(*collector).Freeze(), context.invocationArena);
        }
    }

    // Both Off and Async modes execute the owned packet produced above. Keep
    // the historical virtual solely as an ABI bridge and fail loudly if graph
    // execution ever attempts to re-enter a typed pass through it.
    PassReturn Execute(PassExecutionContext&) final {
        throw std::logic_error(
            "TypedRenderGraphPass reached the removed legacy Execute route");
    }

    void Setup() final {
        if constexpr (requires(Derived& pass) { pass.Initialize(); })
            static_cast<Derived*>(this)->Initialize();
    }
    void Cleanup() final {
        if constexpr (requires(Derived& pass) { pass.ShutdownPass(); })
            static_cast<Derived*>(this)->ShutdownPass();
    }

private:
    std::shared_ptr<const Bindings> m_declaredBindings;

    // A recording failure names the pass in the log, then propagates unchanged. Record runs on a worker, where
    // nothing else could tell which pass failed.
    template<class Fn>
    static void Named(Fn&& record) {
        try { record(); }
        catch (const std::exception& error) {
            spdlog::error("{} failed to record: {}", typeid(Derived).name(), error.what());
            throw;
        }
    }
    static RecordingContext Scoped(RecordingContext& context,
        const std::shared_ptr<const FrozenExecutionBindings>& resources,
        const std::shared_ptr<const FramePreparationContext::ResourceSlots>& slots,
        const std::shared_ptr<const DeclaredRecordingScope>& scope) {
        return resources && slots ? context.WithDeclaredResources(resources, slots, scope) : context;
    }
    struct DeclaredFrame {
        Bindings bindings;
        FrameData data;
        std::shared_ptr<const FrozenExecutionBindings> resources;
        std::shared_ptr<const FramePreparationContext::ResourceSlots> slots;
        std::shared_ptr<const DeclaredRecordingScope> scope;
    };
    // Whether the pass may be recorded on a late recording worker (kRecordOnWorker or RecordOnWorker(), see the contract above).
    static bool RecordsOnWorkerOf() {
        if constexpr (requires { { Derived::RecordOnWorker() } -> std::convertible_to<bool>; }) return Derived::RecordOnWorker();
        else if constexpr (requires { Derived::kRecordOnWorker; }) return Derived::kRecordOnWorker;
        else return false;
    }
    // Whether the pass declares kRecordKeyedBySkip (see the contract above).
    static consteval bool KeyedBySkipOf() {
        if constexpr (requires { Derived::kRecordKeyedBySkip; }) return Derived::kRecordKeyedBySkip;
        else return false;
    }
    // The pass's skip group (see the contract above), or null.
    static std::shared_ptr<const PassSkipGroup> SkipGroupOf(const FrameData& data) {
        if constexpr (requires { { Derived::SkipGroup(data) } -> std::convertible_to<std::shared_ptr<const PassSkipGroup>>; })
            return Derived::SkipGroup(data);
        else return nullptr;
    }
    struct DeclaredRecorder {
        static void Record(const DeclaredFrame& frame, PassRecordContext& context) {
            auto scoped = Scoped(context, frame.resources, frame.slots, frame.scope);
            Named([&] {
                if constexpr (requires(PassRecordContext& record) { Derived::Record(frame.bindings, frame.data, record); })
                    Derived::Record(frame.bindings, frame.data, scoped);
                else {
                    static_assert(std::same_as<FrameData, EmptyPassFrameData>,
                        "Declared passes require static void Record(const Bindings&, const FrameData&, PassRecordContext&)");
                    Derived::Record(frame.bindings, scoped);
                }
            });
        }
        static bool SkipsAtExecution(const DeclaredFrame& frame, const PassRecordContext& context) {
            if constexpr (requires(const PassRecordContext& record) {
                { Derived::SkipsAtExecution(frame.bindings, frame.data, record) } -> std::convertible_to<bool>;
            }) return Derived::SkipsAtExecution(frame.bindings, frame.data, context);
            else return false;
        }
        static uint64_t RecordKeyAtExecution(const DeclaredFrame& frame, const PassRecordContext& context) {
            if constexpr (requires(const PassRecordContext& record) {
                { Derived::RecordKeyAtExecution(frame.bindings, frame.data, record) } -> std::convertible_to<uint64_t>;
            }) return Derived::RecordKeyAtExecution(frame.bindings, frame.data, context);
            else return 0;
        }
        static constexpr bool kKeyedBySkip = KeyedBySkipOf();
        static bool RecordsOnWorker() { return RecordsOnWorkerOf(); }
        static std::shared_ptr<const PassSkipGroup> SkipGroup(const DeclaredFrame& frame) { return SkipGroupOf(frame.data); }
        static void WhenRecordable(const DeclaredFrame& frame, const PassRecordContext& context, std::function<void()> open)
            requires requires(const Bindings& bindings, const FrameData& data, const PassRecordContext& record, std::function<void()> ready) {
                Derived::WhenRecordable(bindings, data, record, std::move(ready));
            }
        {
            Derived::WhenRecordable(frame.bindings, frame.data, context, std::move(open));
        }
        // The kept-recording audit compares the author's frame data only: the recording's key covers the bindings.
        static std::shared_ptr<const PreparedFrameDataAudit> AuditFrameData(const DeclaredFrame& frame) { return MakeFrameDataAudit(frame.data); }
    };
    struct UndeclaredFrame {
        FrameData data;
        std::shared_ptr<const FrozenExecutionBindings> resources;
        std::shared_ptr<const FramePreparationContext::ResourceSlots> slots;
        std::shared_ptr<const DeclaredRecordingScope> scope;
    };
    struct UndeclaredRecorder {
        static void Record(const UndeclaredFrame& frame, PassRecordContext& context) {
            auto scoped = Scoped(context, frame.resources, frame.slots, frame.scope);
            Named([&] {
                if constexpr (requires(PassRecordContext& record) { Derived::Record(frame.data, record); })
                    Derived::Record(frame.data, scoped);
                else {
                    static_assert(std::same_as<FrameData, EmptyPassFrameData>,
                        "Passes require static void Record(const FrameData&, PassRecordContext&)");
                    Derived::Record(scoped);
                }
            });
        }
        static bool SkipsAtExecution(const UndeclaredFrame& frame, const PassRecordContext& context) {
            if constexpr (requires(const PassRecordContext& record) {
                { Derived::SkipsAtExecution(frame.data, record) } -> std::convertible_to<bool>;
            }) return Derived::SkipsAtExecution(frame.data, context);
            else return false;
        }
        static uint64_t RecordKeyAtExecution(const UndeclaredFrame& frame, const PassRecordContext& context) {
            if constexpr (requires(const PassRecordContext& record) {
                { Derived::RecordKeyAtExecution(frame.data, record) } -> std::convertible_to<uint64_t>;
            }) return Derived::RecordKeyAtExecution(frame.data, context);
            else return 0;
        }
        static constexpr bool kKeyedBySkip = KeyedBySkipOf();
        static bool RecordsOnWorker() { return RecordsOnWorkerOf(); }
        static std::shared_ptr<const PassSkipGroup> SkipGroup(const UndeclaredFrame& frame) { return SkipGroupOf(frame.data); }
        static void WhenRecordable(const UndeclaredFrame& frame, const PassRecordContext& context, std::function<void()> open)
            requires requires(const FrameData& data, const PassRecordContext& record, std::function<void()> ready) {
                Derived::WhenRecordable(data, record, std::move(ready));
            }
        {
            Derived::WhenRecordable(frame.data, context, std::move(open));
        }
        static std::shared_ptr<const PreparedFrameDataAudit> AuditFrameData(const UndeclaredFrame& frame) { return MakeFrameDataAudit(frame.data); }
    };

protected:
    void DeclareResourceUsages(RenderPassBuilder* builder) final {
        if constexpr (std::same_as<Bindings, NoPassBindings>) {
            static_assert(requires(Derived& pass, PassBuilder& declaration) {
                { pass.Declare(declaration) } -> std::same_as<void>;
            }, "Typed passes require void Declare(PassBuilder&)");
            static_cast<Derived*>(this)->Declare(*builder);
        } else {
            static_assert(requires(Derived& pass, PassBuilder& declaration) {
                { pass.Declare(declaration) } -> std::same_as<Bindings>;
            }, "Declared passes require Bindings Declare(PassBuilder&)");
            m_declaredBindings = std::make_shared<const Bindings>(static_cast<Derived*>(this)->Declare(*builder));
            this->SetDeclaredBindings(m_declaredBindings);
        }
        this->SetResourceUses(GetResourceUses(*builder));
    }
};

} // namespace org

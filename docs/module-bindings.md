# Module bindings

A module is an extension (`IRenderGraphExtension`) written against names of its own, so that one module can run in hosts
that name their resources and passes differently. The types are in `include/Render/RenderGraph/ModuleBindings.h`.

## The model

A module may describe itself with a `ModuleManifest`, returned from `IRenderGraphExtension::GetManifest`:

- **Imports.** The resources it needs from the host, by logical name (`"HairIn::Camera"`). Each is required or optional,
  and may carry a shape check: a `ResourceKind` (buffer or texture) and a format.
- **Anchors** it places passes against, and anchors it exports.
- **Epochs** it uses.
- **Exports**: the resources it makes itself (see [Exports and kept state](#exports-and-kept-state)).

The host gives each extension instance a `ModuleBindings` table when it adds it:

```cpp
org::ModuleBindings bindings;
bindings.resources = {{"HairIn::Camera", "Builtin::CameraBuffer"}, {"HairIn::Depth", "Builtin::PrimaryCamera::Depth"}};
bindings.anchors = {{"shading.before-lighting-resolve", "LightingResolve"}, {"post.before-tonemap", ""}};
bindings.epochs = {{"hair.simulate", 2}};
host.AddExtension("hair", [] { return std::make_unique<HairModule>(); }, {}, std::move(bindings));
```

The graph then translates the module's names into the host's:

- **Resources.** Lookups and registrations made by the extension (in `PrepareForBuild`, `Initialize`,
  `GatherStructuralPasses`, `FinishBuild`, `AfterExecute`, `Shutdown`) and by its passes (declarations, redeclarations,
  `Setup`, the pass's `ResourceRegistryView`, provider keys, resolvers) go to the bound host resource. The extension's
  passes keep a shared pointer to the extension's bindings (`PassParameters::moduleBindings`), so a pass that declares
  again later (`IDynamicDeclaredResources`) resolves the same way. `RenderGraph::LookedUp` records the host name, so
  `GraphHost::RequestRebuildFor` still finds the graphs that use it.
- **Anchors.** The `after` and `before` lists of an `ExternalInsertPoint` are resolved when the graph orders the passes.
  An anchor bound to `""` drops that constraint.
- **Epochs.** `ExternalPassDesc::SymbolicEpoch(name)` takes its epoch from `bindings.epochs` before the graph filters passes
  by epoch.

A name the table does not map passes through unchanged. An extension without bindings or a manifest behaves exactly as
before, and a graph with no translating bindings never reads the binding scope.

## What stays logical

Shader slots and the pass's own checks use the module's names:

- the names in a pass's declared use layout (`NameUseViews`), so `ResourceDescriptorIndex(HairIn::Camera)` in module HLSL
  binds the host resource the name is bound to;
- the identifiers a pass declared, which its `ResourceRegistryView` checks access by. A pass that declared `X` may request
  `X` at execution and gets the host resource;
- the feature domains a declaration activates, because slot resolution checks them by the slot name.

Logical names are `"::"`-segmented with no dots. `ValidateModuleManifest` refuses a dotted import when the extension is
registered.

## Hosts that wrap or forward a module's passes

A host may register a wrapper around a module's extension (BasicRenderer's `EpochTaggedExtension` tags each pass with a frame
epoch) and may hand some of its passes to another graph to materialize (a later epoch's). The bindings still apply:

- `ExternalPassDesc::bindingScope` carries a pass's own scope. The graph translates the pass's names, resolves its symbolic
  epoch and anchors, and validates its imports through it instead of the gathering extension's scope, and switches
  translation on in a graph none of whose own extensions has bindings.
- `ModuleBindingScope::ResolveAnchor` accepts a host pass name the bindings map to, so a host may resolve anchors before the
  graph does (strict bindings do not reject the already-resolved name).
- The wrapper forwards `GetManifest` and `GetExportProvider` (the wrapped extension, when it is the provider), so the graph
  registers the module's exports. Kept state asked for by the wrapped extension is keyed by the wrapper's registration.
- `RenderGraph::IsModuleImportBound` called with an extension the graph did not register directly (the wrapped one) answers
  from the scope applied on the calling thread, which is the module's during the calls the graph makes into the wrapper.

## Exports and kept state

A module that makes resources of its own lists them in `ModuleManifest::exports`: a logical name, a `ResourceKind` and a
`ResourceLifetime`.

- **Frame**: made and filled each frame, or remade when the graph rebuilds.
- **Persistent**: kept across frames and rebuilds, sized by the module (kept state, below).
- **Published**: content-sized and versioned. The module posts intents to a publication service
  (`ORGModuleServices::IModulePublicationService`) and binds the version a frame accepted; the service owns resizing.

An export is the module's to provide unless the host names it in `ModuleBindings::supplied`:

- The graph registers an extension whose manifest has exports as a resource provider after its `PrepareForBuild`: the
  provider `IRenderGraphExtension::GetExportProvider` returns, or the extension itself if that is null and the extension is
  an `IResourceProvider`. The extension does not call `RegisterProvider` itself. Keys and resolver keys that the host
  supplies are left out.
- For a supplied export the host registers the resource under the bound host name, and the module is never asked for it.
  `ValidateSuppliedExports` refuses a supplied name that is not one of the module's exports.
- After the extensions gather their passes, every unsupplied export must have been provided. Otherwise the build fails
  naming the module, the extension and the export. A lookup of a missing export (supplied or not) fails the same way.
- Two owners for one export fail the build naming both: two extensions exporting one host name, the host registering an
  export it did not supply, or a module registering an export the host supplies. A host registration made before the
  module is added is not caught.
- A logical name is either imported or exported, not both.

Kept state is how a module holds Persistent resources across rebuilds without the host naming its types. The extension
asks for it with `RenderGraph::KeptState<T>(*this)`, which returns one `std::shared_ptr<T>` per extension registration id
and makes it on first use. Each graph a `GraphHost` makes shares the host's `KeptStateStore`, so state made in one build is
found by the next, and by the same extension removed and added again: `RemoveExtension` does not drop it, because hosts
remove and re-add extensions to change the set. `GraphHost::DropKeptState(id)` drops it; otherwise it lives as long as the
host. Asking for an id's state with a different type throws.

## Validation

When an extension with a manifest declares its first pass, every required import must resolve: the name it is bound to
(or the logical name, unmapped) must be a registered resource, a provider key or a resolver. Otherwise the build fails
with a message naming the module, the extension, the pass, the logical name and the host name. Imports with a kind or
format are checked against the registered resource.

An optional import may stay unbound. The module asks `RenderGraph::IsModuleImportBound(*this, "HairIn::Shadows")` in
`GatherStructuralPasses` and skips the passes that need it. A shader slot of an undeclared name read through
`OptionalResourceDescriptorIndex` binds `UINT32_MAX`, as for any optional slot.

With `strict = true`, a resource name or anchor that is neither mapped nor under `ownedPrefix` is an error, as is a
symbolic epoch the table does not map. Use it to find places where a module names a host resource directly. Module-owned
resources live under `ownedPrefix` (for example `"Hair::"`). Two instances of one module that both own resources map those
names to distinct host names, for example `{"Hair::State", "HairA::State"}`.

## Feature domains

`FeatureDomainRegistry` holds no domains of its own. A host registers its domains once at startup with
`FeatureDomainRegistry::Get().RegisterResourceDomain(prefix, domain)`.
